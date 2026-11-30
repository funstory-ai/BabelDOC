"""Sequential PyMuPDF render and stream-application service for scan detection."""

import hashlib
import logging
import math
import re

import cv2
import numpy as np
import pymupdf
from skimage.metrics import structural_similarity

from babeldoc.format.pdf.document_il.utils.raster_geometry import with_pixel_budget

logger = logging.getLogger("babeldoc.format.pdf.document_il.midend.detect_scanned_file")


class ScanFileService:
    cleanup_methods = frozenset({"close"})

    def __init__(self):
        self.pdf = None
        self.before = {}
        self.records = []
        self.applications = []
        self._case3_before_doc = None
        self._case3_after_doc = None
        self._case3_keep_cache = None

    def begin(self, path):
        self.pdf = pymupdf.open(path)
        self.before.clear()

    def render_before(self, page_number):
        geometry = with_pixel_budget(
            self.pdf[page_number], 72, normalize_rotation=False
        )
        image = geometry.image[:, :, ::-1]
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        self.before[page_number] = (geometry, gray)
        self.records.append(
            {
                "page": page_number,
                "before_sha256": hashlib.sha256(gray.tobytes()).hexdigest(),
            }
        )

    @classmethod
    def _replace_stream(cls, pdf, xref, stream):
        pdf.update_stream(xref, stream)

    @classmethod
    def _ensure_resources(cls, pdf, xref, stream, candidates):
        # Keep the same order and helper behavior as PDFCreater's 0.6.4 writer.
        from babeldoc.format.pdf.document_il.backend.pdf_assembler import PdfAssembler

        PdfAssembler._ensure_stream_extgstate_resources(pdf, xref, stream, candidates)
        PdfAssembler._ensure_stream_shading_resources(pdf, xref, stream, candidates)

    @classmethod
    def _snapshot_xref_and_resources(cls, pdf, target_xref, saved_objects):
        from babeldoc.format.pdf.document_il.backend.pdf_assembler import PdfAssembler

        if target_xref not in saved_objects:
            saved_objects[target_xref] = pdf.xref_object(target_xref, compressed=False)
        res_type, res_val = pdf.xref_get_key(target_xref, "Resources")
        res_xref = PdfAssembler._parse_xref_ref(res_val) if res_type == "xref" else None
        if res_xref is not None:
            if res_xref not in saved_objects:
                saved_objects[res_xref] = pdf.xref_object(res_xref, compressed=False)
            res_holder = res_xref
            prefix = ""
        elif res_type == "dict":
            res_holder = target_xref
            prefix = "Resources/"
        else:
            return
        for kind in ("XObject", "ExtGState", "Shading"):
            k_type, k_val = pdf.xref_get_key(res_holder, f"{prefix}{kind}")
            k_xref = PdfAssembler._parse_xref_ref(k_val) if k_type == "xref" else None
            if k_xref is not None and k_xref not in saved_objects:
                saved_objects[k_xref] = pdf.xref_object(k_xref, compressed=False)

    @classmethod
    def _materialize_inherited_page_resources(cls, pdf, page_xref):
        from babeldoc.format.pdf.document_il.backend.pdf_assembler import PdfAssembler

        res_type, _ = pdf.xref_get_key(page_xref, "Resources")
        if res_type != "null":
            return
        cur = page_xref
        visited = set()
        for _ in range(64):
            if cur in visited:
                break
            visited.add(cur)
            p_type, p_val = pdf.xref_get_key(cur, "Parent")
            parent_xref = (
                PdfAssembler._parse_xref_ref(p_val) if p_type == "xref" else None
            )
            if parent_xref is None:
                break
            r_type, r_val = pdf.xref_get_key(parent_xref, "Resources")
            if r_type != "null":
                if r_type == "xref":
                    r_xref = PdfAssembler._parse_xref_ref(r_val)
                    if r_xref is not None:
                        pdf.xref_set_key(
                            page_xref,
                            "Resources",
                            pdf.xref_object(r_xref, compressed=False),
                        )
                elif r_type == "dict":
                    pdf.xref_set_key(page_xref, "Resources", r_val)
                break
            cur = parent_xref

    @classmethod
    def _isolate_xref_resources(
        cls, pdf, target_xref, isolated_set, saved_objects=None
    ):
        from babeldoc.format.pdf.document_il.backend.pdf_assembler import PdfAssembler

        if target_xref in isolated_set:
            return
        if saved_objects is not None:
            cls._snapshot_xref_and_resources(pdf, target_xref, saved_objects)
        cls._materialize_inherited_page_resources(pdf, target_xref)
        res_type, res_val = pdf.xref_get_key(target_xref, "Resources")
        res_xref = PdfAssembler._parse_xref_ref(res_val) if res_type == "xref" else None
        if res_xref is not None:
            new_res_xref = pdf.get_new_xref()
            pdf.update_object(new_res_xref, pdf.xref_object(res_xref, compressed=False))
            pdf.xref_set_key(target_xref, "Resources", f"{new_res_xref} 0 R")
            res_holder = new_res_xref
            prefix = ""
        elif res_type == "dict":
            res_holder = target_xref
            prefix = "Resources/"
        else:
            isolated_set.add(target_xref)
            return

        for kind in ("XObject", "ExtGState", "Shading"):
            k_type, k_val = pdf.xref_get_key(res_holder, f"{prefix}{kind}")
            k_xref = PdfAssembler._parse_xref_ref(k_val) if k_type == "xref" else None
            if k_xref is not None:
                new_k_xref = pdf.get_new_xref()
                pdf.update_object(new_k_xref, pdf.xref_object(k_xref, compressed=False))
                pdf.xref_set_key(res_holder, f"{prefix}{kind}", f"{new_k_xref} 0 R")
        isolated_set.add(target_xref)

    @classmethod
    def _clone_form_xref(cls, pdf, orig_xref, clean_obj_str=None):
        from babeldoc.format.pdf.document_il.backend.pdf_assembler import PdfAssembler

        obj_str = (
            clean_obj_str
            if clean_obj_str is not None
            else pdf.xref_object(orig_xref, compressed=False)
        )
        new_xref = pdf.get_new_xref()
        pdf.update_object(new_xref, obj_str)
        for key in ("Filter", "DecodeParms"):
            try:
                pdf.xref_set_key(new_xref, key, "null")
            except Exception:
                pass
        res_type, res_val = pdf.xref_get_key(new_xref, "Resources")
        res_xref = PdfAssembler._parse_xref_ref(res_val) if res_type == "xref" else None
        if res_xref is not None:
            new_res_xref = pdf.get_new_xref()
            pdf.update_object(new_res_xref, pdf.xref_object(res_xref, compressed=False))
            pdf.xref_set_key(new_xref, "Resources", f"{new_res_xref} 0 R")
            res_holder = new_res_xref
            prefix = ""
        elif res_type == "dict":
            res_holder = new_xref
            prefix = "Resources/"
        else:
            return new_xref

        for kind in ("XObject", "ExtGState", "Shading"):
            k_type, k_val = pdf.xref_get_key(res_holder, f"{prefix}{kind}")
            k_xref = PdfAssembler._parse_xref_ref(k_val) if k_type == "xref" else None
            if k_xref is not None:
                new_k_xref = pdf.get_new_xref()
                pdf.update_object(new_k_xref, pdf.xref_object(k_xref, compressed=False))
                pdf.xref_set_key(res_holder, f"{prefix}{kind}", f"{new_k_xref} 0 R")
        return new_xref

    @classmethod
    def _bind_xobject_resource(cls, pdf, caller_xref, name, target_xref):
        from babeldoc.format.pdf.document_il.backend.pdf_assembler import PdfAssembler

        PdfAssembler._set_resource_ref(
            pdf, caller_xref, "XObject", name, f"{target_xref} 0 R"
        )

    @staticmethod
    def _rewrite_do_call_name(stream_bytes, old_name, new_name):
        pattern = re.compile(
            rb"/"
            + re.escape(old_name.encode("latin-1"))
            + rb"(?=\s+Do(?=$|[\s/\[\(<>%]))"
        )
        return pattern.sub(b"/" + new_name.encode("latin-1"), stream_bytes)

    def _pick_non_colliding_alias(
        self, pdf_doc, caller_xref, source_name, call_name, target_xref, seq_state
    ):
        from babeldoc.format.pdf.document_il.backend.pdf_assembler import PdfAssembler

        def is_free(name):
            try:
                cur_type, cur_val = pdf_doc.xref_get_key(
                    caller_xref, f"Resources/XObject/{name}"
                )
            except Exception:
                return True
            if cur_type == "null" or cur_val == "null":
                return True
            return PdfAssembler._parse_xref_ref(cur_val) == target_xref

        if is_free(call_name):
            return call_name
        clean = (source_name or call_name).lstrip("/")
        while True:
            seq_state[0] += 1
            cand = f"{clean}__r6_s{seq_state[0]}"
            if is_free(cand):
                return cand

    def _apply_forms(
        self,
        pdf_doc,
        page,
        forms,
        page_stream=None,
        saved_forms=None,
        saved_objects=None,
    ):
        candidate_xrefs = [page.xref, *(form["xref_id"] for form in forms)]
        effective_xrefs = {}
        cloned_variants = {}
        clean_form_snapshots = {}
        isolated_xrefs = set()
        applied = []
        seq_state = [0]

        for form in forms:
            orig_xref = form["xref_id"]
            form_stream = form["stream"]
            parent_xobj_id = form.get("parent_xobj_id")
            source_name = form.get("source_name") or ""
            call_name = form.get("call_name") or source_name
            needs_clone = bool(call_name and source_name and call_name != source_name)

            try:
                if saved_objects is not None:
                    self._snapshot_xref_and_resources(pdf_doc, orig_xref, saved_objects)
                if orig_xref not in clean_form_snapshots:
                    clean_form_snapshots[orig_xref] = pdf_doc.xref_object(
                        orig_xref, compressed=False
                    )
                if saved_forms is not None and orig_xref not in saved_forms:
                    saved_forms[orig_xref] = pdf_doc.xref_stream(orig_xref)

                if not needs_clone:
                    target_xref = orig_xref
                    self._isolate_xref_resources(
                        pdf_doc, target_xref, isolated_xrefs, saved_objects
                    )
                    self._ensure_resources(
                        pdf_doc, target_xref, form_stream, candidate_xrefs
                    )
                    self._replace_stream(pdf_doc, target_xref, form_stream)
                else:
                    if parent_xobj_id is not None:
                        if parent_xobj_id not in effective_xrefs:
                            logger.warning(
                                f"missing effective parent xref for parent_xobj_id={parent_xobj_id}, skip binding {call_name}"
                            )
                            xobj_id = form.get("xobj_id")
                            if xobj_id is not None:
                                effective_xrefs[xobj_id] = orig_xref
                            applied.append((form, orig_xref))
                            continue
                        caller_xref = effective_xrefs[parent_xobj_id]
                    else:
                        caller_xref = page.xref

                    variant_key = (orig_xref, form_stream)
                    target_xref = cloned_variants.get(variant_key)
                    if target_xref is None:
                        target_xref = self._clone_form_xref(
                            pdf_doc,
                            orig_xref,
                            clean_obj_str=clean_form_snapshots.get(orig_xref),
                        )
                        self._ensure_resources(
                            pdf_doc, target_xref, form_stream, candidate_xrefs
                        )
                        self._replace_stream(pdf_doc, target_xref, form_stream)
                        cloned_variants[variant_key] = target_xref

                    self._isolate_xref_resources(
                        pdf_doc, caller_xref, isolated_xrefs, saved_objects
                    )
                    bind_name = self._pick_non_colliding_alias(
                        pdf_doc,
                        caller_xref,
                        source_name,
                        call_name,
                        target_xref,
                        seq_state,
                    )
                    if bind_name != call_name:
                        if parent_xobj_id is None and page_stream is not None:
                            page_stream = self._rewrite_do_call_name(
                                page_stream, call_name, bind_name
                            )
                        elif parent_xobj_id is not None:
                            parent_stream = pdf_doc.xref_stream(caller_xref) or b""
                            updated_parent = self._rewrite_do_call_name(
                                parent_stream, call_name, bind_name
                            )
                            if updated_parent != parent_stream:
                                self._replace_stream(
                                    pdf_doc, caller_xref, updated_parent
                                )
                    self._bind_xobject_resource(
                        pdf_doc, caller_xref, bind_name, target_xref
                    )

                xobj_id = form.get("xobj_id")
                if xobj_id is not None:
                    effective_xrefs[xobj_id] = target_xref
                applied.append((form, target_xref))
            except Exception:
                logger.warning(f"update xref {orig_xref} stream fail, continue")
                applied.append((form, orig_xref))
        return candidate_xrefs, applied, page_stream, isolated_xrefs

    def apply_and_compare(self, page_number, stream, forms):
        page = self.pdf[page_number]
        candidate_xrefs, applied, page_stream, isolated_xrefs = self._apply_forms(
            self.pdf, page, forms, page_stream=stream
        )
        container = self.pdf.get_new_xref()
        self.pdf.update_object(container, "<<>>")
        self._isolate_xref_resources(self.pdf, page.xref, isolated_xrefs)
        self._ensure_resources(self.pdf, page.xref, page_stream, candidate_xrefs)
        self._replace_stream(self.pdf, container, page_stream)
        page.set_contents(container)
        self.applications.append(self._application_signature(page, applied))
        geometry, before = self.before.pop(page_number)
        after = geometry.render_at_dpi(page, normalize_rotation=False)[:, :, ::-1]
        after = cv2.cvtColor(after, cv2.COLOR_RGB2GRAY)
        similarity = float(structural_similarity(before, after))
        self.records[-1].update(
            after_sha256=hashlib.sha256(after.tobytes()).hexdigest(), ssim=similarity
        )
        return similarity

    def _application_signature(self, page, applied_forms):
        page_contents = page.get_contents()
        page_stream = self.pdf.xref_stream(page_contents[-1]) if page_contents else b""
        return {
            "page": page.number,
            "page_stream_sha256": hashlib.sha256(page_stream).hexdigest(),
            "page_resources": self.pdf.xref_get_key(page.xref, "Resources"),
            "forms": [
                {
                    "xref_id": effective_xref,
                    "source_xref_id": form["xref_id"],
                    "stream_sha256": hashlib.sha256(
                        self.pdf.xref_stream(effective_xref) or b""
                    ).hexdigest(),
                    "resources": self.pdf.xref_get_key(effective_xref, "Resources"),
                }
                for form, effective_xref in applied_forms
            ],
        }

    def close(self):
        # Match the source's reference-release behavior; do not call Document.close().
        self.pdf = None
        self.before.clear()
        self.end_case3_chunk()

    @staticmethod
    def _bbox_pixel_rect(bx0, by0, bx1, by1, cx0, cy1, rot_m, x_scale, y_scale, w, h):
        pts = [
            pymupdf.Point(x - cx0, cy1 - y) * rot_m
            for x in (bx0, bx1)
            for y in (by0, by1)
        ]
        xs = [p.x * x_scale for p in pts]
        ys = [p.y * y_scale for p in pts]
        ix0 = max(0, min(w, int(math.floor(min(xs)))))
        ix1 = max(0, min(w, int(math.ceil(max(xs)))))
        iy0 = max(0, min(h, int(math.floor(min(ys)))))
        iy1 = max(0, min(h, int(math.ceil(max(ys)))))
        return ix0, iy0, ix1, iy1

    def _render_patched_page_rgb(self, pdf_doc, page_number, stream, forms, geometry):
        page = pdf_doc[page_number]
        saved_forms = {}
        saved_objects = {}
        self._snapshot_xref_and_resources(pdf_doc, page.xref, saved_objects)
        try:
            candidate_xrefs, _, page_stream, isolated_xrefs = self._apply_forms(
                pdf_doc,
                page,
                forms,
                page_stream=stream,
                saved_forms=saved_forms,
                saved_objects=saved_objects,
            )

            container = pdf_doc.get_new_xref()
            pdf_doc.update_object(container, "<<>>")
            self._isolate_xref_resources(
                pdf_doc, page.xref, isolated_xrefs, saved_objects
            )
            self._ensure_resources(pdf_doc, page.xref, page_stream, candidate_xrefs)
            self._replace_stream(pdf_doc, container, page_stream)
            page.set_contents(container)
            rendered = geometry.render_at_dpi(page, normalize_rotation=False)
        finally:
            for xref, obj_str in saved_objects.items():
                try:
                    pdf_doc.update_object(xref, obj_str)
                except Exception:
                    pass
            for xref, saved_stream in saved_forms.items():
                if saved_stream is not None:
                    try:
                        pdf_doc.update_stream(xref, saved_stream)
                    except Exception:
                        pass
        return rendered

    @classmethod
    def _max_rgb_diffs(
        cls, keep_rgb, drop_rgb, bboxes, cx0, cy1, rot_m, x_scale, y_scale, w, h
    ):
        diffs = []
        for bx0, by0, bx1, by1 in bboxes:
            ix0, iy0, ix1, iy1 = cls._bbox_pixel_rect(
                bx0, by0, bx1, by1, cx0, cy1, rot_m, x_scale, y_scale, w, h
            )
            if ix1 > ix0 and iy1 > iy0:
                d = int(
                    np.max(
                        np.abs(
                            keep_rgb[iy0:iy1, ix0:ix1, :].astype(np.int16)
                            - drop_rgb[iy0:iy1, ix0:ix1, :].astype(np.int16)
                        )
                    )
                )
            else:
                d = 255
            diffs.append(d)
        return diffs

    def begin_case3_chunk(self, path):
        self.end_case3_chunk()
        self._case3_before_doc = pymupdf.open(path)
        self._case3_after_doc = pymupdf.open(path)

    def end_case3_chunk(self):
        self._case3_keep_cache = None
        if self._case3_before_doc is not None:
            if not self._case3_before_doc.is_closed:
                self._case3_before_doc.close()
            self._case3_before_doc = None
        if self._case3_after_doc is not None:
            if not self._case3_after_doc.is_closed:
                self._case3_after_doc.close()
            self._case3_after_doc = None

    def verify_case3_pass1(
        self,
        page_number,
        keep_stream,
        keep_forms,
        drop_stream,
        drop_forms,
        all_text_bboxes,
        cand_bboxes,
    ):
        self._case3_keep_cache = None
        before_page = self._case3_before_doc[page_number]
        geometry = with_pixel_budget(before_page, 144, normalize_rotation=False)
        orig_rgb = geometry.image
        keep_rgb = self._render_patched_page_rgb(
            self._case3_after_doc, page_number, keep_stream, keep_forms, geometry
        )
        if keep_rgb.shape != orig_rgb.shape:
            return (False, [])

        h, w, _ = orig_rgb.shape
        diff_bin = (
            np.max(
                np.abs(orig_rgb.astype(np.int16) - keep_rgb.astype(np.int16)),
                axis=2,
            )
            > 10
        )
        text_mask = np.zeros((h, w), dtype=bool)
        mb = before_page.mediabox
        cb = before_page.cropbox
        rot_m = before_page.rotation_matrix
        cx0 = float(cb.x0)
        cy1 = float(mb.y1) - float(cb.y0)
        x_scale = geometry.x_scale
        y_scale = geometry.y_scale
        for bx0, by0, bx1, by1 in all_text_bboxes:
            ix0, iy0, ix1, iy1 = self._bbox_pixel_rect(
                bx0, by0, bx1, by1, cx0, cy1, rot_m, x_scale, y_scale, w, h
            )
            if ix1 > ix0 and iy1 > iy0:
                text_mask[iy0:iy1, ix0:ix1] = True

        non_mask = ~text_mask
        nt_cnt = int(non_mask.sum())
        non_text_diff_ratio = (
            float(diff_bin[non_mask].mean()) if nt_cnt > 0 else float(diff_bin.mean())
        )
        if non_text_diff_ratio >= 0.01:
            return (False, [])

        drop_rgb = self._render_patched_page_rgb(
            self._case3_after_doc, page_number, drop_stream, drop_forms, geometry
        )
        if drop_rgb.shape != keep_rgb.shape:
            return (False, [])

        max_diffs = self._max_rgb_diffs(
            keep_rgb, drop_rgb, cand_bboxes, cx0, cy1, rot_m, x_scale, y_scale, w, h
        )
        if any(d > 2 for d in max_diffs):
            self._case3_keep_cache = (
                int(page_number),
                geometry,
                keep_rgb,
                cx0,
                cy1,
                rot_m,
                x_scale,
                y_scale,
                w,
                h,
            )
        return (True, max_diffs)

    def verify_case3_pass2(self, page_number, drop_stream, drop_forms, pass2_bboxes):
        cache = self._case3_keep_cache
        self._case3_keep_cache = None
        if cache is None or cache[0] != int(page_number):
            return [255] * len(pass2_bboxes)
        _, geometry, keep_rgb, cx0, cy1, rot_m, x_scale, y_scale, w, h = cache
        drop_rgb = self._render_patched_page_rgb(
            self._case3_after_doc, page_number, drop_stream, drop_forms, geometry
        )
        if drop_rgb.shape != keep_rgb.shape:
            return [255] * len(pass2_bboxes)
        return self._max_rgb_diffs(
            keep_rgb, drop_rgb, pass2_bboxes, cx0, cy1, rot_m, x_scale, y_scale, w, h
        )

    @staticmethod
    def _sample_bg_rgb(patch_rgb):
        if patch_rgb.size == 0 or patch_rgb.shape[0] == 0 or patch_rgb.shape[1] == 0:
            return None
        flat = patch_rgb.reshape(-1, 3)
        q = (flat // 16).astype(np.int32)
        keys = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
        vals, cnts = np.unique(keys, return_counts=True)
        mode_key = int(vals[np.argmax(cnts)])
        mode_center = np.array(
            [
                (mode_key // 256) * 16 + 8,
                ((mode_key // 16) % 16) * 16 + 8,
                (mode_key % 16) * 16 + 8,
            ],
            dtype=np.float32,
        )
        dist = np.linalg.norm(flat.astype(np.float32) - mode_center, axis=1)
        near = flat[dist <= 28.0]
        if len(near) == 0:
            near = flat
        med = np.median(near, axis=0)
        r = max(0, min(255, int(round(float(med[0])))))
        g = max(0, min(255, int(round(float(med[1])))))
        b = max(0, min(255, int(round(float(med[2])))))
        if r >= 251 and g >= 251 and b >= 251:
            return (255, 255, 255)
        return (r, g, b)

    @staticmethod
    def _page_crop_params(page, geometry):
        h, w = geometry.image.shape[:2]
        mb = page.mediabox
        cb = page.cropbox
        return (
            float(cb.x0),
            float(mb.y1) - float(cb.y0),
            page.rotation_matrix,
            geometry.x_scale,
            geometry.y_scale,
            w,
            h,
        )

    def _sample_bg_rois(self, rgb_img, rois, crop_params):
        cx0, cy1, rot_m, x_scale, y_scale, w, h = crop_params
        sampled = []
        for bx0, by0, bx1, by1 in rois:
            ix0, iy0, ix1, iy1 = self._bbox_pixel_rect(
                bx0, by0, bx1, by1, cx0, cy1, rot_m, x_scale, y_scale, w, h
            )
            if ix1 > ix0 and iy1 > iy0:
                sampled.append(self._sample_bg_rgb(rgb_img[iy0:iy1, ix0:ix1]))
            else:
                sampled.append(None)
        return sampled

    def sample_bg_colors(self, path, tasks, max_workers=1):
        _ = max_workers
        if not tasks:
            return []
        doc = pymupdf.open(path)
        out = []
        try:
            for page_number, rois in tasks:
                page = doc[page_number]
                geometry = with_pixel_budget(page, 72, normalize_rotation=False)
                crop_params = self._page_crop_params(page, geometry)
                sampled = self._sample_bg_rois(geometry.image, rois, crop_params)
                out.append({"page_number": int(page_number), "rois": sampled})
        finally:
            doc.close()
        return out

    def measure_pages(self, path, tasks, max_workers=1):
        _ = max_workers
        if not tasks:
            return []
        return self._measure_chunk(path, tasks)

    def _measure_chunk(self, path, tasks):
        before_doc = pymupdf.open(path)
        after_doc = pymupdf.open(path)
        out = []
        try:
            for task in tasks:
                if len(task) == 4:
                    page_number, stream, forms, rois = task
                    sample_bg = False
                else:
                    page_number, stream, forms, rois, sample_bg = task
                before_page = before_doc[page_number]
                geometry = with_pixel_budget(before_page, 72, normalize_rotation=False)
                before_gray = cv2.cvtColor(
                    geometry.image[:, :, ::-1], cv2.COLOR_RGB2GRAY
                )

                after_true_rgb = self._render_patched_page_rgb(
                    after_doc, page_number, stream, forms, geometry
                )
                after_rgb = after_true_rgb[:, :, ::-1]
                after_gray = cv2.cvtColor(after_rgb, cv2.COLOR_RGB2GRAY)

                crop_params = self._page_crop_params(before_page, geometry)
                cx0, cy1, rot_m, x_scale, y_scale, w, h = crop_params
                diff_bin = (
                    np.abs(before_gray.astype(np.int16) - after_gray.astype(np.int16))
                    > 10
                )
                text_mask = np.zeros((h, w), dtype=bool)

                roi_metrics = []
                for bx0, by0, bx1, by1 in rois:
                    ix0, iy0, ix1, iy1 = self._bbox_pixel_rect(
                        bx0, by0, bx1, by1, cx0, cy1, rot_m, x_scale, y_scale, w, h
                    )
                    if ix1 > ix0 and iy1 > iy0:
                        text_mask[iy0:iy1, ix0:ix1] = True
                        roi_diff = float(diff_bin[iy0:iy1, ix0:ix1].mean())
                        roi_std = float(after_gray[iy0:iy1, ix0:ix1].std() / 255.0)
                    else:
                        roi_diff = 0.0
                        roi_std = 0.0
                    roi_metrics.append((roi_diff, roi_std))

                roi_bg_rgbs = (
                    self._sample_bg_rois(after_true_rgb, rois, crop_params)
                    if sample_bg
                    else [None] * len(rois)
                )

                t_cnt = int(text_mask.sum())
                non_mask = ~text_mask
                nt_cnt = int(non_mask.sum())
                text_union_diff_ratio = (
                    float(diff_bin[text_mask].mean()) if t_cnt > 0 else 0.0
                )
                non_text_diff_ratio = (
                    float(diff_bin[non_mask].mean()) if nt_cnt > 0 else 0.0
                )
                out.append(
                    {
                        "page_number": int(page_number),
                        "non_text_diff_ratio": non_text_diff_ratio,
                        "text_union_diff_ratio": text_union_diff_ratio,
                        "rois": roi_metrics,
                        "roi_bg_rgbs": roi_bg_rgbs,
                    }
                )
        finally:
            before_doc.close()
            after_doc.close()
        return out
