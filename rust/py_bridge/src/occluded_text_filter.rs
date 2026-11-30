//! PyO3 adapter for pre-`ParagraphFinder` Case 3 occluded buried-text filtering.

use crate::callbacks::{self, CallbackService, CancelFlag, Request};
use crate::scan_detection::{Failure, FileLayer, forms_arg};
use babeldoc_ir::{LayoutParserIrDocument, LayoutParserIrPage};
use babeldoc_pipeline_stages::stages::occluded_text_filter::{
    self as stage, char_pixel_bbox, collect_candidate_bboxes, collect_page_text_bboxes,
    compute_pass2_overlap_peel_indices,
};
use babeldoc_pipeline_stages::stages::page_render_backend::{Case3PageOutcome, Case3VerifyBackend};
use babeldoc_pipeline_stages::{SilentProgress, StageContext};
use babeldoc_writer_core as writer;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

const CASE3_STAGE_NAME: &str = "FilterOccludedText";

struct Case3Backend<'a> {
    file: &'a FileLayer<'a>,
    input_path: String,
    options: writer::BuildOptions,
}

impl Case3VerifyBackend for Case3Backend<'_> {
    type Error = Failure;

    fn verify_case3_pages(
        &mut self,
        pages: &[&LayoutParserIrPage],
        document: &LayoutParserIrDocument,
    ) -> Result<Vec<Case3PageOutcome>, Failure> {
        if pages.is_empty() {
            return Ok(Vec::new());
        }
        struct ChunkGuard<'a> {
            file: &'a FileLayer<'a>,
            active: bool,
        }
        impl Drop for ChunkGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    let _ = self.file.call(CASE3_STAGE_NAME, "end_case3_chunk", ());
                }
            }
        }

        self.file
            .call(CASE3_STAGE_NAME, "begin_case3_chunk", (self.input_path.clone(),))?;
        let mut guard = ChunkGuard {
            file: self.file,
            active: true,
        };

        let opts = writer::BuildOptions {
            skip_char: false,
            debug: false,
            ocr_workaround: false,
            skip_form_render: self.options.skip_form_render,
            skip_curve_render: self.options.skip_curve_render,
            ..Default::default()
        };

        let mut outcomes = Vec::with_capacity(pages.len());
        for &page in pages {
            let page_number = page.page_number().0;
            let cands = page.case3_candidates();
            if cands.is_empty() {
                outcomes.push(Case3PageOutcome {
                    page_number,
                    alignment_ok: true,
                    confirmed_indices: Vec::new(),
                });
                continue;
            }
            let n_chars = page.ungrouped_characters().len();
            let mut drop_mask = vec![false; n_chars];
            for &idx in cands {
                if let Some(slot) = drop_mask.get_mut(idx as usize) {
                    *slot = true;
                }
            }
            let Ok(keep_out) =
                writer::build_layout_parser_page_output(document, page, &opts, None)
            else {
                outcomes.push(Case3PageOutcome {
                    page_number,
                    alignment_ok: false,
                    confirmed_indices: Vec::new(),
                });
                continue;
            };
            let Ok(drop_out) =
                writer::build_layout_parser_page_output(document, page, &opts, Some(&drop_mask))
            else {
                outcomes.push(Case3PageOutcome {
                    page_number,
                    alignment_ok: false,
                    confirmed_indices: Vec::new(),
                });
                continue;
            };

            let all_text_bboxes = collect_page_text_bboxes(page);
            let cand_bboxes = collect_candidate_bboxes(page);

            let pass1_args = Python::attach(|py| -> PyResult<Py<PyTuple>> {
                let keep_forms = forms_arg(py, &keep_out.forms)?;
                let drop_forms = forms_arg(py, &drop_out.forms)?;
                let all_boxes = PyList::new(
                    py,
                    all_text_bboxes.iter().map(|b| (b[0], b[1], b[2], b[3])),
                )?;
                let c_boxes = PyList::new(
                    py,
                    cand_bboxes.iter().map(|b| (b[0], b[1], b[2], b[3])),
                )?;
                PyTuple::new(
                    py,
                    &[
                        i64::from(page_number).into_pyobject(py)?.into_any(),
                        pyo3::types::PyBytes::new(py, &keep_out.stream).into_any(),
                        keep_forms.into_bound(py).into_any(),
                        pyo3::types::PyBytes::new(py, &drop_out.stream).into_any(),
                        drop_forms.into_bound(py).into_any(),
                        all_boxes.into_any(),
                        c_boxes.into_any(),
                    ],
                )
                .map(Bound::unbind)
            })?;

            let pass1_res = self
                .file
                .runtime
                .block_on(self.file.service.request(Request {
                    stage: CASE3_STAGE_NAME.into(),
                    job: "verify_case3_pass1".into(),
                    service: "scan".into(),
                    method: "verify_case3_pass1".into(),
                    args: pass1_args,
                    kwargs: None,
                }))
                .map_err(|e| Failure::Python(e.into_python()))?;

            let (alignment_ok, pass1_diffs): (bool, Vec<u8>) =
                Python::attach(|py| pass1_res.bind(py).extract())?;

            if !alignment_ok || pass1_diffs.len() != cands.len() {
                outcomes.push(Case3PageOutcome {
                    page_number,
                    alignment_ok: false,
                    confirmed_indices: Vec::new(),
                });
                continue;
            }

            let mut confirmed = Vec::new();
            for (&idx, &diff) in cands.iter().zip(pass1_diffs.iter()) {
                if diff <= 2 {
                    confirmed.push(idx);
                }
            }

            let pass2_indices = compute_pass2_overlap_peel_indices(page, &pass1_diffs);
            if !pass2_indices.is_empty() {
                let mut pass2_mask = vec![false; n_chars];
                let mut pass2_bboxes = Vec::with_capacity(pass2_indices.len());
                for &idx in &pass2_indices {
                    if let Some(slot) = pass2_mask.get_mut(idx as usize) {
                        *slot = true;
                    }
                    if let Some(ch) = page.ungrouped_characters().get(idx as usize) {
                        pass2_bboxes.push(char_pixel_bbox(ch));
                    } else {
                        pass2_bboxes.push([0.0; 4]);
                    }
                }
                if let Ok(drop2_out) =
                    writer::build_layout_parser_page_output(document, page, &opts, Some(&pass2_mask))
                {
                    let pass2_args = Python::attach(|py| -> PyResult<Py<PyTuple>> {
                        let drop2_forms = forms_arg(py, &drop2_out.forms)?;
                        let p2_boxes = PyList::new(
                            py,
                            pass2_bboxes.iter().map(|b| (b[0], b[1], b[2], b[3])),
                        )?;
                        PyTuple::new(
                            py,
                            &[
                                i64::from(page_number).into_pyobject(py)?.into_any(),
                                pyo3::types::PyBytes::new(py, &drop2_out.stream).into_any(),
                                drop2_forms.into_bound(py).into_any(),
                                p2_boxes.into_any(),
                            ],
                        )
                        .map(Bound::unbind)
                    })?;

                    let pass2_res = self
                        .file
                        .runtime
                        .block_on(self.file.service.request(Request {
                            stage: CASE3_STAGE_NAME.into(),
                            job: "verify_case3_pass2".into(),
                            service: "scan".into(),
                            method: "verify_case3_pass2".into(),
                            args: pass2_args,
                            kwargs: None,
                        }))
                        .map_err(|e| Failure::Python(e.into_python()))?;

                    let pass2_diffs: Vec<u8> = Python::attach(|py| pass2_res.bind(py).extract())?;
                    for (&idx, &diff) in pass2_indices.iter().zip(pass2_diffs.iter()) {
                        if diff <= 2 {
                            confirmed.push(idx);
                        }
                    }
                }
            }

            outcomes.push(Case3PageOutcome {
                page_number,
                alignment_ok: true,
                confirmed_indices: confirmed,
            });
        }

        guard.active = false;
        self.file
            .call(CASE3_STAGE_NAME, "end_case3_chunk", ())?;
        Ok(outcomes)
    }
}

pub fn process(
    py: Python<'_>,
    document: LayoutParserIrDocument,
    config_obj: &Bound<'_, PyAny>,
    dispatcher: Option<Py<PyAny>>,
    flag: CancelFlag,
) -> PyResult<LayoutParserIrDocument> {
    if !document
        .pages()
        .iter()
        .any(|p| !p.case3_candidates().is_empty())
    {
        return Ok(document);
    }

    let remove_occluded_text: bool = config_obj
        .getattr("remove_occluded_text")
        .and_then(|v| v.extract())
        .unwrap_or(true);
    let dispatcher = dispatcher.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("missing scan callback executor")
    })?;
    let input_path: String = config_obj
        .call_method1("get_working_file_path", ("input.pdf",))?
        .str()?
        .to_str()?
        .to_owned();
    let skip_form_render: bool = config_obj.getattr("skip_form_render")?.extract()?;
    let skip_curve_render: bool = config_obj.getattr("skip_curve_render")?.extract()?;
    let recorder = callbacks::Recorder::for_dispatcher(py, dispatcher.bind(py));

    callbacks::run(py, 1, move |runtime, _progress| {
        let file = FileLayer {
            runtime,
            service: crate::callbacks::PythonService {
                dispatcher,
                recorder,
            },
        };
        let mut backend = Case3Backend {
            file: &file,
            input_path,
            options: writer::BuildOptions {
                debug: false,
                ocr_workaround: false,
                skip_form_render,
                skip_curve_render,
                ..Default::default()
            },
        };
        let reporter = SilentProgress::new();
        let context = StageContext::new(&flag, &reporter);
        stage::process(document, remove_occluded_text, &mut backend, &context)
            .map_err(|error| Python::attach(|py| error.into_python(py)))
    })
}
