//! Pre-`ParagraphFinder` filtering for duplicate `3 Tr` (`SourceRenderMode::Invisible`)
//! layers and pure-digital companion `3 Tr` retrieval/netlist overlays.

use crate::stages::ocr_classification::is_space_or_empty;
use babeldoc_ir::{
    LayoutParserCharacter, LayoutParserCharacterPayload, LayoutParserIrPage, RenderOrder,
    RenderScope, SourceRenderMode, UnicodeDecodeStatus,
};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ScopeKey {
    Main,
    Form(u32),
}

impl ScopeKey {
    fn from_scope(scope: &RenderScope) -> Self {
        match scope {
            RenderScope::PageMainStream => Self::Main,
            RenderScope::FormXobject { xobj_id } => Self::Form(xobj_id.0),
        }
    }
}

#[derive(Clone, Copy)]
enum TextKey<'a> {
    Decoded(&'a str),
    FontCid(&'a str, u32),
    UnresolvedCid,
}

impl PartialEq for TextKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Decoded(a), Self::Decoded(b)) => a == b,
            (Self::FontCid(fa, ca), Self::FontCid(fb, cb)) => fa == fb && ca == cb,
            _ => false,
        }
    }
}

struct Tr3Char<'a> {
    orig_idx: usize,
    render_order: (i64, i64),
    occluded_by_bg: bool,
    bbox: [f64; 4],
    key: TextKey<'a>,
}

struct CompanionTr3Char<'a> {
    orig_idx: usize,
    bbox: [f64; 4],
    key: TextKey<'a>,
}

struct VisChar<'a> {
    bbox: [f64; 4],
    key: TextKey<'a>,
}

pub(crate) struct SpatialGrid {
    cell_size: f64,
    cells: HashMap<(i64, i64), Vec<usize>>,
    large: Vec<usize>,
}

impl SpatialGrid {
    fn compute_cell_size(crop: [f64; 4]) -> f64 {
        let page_w = (crop[2] - crop[0]).abs();
        let page_h = (crop[3] - crop[1]).abs();
        let raw_max = match (page_w.is_finite(), page_h.is_finite()) {
            (true, true) => page_w.max(page_h),
            (true, false) => page_w,
            (false, true) => page_h,
            (false, false) => 100.0,
        };
        (raw_max.max(100.0) / 64.0).max(4.0)
    }

    pub(crate) fn build(crop: [f64; 4], boxes: impl Iterator<Item = [f64; 4]>, hint: usize) -> Self {
        let mut grid = Self::empty(crop, hint);
        for (idx, b) in boxes.enumerate() {
            grid.insert(idx, b);
        }
        grid
    }

    pub(crate) fn empty(crop: [f64; 4], hint: usize) -> Self {
        let cell_size = Self::compute_cell_size(crop);
        Self {
            cell_size,
            cells: HashMap::with_capacity(hint.min(8192)),
            large: Vec::new(),
        }
    }

    fn cell_coord(&self, v: f64) -> i64 {
        (v / self.cell_size).clamp(-1e12, 1e12).floor() as i64
    }

    pub(crate) fn insert(&mut self, item_idx: usize, b: [f64; 4]) {
        let gx0 = self.cell_coord(b[0]);
        let gx1 = self.cell_coord(b[2]);
        let gy0 = self.cell_coord(b[1]);
        let gy1 = self.cell_coord(b[3]);
        if (gx1 - gx0) > 16 || (gy1 - gy0) > 16 {
            self.large.push(item_idx);
            return;
        }
        for gy in gy0..=gy1 {
            for gx in gx0..=gx1 {
                self.cells.entry((gx, gy)).or_default().push(item_idx);
            }
        }
    }

    pub(crate) fn query(
        &self,
        b: [f64; 4],
        stamps: &mut [u32],
        stamp: u32,
        out: &mut Vec<usize>,
    ) {
        out.clear();
        let gx0 = self.cell_coord(b[0]);
        let gx1 = self.cell_coord(b[2]);
        let gy0 = self.cell_coord(b[1]);
        let gy1 = self.cell_coord(b[3]);
        let span_x = gx1 - gx0 + 1;
        let span_y = gy1 - gy0 + 1;
        if span_x > 16 || span_y > 16 || span_x.saturating_mul(span_y) > self.cells.len() as i64 {
            for (&(gx, gy), bucket) in &self.cells {
                if gx >= gx0 && gx <= gx1 && gy >= gy0 && gy <= gy1 {
                    for &idx in bucket {
                        if stamps[idx] != stamp {
                            stamps[idx] = stamp;
                            out.push(idx);
                        }
                    }
                }
            }
        } else {
            for gy in gy0..=gy1 {
                for gx in gx0..=gx1 {
                    if let Some(bucket) = self.cells.get(&(gx, gy)) {
                        for &idx in bucket {
                            if stamps[idx] != stamp {
                                stamps[idx] = stamp;
                                out.push(idx);
                            }
                        }
                    }
                }
            }
        }
        for &idx in &self.large {
            if stamps[idx] != stamp {
                stamps[idx] = stamp;
                out.push(idx);
            }
        }
    }
}

pub(crate) fn normalize_box(x0: f64, y0: f64, x1: f64, y1: f64) -> Option<[f64; 4]> {
    if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
        return None;
    }
    let nx0 = x0.min(x1);
    let ny0 = y0.min(y1);
    let nx1 = x0.max(x1);
    let ny1 = y0.max(y1);
    (nx1 > nx0 && ny1 > ny0).then_some([nx0, ny0, nx1, ny1])
}

fn char_box(ch: &LayoutParserCharacter) -> Option<[f64; 4]> {
    let LayoutParserCharacterPayload::SourceGlyph { visual_bbox, .. } = ch.payload();
    normalize_box(visual_bbox.x, visual_bbox.y, visual_bbox.x2, visual_bbox.y2).or_else(|| {
        let b = ch.bounding_box();
        normalize_box(b.x, b.y, b.x2, b.y2)
    })
}

fn decode_text_key<'a>(
    page: &'a LayoutParserIrPage,
    ch: &'a LayoutParserCharacter,
    decode: &'a UnicodeDecodeStatus,
) -> Option<TextKey<'a>> {
    match decode {
        UnicodeDecodeStatus::Decoded { text } => {
            if is_space_or_empty(text) {
                None
            } else {
                Some(TextKey::Decoded(text.as_str()))
            }
        }
        UnicodeDecodeStatus::FallbackCid { cid } => {
            let style_pool = page.styles();
            let sid = *ch.style();
            let font_key = (sid.0 < style_pool.len())
                .then(|| style_pool.get(sid).font_key.as_deref())
                .flatten();
            match font_key {
                Some(fk) => Some(TextKey::FontCid(fk, *cid)),
                None => Some(TextKey::UnresolvedCid),
            }
        }
    }
}

fn char_render_order(order: &RenderOrder) -> (i64, i64) {
    match order {
        RenderOrder::Original { order, sub } => (*order, *sub),
        RenderOrder::OcrForeground { sub } => (i64::MAX, *sub),
    }
}

pub(crate) fn box_iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    if ix1 <= ix0 || iy1 <= iy0 {
        return 0.0;
    }
    let inter = (ix1 - ix0) * (iy1 - iy0);
    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

pub(crate) fn overlap_over_min_area(a: [f64; 4], b: [f64; 4]) -> f64 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    if ix1 <= ix0 || iy1 <= iy0 {
        return 0.0;
    }
    let inter = (ix1 - ix0) * (iy1 - iy0);
    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    let min_area = area_a.min(area_b);
    if min_area > 0.0 {
        inter / min_area
    } else {
        0.0
    }
}

fn page_crop_array(page: &LayoutParserIrPage) -> [f64; 4] {
    let c = page.cropbox();
    [c.x.min(c.x2), c.y.min(c.y2), c.x.max(c.x2), c.y.max(c.y2)]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RunCharState {
    Kept,
    Deleted,
}

fn mark_orphaned_tr3_spaces(
    page: &LayoutParserIrPage,
    scopes: &HashSet<ScopeKey>,
    deleted: &mut [bool],
) {
    if scopes.is_empty() {
        return;
    }
    let chars = page.ungrouped_characters();
    let mut run: Vec<(usize, Option<RunCharState>)> = Vec::new();
    let mut current_scope: Option<ScopeKey> = None;

    let flush_run = |run: &mut Vec<(usize, Option<RunCharState>)>, deleted: &mut [bool]| {
        if run.is_empty() {
            return;
        }
        let has_deleted_nonspace = run
            .iter()
            .any(|(_, state)| *state == Some(RunCharState::Deleted));
        if !has_deleted_nonspace {
            run.clear();
            return;
        }
        let first_kept = run
            .iter()
            .position(|(_, state)| *state == Some(RunCharState::Kept));
        let last_kept = run
            .iter()
            .rposition(|(_, state)| *state == Some(RunCharState::Kept));
        let (Some(fk), Some(lk)) = (first_kept, last_kept) else {
            for &(orig_idx, state) in run.iter() {
                if state.is_none() {
                    deleted[orig_idx] = true;
                }
            }
            run.clear();
            return;
        };
        let mut p = 0usize;
        let mut left_state: Option<RunCharState> = None;
        while p < run.len() {
            if let Some(st) = run[p].1 {
                left_state = Some(st);
                p += 1;
                continue;
            }
            let seg_start = p;
            while p < run.len() && run[p].1.is_none() {
                p += 1;
            }
            let right_state = if p < run.len() { run[p].1 } else { None };
            let between_deleted = left_state == Some(RunCharState::Deleted)
                && right_state == Some(RunCharState::Deleted);
            for pos in seg_start..p {
                if pos < fk || pos > lk || between_deleted {
                    deleted[run[pos].0] = true;
                }
            }
        }
        run.clear();
    };

    for (idx, ch) in chars.iter().enumerate() {
        let LayoutParserCharacterPayload::SourceGlyph {
            decode,
            scope: ch_scope,
            render_mode,
            ..
        } = ch.payload();
        let sk = ScopeKey::from_scope(ch_scope);
        if *render_mode != SourceRenderMode::Invisible || !scopes.contains(&sk) {
            flush_run(&mut run, deleted);
            current_scope = None;
            continue;
        }
        if current_scope != Some(sk) {
            flush_run(&mut run, deleted);
            current_scope = Some(sk);
        }
        let state = if decode_text_key(page, ch, decode).is_some() {
            Some(if deleted[idx] {
                RunCharState::Deleted
            } else {
                RunCharState::Kept
            })
        } else {
            None
        };
        run.push((idx, state));
    }
    flush_run(&mut run, deleted);
}

/// Part A: Removes redundant `3 Tr` (`SourceRenderMode::Invisible`) copies from
/// `page.ungrouped_characters_mut()` prior to `ParagraphFinder`, covering both
/// cross-`RenderScope` weaker-layer elimination and same-`RenderScope` multi-pass
/// high-IoU deduplication. Remaps `page.case3_candidates_mut()` if any deletions occur.
pub fn dedup_duplicate_tr3(page: &mut LayoutParserIrPage) {
    let crop = page_crop_array(page);
    let deleted = {
        let chars = page.ungrouped_characters();
        if chars.is_empty() {
            return;
        }
        let mut tr3_by_scope: HashMap<ScopeKey, Vec<Tr3Char<'_>>> = HashMap::new();
        for (orig_idx, ch) in chars.iter().enumerate() {
            let LayoutParserCharacterPayload::SourceGlyph {
                decode,
                scope,
                render_mode,
                visibility,
                ..
            } = ch.payload();
            if *render_mode != SourceRenderMode::Invisible {
                continue;
            }
            let Some(key) = decode_text_key(page, ch, decode) else {
                continue;
            };
            let Some(bbox) = char_box(ch) else {
                continue;
            };
            let scope_key = ScopeKey::from_scope(scope);
            tr3_by_scope.entry(scope_key).or_default().push(Tr3Char {
                orig_idx,
                render_order: char_render_order(ch.render_order()),
                occluded_by_bg: visibility.occluded_by_bg,
                bbox,
                key,
            });
        }
        if tr3_by_scope.is_empty() {
            return;
        }

        let mut scope_groups: Vec<(ScopeKey, (i64, i64), Vec<Tr3Char<'_>>)> = tr3_by_scope
            .into_iter()
            .map(|(scope_key, items)| {
                let min_order = items
                    .iter()
                    .map(|c| c.render_order)
                    .min()
                    .unwrap_or((i64::MAX, i64::MAX));
                (scope_key, min_order, items)
            })
            .collect();
        scope_groups.sort_by(|a, b| {
            b.2.len()
                .cmp(&a.2.len())
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut deleted = vec![false; chars.len()];
        let mut dropped_scopes: HashSet<ScopeKey> = HashSet::new();
        let mut scopes_needing_space_cleanup: HashSet<ScopeKey> = HashSet::new();

        // 1) Cross-RenderScope dominant layer elimination.
        if scope_groups.len() >= 2 {
            let mut surviving: Vec<(usize, SpatialGrid)> = Vec::with_capacity(scope_groups.len());
            surviving.push((
                0,
                SpatialGrid::build(
                    crop,
                    scope_groups[0].2.iter().map(|c| c.bbox),
                    scope_groups[0].2.len(),
                ),
            ));
            let mut cand_buf = Vec::new();
            for wi in 1..scope_groups.len() {
                let scope_key = scope_groups[wi].0;
                let w_cnt = scope_groups[wi].2.len();
                let mut drop_weak_scope = false;
                let mut partial_delete_orig_indices: Vec<usize> = Vec::new();
                for &(si, ref s_grid) in &surviving {
                    let strong = &scope_groups[si].2;
                    let weak = &scope_groups[wi].2;
                    let mut stamps = vec![0u32; strong.len()];
                    let mut ov_orig_indices: Vec<usize> = Vec::new();
                    let mut same_cnt = 0usize;
                    for (pos, w) in weak.iter().enumerate() {
                        s_grid.query(w.bbox, &mut stamps, (pos as u32) + 1, &mut cand_buf);
                        let mut hit_ov = false;
                        let mut hit_same = false;
                        for &sj in &cand_buf {
                            if overlap_over_min_area(w.bbox, strong[sj].bbox) >= 0.35 {
                                hit_ov = true;
                                if w.key == strong[sj].key {
                                    hit_same = true;
                                    break;
                                }
                            }
                        }
                        if hit_ov {
                            ov_orig_indices.push(w.orig_idx);
                        }
                        if hit_same {
                            same_cnt += 1;
                        }
                    }
                    let ov_cnt = ov_orig_indices.len();
                    if ov_cnt * 2 >= w_cnt && same_cnt >= 3 && same_cnt * 100 >= w_cnt * 40 {
                        if ov_cnt * 100 >= w_cnt * 85 {
                            drop_weak_scope = true;
                            break;
                        }
                        partial_delete_orig_indices.extend(ov_orig_indices);
                    }
                }
                if drop_weak_scope {
                    dropped_scopes.insert(scope_key);
                } else {
                    if !partial_delete_orig_indices.is_empty() {
                        for orig_idx in partial_delete_orig_indices {
                            deleted[orig_idx] = true;
                        }
                        scopes_needing_space_cleanup.insert(scope_key);
                        scope_groups[wi].2.retain(|c| !deleted[c.orig_idx]);
                    }
                    let remaining = &scope_groups[wi].2;
                    if !remaining.is_empty() {
                        surviving.push((
                            wi,
                            SpatialGrid::build(
                                crop,
                                remaining.iter().map(|c| c.bbox),
                                remaining.len(),
                            ),
                        ));
                    }
                }
            }
        }

        if !dropped_scopes.is_empty() {
            for (idx, ch) in chars.iter().enumerate() {
                let LayoutParserCharacterPayload::SourceGlyph {
                    scope, render_mode, ..
                } = ch.payload();
                if *render_mode == SourceRenderMode::Invisible
                    && dropped_scopes.contains(&ScopeKey::from_scope(scope))
                {
                    deleted[idx] = true;
                }
            }
        }

        // 2) Same-RenderScope multi-pass same-character high-IoU deduplication.
        for (scope_key, _, items) in &scope_groups {
            if dropped_scopes.contains(scope_key) || items.len() < 2 {
                continue;
            }
            let grid = SpatialGrid::build(crop, items.iter().map(|c| c.bbox), items.len());
            let mut stamps = vec![0u32; items.len()];
            let mut cand_buf = Vec::new();
            let mut same_pairs = 0usize;
            let mut diff_pairs = 0usize;
            for (i, a) in items.iter().enumerate() {
                grid.query(a.bbox, &mut stamps, (i as u32) + 1, &mut cand_buf);
                for &j in &cand_buf {
                    if j <= i {
                        continue;
                    }
                    if box_iou(a.bbox, items[j].bbox) >= 0.70 {
                        if a.key == items[j].key {
                            same_pairs += 1;
                        } else {
                            diff_pairs += 1;
                        }
                    }
                }
            }
            if same_pairs < 5 || same_pairs < diff_pairs {
                continue;
            }

            let mut order: Vec<usize> = (0..items.len()).collect();
            order.sort_by(|&ia, &ib| {
                let a = &items[ia];
                let b = &items[ib];
                (a.occluded_by_bg as u8)
                    .cmp(&(b.occluded_by_bg as u8))
                    .then_with(|| a.render_order.cmp(&b.render_order))
                    .then_with(|| a.orig_idx.cmp(&b.orig_idx))
            });

            let mut kept_grid = SpatialGrid::empty(crop, items.len());
            let mut kept_stamps = vec![0u32; items.len()];
            let mut any_deleted = false;
            for (step, &item_idx) in order.iter().enumerate() {
                let cand = &items[item_idx];
                kept_grid.query(cand.bbox, &mut kept_stamps, (step as u32) + 1, &mut cand_buf);
                let is_dup = cand_buf.iter().any(|&kept_idx| {
                    items[kept_idx].key == cand.key
                        && box_iou(cand.bbox, items[kept_idx].bbox) >= 0.70
                });
                if is_dup {
                    deleted[cand.orig_idx] = true;
                    any_deleted = true;
                } else {
                    kept_grid.insert(item_idx, cand.bbox);
                }
            }
            if any_deleted {
                scopes_needing_space_cleanup.insert(*scope_key);
            }
        }

        // 3) Clean up orphaned 3 Tr spaces left in runs whose non-space 3 Tr chars were deleted.
        mark_orphaned_tr3_spaces(page, &scopes_needing_space_cleanup, &mut deleted);

        deleted
    };

    if !deleted.iter().any(|&d| d) {
        return;
    }

    if !page.case3_candidates().is_empty() {
        let n = page.ungrouped_characters().len();
        let mut old_to_new: Vec<Option<u32>> = vec![None; n];
        let mut next_idx = 0u32;
        for (i, &is_del) in deleted.iter().enumerate() {
            if !is_del {
                old_to_new[i] = Some(next_idx);
                next_idx += 1;
            }
        }
        let remapped: Vec<u32> = page
            .case3_candidates()
            .iter()
            .filter_map(|&old| old_to_new.get(old as usize).copied().flatten())
            .collect();
        *page.case3_candidates_mut() = remapped;
    }

    let mut pos = 0usize;
    page.ungrouped_characters_mut().retain(|_| {
        let keep = !deleted[pos];
        pos += 1;
        keep
    });
}

/// Part B.1: On non-scan digital pages (`!bg_ge50 && !mask_only_ge50 && !is_ocr_on`),
/// identifies companion searchable/netlist `3 Tr` layers (or sporadic single `3 Tr` chars)
/// directly overlapping visible non-hidden characters, returning their indices to route into
/// `ParagraphFinder`'s `skipped` (`ungrouped_characters`) list as in-place `3 Tr`.
pub fn find_companion_tr3_skip_indices(
    page: &LayoutParserIrPage,
    is_ocr_on: bool,
    excluded_case3: &HashSet<usize>,
) -> HashSet<usize> {
    let sig = page.ocr_signals();
    if sig.bg_ge50 || sig.mask_only_ge50 || is_ocr_on {
        return HashSet::new();
    }

    let chars = page.ungrouped_characters();
    if chars.is_empty() {
        return HashSet::new();
    }

    let mut vis_chars: Vec<VisChar<'_>> = Vec::new();
    let mut tr3_nonspace_by_scope: HashMap<ScopeKey, Vec<CompanionTr3Char<'_>>> = HashMap::new();
    let mut tr3_all_by_scope: HashMap<ScopeKey, Vec<usize>> = HashMap::new();

    for (orig_idx, ch) in chars.iter().enumerate() {
        let LayoutParserCharacterPayload::SourceGlyph {
            decode,
            scope,
            render_mode,
            visibility,
            ..
        } = ch.payload();
        if *render_mode == SourceRenderMode::Invisible {
            let scope_key = ScopeKey::from_scope(scope);
            tr3_all_by_scope
                .entry(scope_key)
                .or_default()
                .push(orig_idx);
            if let Some(key) = decode_text_key(page, ch, decode)
                && let Some(bbox) = char_box(ch)
            {
                tr3_nonspace_by_scope
                    .entry(scope_key)
                    .or_default()
                    .push(CompanionTr3Char {
                        orig_idx,
                        bbox,
                        key,
                    });
            }
            continue;
        }
        if excluded_case3.contains(&orig_idx)
            || matches!(*render_mode, SourceRenderMode::ClipOnly)
            || visibility.ca_zero
            || visibility.clipped
        {
            continue;
        }
        if let Some(key) = decode_text_key(page, ch, decode)
            && let Some(bbox) = char_box(ch)
        {
            vis_chars.push(VisChar { bbox, key });
        }
    }

    if vis_chars.is_empty() || tr3_nonspace_by_scope.is_empty() {
        return HashSet::new();
    }

    let crop = page_crop_array(page);
    let vis_grid = SpatialGrid::build(crop, vis_chars.iter().map(|v| v.bbox), vis_chars.len());
    let mut stamps = vec![0u32; vis_chars.len()];
    let mut stamp = 0u32;
    let mut cand_buf = Vec::new();
    let mut skip_set = HashSet::new();

    for (scope_key, items) in tr3_nonspace_by_scope {
        let nonspace_cnt = items.len();
        let mut ov_vis_cnt = 0usize;
        let mut same_anchor_cnt = 0usize;
        let mut single_ov_indices = Vec::new();

        for ch in &items {
            stamp += 1;
            vis_grid.query(ch.bbox, &mut stamps, stamp, &mut cand_buf);
            let mut hit_15 = false;
            let mut hit_25 = false;
            let mut hit_same_15 = false;
            for &vj in &cand_buf {
                let ov = overlap_over_min_area(ch.bbox, vis_chars[vj].bbox);
                if ov >= 0.15 {
                    hit_15 = true;
                    if ch.key == vis_chars[vj].key {
                        hit_same_15 = true;
                    }
                }
                if ov >= 0.25 {
                    hit_25 = true;
                }
                if hit_same_15 && hit_25 {
                    break;
                }
            }
            if hit_15 {
                ov_vis_cnt += 1;
            }
            if hit_same_15 {
                same_anchor_cnt += 1;
            }
            if hit_25 {
                single_ov_indices.push(ch.orig_idx);
            }
        }

        let whole_scope = nonspace_cnt >= 20
            && ov_vis_cnt * 100 >= nonspace_cnt * 15
            && same_anchor_cnt >= 10
            && same_anchor_cnt * 100 >= nonspace_cnt * 3;
        if whole_scope {
            if let Some(all_indices) = tr3_all_by_scope.get(&scope_key) {
                skip_set.extend(all_indices.iter().copied());
            }
        } else {
            skip_set.extend(single_ov_indices);
        }
    }

    skip_set
}

