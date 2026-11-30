//! Pre-`ParagraphFinder` Case 3 occluded buried-text RGB verification and filtering.

use crate::stages::ocr_classification::is_unicode_space;
use crate::stages::page_render_backend::{Case3PageOutcome, Case3VerifyBackend};
use crate::{StageContext, StageError};
use babeldoc_ir::{
    LayoutParserCharacter, LayoutParserCharacterPayload, LayoutParserIrDocument,
    LayoutParserIrPage, RenderOrder, UnicodeDecodeStatus,
};
use std::collections::{HashMap, HashSet};

fn char_is_space(ch: &LayoutParserCharacter) -> bool {
    match ch.payload() {
        LayoutParserCharacterPayload::SourceGlyph { decode, .. } => match decode {
            UnicodeDecodeStatus::Decoded { text } => text.trim().is_empty() || is_unicode_space(text),
            UnicodeDecodeStatus::FallbackCid { .. } => false,
        },
    }
}

pub fn char_pixel_bbox(ch: &LayoutParserCharacter) -> [f64; 4] {
    let b = ch.bounding_box();
    let mut x0 = b.x.min(b.x2);
    let mut y0 = b.y.min(b.y2);
    let mut x1 = b.x.max(b.x2);
    let mut y1 = b.y.max(b.y2);
    let LayoutParserCharacterPayload::SourceGlyph { visual_bbox, .. } = ch.payload();
    if visual_bbox.x.is_finite()
        && visual_bbox.y.is_finite()
        && visual_bbox.x2.is_finite()
        && visual_bbox.y2.is_finite()
        && visual_bbox.x2 > visual_bbox.x
        && visual_bbox.y2 > visual_bbox.y
    {
        x0 = x0.min(visual_bbox.x);
        y0 = y0.min(visual_bbox.y);
        x1 = x1.max(visual_bbox.x2);
        y1 = y1.max(visual_bbox.y2);
    }
    [x0, y0, x1, y1]
}

pub fn collect_page_text_bboxes(page: &LayoutParserIrPage) -> Vec<[f64; 4]> {
    let mut out = Vec::new();
    for ch in page.ungrouped_characters() {
        if char_is_space(ch) {
            continue;
        }
        let b = char_pixel_bbox(ch);
        if b.iter().all(|v| v.is_finite()) && b[2] > b[0] && b[3] > b[1] {
            out.push(b);
        }
    }
    out
}

pub fn collect_candidate_bboxes(page: &LayoutParserIrPage) -> Vec<[f64; 4]> {
    page.case3_candidates()
        .iter()
        .map(|&idx| {
            page.ungrouped_characters()
                .get(idx as usize)
                .map(char_pixel_bbox)
                .unwrap_or([0.0; 4])
        })
        .collect()
}

fn boxes_overlap_for_peel(a: [f64; 4], b: [f64; 4]) -> bool {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    if ix1 <= ix0 || iy1 <= iy0 {
        return false;
    }
    let inter_area = (ix1 - ix0) * (iy1 - iy0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let min_area = area_a.min(area_b);
    min_area > 0.0 && inter_area / min_area >= 0.15
}

fn char_order(ch: &LayoutParserCharacter) -> i64 {
    match ch.render_order() {
        RenderOrder::Original { order, .. } => *order,
        RenderOrder::OcrForeground { .. } => i64::MAX,
    }
}

/// Returns candidate indices (subset of `page.case3_candidates()`) eligible for the
/// single overlap-peel pass 2: kept in pass 1 (`diff > 2`) and spatially overlapping
/// at least one higher-`render_order` kept candidate.
pub fn compute_pass2_overlap_peel_indices(
    page: &LayoutParserIrPage,
    pass1_diffs: &[u8],
) -> Vec<u32> {
    let cands = page.case3_candidates();
    let chars = page.ungrouped_characters();
    let mut kept: Vec<(u32, i64, [f64; 4])> = Vec::new();
    for (&idx, &diff) in cands.iter().zip(pass1_diffs.iter()) {
        if diff > 2 {
            if let Some(ch) = chars.get(idx as usize) {
                kept.push((idx, char_order(ch), char_pixel_bbox(ch)));
            }
        }
    }
    if kept.len() < 2 {
        return Vec::new();
    }
    let mut pass2 = Vec::new();
    for &(idx_low, order_low, box_low) in &kept {
        let overlapped_by_higher = kept.iter().any(|&(idx_high, order_high, box_high)| {
            idx_high != idx_low
                && order_high > order_low
                && boxes_overlap_for_peel(box_low, box_high)
        });
        if overlapped_by_higher {
            pass2.push(idx_low);
        }
    }
    pass2
}

pub fn process<E, B>(
    mut document: LayoutParserIrDocument,
    remove_occluded_text: bool,
    backend: &mut B,
    context: &StageContext<'_, E>,
) -> Result<LayoutParserIrDocument, E>
where
    E: From<StageError>,
    B: Case3VerifyBackend<Error = E>,
{
    let candidate_indices: Vec<usize> = document
        .pages()
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.case3_candidates().is_empty())
        .map(|(i, _)| i)
        .collect();

    if candidate_indices.is_empty() {
        return Ok(document);
    }

    const MEASURE_BATCH_SIZE: usize = 32;
    let mut outcomes: HashMap<usize, Case3PageOutcome> =
        HashMap::with_capacity(candidate_indices.len());
    for chunk in candidate_indices.chunks(MEASURE_BATCH_SIZE) {
        context.check_cancelled()?;
        let batch_pages: Vec<&LayoutParserIrPage> =
            chunk.iter().map(|&idx| &document.pages()[idx]).collect();
        let results = backend.verify_case3_pages(&batch_pages, &document)?;
        for (&page_idx, outcome) in chunk.iter().zip(results.into_iter()) {
            outcomes.insert(page_idx, outcome);
        }
    }

    for (page_idx, page) in document.pages_mut().iter_mut().enumerate() {
        let Some(outcome) = outcomes.remove(&page_idx) else {
            page.case3_candidates_mut().clear();
            continue;
        };
        if !outcome.alignment_ok || outcome.confirmed_indices.is_empty() {
            page.case3_candidates_mut().clear();
            continue;
        }
        if remove_occluded_text {
            let drop_set: HashSet<usize> = outcome
                .confirmed_indices
                .iter()
                .map(|&idx| idx as usize)
                .collect();
            let mut pos = 0usize;
            page.ungrouped_characters_mut().retain(|_| {
                let keep = !drop_set.contains(&pos);
                pos += 1;
                keep
            });
            page.case3_candidates_mut().clear();
        } else {
            *page.case3_candidates_mut() = outcome.confirmed_indices;
        }
    }

    Ok(document)
}

