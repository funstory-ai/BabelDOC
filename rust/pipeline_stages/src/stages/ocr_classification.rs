//! Middle-gate paragraph-level three-state OCR classification (`VisibleVector` /
//! `BackgroundOcr` / `InvisibleMetadataSkip`) run after `ParagraphFinder` and before
//! `StylesAndFormulas`.

use crate::stages::page_render_backend::{
    BgSampleRequest, PageBgSample, PageDiffMetrics, PageRenderBackend, ParagraphPageMeasureRequest,
};
use crate::{StageContext, StageError};
use babeldoc_ir::{
    ParagraphFinderCharacter, ParagraphFinderCharacterPayload, ParagraphFinderIrDocument,
    ParagraphFinderIrPage, ParagraphFinderParagraph, ParagraphFinderParagraphContent,
    ParagraphOcrState, SourceRenderMode,
};
use std::collections::HashMap;

pub(crate) fn is_unicode_space(text: &str) -> bool {
    let text = text.strip_suffix('\n').unwrap_or(text);
    !text.is_empty()
        && text.chars().all(|c| {
            matches!(
                c,
                ' ' | '\u{a0}'
                    | '\u{1680}'
                    | '\u{2000}'..='\u{200a}'
                    | '\u{202f}'
                    | '\u{205f}'
                    | '\u{3000}'
                    | '\u{200b}'
                    | '\u{2060}'
                    | '\t'
            )
        })
}

pub(crate) fn is_space_or_empty(text: &str) -> bool {
    text.trim().is_empty() || is_unicode_space(text)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OcrMode {
    Auto,
    On,
    Off,
}

impl OcrMode {
    pub fn parse_resolved_str(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "on" => Some(Self::On),
            "off" => Some(Self::Off),
            _ => None,
        }
    }

    pub fn from_resolved_str(value: &str) -> Self {
        Self::parse_resolved_str(value).unwrap_or(Self::Auto)
    }

    pub fn needs_render_backend(self, adaptive_ocr_mask: bool) -> bool {
        self == Self::Auto || (self == Self::On && adaptive_ocr_mask)
    }
}

fn char_text(ch: &ParagraphFinderCharacter) -> Option<&str> {
    match ch.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph { decode, .. } => match decode {
            babeldoc_ir::UnicodeDecodeStatus::Decoded { text } => Some(text.as_str()),
            babeldoc_ir::UnicodeDecodeStatus::FallbackCid { .. } => None,
        },
        ParagraphFinderCharacterPayload::SyntheticSpace { .. } => Some(" "),
    }
}

fn char_is_space(ch: &ParagraphFinderCharacter) -> bool {
    char_text(ch).is_some_and(is_space_or_empty)
}

fn char_has_explicit_hidden(ch: &ParagraphFinderCharacter) -> bool {
    match ch.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph {
            render_mode,
            visibility,
            ..
        } => *render_mode == SourceRenderMode::Invisible || visibility.has_explicit_hidden(),
        ParagraphFinderCharacterPayload::SyntheticSpace { .. } => false,
    }
}

fn page_has_suspicious_chars(page: &ParagraphFinderIrPage) -> bool {
    page.paragraphs().iter().any(|p| {
        p.content().iter().any(|comp| match comp {
            ParagraphFinderParagraphContent::Line { value } => {
                value.characters().iter().any(char_has_explicit_hidden)
            }
        })
    })
}

fn char_is_tr3_invisible(ch: &ParagraphFinderCharacter) -> bool {
    match ch.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph { render_mode, .. } => {
            *render_mode == SourceRenderMode::Invisible
        }
        ParagraphFinderCharacterPayload::SyntheticSpace { .. } => false,
    }
}

fn pf_char_box(ch: &ParagraphFinderCharacter) -> Option<[f64; 4]> {
    let raw = match ch.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } => *visual_bbox,
        ParagraphFinderCharacterPayload::SyntheticSpace { visual_bbox } => *visual_bbox,
    };
    crate::stages::invisible_text_filter::normalize_box(raw.x, raw.y, raw.x2, raw.y2).or_else(
        || {
            let b = ch.bounding_box();
            crate::stages::invisible_text_filter::normalize_box(b.x, b.y, b.x2, b.y2)
        },
    )
}

fn is_visible_non_hidden_pf_char(ch: &ParagraphFinderCharacter) -> bool {
    if char_is_space(ch) {
        return false;
    }
    match ch.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph {
            render_mode,
            visibility,
            ..
        } => {
            !matches!(
                *render_mode,
                SourceRenderMode::Invisible | SourceRenderMode::ClipOnly
            ) && !visibility.ca_zero
                && !visibility.clipped
        }
        ParagraphFinderCharacterPayload::SyntheticSpace { .. } => false,
    }
}

fn collect_visible_non_hidden_boxes(page: &ParagraphFinderIrPage) -> Vec<[f64; 4]> {
    let mut boxes = Vec::new();
    for ch in page.ungrouped_characters() {
        if is_visible_non_hidden_pf_char(ch)
            && let Some(b) = pf_char_box(ch)
        {
            boxes.push(b);
        }
    }
    for para in page.paragraphs() {
        for comp in para.content() {
            let ParagraphFinderParagraphContent::Line { value } = comp;
            for ch in value.characters() {
                if is_visible_non_hidden_pf_char(ch)
                    && let Some(b) = pf_char_box(ch)
                {
                    boxes.push(b);
                }
            }
        }
    }
    boxes
}

fn paragraph_is_all_tr3_invisible(para: &ParagraphFinderParagraph) -> bool {
    let mut nonspace_total = 0usize;
    for comp in para.content() {
        let ParagraphFinderParagraphContent::Line { value } = comp;
        for ch in value.characters() {
            if char_is_space(ch) {
                continue;
            }
            nonspace_total += 1;
            if !char_is_tr3_invisible(ch) {
                return false;
            }
        }
    }
    nonspace_total > 0
}

fn has_substantial_visible_overlap(
    para: &ParagraphFinderParagraph,
    visible_boxes: &[[f64; 4]],
    vis_grid: &crate::stages::invisible_text_filter::SpatialGrid,
    stamps: &mut Vec<u32>,
    stamp: &mut u32,
    cand_buf: &mut Vec<usize>,
) -> bool {
    if visible_boxes.is_empty() {
        return false;
    }
    if stamps.len() < visible_boxes.len() {
        stamps.resize(visible_boxes.len(), 0);
    }
    let mut tr3_nonspace = 0usize;
    let mut overlapped = 0usize;
    for comp in para.content() {
        let ParagraphFinderParagraphContent::Line { value } = comp;
        for ch in value.characters() {
            if char_is_space(ch) || !char_is_tr3_invisible(ch) {
                continue;
            }
            tr3_nonspace += 1;
            if let Some(b) = pf_char_box(ch) {
                *stamp = stamp.wrapping_add(1);
                if *stamp == 0 {
                    stamps.fill(0);
                    *stamp = 1;
                }
                vis_grid.query(b, stamps, *stamp, cand_buf);
                if cand_buf.iter().any(|&vi| {
                    crate::stages::invisible_text_filter::overlap_over_min_area(
                        b,
                        visible_boxes[vi],
                    ) >= 0.15
                }) {
                    overlapped += 1;
                }
            }
        }
    }
    tr3_nonspace > 0 && overlapped * 5 >= tr3_nonspace
}

fn is_candidate_page(page: &ParagraphFinderIrPage) -> bool {
    let sig = page.ocr_signals();
    sig.bg_ge50 || sig.mask_only_ge50 || page_has_suspicious_chars(page)
}

fn paragraph_has_majority(
    para: &ParagraphFinderParagraph,
    pred: impl Fn(&ParagraphFinderCharacter) -> bool,
) -> bool {
    let mut nonspace_total = 0usize;
    let mut nonspace_matched = 0usize;
    let mut all_total = 0usize;
    let mut all_matched = 0usize;

    for comp in para.content() {
        let ParagraphFinderParagraphContent::Line { value } = comp;
        for ch in value.characters() {
            all_total += 1;
            let matched = pred(ch);
            if matched {
                all_matched += 1;
            }
            if !char_is_space(ch) {
                nonspace_total += 1;
                if matched {
                    nonspace_matched += 1;
                }
            }
        }
    }

    let (denom, matched_cnt) = if nonspace_total > 0 {
        (nonspace_total, nonspace_matched)
    } else {
        (all_total, all_matched)
    };
    denom > 0 && matched_cnt * 2 >= denom
}

pub fn classify_paragraph_from_metrics(
    para: &ParagraphFinderParagraph,
    has_bg_or_mask: bool,
    sentinel_triggered: bool,
    diff_ratio: f64,
    after_bg_std: f64,
) -> ParagraphOcrState {
    if sentinel_triggered {
        let is_hidden = paragraph_has_majority(para, |ch| match ch.payload() {
            ParagraphFinderCharacterPayload::SourceGlyph {
                render_mode,
                visibility,
                ..
            } => {
                *render_mode == SourceRenderMode::Invisible
                    || visibility.ca_zero
                    || visibility.clipped
                    || (has_bg_or_mask && visibility.occluded_by_bg)
            }
            ParagraphFinderCharacterPayload::SyntheticSpace { .. } => false,
        });
        return if is_hidden {
            ParagraphOcrState::BackgroundOcr
        } else {
            ParagraphOcrState::VisibleVector
        };
    }

    let has_explicit_hidden = paragraph_has_majority(para, char_has_explicit_hidden);
    if diff_ratio >= 0.02 || (diff_ratio >= 0.01 && !has_explicit_hidden) {
        return ParagraphOcrState::VisibleVector;
    }

    if after_bg_std >= 0.02 && (has_explicit_hidden || has_bg_or_mask) {
        ParagraphOcrState::BackgroundOcr
    } else {
        ParagraphOcrState::InvisibleMetadataSkip
    }
}

pub fn apply_non_auto_mode(
    ocr_mode: OcrMode,
    mut document: ParagraphFinderIrDocument,
) -> ParagraphFinderIrDocument {
    let state = match ocr_mode {
        OcrMode::On => ParagraphOcrState::BackgroundOcr,
        OcrMode::Off | OcrMode::Auto => ParagraphOcrState::VisibleVector,
    };
    for page in document.pages_mut() {
        for para in page.paragraphs_mut() {
            para.set_ocr_state(state);
            para.set_bg_rgb(None);
        }
    }
    document
}

fn collect_valid_para_bboxes(page: &ParagraphFinderIrPage) -> (Vec<[f64; 4]>, Vec<Option<usize>>) {
    let mut rois = Vec::new();
    let mut para_map = Vec::with_capacity(page.paragraphs().len());
    for para in page.paragraphs() {
        if let Some(b) = para.bounding_box()
            && b.x2 > b.x
            && b.y2 > b.y
        {
            let idx = rois.len();
            rois.push([b.x, b.y, b.x2, b.y2]);
            para_map.push(Some(idx));
        } else {
            para_map.push(None);
        }
    }
    (rois, para_map)
}

pub fn process<E, B>(
    ocr_mode: OcrMode,
    adaptive_ocr_mask: bool,
    mut document: ParagraphFinderIrDocument,
    backend: &mut B,
    context: &StageContext<'_, E>,
) -> Result<ParagraphFinderIrDocument, E>
where
    E: From<StageError>,
    B: PageRenderBackend<Error = E>,
{
    const MEASURE_BATCH_SIZE: usize = 32;

    if !ocr_mode.needs_render_backend(adaptive_ocr_mask) {
        return Ok(apply_non_auto_mode(ocr_mode, document));
    }

    if ocr_mode == OcrMode::On {
        document = apply_non_auto_mode(ocr_mode, document);
        let mut page_targets: Vec<(usize, Vec<Option<usize>>, Vec<[f64; 4]>)> = Vec::new();
        for (page_idx, page) in document.pages().iter().enumerate() {
            let (rois, para_map) = collect_valid_para_bboxes(page);
            if !rois.is_empty() {
                page_targets.push((page_idx, para_map, rois));
            }
        }
        let mut all_samples: Vec<PageBgSample> = Vec::with_capacity(page_targets.len());
        for chunk_start in (0..page_targets.len()).step_by(MEASURE_BATCH_SIZE) {
            context.check_cancelled()?;
            let chunk_end = (chunk_start + MEASURE_BATCH_SIZE).min(page_targets.len());
            let batch_reqs: Vec<BgSampleRequest> = (chunk_start..chunk_end)
                .map(|i| {
                    let page_idx = page_targets[i].0;
                    BgSampleRequest {
                        page_number: document.pages()[page_idx].page_number().0,
                        rois: page_targets[i].2.clone(),
                    }
                })
                .collect();
            all_samples.extend(backend.sample_bg_pages(&batch_reqs)?);
        }
        for (pos, (page_idx, para_map, _)) in page_targets.iter().enumerate() {
            let Some(sample) = all_samples.get(pos) else {
                continue;
            };
            let page = &mut document.pages_mut()[*page_idx];
            for (para_idx, para) in page.paragraphs_mut().iter_mut().enumerate() {
                let rgb = para_map
                    .get(para_idx)
                    .and_then(|opt| *opt)
                    .and_then(|roi_idx| sample.rois.get(roi_idx).copied().flatten());
                para.set_bg_rgb(rgb);
            }
        }
        return Ok(document);
    }

    let mut candidate_indices = Vec::new();
    let mut candidate_roi_maps: Vec<Vec<Option<usize>>> = Vec::new();
    let mut candidate_rois: Vec<Vec<[f64; 4]>> = Vec::new();

    for (page_idx, page) in document.pages().iter().enumerate() {
        if !is_candidate_page(page) {
            continue;
        }
        let (rois, roi_map) = collect_valid_para_bboxes(page);
        candidate_indices.push(page_idx);
        candidate_rois.push(rois);
        candidate_roi_maps.push(roi_map);
    }

    if candidate_indices.is_empty() {
        for page in document.pages_mut() {
            for para in page.paragraphs_mut() {
                para.set_ocr_state(ParagraphOcrState::VisibleVector);
                para.set_bg_rgb(None);
            }
        }
        return Ok(document);
    }

    let mut all_metrics: Vec<PageDiffMetrics> = Vec::with_capacity(candidate_indices.len());
    for chunk_start in (0..candidate_indices.len()).step_by(MEASURE_BATCH_SIZE) {
        context.check_cancelled()?;
        let chunk_end = (chunk_start + MEASURE_BATCH_SIZE).min(candidate_indices.len());
        let batch_reqs: Vec<ParagraphPageMeasureRequest<'_>> = (chunk_start..chunk_end)
            .map(|i| {
                let page_idx = candidate_indices[i];
                ParagraphPageMeasureRequest {
                    page: &document.pages()[page_idx],
                    para_rois: candidate_rois[i].clone(),
                    sample_bg: adaptive_ocr_mask,
                }
            })
            .collect();
        let metrics = backend.measure_paragraph_pages(&batch_reqs, &document)?;
        all_metrics.extend(metrics);
    }

    let mut metrics_by_page = HashMap::new();
    for (pos, page_idx) in candidate_indices.iter().enumerate() {
        if let Some(m) = all_metrics.get(pos) {
            metrics_by_page.insert(*page_idx, (m, &candidate_roi_maps[pos]));
        }
    }

    for (page_idx, page) in document.pages_mut().iter_mut().enumerate() {
        let Some((metrics, roi_map)) = metrics_by_page.get(&page_idx) else {
            for para in page.paragraphs_mut() {
                para.set_ocr_state(ParagraphOcrState::VisibleVector);
                para.set_bg_rgb(None);
            }
            continue;
        };
        let has_bg_or_mask = page.ocr_signals().bg_ge50 || page.ocr_signals().mask_only_ge50;
        let sentinel_triggered = metrics.non_text_diff_ratio >= 0.01;
        let trust_bg_sample = adaptive_ocr_mask && !sentinel_triggered;
        let mut visible_index: Option<(
            Vec<[f64; 4]>,
            crate::stages::invisible_text_filter::SpatialGrid,
        )> = None;
        let mut vis_stamps: Vec<u32> = Vec::new();
        let mut vis_stamp: u32 = 0;
        let mut vis_cand_buf: Vec<usize> = Vec::new();
        let para_count = page.paragraphs().len();
        for para_idx in 0..para_count {
            let roi_idx = roi_map.get(para_idx).and_then(|opt| *opt);
            let (diff_ratio, after_bg_std) = roi_idx
                .and_then(|idx| metrics.rois.get(idx))
                .map_or((0.0, 0.0), |m| (m.diff_ratio, m.after_bg_std));
            let (state, bg_rgb) = {
                let para = &page.paragraphs()[para_idx];
                let mut state = classify_paragraph_from_metrics(
                    para,
                    has_bg_or_mask,
                    sentinel_triggered,
                    diff_ratio,
                    after_bg_std,
                );
                if !sentinel_triggered
                    && state == ParagraphOcrState::VisibleVector
                    && diff_ratio >= 0.02
                    && paragraph_is_all_tr3_invisible(para)
                {
                    let (visible_boxes, vis_grid) = visible_index.get_or_insert_with(|| {
                        let boxes = collect_visible_non_hidden_boxes(page);
                        let c = page.cropbox();
                        let crop = [c.x.min(c.x2), c.y.min(c.y2), c.x.max(c.x2), c.y.max(c.y2)];
                        let grid = crate::stages::invisible_text_filter::SpatialGrid::build(
                            crop,
                            boxes.iter().copied(),
                            boxes.len(),
                        );
                        (boxes, grid)
                    });
                    if has_substantial_visible_overlap(
                        para,
                        visible_boxes,
                        vis_grid,
                        &mut vis_stamps,
                        &mut vis_stamp,
                        &mut vis_cand_buf,
                    ) {
                        state = ParagraphOcrState::InvisibleMetadataSkip;
                    }
                }
                let bg_rgb = if trust_bg_sample && state == ParagraphOcrState::BackgroundOcr {
                    roi_idx.and_then(|idx| metrics.roi_bg_rgbs.get(idx).copied().flatten())
                } else {
                    None
                };
                (state, bg_rgb)
            };
            let para = &mut page.paragraphs_mut()[para_idx];
            para.set_ocr_state(state);
            para.set_bg_rgb(bg_rgb);
        }
    }

    Ok(document)
}

