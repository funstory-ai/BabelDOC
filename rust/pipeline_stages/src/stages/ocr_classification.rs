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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::page_render_backend::PageRoiMetric;
    use babeldoc_ir::{
        BoundingBox, ClipPool, CurveCtmPool, DebugId, FontPool, GraphicOp, GraphicOpPool,
        GraphicStatePool, LayoutId, PageNumber, PageObjectId, PageOcrSignals,
        ParagraphFinderCharacter, ParagraphFinderCharacterPayload, ParagraphFinderIrDocument,
        ParagraphFinderIrPage, ParagraphFinderLine, ParagraphFinderParagraph,
        ParagraphFinderParagraphContent, ParagraphId, ParagraphLayoutRole, ParagraphOrigin,
        RenderOrder, RenderScope, SourceRenderMode, SourceVisibilitySignals, StyleId, StylePool,
        UnicodeDecodeStatus, push_graphic_ops,
    };

    struct StubBackend {
        calls: usize,
        metrics: Vec<PageDiffMetrics>,
    }

    impl PageRenderBackend for StubBackend {
        type Error = StageError;

        fn measure_paragraph_pages(
            &mut self,
            pages: &[ParagraphPageMeasureRequest<'_>],
            _document: &ParagraphFinderIrDocument,
        ) -> Result<Vec<PageDiffMetrics>, Self::Error> {
            self.calls += pages.len();
            Ok(std::mem::take(&mut self.metrics))
        }
    }

    fn mk_para(
        id: u32,
        y: f64,
        render_mode: SourceRenderMode,
        visibility: SourceVisibilitySignals,
    ) -> ParagraphFinderParagraph {
        let b = BoundingBox {
            x: 10.0,
            y,
            x2: 110.0,
            y2: y + 20.0,
        };
        let ch = ParagraphFinderCharacter::new(
            StyleId(0),
            b,
            RenderOrder::Original {
                order: i64::from(id),
                sub: 0,
            },
            10.0,
            false,
            None,
            false,
            None,
            ParagraphFinderCharacterPayload::SourceGlyph {
                cid: 65,
                decode: UnicodeDecodeStatus::Decoded { text: "A".into() },
                visual_bbox: b,
                scope: RenderScope::PageMainStream,
                render_mode,
                visibility,
            },
        );
        ParagraphFinderParagraph::new(
            ParagraphId(id),
            ParagraphOrigin::DocumentText {
                debug_id: DebugId(format!("p{id}")),
                layout_id: LayoutId(1),
                layout_role: ParagraphLayoutRole::LlmBody,
                raw_layout_label: "text".into(),
            },
            Some(b),
            Some(StyleId(0)),
            vec![ParagraphFinderParagraphContent::Line {
                value: ParagraphFinderLine::new(b, vec![ch]),
            }],
            RenderScope::PageMainStream,
            Some("A".into()),
            false,
            false,
            Some(i64::from(id)),
            ParagraphOcrState::VisibleVector,
            None,
        )
    }

    fn mk_doc(pages: Vec<ParagraphFinderIrPage>) -> ParagraphFinderIrDocument {
        let ids = pages.iter().map(|p| *p.page_object_id()).collect();
        let mut ops = GraphicOpPool::new();
        let mut gs = GraphicStatePool::new();
        push_graphic_ops(
            &mut ops,
            &mut gs,
            [GraphicOp::FillGray(0.0), GraphicOp::StrokeGray(0.0)],
        );
        ParagraphFinderIrDocument::new(
            pages,
            ids,
            gs,
            FontPool::new(),
            CurveCtmPool::new(),
            ops,
            ClipPool::new(),
        )
    }

    fn mk_page(ocr_signals: PageOcrSignals, paragraphs: Vec<ParagraphFinderParagraph>) -> ParagraphFinderIrPage {
        let mut styles = StylePool::new();
        styles.push(babeldoc_ir::CharacterStyle {
            graphic_state: babeldoc_ir::GraphicStateId(0),
            font_key: Some("F1".into()),
            font_size: Some(12.0),
        });
        ParagraphFinderIrPage::new(
            PageNumber(0),
            PageObjectId(1),
            BoundingBox {
                x: 0.0,
                y: 0.0,
                x2: 600.0,
                y2: 800.0,
            },
            ocr_signals,
            vec![],
            vec![],
            vec![],
            styles,
            vec![],
            vec![],
            vec![],
            paragraphs,
            vec![],
            vec![],
            vec![],
        )
    }

    #[test]
    fn auto_three_state_classifies_visible_ocr_and_invisible_metadata_and_skips_pure_digital() {
        let cancel = crate::NoopCancellation;
        let progress = crate::NoopProgress;
        let ctx = StageContext::new(&cancel, &progress);

        // 1. Pure digital page (bg_ge50=false, no hidden chars) -> 0 renders, VisibleVector.
        let digital_doc = mk_doc(vec![mk_page(
            PageOcrSignals::default(),
            vec![mk_para(
                1,
                100.0,
                SourceRenderMode::Fill,
                SourceVisibilitySignals::default(),
            )],
        )]);
        let mut noop = StubBackend {
            calls: 0,
            metrics: vec![],
        };
        let digital_out = process(OcrMode::Auto, true, digital_doc, &mut noop, &ctx).unwrap();
        assert_eq!(noop.calls, 0);
        assert_eq!(
            *digital_out.pages()[0].paragraphs()[0].ocr_state(),
            ParagraphOcrState::VisibleVector
        );

        // 2. Mixed candidate page (bg_ge50=true):
        //   p0: visible overlay text (diff=0.05) -> VisibleVector
        //   p1: Tr=3 OCR over scan bg (diff=0.0, std=0.10) -> BackgroundOcr
        //   p2: flat-background Tr=0 hidden metadata (diff=0.0, std=0.005) -> InvisibleMetadataSkip
        //   p3: explicit /ca 0 over textured bg (diff=0.015, std=0.05) -> BackgroundOcr
        let mixed_page = mk_page(
            PageOcrSignals {
                bg_ge50: true,
                mask_only_ge50: false,
            },
            vec![
                mk_para(1, 50.0, SourceRenderMode::Fill, SourceVisibilitySignals::default()),
                mk_para(2, 100.0, SourceRenderMode::Invisible, SourceVisibilitySignals::default()),
                mk_para(3, 150.0, SourceRenderMode::Fill, SourceVisibilitySignals::default()),
                mk_para(
                    4,
                    200.0,
                    SourceRenderMode::Fill,
                    SourceVisibilitySignals {
                        ca_zero: true,
                        ..Default::default()
                    },
                ),
            ],
        );
        let mut backend = StubBackend {
            calls: 0,
            metrics: vec![PageDiffMetrics {
                page_number: 0,
                non_text_diff_ratio: 0.0,
                text_union_diff_ratio: 0.0,
                rois: vec![
                    PageRoiMetric { diff_ratio: 0.05, after_bg_std: 0.02 },
                    PageRoiMetric { diff_ratio: 0.0, after_bg_std: 0.10 },
                    PageRoiMetric { diff_ratio: 0.0, after_bg_std: 0.005 },
                    PageRoiMetric { diff_ratio: 0.015, after_bg_std: 0.05 },
                ],
                ..Default::default()
            }],
        };
        let mixed_out = process(OcrMode::Auto, true, mk_doc(vec![mixed_page]), &mut backend, &ctx).unwrap();
        assert_eq!(backend.calls, 1);
        let paras = mixed_out.pages()[0].paragraphs();
        assert_eq!(*paras[0].ocr_state(), ParagraphOcrState::VisibleVector);
        assert_eq!(*paras[1].ocr_state(), ParagraphOcrState::BackgroundOcr);
        assert_eq!(*paras[2].ocr_state(), ParagraphOcrState::InvisibleMetadataSkip);
        assert_eq!(*paras[3].ocr_state(), ParagraphOcrState::BackgroundOcr);

        // 3. Sentinel triggered (e.g. rotated page or dropped skewed watermark with non_text_diff_ratio >= 0.01):
        // white_text is excluded from unconditional fallback (98.8% visible white-on-dark),
        // while unambiguous hidden flags (Tr=3, /ca 0, clipped, occluded_by_bg) remain BackgroundOcr.
        let sentinel_page = mk_page(
            PageOcrSignals {
                bg_ge50: true,
                mask_only_ge50: false,
            },
            vec![
                mk_para(1, 50.0, SourceRenderMode::Fill, SourceVisibilitySignals::default()),
                mk_para(
                    2,
                    100.0,
                    SourceRenderMode::Fill,
                    SourceVisibilitySignals {
                        white_text: true,
                        ..Default::default()
                    },
                ),
                mk_para(
                    3,
                    150.0,
                    SourceRenderMode::Fill,
                    SourceVisibilitySignals {
                        ca_zero: true,
                        ..Default::default()
                    },
                ),
                mk_para(4, 200.0, SourceRenderMode::Invisible, SourceVisibilitySignals::default()),
                mk_para(
                    5,
                    250.0,
                    SourceRenderMode::Fill,
                    SourceVisibilitySignals {
                        clipped: true,
                        ..Default::default()
                    },
                ),
                mk_para(
                    6,
                    300.0,
                    SourceRenderMode::Fill,
                    SourceVisibilitySignals {
                        occluded_by_bg: true,
                        ..Default::default()
                    },
                ),
            ],
        );
        let mut sentinel_backend = StubBackend {
            calls: 0,
            metrics: vec![PageDiffMetrics {
                page_number: 0,
                non_text_diff_ratio: 0.05,
                text_union_diff_ratio: 0.05,
                rois: vec![
                    PageRoiMetric { diff_ratio: 0.0, after_bg_std: 0.0 },
                    PageRoiMetric { diff_ratio: 0.9, after_bg_std: 0.0 },
                    PageRoiMetric { diff_ratio: 0.9, after_bg_std: 0.0 },
                    PageRoiMetric { diff_ratio: 0.9, after_bg_std: 0.0 },
                    PageRoiMetric { diff_ratio: 0.9, after_bg_std: 0.0 },
                    PageRoiMetric { diff_ratio: 0.9, after_bg_std: 0.0 },
                ],
                ..Default::default()
            }],
        };
        let sentinel_out = process(
            OcrMode::Auto,
            true,
            mk_doc(vec![sentinel_page]),
            &mut sentinel_backend,
            &ctx,
        )
        .unwrap();
        let sparas = sentinel_out.pages()[0].paragraphs();
        assert_eq!(*sparas[0].ocr_state(), ParagraphOcrState::VisibleVector);
        assert_eq!(*sparas[1].ocr_state(), ParagraphOcrState::VisibleVector);
        assert_eq!(*sparas[2].ocr_state(), ParagraphOcrState::BackgroundOcr);
        assert_eq!(*sparas[3].ocr_state(), ParagraphOcrState::BackgroundOcr);
        assert_eq!(*sparas[4].ocr_state(), ParagraphOcrState::BackgroundOcr);
        assert_eq!(*sparas[5].ocr_state(), ParagraphOcrState::BackgroundOcr);

        // 4. Non-sentinel page with white_text: preserves white-on-white OCR (diff_ratio < 0.01)
        // and white-on-dark visible text (diff_ratio >= 0.02).
        let white_non_sentinel_page = mk_page(
            PageOcrSignals::default(),
            vec![
                mk_para(
                    1,
                    50.0,
                    SourceRenderMode::Fill,
                    SourceVisibilitySignals {
                        white_text: true,
                        ..Default::default()
                    },
                ),
                mk_para(
                    2,
                    100.0,
                    SourceRenderMode::Fill,
                    SourceVisibilitySignals {
                        white_text: true,
                        ..Default::default()
                    },
                ),
                mk_para(
                    3,
                    150.0,
                    SourceRenderMode::Fill,
                    SourceVisibilitySignals {
                        white_text: true,
                        ..Default::default()
                    },
                ),
            ],
        );
        let mut white_backend = StubBackend {
            calls: 0,
            metrics: vec![PageDiffMetrics {
                page_number: 0,
                non_text_diff_ratio: 0.0,
                text_union_diff_ratio: 0.2,
                rois: vec![
                    PageRoiMetric { diff_ratio: 0.35, after_bg_std: 0.15 },
                    PageRoiMetric { diff_ratio: 0.002, after_bg_std: 0.08 },
                    PageRoiMetric { diff_ratio: 0.002, after_bg_std: 0.005 },
                ],
                ..Default::default()
            }],
        };
        let white_out = process(
            OcrMode::Auto,
            true,
            mk_doc(vec![white_non_sentinel_page]),
            &mut white_backend,
            &ctx,
        )
        .unwrap();
        assert_eq!(white_backend.calls, 1);
        let wparas = white_out.pages()[0].paragraphs();
        assert_eq!(*wparas[0].ocr_state(), ParagraphOcrState::VisibleVector);
        assert_eq!(*wparas[1].ocr_state(), ParagraphOcrState::BackgroundOcr);
        assert_eq!(*wparas[2].ocr_state(), ParagraphOcrState::InvisibleMetadataSkip);

        // 5. Edge cases: empty para (denom == 0), space-only para (nonspace_total == 0),
        // and sentinel_triggered with has_bg_or_mask == false & occluded_by_bg == true.
        let mut empty_para = mk_para(1, 50.0, SourceRenderMode::Fill, SourceVisibilitySignals::default());
        *empty_para.content_mut() = vec![];
        assert_eq!(
            classify_paragraph_from_metrics(&empty_para, false, true, 0.0, 0.0),
            ParagraphOcrState::VisibleVector
        );
        assert_eq!(
            classify_paragraph_from_metrics(&empty_para, false, false, 0.0, 0.1),
            ParagraphOcrState::InvisibleMetadataSkip
        );

        let b = BoundingBox {
            x: 10.0,
            y: 50.0,
            x2: 110.0,
            y2: 70.0,
        };
        let space_ch = ParagraphFinderCharacter::new(
            StyleId(0),
            b,
            RenderOrder::Original { order: 1, sub: 0 },
            10.0,
            false,
            None,
            false,
            None,
            ParagraphFinderCharacterPayload::SourceGlyph {
                cid: 32,
                decode: UnicodeDecodeStatus::Decoded { text: " ".into() },
                visual_bbox: b,
                scope: RenderScope::PageMainStream,
                render_mode: SourceRenderMode::Invisible,
                visibility: SourceVisibilitySignals::default(),
            },
        );
        let mut space_only_para = mk_para(2, 50.0, SourceRenderMode::Fill, SourceVisibilitySignals::default());
        *space_only_para.content_mut() = vec![ParagraphFinderParagraphContent::Line {
            value: ParagraphFinderLine::new(b, vec![space_ch]),
        }];
        assert_eq!(
            classify_paragraph_from_metrics(&space_only_para, false, true, 0.0, 0.0),
            ParagraphOcrState::BackgroundOcr
        );

        let occluded_only_para = mk_para(
            3,
            50.0,
            SourceRenderMode::Fill,
            SourceVisibilitySignals {
                occluded_by_bg: true,
                ..Default::default()
            },
        );
        assert_eq!(
            classify_paragraph_from_metrics(&occluded_only_para, false, true, 0.9, 0.0),
            ParagraphOcrState::VisibleVector
        );
        assert_eq!(
            classify_paragraph_from_metrics(&occluded_only_para, true, true, 0.9, 0.0),
            ParagraphOcrState::BackgroundOcr
        );
    }

    #[test]
    fn auto_batches_candidate_pages_in_chunks_of_32() {
        struct BatchSpyBackend {
            batch_sizes: Vec<usize>,
        }
        impl PageRenderBackend for BatchSpyBackend {
            type Error = StageError;

            fn measure_paragraph_pages(
                &mut self,
                pages: &[ParagraphPageMeasureRequest<'_>],
                _document: &ParagraphFinderIrDocument,
            ) -> Result<Vec<PageDiffMetrics>, Self::Error> {
                self.batch_sizes.push(pages.len());
                Ok(pages
                    .iter()
                    .map(|req| PageDiffMetrics {
                        page_number: req.page.page_number().0,
                        non_text_diff_ratio: 0.0,
                        text_union_diff_ratio: 0.0,
                        rois: req
                            .para_rois
                            .iter()
                            .map(|_| PageRoiMetric {
                                diff_ratio: 0.0,
                                after_bg_std: 0.10,
                            })
                            .collect(),
                        ..Default::default()
                    })
                    .collect())
            }
        }

        let pages = (0..40)
            .map(|_| {
                mk_page(
                    PageOcrSignals {
                        bg_ge50: true,
                        mask_only_ge50: false,
                    },
                    vec![mk_para(
                        1,
                        50.0,
                        SourceRenderMode::Invisible,
                        SourceVisibilitySignals::default(),
                    )],
                )
            })
            .collect();
        let cancel = crate::NoopCancellation;
        let progress = crate::NoopProgress;
        let ctx = StageContext::new(&cancel, &progress);
        let mut backend = BatchSpyBackend {
            batch_sizes: Vec::new(),
        };
        let out = process(OcrMode::Auto, true, mk_doc(pages), &mut backend, &ctx).unwrap();
        assert_eq!(backend.batch_sizes, vec![32, 8]);
        assert_eq!(out.pages().len(), 40);
        assert!(out
            .pages()
            .iter()
            .all(|p| *p.paragraphs()[0].ocr_state() == ParagraphOcrState::BackgroundOcr));
    }

    #[test]
    fn adaptive_bg_rgb_populates_auto_and_on_and_skips_sentinel_or_disabled() {
        struct BgSpyBackend {
            measure_calls: usize,
            sample_calls: usize,
            sample_batches: Vec<usize>,
        }
        impl PageRenderBackend for BgSpyBackend {
            type Error = StageError;

            fn measure_paragraph_pages(
                &mut self,
                pages: &[ParagraphPageMeasureRequest<'_>],
                _document: &ParagraphFinderIrDocument,
            ) -> Result<Vec<PageDiffMetrics>, Self::Error> {
                self.measure_calls += pages.len();
                Ok(pages
                    .iter()
                    .map(|req| {
                        let sentinel = req.page.page_number().0 == 1;
                        PageDiffMetrics {
                            page_number: req.page.page_number().0,
                            non_text_diff_ratio: if sentinel { 0.05 } else { 0.0 },
                            text_union_diff_ratio: 0.0,
                            rois: req
                                .para_rois
                                .iter()
                                .map(|_| PageRoiMetric {
                                    diff_ratio: 0.0,
                                    after_bg_std: 0.10,
                                })
                                .collect(),
                            roi_bg_rgbs: if req.sample_bg {
                                vec![Some([18, 45, 92]); req.para_rois.len()]
                            } else {
                                vec![]
                            },
                        }
                    })
                    .collect())
            }

            fn sample_bg_pages(
                &mut self,
                pages: &[BgSampleRequest],
            ) -> Result<Vec<PageBgSample>, Self::Error> {
                self.sample_calls += pages.len();
                self.sample_batches.push(pages.len());
                Ok(pages
                    .iter()
                    .map(|req| PageBgSample {
                        page_number: req.page_number,
                        rois: vec![Some([240, 240, 235]); req.rois.len()],
                    })
                    .collect())
            }
        }

        let mk_page_with_layout = |page_num: u32| {
            let mut styles = StylePool::new();
            styles.push(babeldoc_ir::CharacterStyle {
                graphic_state: babeldoc_ir::GraphicStateId(0),
                font_key: Some("F1".into()),
                font_size: Some(12.0),
            });
            ParagraphFinderIrPage::new(
                PageNumber(page_num),
                PageObjectId(page_num + 1),
                BoundingBox {
                    x: 0.0,
                    y: 0.0,
                    x2: 600.0,
                    y2: 800.0,
                },
                PageOcrSignals {
                    bg_ge50: true,
                    mask_only_ge50: false,
                },
                vec![],
                vec![],
                vec![],
                styles,
                vec![babeldoc_ir::ParagraphFinderLayoutRegion::new(
                    LayoutId(1),
                    BoundingBox {
                        x: 5.0,
                        y: 45.0,
                        x2: 120.0,
                        y2: 75.0,
                    },
                    "text".into(),
                )],
                vec![],
                vec![],
                vec![mk_para(
                    1,
                    50.0,
                    SourceRenderMode::Invisible,
                    SourceVisibilitySignals::default(),
                )],
                vec![],
                vec![],
                vec![],
            )
        };

        let cancel = crate::NoopCancellation;
        let progress = crate::NoopProgress;
        let ctx = StageContext::new(&cancel, &progress);

        // 1. Auto mode with adaptive_ocr_mask=true: clean page populates bg_rgb on para;
        //    sentinel page (page 1) drops pixel-sampled bg_rgb to None.
        let mut auto_backend = BgSpyBackend {
            measure_calls: 0,
            sample_calls: 0,
            sample_batches: vec![],
        };
        let auto_out = process(
            OcrMode::Auto,
            true,
            mk_doc(vec![mk_page_with_layout(0), mk_page_with_layout(1)]),
            &mut auto_backend,
            &ctx,
        )
        .unwrap();
        assert_eq!(auto_backend.measure_calls, 2);
        assert_eq!(auto_backend.sample_calls, 0);
        assert_eq!(*auto_out.pages()[0].paragraphs()[0].bg_rgb(), Some([18, 45, 92]));
        assert_eq!(*auto_out.pages()[1].paragraphs()[0].bg_rgb(), None);

        // 2. On with adaptive_ocr_mask=false: zero renders, bg_rgb=None.
        let mut off_backend = BgSpyBackend {
            measure_calls: 0,
            sample_calls: 0,
            sample_batches: vec![],
        };
        let off_out = process(
            OcrMode::On,
            false,
            mk_doc(vec![mk_page_with_layout(0)]),
            &mut off_backend,
            &ctx,
        )
        .unwrap();
        assert_eq!(off_backend.measure_calls, 0);
        assert_eq!(off_backend.sample_calls, 0);
        assert_eq!(
            *off_out.pages()[0].paragraphs()[0].ocr_state(),
            ParagraphOcrState::BackgroundOcr
        );
        assert_eq!(*off_out.pages()[0].paragraphs()[0].bg_rgb(), None);

        // 3. On with adaptive_ocr_mask=true: single-render batch sampling in chunks of 32.
        let pages_40 = (0..40).map(mk_page_with_layout).collect();
        let mut on_backend = BgSpyBackend {
            measure_calls: 0,
            sample_calls: 0,
            sample_batches: vec![],
        };
        let on_out = process(OcrMode::On, true, mk_doc(pages_40), &mut on_backend, &ctx).unwrap();
        assert_eq!(on_backend.measure_calls, 0);
        assert_eq!(on_backend.sample_calls, 40);
        assert_eq!(on_backend.sample_batches, vec![32, 8]);
        assert_eq!(*on_out.pages()[0].paragraphs()[0].bg_rgb(), Some([240, 240, 235]));
    }

    #[test]
    fn tr3_paragraph_with_high_diff_ratio_checks_substantial_visible_overlap_and_preserves_white_text() {
        let cancel = crate::NoopCancellation;
        let progress = crate::NoopProgress;
        let ctx = StageContext::new(&cancel, &progress);

        let mk_multi_char_para = |id: u32,
                                  chars_spec: Vec<(f64, f64, &str, SourceRenderMode, SourceVisibilitySignals)>| {
            let mut chs = Vec::new();
            let mut bx0 = f64::INFINITY;
            let mut by0 = f64::INFINITY;
            let mut bx1 = f64::NEG_INFINITY;
            let mut by1 = f64::NEG_INFINITY;
            for (idx, (x0, y0, txt, rm, vis)) in chars_spec.into_iter().enumerate() {
                let bb = BoundingBox {
                    x: x0,
                    y: y0,
                    x2: x0 + 10.0,
                    y2: y0 + 14.0,
                };
                bx0 = bx0.min(bb.x);
                by0 = by0.min(bb.y);
                bx1 = bx1.max(bb.x2);
                by1 = by1.max(bb.y2);
                chs.push(ParagraphFinderCharacter::new(
                    StyleId(0),
                    bb,
                    RenderOrder::Original {
                        order: (id * 100 + idx as u32) as i64,
                        sub: 0,
                    },
                    10.0,
                    false,
                    None,
                    false,
                    None,
                    ParagraphFinderCharacterPayload::SourceGlyph {
                        cid: 65,
                        decode: UnicodeDecodeStatus::Decoded { text: txt.into() },
                        visual_bbox: bb,
                        scope: RenderScope::PageMainStream,
                        render_mode: rm,
                        visibility: vis,
                    },
                ));
            }
            let para_bb = BoundingBox {
                x: bx0,
                y: by0,
                x2: bx1,
                y2: by1,
            };
            ParagraphFinderParagraph::new(
                ParagraphId(id),
                ParagraphOrigin::DocumentText {
                    debug_id: DebugId(format!("p{id}")),
                    layout_id: LayoutId(id),
                    layout_role: ParagraphLayoutRole::LlmBody,
                    raw_layout_label: "text".into(),
                },
                Some(para_bb),
                Some(StyleId(0)),
                vec![ParagraphFinderParagraphContent::Line {
                    value: ParagraphFinderLine::new(para_bb, chs),
                }],
                RenderScope::PageMainStream,
                Some("TEXT".into()),
                false,
                false,
                Some(i64::from(id)),
                ParagraphOcrState::VisibleVector,
                None,
            )
        };

        // p1: 3 Tr paragraph (4 chars) overlapping visible p0 -> InvisibleMetadataSkip
        // p2: 3 Tr scan paragraph (10 chars) grazed by only 1 visible char (10% < 20%) -> NOT skipped
        // p3: 0 Tr white_text over dark bg -> stays VisibleVector
        let p0 = mk_multi_char_para(
            1,
            vec![
                (20.0, 50.0, "V", SourceRenderMode::Fill, SourceVisibilitySignals::default()),
                (32.0, 50.0, "I", SourceRenderMode::Fill, SourceVisibilitySignals::default()),
                (44.0, 50.0, "S", SourceRenderMode::Fill, SourceVisibilitySignals::default()),
                (20.0, 200.0, "F", SourceRenderMode::Fill, SourceVisibilitySignals::default()),
            ],
        );
        let p1 = mk_multi_char_para(
            2,
            vec![
                (20.0, 50.0, "V", SourceRenderMode::Invisible, SourceVisibilitySignals::default()),
                (32.0, 50.0, "I", SourceRenderMode::Invisible, SourceVisibilitySignals::default()),
                (44.0, 50.0, "S", SourceRenderMode::Invisible, SourceVisibilitySignals::default()),
                (56.0, 50.0, "X", SourceRenderMode::Invisible, SourceVisibilitySignals::default()),
            ],
        );
        let mut scan_chars = vec![(
            20.0,
            200.0,
            "F",
            SourceRenderMode::Invisible,
            SourceVisibilitySignals::default(),
        )];
        for i in 1..10 {
            scan_chars.push((
                20.0 + (i as f64) * 12.0,
                200.0,
                "S",
                SourceRenderMode::Invisible,
                SourceVisibilitySignals::default(),
            ));
        }
        let p2 = mk_multi_char_para(3, scan_chars);
        let p3 = mk_multi_char_para(
            4,
            vec![(
                20.0,
                300.0,
                "W",
                SourceRenderMode::Fill,
                SourceVisibilitySignals {
                    white_text: true,
                    ..Default::default()
                },
            )],
        );

        let page = mk_page(
            PageOcrSignals {
                bg_ge50: true,
                mask_only_ge50: false,
            },
            vec![p0, p1, p2, p3],
        );
        let mut backend = StubBackend {
            calls: 0,
            metrics: vec![PageDiffMetrics {
                page_number: 0,
                non_text_diff_ratio: 0.0,
                text_union_diff_ratio: 0.2,
                rois: vec![
                    PageRoiMetric { diff_ratio: 0.30, after_bg_std: 0.0 },
                    PageRoiMetric { diff_ratio: 0.30, after_bg_std: 0.05 },
                    PageRoiMetric { diff_ratio: 0.03, after_bg_std: 0.12 },
                    PageRoiMetric { diff_ratio: 0.35, after_bg_std: 0.0 },
                ],
                ..Default::default()
            }],
        };
        let out = process(OcrMode::Auto, true, mk_doc(vec![page]), &mut backend, &ctx).unwrap();
        let paras = out.pages()[0].paragraphs();
        assert_eq!(*paras[0].ocr_state(), ParagraphOcrState::VisibleVector);
        assert_eq!(*paras[1].ocr_state(), ParagraphOcrState::InvisibleMetadataSkip);
        assert_eq!(*paras[2].ocr_state(), ParagraphOcrState::VisibleVector);
        assert_eq!(*paras[3].ocr_state(), ParagraphOcrState::VisibleVector);

        // Digital page where 3 Tr lives ONLY in ungrouped_characters (already skipped by Part B.1)
        // must incur 0 renders.
        let mut ungrouped_only_page = mk_page(
            PageOcrSignals::default(),
            vec![mk_para(
                10,
                50.0,
                SourceRenderMode::Fill,
                SourceVisibilitySignals::default(),
            )],
        );
        let b = BoundingBox {
            x: 10.0,
            y: 50.0,
            x2: 20.0,
            y2: 70.0,
        };
        ungrouped_only_page
            .ungrouped_characters_mut()
            .push(ParagraphFinderCharacter::new(
                StyleId(0),
                b,
                RenderOrder::Original { order: 99, sub: 0 },
                10.0,
                false,
                None,
                false,
                None,
                ParagraphFinderCharacterPayload::SourceGlyph {
                    cid: 65,
                    decode: UnicodeDecodeStatus::Decoded { text: "A".into() },
                    visual_bbox: b,
                    scope: RenderScope::PageMainStream,
                    render_mode: SourceRenderMode::Invisible,
                    visibility: SourceVisibilitySignals::default(),
                },
            ));
        let mut noop = StubBackend {
            calls: 0,
            metrics: vec![],
        };
        let noop_out = process(
            OcrMode::Auto,
            true,
            mk_doc(vec![ungrouped_only_page]),
            &mut noop,
            &ctx,
        )
        .unwrap();
        assert_eq!(noop.calls, 0);
        assert_eq!(
            *noop_out.pages()[0].paragraphs()[0].ocr_state(),
            ParagraphOcrState::VisibleVector
        );

        // Mixed 3 Tr + 0 Tr paragraph (even with >50% 3 Tr overlapping visible chars & diff_ratio >= 0.02)
        // must remain VisibleVector and NEVER be skipped as InvisibleMetadataSkip.
        let mixed_tr3_tr0_para = mk_multi_char_para(
            20,
            vec![
                (20.0, 50.0, "V", SourceRenderMode::Invisible, SourceVisibilitySignals::default()),
                (32.0, 50.0, "I", SourceRenderMode::Invisible, SourceVisibilitySignals::default()),
                (44.0, 50.0, "S", SourceRenderMode::Invisible, SourceVisibilitySignals::default()),
                (56.0, 50.0, "X", SourceRenderMode::Invisible, SourceVisibilitySignals::default()),
                (68.0, 50.0, "Y", SourceRenderMode::Fill, SourceVisibilitySignals::default()),
                (80.0, 50.0, "Z", SourceRenderMode::Fill, SourceVisibilitySignals::default()),
            ],
        );
        let mixed_tr3_page = mk_page(
            PageOcrSignals {
                bg_ge50: true,
                mask_only_ge50: false,
            },
            vec![mixed_tr3_tr0_para],
        );
        let mut mixed_tr3_backend = StubBackend {
            calls: 0,
            metrics: vec![PageDiffMetrics {
                page_number: 0,
                non_text_diff_ratio: 0.0,
                text_union_diff_ratio: 0.2,
                rois: vec![PageRoiMetric {
                    diff_ratio: 0.30,
                    after_bg_std: 0.05,
                }],
                ..Default::default()
            }],
        };
        let mixed_tr3_out = process(
            OcrMode::Auto,
            true,
            mk_doc(vec![mixed_tr3_page]),
            &mut mixed_tr3_backend,
            &ctx,
        )
        .unwrap();
        assert_eq!(
            *mixed_tr3_out.pages()[0].paragraphs()[0].ocr_state(),
            ParagraphOcrState::VisibleVector
        );
    }
}
