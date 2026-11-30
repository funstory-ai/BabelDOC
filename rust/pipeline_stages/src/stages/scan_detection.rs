//! Front-gate scanned-PDF detection (`Auto` structural pure-scan rejection).

use crate::stages::ocr_classification::{OcrMode, is_unicode_space};
use crate::{StageContext, StageError};
use babeldoc_ir::{
    LayoutParserIrDocument, ScanDetectionCharacter, ScanDetectionCharacterPayload,
    ScanDetectionIrDocument, ScanDetectionIrPage,
};

pub trait ScanConfig {
    fn ocr_mode(&self) -> OcrMode;
    fn skip_scanned_detection(&self) -> bool;
}

pub struct Decision {
    pub checked_pages: Vec<i64>,
    pub scanned: usize,
    pub non_scanned: usize,
    pub hit: bool,
}

pub fn threshold(total: usize) -> (f64, f64) {
    let threshold = (0.8_f64 * total as f64).max(1.0);
    let non_scanned_threshold = total as f64 - 0.8_f64 * total as f64;
    (threshold, non_scanned_threshold)
}

pub fn into_layout_parser(mut document: ScanDetectionIrDocument) -> LayoutParserIrDocument {
    let pages = std::mem::take(document.pages_mut())
        .into_iter()
        .map(|mut page| {
            let xobjects = page
                .xobjects()
                .iter()
                .cloned()
                .map(|x| x.into_layout_parser())
                .collect();
            let chars = std::mem::take(page.ungrouped_characters_mut())
                .into_iter()
                .map(|c| {
                    let payload = c.payload().clone().into_layout_parser();
                    c.into_layout_parser(payload)
                })
                .collect();
            let curves = page
                .curves()
                .iter()
                .cloned()
                .map(|c| c.into_layout_parser())
                .collect();
            let forms = page
                .forms()
                .iter()
                .cloned()
                .map(|f| f.into_layout_parser())
                .collect();
            page.into_layout_parser(xobjects, Vec::new(), Vec::new(), Vec::new(), chars, curves, forms)
        })
        .collect();
    document.into_layout_parser(pages)
}

fn char_is_space(ch: &ScanDetectionCharacter) -> bool {
    match ch.payload() {
        ScanDetectionCharacterPayload::SourceGlyph { decode, .. } => match decode {
            babeldoc_ir::UnicodeDecodeStatus::Decoded { text } => is_unicode_space(text),
            babeldoc_ir::UnicodeDecodeStatus::FallbackCid { .. } => false,
        },
    }
}

/// O(N log N) sweep-line union area of axis-aligned rectangles.
pub(crate) fn union_area(boxes: &[[f64; 4]]) -> f64 {
    let valid: Vec<[f64; 4]> = boxes
        .iter()
        .copied()
        .filter(|b| b[2] > b[0] && b[3] > b[1] && b.iter().all(|v| v.is_finite()))
        .collect();
    if valid.is_empty() {
        return 0.0;
    }
    let mut ys: Vec<f64> = Vec::with_capacity(valid.len() * 2);
    for b in &valid {
        ys.push(b[1]);
        ys.push(b[3]);
    }
    ys.sort_by(|a, b| a.total_cmp(b));
    ys.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);
    if ys.len() < 2 {
        return 0.0;
    }

    struct Event {
        x: f64,
        y0: usize,
        y1: usize,
        delta: i32,
    }
    let mut events = Vec::with_capacity(valid.len() * 2);
    for b in &valid {
        let y0 = ys.partition_point(|&y| y < b[1] - 1e-9).min(ys.len() - 1);
        let y1 = ys.partition_point(|&y| y < b[3] - 1e-9).min(ys.len() - 1);
        if y1 > y0 {
            events.push(Event {
                x: b[0],
                y0,
                y1,
                delta: 1,
            });
            events.push(Event {
                x: b[2],
                y0,
                y1,
                delta: -1,
            });
        }
    }
    if events.is_empty() {
        return 0.0;
    }
    events.sort_by(|a, b| a.x.total_cmp(&b.x));

    let m = ys.len() - 1;
    let mut count = vec![0i32; 4 * m];
    let mut covered = vec![0.0f64; 4 * m];

    #[allow(clippy::too_many_arguments)]
    fn update(
        node: usize,
        l: usize,
        r: usize,
        ql: usize,
        qr: usize,
        delta: i32,
        ys: &[f64],
        count: &mut [i32],
        covered: &mut [f64],
    ) {
        if ql >= r || qr <= l {
            return;
        }
        if ql <= l && r <= qr {
            count[node] += delta;
        } else {
            let mid = (l + r) / 2;
            update(node * 2, l, mid, ql, qr, delta, ys, count, covered);
            update(node * 2 + 1, mid, r, ql, qr, delta, ys, count, covered);
        }
        if count[node] > 0 {
            covered[node] = ys[r] - ys[l];
        } else if l + 1 == r {
            covered[node] = 0.0;
        } else {
            covered[node] = covered[node * 2] + covered[node * 2 + 1];
        }
    }

    let mut area = 0.0;
    let mut prev_x = events[0].x;
    let mut i = 0;
    while i < events.len() {
        let x = events[i].x;
        if x > prev_x {
            area += (x - prev_x) * covered[1];
            prev_x = x;
        }
        while i < events.len() && (events[i].x - x).abs() <= 1e-12 {
            update(
                1,
                0,
                m,
                events[i].y0,
                events[i].y1,
                events[i].delta,
                &ys,
                &mut count,
                &mut covered,
            );
            i += 1;
        }
    }
    area
}

fn percentile_90(vals: &mut Vec<f64>) -> f64 {
    vals.retain(|v| v.is_finite() && *v > 0.0);
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    if n == 1 {
        return vals[0];
    }
    let pos = 0.90 * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    vals[lo] * (1.0 - frac) + vals[hi] * frac
}

/// Q1 calibrated Auto-mode structural gate: rejects only untranslatable no-text or footer-only scans.
pub fn is_auto_pure_scan_page(page: &ScanDetectionIrPage) -> bool {
    let sig = page.ocr_signals();
    if !(sig.bg_ge50 || sig.mask_only_ge50) {
        return false;
    }
    let mut char_nonspace = 0usize;
    let mut boxes = Vec::new();
    let mut font_sizes = Vec::new();
    for ch in page.ungrouped_characters() {
        if char_is_space(ch) {
            continue;
        }
        char_nonspace += 1;
        if char_nonspace > 80 {
            return false;
        }
        let b = ch.bounding_box();
        if b.x2 > b.x && b.y2 > b.y {
            boxes.push([b.x, b.y, b.x2, b.y2]);
        }
        if let Some(fs) = page.styles().get(*ch.style()).font_size {
            font_sizes.push(fs);
        }
    }
    if char_nonspace == 0 {
        return true;
    }
    let crop = page.cropbox();
    let crop_area = ((crop.x2 - crop.x) * (crop.y2 - crop.y)).abs();
    let text_area_ratio = if crop_area > 0.0 {
        union_area(&boxes) / crop_area
    } else {
        0.0
    };
    let fs_p90 = percentile_90(&mut font_sizes);
    text_area_ratio <= 0.010 && fs_p90 <= 12.0
}

pub fn process<E, C>(
    document: ScanDetectionIrDocument,
    should_translate: impl Fn(i64) -> bool,
    config: &C,
    context: &StageContext<'_, E>,
) -> Result<(LayoutParserIrDocument, Decision), E>
where
    E: From<StageError>,
    C: ScanConfig,
{
    let mode = config.ocr_mode();
    if config.skip_scanned_detection() || matches!(mode, OcrMode::On | OcrMode::Off) {
        return Ok((
            into_layout_parser(document),
            Decision {
                checked_pages: vec![],
                scanned: 0,
                non_scanned: 0,
                hit: false,
            },
        ));
    }

    let page_indices: Vec<(i64, usize)> = document
        .pages()
        .iter()
        .enumerate()
        .filter_map(|(idx, page)| {
            let number = page.page_number().0 as i64;
            should_translate(number + 1).then_some((number, idx))
        })
        .collect();

    if page_indices.is_empty() {
        return Ok((
            into_layout_parser(document),
            Decision {
                checked_pages: vec![],
                scanned: 0,
                non_scanned: 0,
                hit: false,
            },
        ));
    }

    let total = page_indices.len();
    let (threshold, _) = threshold(total);
    let needed = threshold.ceil() as usize;
    let mut scanned = 0usize;
    let mut non_scanned = 0usize;
    let mut checked_pages = vec![];

    match mode {
        OcrMode::Auto => {
            for (idx, &(number, page_idx)) in page_indices.iter().enumerate() {
                context.check_cancelled()?;
                let remaining = total - idx;
                if scanned < needed && scanned + remaining >= needed {
                    checked_pages.push(number);
                    if is_auto_pure_scan_page(&document.pages()[page_idx]) {
                        scanned += 1;
                    } else {
                        non_scanned += 1;
                    }
                } else {
                    non_scanned += 1;
                }
                context.report_progress(1, Some(total as u64))?;
            }
        }
        OcrMode::On | OcrMode::Off => unreachable!(),
    }

    let decision = Decision {
        checked_pages,
        scanned,
        non_scanned,
        hit: scanned as f64 >= threshold,
    };
    if decision.hit {
        log::warn!(
            target: "babeldoc.format.pdf.document_il.midend.detect_scanned_file",
            "Detected {scanned} scanned pages, which is more than 80% of the total pages. Please check the input PDF file."
        );
        return Err(StageError::ScannedPdf("Scanned PDF detected.".into()).into());
    }
    Ok((into_layout_parser(document), decision))
}

