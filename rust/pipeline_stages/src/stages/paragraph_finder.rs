//! Serial paragraph construction over `babeldoc-ir`.
use super::paragraph_finder_inputs::{DebugIdSource, ParagraphFinderInputs};
use super::tree_metrics::*;
use crate::shared::layout_helper::{
    self as lh, CharacterLike, HEIGHT_NOT_USFUL_CHAR_IN_CHAR, Layout, LayoutIndex, SPACE_REGEX,
    UnicodePart,
};
use crate::shared::style::{INDIGO, PaletteColor};
use crate::{StageContext, StageError};
use babeldoc_ir::{
    BoundingBox, DebugId, DebugRectangleGeometry, FontPool, GraphicOpPool, GraphicStateId,
    GraphicStatePool, LayoutId, LayoutParserIrDocument, LayoutParserIrPage,
    ParagraphFinderCharacter, ParagraphFinderCharacterPayload, ParagraphFinderDebugRectangle,
    ParagraphFinderIrDocument, ParagraphFinderIrPage, ParagraphFinderLayoutRegion,
    ParagraphFinderLine, ParagraphFinderParagraph, ParagraphFinderParagraphContent, ParagraphId,
    ParagraphLayoutRole, ParagraphOrigin, RenderOrder, RenderScope, UnicodeDecodeStatus,
};
use log::{error, warn};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

const LOG_TARGET: &str = "babeldoc.format.pdf.document_il.midend.paragraph_finder";
static CID_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\(cid:\d+\)$").expect("literal CID regex"));
static DOTS_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\.{20,}").expect("literal dots regex"));

fn median(xs: &[f64]) -> f64 {
    match xs.len() {
        0 => 0.,
        n if n % 2 == 1 => xs[n / 2],
        n => (xs[n / 2 - 1] + xs[n / 2]) / 2.,
    }
}

fn python_space(c: char) -> bool {
    matches!(
        c as u32,
        0x09..=0x0d
            | 0x1c..=0x20
            | 0x85
            | 0xa0
            | 0x1680
            | 0x2000..=0x200a
            | 0x2028..=0x2029
            | 0x202f
            | 0x205f
            | 0x3000
    )
}

fn space(s: &str) -> bool {
    !s.is_empty() && s.chars().all(python_space)
}

fn id(ids: &mut dyn DebugIdSource) -> Result<String, StageError> {
    let id = ids.next_id()?;
    if id.len() != 5
        || !id
            .chars()
            .all(|c| "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz".contains(c))
    {
        return Err(StageError::failed(
            "injected debug ID must be five Base58 characters",
        ));
    }
    Ok(id)
}

fn char_visual(c: &ParagraphFinderCharacter) -> Result<BoundingBox, StageError> {
    need(c.char_visual_bbox(), "character.visual_bbox")
}

fn char_scope(c: &ParagraphFinderCharacter) -> Option<&RenderScope> {
    match c.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph { scope, .. } => Some(scope),
        ParagraphFinderCharacterPayload::SyntheticSpace { .. } => None,
    }
}

fn is_skipped_cid_122_125(c: &ParagraphFinderCharacter) -> bool {
    match c.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph { decode, .. } => match decode {
            UnicodeDecodeStatus::FallbackCid { cid } => matches!(cid, 122..=125),
            UnicodeDecodeStatus::Decoded { text } => {
                matches!(
                    text.as_str(),
                    "(cid:122)" | "(cid:123)" | "(cid:124)" | "(cid:125)"
                )
            }
        },
        ParagraphFinderCharacterPayload::SyntheticSpace { .. } => false,
    }
}

fn is_cid_character(c: &ParagraphFinderCharacter) -> bool {
    match c.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph { decode, .. } => match decode {
            UnicodeDecodeStatus::FallbackCid { .. } => true,
            UnicodeDecodeStatus::Decoded { text } => CID_PATTERN.is_match(text),
        },
        ParagraphFinderCharacterPayload::SyntheticSpace { .. } => false,
    }
}

fn text_chars(cs: &[ParagraphFinderCharacter]) -> String {
    let mut out = String::new();
    for c in cs {
        if let Some(s) = c.char_unicode_cow() {
            out.push_str(&s);
        }
    }
    out
}

fn layout_role_from_label(label: &str) -> ParagraphLayoutRole {
    match label {
        "title" => ParagraphLayoutRole::Title,
        "text" | "plain text" | "paragraph_hybrid" => ParagraphLayoutRole::LlmBody,
        _ => ParagraphLayoutRole::OtherText {
            label: label.to_owned(),
        },
    }
}

/// Stage-local working paragraph before freezing into `ParagraphFinderParagraph`.
#[derive(Clone)]
struct WorkingParagraph {
    debug_id: String,
    layout_id: LayoutId,
    raw_layout_label: String,
    direct_chars: Vec<ParagraphFinderCharacter>,
    lines: Vec<ParagraphFinderLine>,
    bounding_box: Option<BoundingBox>,
    scope: RenderScope,
    unicode: Option<String>,
    vertical: bool,
    first_line_indent: bool,
    render_order: Option<i64>,
}

impl WorkingParagraph {
    fn all_chars(&self) -> Vec<&ParagraphFinderCharacter> {
        let mut out = Vec::new();
        for line in &self.lines {
            out.extend(line.characters().iter());
        }
        out.extend(self.direct_chars.iter());
        out
    }

    fn update(&mut self, unicode: bool) -> Result<(), StageError> {
        if self.lines.is_empty() && self.direct_chars.is_empty() {
            return Ok(());
        }
        let (computed_unicode, b, vertical, scope, indent) = {
            let cs = self.all_chars();
            if cs.is_empty() {
                error!(
                    target: LOG_TARGET,
                    "Unexpected empty composition in WorkingParagraph."
                );
                return Ok(());
            }
            let computed_unicode = if unicode {
                let parts = cs
                    .iter()
                    .map(|c| UnicodePart::Character(*c))
                    .collect::<Vec<_>>();
                Some(lh::get_char_unicode_string(&parts)?)
            } else {
                None
            };
            let boxes = cs
                .iter()
                .map(|c| char_visual(c))
                .collect::<Result<Vec<_>, _>>()?;
            let b = union_boxes(&boxes)?;
            let first = cs[0];
            let vertical = *first.vertical();
            let scope = char_scope(first).cloned();
            let indent = if let Some(first_line) = self.lines.first() {
                // A list item is already hanging-indented by its marker: the
                // few points between the marker and the block's left edge must
                // not turn into an extra first-line indent, which typesetting
                // would render as a visible shift of the translated line.
                match first_line.characters().first() {
                    Some(c) => {
                        char_visual(c)?.x - b.x > 1.
                            && !lh::is_list_marker_line(&text_chars(first_line.characters()))
                    }
                    None => false,
                }
            } else {
                false
            };
            (computed_unicode, b, vertical, scope, indent)
        };
        if let Some(u) = computed_unicode {
            self.unicode = Some(u);
        }
        self.vertical = vertical;
        if let Some(scope) = scope {
            self.scope = scope;
        }
        self.first_line_indent = indent;
        self.bounding_box = Some(b);
        Ok(())
    }

    fn split_lines(&mut self) -> Result<(), StageError> {
        if self.direct_chars.is_empty() {
            return Ok(());
        }
        let cs = std::mem::take(&mut self.direct_chars);
        let bounds = cs
            .iter()
            .map(|c| {
                let b = char_visual(c)?;
                Ok((b.y, b.y2))
            })
            .collect::<Result<Vec<_>, StageError>>()?;
        let min = bounds.iter().map(|b| b.0).fold(f64::INFINITY, f64::min);
        let max = bounds.iter().map(|b| b.1).fold(f64::NEG_INFINITY, f64::max);
        let step = 0.25;
        let m = ((max - min) / step).ceil() as usize;
        let mut separators = vec![];
        if max - min >= 5. && m > 0 {
            let mut hist = vec![0i32; m + 1];
            for (lo, hi) in &bounds {
                let start = ((max as f32 - *hi as f32) / step as f32).floor() as i32;
                let end = (((max as f32 - *lo as f32) / step as f32).floor() as i32 + 1)
                    .clamp(0, m as i32);
                for (i, delta) in [(start, 1i32), (end, -1i32)] {
                    let i = if i < 0 { i + (m + 1) as i32 } else { i };
                    if i >= 0 && (i as usize) <= m {
                        hist[i as usize] = hist[i as usize].wrapping_add(delta);
                    }
                }
            }
            let mut sum = 0i32;
            let mut gap = None;
            for (i, h) in hist[..m].iter().enumerate() {
                sum = sum.wrapping_add(*h);
                if sum < 1 && gap.is_none() {
                    gap = Some(i);
                } else if sum >= 1 {
                    if let Some(start) = gap.take() {
                        separators.push(max - start as f64 * step);
                    }
                }
            }
            if let Some(start) = gap {
                separators.push(max - start as f64 * step);
            }
            separators.sort_by(|a, b| b.total_cmp(a));
        }
        let mut heights = bounds
            .iter()
            .map(|(lo, hi)| hi - lo)
            .filter(|h| *h > 0.5)
            .collect::<Vec<_>>();
        heights.sort_by(f64::total_cmp);
        let median_char_height = median(&heights);
        let mut lists = vec![vec![]; separators.len() + 1];
        for (ch, b) in cs.into_iter().zip(bounds) {
            let center = (b.0 + b.1) / 2.;
            let mut slot = 0;
            for sep in &separators {
                if center > *sep {
                    break;
                }
                slot += 1;
            }
            lists[slot].push(ch);
        }
        // Degenerate case: stacked lines whose ink touches vertically leave no
        // empty 0.25pt strip, so several visual lines collapse into one "line"
        // (issue #640). Split any such over-tall line by clustering characters
        // on the distance between their bbox centers.
        if median_char_height > 0. && max - min >= 5. {
            let threshold = median_char_height * 0.75;
            let mut split_lists: Vec<Vec<ParagraphFinderCharacter>> = Vec::with_capacity(lists.len());
            for list in lists {
                if list.len() < 2 {
                    split_lists.push(list);
                    continue;
                }
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for ch in &list {
                    let b = *ch.bounding_box();
                    lo = lo.min(b.y);
                    hi = hi.max(b.y2);
                }
                if hi - lo <= median_char_height * 1.6 {
                    split_lists.push(list);
                    continue;
                }
                let mut order = list;
                order.sort_by(|a, b| {
                    let ca = (a.bounding_box().y + a.bounding_box().y2) / 2.;
                    let cb = (b.bounding_box().y + b.bounding_box().y2) / 2.;
                    cb.total_cmp(&ca)
                });
                let mut chunk: Vec<ParagraphFinderCharacter> = Vec::new();
                let mut prev: Option<f64> = None;
                for ch in order {
                    let center = (ch.bounding_box().y + ch.bounding_box().y2) / 2.;
                    if let Some(pc) = prev {
                        if (pc - center).abs() > threshold && !chunk.is_empty() {
                            split_lists.push(std::mem::take(&mut chunk));
                        }
                    }
                    prev = Some(center);
                    chunk.push(ch);
                }
                if !chunk.is_empty() {
                    split_lists.push(chunk);
                }
            }
            lists = split_lists;
        }
        let mut existing = std::mem::take(&mut self.lines);
        for cs in lists {
            if !cs.is_empty() {
                let b = union_boxes(
                    &cs.iter().map(char_visual).collect::<Result<Vec<_>, _>>()?,
                )?;
                self.lines.push(ParagraphFinderLine::new(b, cs));
            }
        }
        self.lines.append(&mut existing);
        self.update(false)
    }

    fn spacing(&mut self) -> Result<(), StageError> {
        let existing = std::mem::take(&mut self.lines);
        for line in existing {
            let cs = line.characters();
            let text = text_chars(cs);
            if text.trim_matches(python_space).is_empty() {
                continue;
            }
            let mut kept = vec![];
            for ch in cs {
                if !space(ch.char_unicode_cow().as_deref().unwrap_or("")) || !kept.is_empty() {
                    kept.push(ch.clone());
                }
            }
            while let Some(c) = kept.last() {
                if !space(c.char_unicode_cow().as_deref().unwrap_or("")) {
                    break;
                }
                kept.pop();
            }
            if !kept.is_empty() {
                let b = union_boxes(
                    &kept.iter().map(char_visual).collect::<Result<Vec<_>, _>>()?,
                )?;
                self.lines.push(ParagraphFinderLine::new(b, kept));
            }
        }
        self.update(false)
    }
}

fn dummy(source: &ParagraphFinderCharacter, b: BoundingBox) -> ParagraphFinderCharacter {
    ParagraphFinderCharacter::new(
        *source.style(),
        b,
        RenderOrder::OcrForeground { sub: 0 },
        b.x2 - b.x,
        *source.vertical(),
        *source.scale(),
        false,
        None,
        ParagraphFinderCharacterPayload::SyntheticSpace { visual_bbox: b },
    )
}

/// Inserts synthetic whitespace characters inside and across lines.
pub fn add_spaces_to_lines(lines: &mut [ParagraphFinderLine]) -> Result<(), StageError> {
    for line in lines.iter_mut() {
        let cs = line.characters();
        let mut distances = vec![];
        for pair in cs.windows(2) {
            let d = pair[1].bounding_box().x - pair[0].bounding_box().x2;
            if d > 1. {
                distances.push(d);
            }
        }
        distances.sort_by(f64::total_cmp);
        distances.dedup_by(|a, b| a == b);
        let med = match distances.as_slice() {
            [] => 1.,
            [one] => *one,
            many => many[1],
        };
        let mut out = Vec::with_capacity(cs.len());
        for (i, ch) in cs.iter().enumerate() {
            out.push(ch.clone());
            if let Some(next) = cs.get(i + 1) {
                let bb = *ch.bounding_box();
                let d = next.bounding_box().x - bb.x2;
                if d >= med || Layout::is_newline(Some(ch), next) {
                    let x = bb.x2;
                    out.push(dummy(
                        ch,
                        BoundingBox {
                            x,
                            y: bb.y,
                            x2: x + d.abs().min(med),
                            y2: bb.y2,
                        },
                    ));
                }
            }
        }
        line.set_characters(out);
    }
    for idx in 0..lines.len().saturating_sub(1) {
        let last = lines[idx].characters().last().cloned();
        let next = lines[idx + 1].characters().first().cloned();
        let (Some(last), Some(next)) = (last, next) else {
            continue;
        };
        let a = *last.bounding_box();
        let b = *next.bounding_box();
        let d = b.x - a.x2;
        if d > 1. {
            let x = a.x2;
            lines[idx].characters_mut().push(dummy(
                &last,
                BoundingBox {
                    x,
                    y: a.y,
                    x2: x + d,
                    y2: a.y2,
                },
            ));
        }
    }
    Ok(())
}

struct Palette {
    colors: HashMap<usize, GraphicStateId>,
}

impl Palette {
    fn graphic_state(
        &mut self,
        color: &'static PaletteColor,
        ops: &mut GraphicOpPool,
        pool: &mut GraphicStatePool,
    ) -> GraphicStateId {
        *self
            .colors
            .entry(color as *const _ as usize)
            .or_insert_with(|| color.push_graphic_state(ops, pool))
    }
}

pub fn process_with(
    inputs: &mut ParagraphFinderInputs<'_>,
    mut document: LayoutParserIrDocument,
    context: &mut StageContext<'_>,
) -> Result<ParagraphFinderIrDocument, StageError> {
    let mut graphic_ops = std::mem::take(document.graphic_ops_mut());
    let mut graphic_states = std::mem::take(document.graphic_states_mut());
    let raw_pages = std::mem::take(document.pages_mut());
    let total = raw_pages.len() as u64;
    let mut palette = Palette {
        colors: HashMap::new(),
    };
    let mut pf_pages = Vec::with_capacity(raw_pages.len());
    for page in raw_pages {
        context.check_cancelled()?;
        pf_pages.push(process_page(
            page,
            document.fonts(),
            &mut graphic_ops,
            &mut graphic_states,
            inputs,
            &mut palette,
        )?);
        context.report_progress(1, Some(total))?;
    }
    document.set_graphic_ops(graphic_ops);
    document.set_graphic_states(graphic_states);
    if total == 0 {
        return Ok(document.into_paragraph_finder(pf_pages));
    }
    babeldoc_ir::known_wrong!(
        id = "H2",
        stage = "ParagraphFinder",
        summary = "Skips (cid:122)..=(cid:125) characters and rejects documents where >80% of paragraphs exceed the 80% CID heuristic",
        stage2_note = "Separate decode failure status from extraction policy in M4",
    );
    let mut count = 0usize;
    let mut cid_count = 0usize;
    for page in &pf_pages {
        for p in page.paragraphs() {
            count += 1;
            let mut total_chars = 0usize;
            let mut n = 0usize;
            for comp in p.content() {
                let ParagraphFinderParagraphContent::Line { value } = comp;
                for c in value.characters() {
                    total_chars += 1;
                    if is_cid_character(c) {
                        n += 1;
                    }
                }
            }
            if n as f64 > total_chars as f64 * 0.8 {
                cid_count += 1;
            }
        }
    }
    if count == 0 {
        return Err(StageError::ExtractText(
            "The document contains no paragraphs.".into(),
        ));
    }
    if cid_count as f64 / count as f64 > 0.8 {
        return Err(StageError::ExtractText(
            "The document contains too many CID paragraphs.".into(),
        ));
    }
    Ok(document.into_paragraph_finder(pf_pages))
}

fn process_page(
    mut lp_page: LayoutParserIrPage,
    fonts: &FontPool,
    graphic_ops: &mut GraphicOpPool,
    graphic_states: &mut GraphicStatePool,
    inputs: &mut ParagraphFinderInputs<'_>,
    palette: &mut Palette,
) -> Result<ParagraphFinderIrPage, StageError> {
    let mut pf_layouts: Vec<ParagraphFinderLayoutRegion> = std::mem::take(lp_page.layouts_mut())
        .into_iter()
        .map(babeldoc_ir::LayoutParserLayoutRegion::into_paragraph_finder)
        .collect();
    let (index, _) = LayoutIndex::build(&pf_layouts)?;
    let text_boxes = pf_layouts
        .iter()
        .filter(|l| lh::is_text_layout(Some(&Layout::new(*l.id(), l.class_name().clone()))))
        .map(|l| *l.bounding_box())
        .collect::<Vec<_>>();
    for l in &mut pf_layouts {
        if l.class_name() == "formula" && !text_boxes.is_empty() {
            let mut isolated = true;
            for b in &text_boxes {
                if lh::calculate_iou_for_boxes(l.bounding_box(), b)? >= 0.5 {
                    isolated = false;
                    break;
                }
            }
            if isolated {
                l.set_class_name("isolate_formula".into());
            }
        }
    }
    // Python layout_map reflects updated class_name in place.
    let (_, map) = LayoutIndex::build(&pf_layouts)?;
    crate::stages::invisible_text_filter::dedup_duplicate_tr3(&mut lp_page);
    let mut pre_skipped: HashSet<usize> = lp_page
        .case3_candidates()
        .iter()
        .map(|&idx| idx as usize)
        .collect();
    let companion_tr3_skip =
        crate::stages::invisible_text_filter::find_companion_tr3_skip_indices(
            &lp_page,
            inputs.config.is_ocr_on,
            &pre_skipped,
        );
    pre_skipped.extend(companion_tr3_skip);
    let raw_chars = lp_page.ungrouped_characters();
    let mut areas = raw_chars
        .iter()
        .enumerate()
        .filter(|(idx, _)| !pre_skipped.contains(idx))
        .map(|(_, c)| {
            let babeldoc_ir::LayoutParserCharacterPayload::SourceGlyph { visual_bbox: b, .. } =
                c.payload();
            (b.x2 - b.x) * (b.y2 - b.y)
        })
        .collect::<Vec<_>>();
    areas.sort_by(f64::total_cmp);
    let med = median(&areas);

    babeldoc_ir::known_wrong!(
        id = "H4",
        stage = "ParagraphFinder",
        summary = "Assigns characters to paragraphs using a single DEFAULT_LAYOUT_PRIORITY ordering and hard-coded TEXT layout whitelist",
        stage2_note = "Review multi-class layout priority and translatability policy in M4",
    );

    let mut paras: Vec<WorkingParagraph> = Vec::new();
    let mut current_layout = None::<Layout>;
    let mut skipped = Vec::new();
    for (idx, raw_ch) in raw_chars.iter().cloned().enumerate() {
        let ch_temp_payload = match raw_ch.payload().clone() {
            babeldoc_ir::LayoutParserCharacterPayload::SourceGlyph {
                cid,
                decode,
                visual_bbox,
                scope,
                render_mode,
                visibility,
            } => ParagraphFinderCharacterPayload::SourceGlyph {
                cid,
                decode,
                visual_bbox,
                scope,
                render_mode,
                visibility,
            },
        };
        let mut ch = raw_ch.into_paragraph_finder(None, ch_temp_payload);
        let layout = lh::get_character_layout(&ch, &index, &map)?;
        let fid = lh::is_character_in_formula_layout(&ch, &index, &map)?;
        ch.set_formula_layout_id(fid);
        if pre_skipped.contains(&idx)
            || !lh::is_text_layout(layout.as_ref())
            || is_skipped_cid_122_125(&ch)
        {
            skipped.push(ch);
            continue;
        }
        let layout = layout.unwrap();
        let b = char_visual(&ch)?;
        let area = (b.x2 - b.x) * (b.y2 - b.y);
        let mut new = paras.is_empty();
        if let (Some(p), Some(old)) = (paras.last(), &current_layout) {
            let comps_len = p.direct_chars.len();
            if !(area < med * 0.05 && comps_len > 0 && layout.id == old.id)
                && !HEIGHT_NOT_USFUL_CHAR_IN_CHAR
                    .iter()
                    .any(|s| *s == ch.char_unicode_cow().as_deref())
            {
                let different_xobj = p
                    .direct_chars
                    .last()
                    .is_some_and(|last| char_scope(last) != char_scope(&ch));
                let unicode = ch.char_unicode_cow();
                // A run split can fall inside a word ("execute|d from the GUI."):
                // no gap, no space, same baseline. Never start a paragraph there.
                let split_inside_word = p.direct_chars.last().is_some_and(|last| {
                    let lb = char_visual(last).unwrap_or(b);
                    let lc = last.char_unicode_cow();
                    let both_word = |s: Option<&str>| {
                        s.and_then(|s| s.chars().next()).is_some_and(|c| c.is_alphanumeric())
                    };
                    both_word(lc.as_deref())
                        && both_word(unicode.as_deref())
                        && (lb.y - b.y).abs() < (b.y2 - b.y).max(lb.y2 - lb.y) * 0.3
                        && (b.x - lb.x2).abs() < (b.y2 - b.y).max(lb.y2 - lb.y) * 0.4
                });
                if split_inside_word && !different_xobj {
                    // keep the glyph in the current paragraph
                } else if (layout.id != old.id
                    && !SPACE_REGEX
                        .find(unicode.as_deref().unwrap_or(""))
                        .is_some_and(|m| m.start() == 0))
                    || different_xobj
                    || (lh::is_bullet_point(&ch) && comps_len == 0)
                {
                    new = true;
                }
            }
        }
        if new {
            let debug_id = id(inputs.debug_ids)?;
            let scope = char_scope(&ch).cloned().unwrap_or(RenderScope::PageMainStream);
            paras.push(WorkingParagraph {
                debug_id,
                layout_id: layout.id,
                raw_layout_label: layout.name.clone(),
                direct_chars: Vec::new(),
                lines: Vec::new(),
                bounding_box: None,
                scope,
                unicode: None,
                vertical: false,
                first_line_indent: false,
                render_order: None,
            });
            current_layout = Some(layout);
        }
        paras.last_mut().unwrap().direct_chars.push(ch);
    }

    for p in &mut paras {
        p.update(false)?;
    }

    // Retain Python font decoding / None-or-empty regex evaluation errors.
    for &font_id in lp_page.fonts() {
        if let Some(font) = fonts.try_get(font_id) {
            crate::shared::formula_helper::font_with_matcher(
                &font.name,
                inputs.config.formula_font_pattern_hits.as_ref(),
                inputs.config.formula_matcher.as_deref(),
            )?;
        }
    }
    for xobject in lp_page.xobjects() {
        for &font_id in xobject.fonts() {
            if let Some(font) = fonts.try_get(font_id) {
                crate::shared::formula_helper::font_with_matcher(
                    &font.name,
                    inputs.config.formula_font_pattern_hits.as_ref(),
                    inputs.config.formula_matcher.as_deref(),
                )?;
            }
        }
    }

    for p in &mut paras {
        p.split_lines()?;
    }
    for p in &mut paras {
        add_spaces_to_lines(&mut p.lines)?;
        p.spacing()?;
        p.update(false)?;
    }

    let mut widths = vec![];
    for p in &paras {
        for l in &p.lines {
            let b = l.bounding_box();
            widths.push(b.x2 - b.x);
        }
    }
    widths.sort_by(f64::total_cmp);
    let width = median(&widths);

    let mut i = 0;
    while i < paras.len() {
        let lines_len = paras[i].lines.len();
        for j in 1..lines_len {
            let prev = &paras[i].lines[j - 1];
            let curr = &paras[i].lines[j];
            let b = *prev.bounding_box();
            let text = text_chars(prev.characters());
            let bullet = curr
                .characters()
                .first()
                .is_some_and(lh::is_bullet_point)
                || lh::is_list_marker_line(&text_chars(curr.characters()))
                || lh::is_lone_list_marker(&text_chars(curr.characters()));
            if DOTS_PATTERN.is_match(&text)
                || (inputs.config.split_short_lines
                    && b.x2 - b.x < width * inputs.config.short_line_split_factor)
                || bullet
            {
                let tail = paras[i].lines.split_off(j);
                let debug_id = id(inputs.debug_ids)?;
                let mut new_para = WorkingParagraph {
                    debug_id,
                    layout_id: paras[i].layout_id,
                    raw_layout_label: paras[i].raw_layout_label.clone(),
                    direct_chars: Vec::new(),
                    lines: tail,
                    bounding_box: Some(BoundingBox {
                        x: 0.,
                        y: 0.,
                        x2: 0.,
                        y2: 0.,
                    }),
                    scope: paras[i].scope.clone(),
                    unicode: Some(String::new()),
                    vertical: false,
                    first_line_indent: false,
                    render_order: None,
                };
                paras[i].update(false)?;
                new_para.update(false)?;
                paras.insert(i + 1, new_para);
                break;
            }
        }
        i += 1;
    }

    merge_wrapped_lines(&mut paras)?;

    if inputs.config.merge_alternating_line_numbers.unwrap_or(true) {
        let mut i = 0;
        while i + 2 < paras.len() {
            let mut j = i + 1;
            while j < paras.len() {
                let mut is_line_number = true;
                for line in &paras[j].lines {
                    for character in line.characters() {
                        if !character
                            .char_unicode_cow()
                            .as_deref()
                            .unwrap_or_default()
                            .chars()
                            .all(|c| c.is_ascii_digit() || python_space(c))
                        {
                            is_line_number = false;
                        }
                    }
                }
                if is_line_number {
                    j += 1;
                } else {
                    break;
                }
            }
            if j > i + 1
                && j < paras.len()
                && paras[i].layout_id == paras[j].layout_id
                && paras[i].scope == paras[j].scope
            {
                let mut tail = paras.remove(j);
                paras[i].lines.append(&mut tail.lines);
                paras[i].update(false)?;
            } else {
                i += 1;
            }
        }
    }

    for p in &mut paras {
        p.update(true)?;
    }

    let final_skipped = skipped;

    fix_overlap(&mut paras, *lp_page.page_number())?;

    let mut debug_rects: Vec<ParagraphFinderDebugRectangle> =
        std::mem::take(lp_page.debug_rectangles_mut())
            .into_iter()
            .map(babeldoc_ir::LayoutParserDebugRectangle::into_paragraph_finder)
            .collect();

    for p in &mut paras {
        let mut order: Option<i64> = None;
        for l in &p.lines {
            if inputs.config.debug {
                let gs = palette.graphic_state(&INDIGO, graphic_ops, graphic_states);
                debug_rects.push(ParagraphFinderDebugRectangle::new(
                    DebugRectangleGeometry::Fixed {
                        bounding_box: *l.bounding_box(),
                    },
                    gs,
                    Some(0.2),
                    RenderScope::PageMainStream,
                    RenderOrder::OcrForeground { sub: 0 },
                ));
            }
            for ch in l.characters() {
                if let RenderOrder::Original { order: o, .. } = *ch.render_order() {
                    order = Some(order.map_or(o, |prev| prev.min(o)));
                }
            }
        }
        p.render_order = order;
    }

    align_list_items(&mut paras)?;

    let final_paragraphs = paras
        .into_iter()
        .enumerate()
        .map(|(idx, p)| {
            let id = ParagraphId((idx + 1) as u32);
            let origin = ParagraphOrigin::DocumentText {
                debug_id: DebugId(p.debug_id),
                layout_id: p.layout_id,
                layout_role: layout_role_from_label(&p.raw_layout_label),
                raw_layout_label: p.raw_layout_label,
            };
            let content = p
                .lines
                .into_iter()
                .map(|value| ParagraphFinderParagraphContent::Line { value })
                .collect();
            ParagraphFinderParagraph::new(
                id,
                origin,
                p.bounding_box,
                None,
                content,
                p.scope,
                p.unicode,
                p.vertical,
                p.first_line_indent,
                p.render_order,
                babeldoc_ir::ParagraphOcrState::VisibleVector,
                None,
            )
        })
        .collect();

    let xobjects = lp_page
        .xobjects()
        .iter()
        .cloned()
        .map(babeldoc_ir::LayoutParserFormXobject::into_paragraph_finder)
        .collect();
    let debug_labels = std::mem::take(lp_page.debug_labels_mut())
        .into_iter()
        .map(babeldoc_ir::LayoutParserDebugLabel::into_paragraph_finder)
        .collect();
    let curves = lp_page
        .curves()
        .iter()
        .cloned()
        .map(babeldoc_ir::LayoutParserCurve::into_paragraph_finder)
        .collect();
    let forms = lp_page
        .forms()
        .iter()
        .cloned()
        .map(babeldoc_ir::LayoutParserFormInstance::into_paragraph_finder)
        .collect();

    Ok(lp_page.into_paragraph_finder(
        xobjects,
        pf_layouts,
        debug_rects,
        debug_labels,
        final_paragraphs,
        final_skipped,
        curves,
        forms,
    ))
}

/// A wrapped line of a list item often starts left of its marker (at the page
/// margin), which stretches the paragraph box to the left. Re-anchoring the box
/// on the marker keeps the translated item aligned with its sibling bullets
/// instead of sticking out to the left.
fn align_list_items(paras: &mut Vec<WorkingParagraph>) -> Result<(), StageError> {
    for p in paras.iter_mut() {
        let Some(first_line) = p.lines.first() else {
            continue;
        };
        if !lh::is_list_marker_line(&text_chars(first_line.characters())) {
            continue;
        }
        let Some(c) = first_line.characters().first() else {
            continue;
        };
        let x = char_visual(c)?.x;
        if let Some(bx) = p.bounding_box.as_mut() {
            if x > bx.x + 1. {
                bx.x = x;
            }
        }
    }
    Ok(())
}

fn merge_wrapped_lines(paras: &mut Vec<WorkingParagraph>) -> Result<(), StageError> {
    let mut i = 0;
    while i + 1 < paras.len() {
        // A dash drawn as its own run belongs to the line below it, not to the
        // item above: prepend it instead of appending it.
        if let (Some(last), Some(first)) = (paras[i].lines.last(), paras[i + 1].lines.first()) {
            let lone_marker = paras[i].lines.len() == 1
                && lh::is_lone_list_marker(&text_chars(last.characters()));
            let ab = *last.bounding_box();
            let bb = *first.bounding_box();
            let h = bb.y2 - bb.y;
            let adjacent = h > 0.5 && (ab.y - bb.y2).abs() < h * 1.6;
            if lone_marker && adjacent && paras[i].scope == paras[i + 1].scope {
                // Fold the dash into the first line of the item below so the
                // rebuilt paragraph keeps "- text" on one visual line.
                let marker = paras.remove(i);
                let mb = marker.lines.last().map(|l| *l.bounding_box());
                let mut chars: Vec<_> = marker
                    .lines
                    .last()
                    .map(|l| l.characters().to_vec())
                    .unwrap_or_default();
                let target = &mut paras[i];
                if let (Some(first), Some(mb)) = (target.lines.first_mut(), mb) {
                    chars.extend(first.characters().iter().cloned());
                    let fb = *first.bounding_box();
                    let merged = BoundingBox {
                        x: fb.x.min(mb.x),
                        y: fb.y.min(mb.y),
                        x2: fb.x2.max(mb.x2),
                        y2: fb.y2.max(mb.y2),
                    };
                    *first = ParagraphFinderLine::new(merged, chars);
                }
                target.update(false)?;
                continue;
            }
        }
        let (mergeable, same_line) = {
            let a = &paras[i];
            let b = &paras[i + 1];
            match (a.lines.last(), b.lines.first()) {
                (Some(a_last), Some(b_first)) => {
                    let ab = *a_last.bounding_box();
                    let bb = *b_first.bounding_box();
                    let h = bb.y2 - bb.y;
                    let a_text = text_chars(a_last.characters());
                    let b_text = text_chars(b_first.characters());
                    let aligned = (bb.x - ab.x).abs() < h * 1.5;
                    let contiguous = h > 0.5 && (ab.y - bb.y2).abs() < h * 0.8;
                    let same_baseline =
                        h > 0.5 && (bb.y2 - ab.y2).abs() < h * 0.6 && (bb.y - ab.y).abs() < h * 0.6;
                    let rule_a = is_rule_line(&a_text);
                    let rule_b = is_rule_line(&b_text);
                    let marker_b = lh::is_list_marker_line(&b_text);
                    // Pieces drawn on one baseline ("------ 3. Enhancements -----")
                    // are one visual line, never two paragraphs. A list item that
                    // starts on the same baseline keeps its own boundary, but
                    // decorative rule fragments are exactly what has to be joined.
                    let hgap = bb.x - ab.x2;
                    let one_line = same_baseline && hgap > -h && hgap < h * 2.5 && !marker_b;
                    let wrapped = aligned
                        && contiguous
                        && !rule_a
                        && !rule_b
                        && !marker_b
                        && !a_text.trim_matches(python_space).is_empty();
                    (a.scope == b.scope && (one_line || wrapped), one_line)
                }
                _ => (false, false),
            }
        };
        // Fold only when the right-hand block is a single line: a multi-line
        // block merged this way would lose every line but the first.
        if mergeable && same_line && paras[i + 1].lines.len() == 1 {
            // Same visual line: fold the glyphs into the last line instead of
            // appending a second line for the same baseline.
            let tail = paras.remove(i + 1);
            let tb = tail.lines.first().map(|l| *l.bounding_box());
            let tail_chars = tail
                .lines
                .first()
                .map(|l| l.characters().to_vec())
                .unwrap_or_default();
            let target = &mut paras[i];
            if let (Some(tb), Some(last)) = (tb, target.lines.last_mut()) {
                let lb = *last.bounding_box();
                let mut merged: Vec<_> = last.characters().to_vec();
                merged.extend(tail_chars);
                let box_ = BoundingBox {
                    x: lb.x.min(tb.x),
                    y: lb.y.min(tb.y),
                    x2: lb.x2.max(tb.x2),
                    y2: lb.y2.max(tb.y2),
                };
                *last = ParagraphFinderLine::new(box_, merged);
            }
            target.update(false)?;
        } else if mergeable {
            let mut tail = paras.remove(i + 1);
            paras[i].lines.append(&mut tail.lines);
            paras[i].update(false)?;
        } else {
            i += 1;
        }
    }
    Ok(())
}

/// Decorative rules and separators ("------", "=====") are never merged into
/// their neighbours nor used as a merge target.
fn is_rule_line(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.chars().count() >= 3
        && trimmed
            .chars()
            .all(|c| matches!(c, '-' | '_' | '=' | '*' | '.' | '·' | '—' | '–' | ' '))
}

fn fix_overlap(
    paras: &mut [WorkingParagraph],
    page_number: babeldoc_ir::PageNumber,
) -> Result<(), StageError> {
    let n = paras.len();
    if n < 2 {
        return Ok(());
    }
    let limit = n * n;
    let mut iterations = 0;
    while iterations < limit {
        iterations += 1;
        let mut found = false;
        for i in 0..n {
            for j in i + 1..n {
                let (Some(aa), Some(bb)) = (paras[i].bounding_box, paras[j].bounding_box) else {
                    continue;
                };
                if paras[i].scope != paras[j].scope {
                    continue;
                }
                let (ax, ay, ax2, ay2) = (aa.x, aa.y, aa.x2, aa.y2);
                let (bx, by, bx2, by2) = (bb.x, bb.y, bb.x2, bb.y2);
                if ax >= bx2
                    || ax2 <= bx
                    || ay >= by2
                    || ay2 <= by
                    || (ay <= by && ay2 >= by2)
                    || (by <= ay && by2 >= ay2)
                {
                    continue;
                }
                let ys = ay.max(by);
                let ye = ay2.min(by2);
                if ye - ys <= 1e-6 || ax2.min(bx2) - ax.max(bx) <= 1e-6 {
                    continue;
                }
                found = true;
                let hi = if ay2 > by && ay < by {
                    j
                } else if ay2 < by2 {
                    j
                } else {
                    i
                };
                let lo = if hi == i { j } else { i };
                let mid = ys + (ye - ys) / 2.;
                let h_y = paras[hi].bounding_box.unwrap().y;
                let l_y2 = paras[lo].bounding_box.unwrap().y2;
                if mid > h_y && mid < l_y2 {
                    paras[hi].bounding_box.as_mut().unwrap().y = mid + 1.;
                    paras[lo].bounding_box.as_mut().unwrap().y2 = mid - 1.;
                } else {
                    let higher = paras[hi].debug_id.as_str();
                    let lower = paras[lo].debug_id.as_str();
                    let hb = paras[hi].bounding_box;
                    let lb = paras[lo].bounding_box;
                    warn!(
                        target: LOG_TARGET,
                        "Could not resolve overlap between paragraphs {higher} and {lower} using simple midpoint strategy. Midpoint: {mid}, Higher Box: {hb:?}, Lower Box: {lb:?}"
                    );
                }
            }
        }
        if !found {
            break;
        }
    }
    if iterations == limit {
        warn!(
            target: LOG_TARGET,
            "Maximum iterations ({iterations}) reached in fix_overlapping_paragraphs for page {}. Some overlaps might remain.",
            page_number.0
        );
    }
    Ok(())
}

