//! Serial formula/style classification over `babeldoc-ir`.
use super::styles_and_formulas_config::StylesAndFormulasConfig;
use super::tree_metrics::*;
use crate::shared::formula_helper as fh;
use crate::shared::layout_helper::{
    self as lh, CharacterLike, LEFT_BRACKET, LayoutIndex, RIGHT_BRACKET, calculate_iou_for_boxes,
    is_bullet_point, is_same_graphic_state, is_same_style,
};
use crate::{StageContext, StageError};
use babeldoc_ir::{
    BoundingBox, CharacterStyle, FontPool, FormPayload, Formula, FormulaId, FormulaPool,
    FormulaProtectionReason, GraphicOp, GraphicOpPool, GraphicState, GraphicStateId,
    GraphicStatePool, InlineImageValue, ParagraphFinderCharacter, ParagraphFinderCharacterPayload,
    ParagraphFinderCurve, ParagraphFinderFormInstance, ParagraphFinderIrDocument,
    ParagraphFinderIrPage, ParagraphFinderParagraph, ParagraphFinderParagraphContent,
    ParagraphOrigin, RenderOrder, RenderScope, SourceRenderMode, StyleId, StylePool,
    StylesAndFormulasCharacter, StylesAndFormulasCharacterPayload, StylesAndFormulasCurve,
    StylesAndFormulasFormInstance, StylesAndFormulasIrDocument, StylesAndFormulasIrPage,
    StylesAndFormulasParagraphContent, StylesAndFormulasStyledSourceText, collect_effective_ops,
    graphic_states_equivalent,
};
use log::debug;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::LazyLock;

const LOG_TARGET: &str = "babeldoc.format.pdf.document_il.midend.styles_and_formulas";
static COMMA_FORMULA_REMOVE_PATTERN: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r"[0-9\[\],\s]").expect("literal formula cleanup regex"));
static TRANSLATABLE_FORMULA_PATTERN: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"^[0-9, .]+$").expect("literal translatable formula regex")
});

fn failed(e: impl std::fmt::Display) -> StageError {
    StageError::failed(e.to_string())
}

fn has_formula_layout(c: &ParagraphFinderCharacter) -> bool {
    c.formula_layout_id().is_some_and(|id| id.0 != 0)
}

fn char_unicode_for_formula(c: &ParagraphFinderCharacter) -> Option<String> {
    c.char_unicode_cow().map(|s| s.into_owned())
}

fn push_unique_reason(reasons: &mut Vec<FormulaProtectionReason>, reason: FormulaProtectionReason) {
    if !reasons.contains(&reason) {
        reasons.push(reason);
    }
}

fn extend_unique_reasons(
    target: &mut Vec<FormulaProtectionReason>,
    other: &[FormulaProtectionReason],
) {
    for &r in other {
        push_unique_reason(target, r);
    }
}

fn classify_characters_in_composition(
    config: &StylesAndFormulasConfig,
    characters: &[ParagraphFinderCharacter],
    styles: &StylePool,
    formula_font_ids: &BTreeSet<String>,
    first_is_bullet_so_far: bool,
) -> Result<(Vec<(bool, bool, Vec<FormulaProtectionReason>)>, bool), StageError> {
    if characters.is_empty() {
        return Ok((Vec::new(), first_is_bullet_so_far));
    }
    let mut first_is_bullet = first_is_bullet_so_far;
    let mut in_formula_state = false;
    let mut in_corner_mark_state = false;
    let mut is_formula_tags = Vec::with_capacity(characters.len());
    let mut corner_mark_flags = Vec::with_capacity(characters.len());
    let mut char_reasons = Vec::with_capacity(characters.len());

    for (index, character) in characters.iter().enumerate() {
        let is_start_of_segment = index == 0
            || is_formula_tags
                .last()
                .is_some_and(|tag| *tag != in_formula_state);
        if !first_is_bullet && is_start_of_segment && is_bullet_point(character) {
            first_is_bullet = true;
        }
        let unicode_owned = char_unicode_for_formula(character);
        let unicode = unicode_owned.as_deref().unwrap_or_default();
        let layout_formula = has_formula_layout(character);
        let mut character_formula = layout_formula;
        if !character_formula {
            let hit = config
                .character_pattern_hits
                .as_ref()
                .and_then(|m| m.get(unicode).copied());
            let mapped = fh::start_char_with_matcher(
                unicode,
                &config.font_mapper,
                hit,
                config.formula_matcher.as_deref(),
            )?;
            character_formula = mapped && !in_formula_state;
            if !character_formula {
                let middle = fh::start_char_with_matcher(
                    unicode,
                    &config.font_mapper,
                    hit,
                    config.formula_matcher.as_deref(),
                )? || unicode.starts_with(',');
                character_formula = middle && in_formula_state;
            }
        }
        let visual = need(character.char_visual_bbox(), "visual_bbox.box")?;
        let actual = *character.bounding_box();
        let style = styles.get(*character.style());
        let font_formula = style
            .font_key
            .as_ref()
            .is_some_and(|id| formula_font_ids.contains(id));
        let vertical_formula = *character.vertical();
        let bbox_mismatch = actual.x > visual.x2
            || actual.x2 < visual.x
            || actual.y > visual.y2
            || actual.y2 < visual.y;
        let mut is_formula = character_formula
            || font_formula
            || vertical_formula
            || (unicode_owned.is_none() && in_formula_state)
            || bbox_mismatch;

        let previous = index.checked_sub(1).map(|idx| &characters[idx]);
        let next = characters.get(index + 1);
        let is_space = character
            .char_unicode_cow()
            .as_deref()
            .is_some_and(|value| !value.is_empty() && value.chars().all(char::is_whitespace));
        let previous_is_space = previous
            .and_then(|c| c.char_unicode_cow())
            .as_deref()
            .is_some_and(|value| !value.is_empty() && value.chars().all(char::is_whitespace));
        let current_size = style.font_size.unwrap_or(f64::NAN);
        let previous_size = previous
            .and_then(|c| styles.get(*c.style()).font_size)
            .unwrap_or(f64::NAN);
        let next_size = next
            .and_then(|c| styles.get(*c.style()).font_size)
            .unwrap_or(f64::NAN);
        let is_corner_mark = (previous.is_some()
            && !is_space
            && !previous_is_space
            && !first_is_bullet
            && current_size < previous_size * 0.79
            && !in_corner_mark_state)
            || (previous.is_some()
                && !is_space
                && !previous_is_space
                && !first_is_bullet
                && current_size < previous_size * 1.1
                && in_corner_mark_state)
            || (previous.is_none()
                && next.is_some()
                && !is_space
                && !previous_is_space
                && !first_is_bullet
                && current_size < next_size * 0.79
                && !in_corner_mark_state);
        is_formula |= is_corner_mark;
        if character.char_unicode_cow().as_deref() == Some(" ") {
            is_formula = in_formula_state;
        }
        if is_formula != in_formula_state {
            in_formula_state = is_formula;
        }
        in_corner_mark_state = is_corner_mark;
        let mut reasons = Vec::new();
        if is_formula {
            if layout_formula {
                push_unique_reason(&mut reasons, FormulaProtectionReason::LayoutBox);
            }
            if font_formula {
                push_unique_reason(&mut reasons, FormulaProtectionReason::FormulaFont);
            }
            if vertical_formula {
                push_unique_reason(&mut reasons, FormulaProtectionReason::VerticalText);
            }
            if bbox_mismatch {
                push_unique_reason(&mut reasons, FormulaProtectionReason::BboxMismatch);
            }
            if is_corner_mark {
                push_unique_reason(&mut reasons, FormulaProtectionReason::CornerMark);
            }
        }
        is_formula_tags.push(is_formula);
        corner_mark_flags.push(is_corner_mark);
        char_reasons.push(reasons);
    }

    Ok((
        is_formula_tags
            .into_iter()
            .zip(corner_mark_flags)
            .zip(char_reasons)
            .map(|((a, b), r)| (a, b, r))
            .collect(),
        first_is_bullet,
    ))
}

fn expanded_box(formula_box: &BoundingBox, tolerance: f64) -> BoundingBox {
    BoundingBox {
        x: formula_box.x - tolerance,
        y: formula_box.y - tolerance,
        x2: formula_box.x2 + tolerance,
        y2: formula_box.y2 + tolerance,
    }
}

fn calculate_element_formula_iou(
    element_box: &BoundingBox,
    formula_box: &BoundingBox,
    tolerance: f64,
) -> Result<f64, StageError> {
    let expanded = expanded_box(formula_box, tolerance);
    calculate_iou_for_boxes(element_box, &expanded).map_err(failed)
}

fn is_element_contained_exact(
    element_box: &BoundingBox,
    formula_box: &BoundingBox,
    threshold: f64,
) -> Result<bool, StageError> {
    Ok(calculate_iou_for_boxes(element_box, formula_box).map_err(failed)? >= threshold)
}

fn is_element_contained_in_formula(
    element_box: &BoundingBox,
    formula_box: &BoundingBox,
) -> Result<bool, StageError> {
    Ok(calculate_element_formula_iou(element_box, formula_box, 2.0)? >= 0.95)
}

/// Flat horizontal rules (fraction bars, radical vinculums) can have a zero
/// or near-zero height bounding box, causing area-based IoU to return 0.0.
/// Claim them by horizontal overlap, formula width guard, and vertical proximity.
fn flat_curve_formula_score(curve_box: &BoundingBox, formula_box: &BoundingBox) -> Option<f64> {
    let height = curve_box.y2 - curve_box.y;
    let width = curve_box.x2 - curve_box.x;
    let formula_width = formula_box.x2 - formula_box.x;
    if !(0.0..=2.0).contains(&height)
        || width < 1.0
        || width <= height * 2.0
        || formula_width <= 0.0
    {
        return None;
    }
    // `overlap / width >= 0.85` bounds `width <= formula_width / 0.85`.
    let overlap = (curve_box.x2.min(formula_box.x2) - curve_box.x.max(formula_box.x)).max(0.0);
    let ratio = overlap / width;
    if ratio < 0.85 {
        return None;
    }
    let middle = (curve_box.y + curve_box.y2) / 2.0;
    let tolerance = 4.0;
    if middle < formula_box.y - tolerance || middle > formula_box.y2 + tolerance {
        return None;
    }
    let distance = if middle < formula_box.y {
        formula_box.y - middle
    } else if middle > formula_box.y2 {
        middle - formula_box.y2
    } else {
        0.0
    };
    let coverage = overlap / formula_width;
    Some(ratio + 0.1 * coverage - 0.02 * distance)
}

fn calculate_element_formula_distance(element_box: &BoundingBox, formula_box: &BoundingBox) -> f64 {
    let dx = if element_box.x2 < formula_box.x {
        formula_box.x - element_box.x2
    } else if element_box.x > formula_box.x2 {
        element_box.x - formula_box.x2
    } else {
        0.0
    };
    let dy = if element_box.y2 < formula_box.y {
        formula_box.y - element_box.y2
    } else if element_box.y > formula_box.y2 {
        element_box.y - formula_box.y2
    } else {
        0.0
    };
    (dx * dx + dy * dy).sqrt()
}

fn is_x_axis_contained(first: &BoundingBox, second: &BoundingBox) -> bool {
    (first.x >= second.x && first.x2 <= second.x2) || (second.x >= first.x && second.x2 <= first.x2)
}

fn has_y_intersection(first: &BoundingBox, second: &BoundingBox) -> bool {
    !(first.y2 < second.y - 1.0 || second.y2 < first.y - 1.0)
}

fn is_x_axis_adjacent(first: &BoundingBox, second: &BoundingBox, tolerance: f64) -> bool {
    let intersection = !(first.x2 < second.x || second.x2 < first.x);
    intersection
        || (first.x2 - second.x).abs() <= tolerance
        || (second.x2 - first.x).abs() <= tolerance
}

fn calculate_y_iou(first: &BoundingBox, second: &BoundingBox) -> f64 {
    let intersection = (first.y2.min(second.y2) - first.y.max(second.y)).max(0.0);
    let union = (first.y2 - first.y) + (second.y2 - second.y) - intersection;
    if union <= 0.0 {
        0.0
    } else {
        intersection / union
    }
}

#[derive(Clone)]
struct LocalFormula {
    bounding_box: BoundingBox,
    characters: Vec<ParagraphFinderCharacter>,
    curves: Vec<ParagraphFinderCurve>,
    forms: Vec<ParagraphFinderFormInstance>,
    x_offset: f64,
    y_offset: f64,
    x_advance: f64,
    line_id: Option<i64>,
    is_corner_mark: bool,
    protection_reasons: Vec<FormulaProtectionReason>,
}

#[derive(Clone)]
enum LocalComposition {
    Line {
        bounding_box: BoundingBox,
        characters: Vec<ParagraphFinderCharacter>,
    },
    Formula(LocalFormula),
}

struct LocalParagraph {
    source: ParagraphFinderParagraph,
    has_debug_id: bool,
    compositions: Vec<LocalComposition>,
}

fn make_local_comp(
    cs: Vec<ParagraphFinderCharacter>,
    formula: bool,
    line_id: Option<i64>,
    is_corner_mark: bool,
    protection_reasons: Vec<FormulaProtectionReason>,
) -> Result<LocalComposition, StageError> {
    if formula {
        let bounding_box = fh::compute_formula_bounding_box(&cs).map_err(failed)?;
        Ok(LocalComposition::Formula(LocalFormula {
            bounding_box,
            characters: cs,
            curves: Vec::new(),
            forms: Vec::new(),
            x_offset: 0.0,
            y_offset: 0.0,
            x_advance: 0.0,
            line_id,
            is_corner_mark,
            protection_reasons,
        }))
    } else {
        let boxes = cs
            .iter()
            .map(|c| need(c.char_visual_bbox(), "character.visual_bbox"))
            .collect::<Result<Vec<_>, _>>()?;
        let bounding_box = union_boxes(&boxes)?;
        Ok(LocalComposition::Line {
            bounding_box,
            characters: cs,
        })
    }
}

fn update_local_formula(f: &mut LocalFormula) -> Result<(), StageError> {
    f.bounding_box = fh::compute_formula_bounding_box(&f.characters).map_err(failed)?;
    Ok(())
}

fn formula_text(cs: &[ParagraphFinderCharacter]) -> Result<String, StageError> {
    let mut out = String::new();
    for (i, c) in cs.iter().enumerate() {
        let s = c.char_unicode_cow().ok_or_else(|| {
            StageError::failed(format!(
                "sequence item {i}: expected str instance, NoneType found"
            ))
        })?;
        out.push_str(&s);
    }
    Ok(out)
}

fn formula_layout(cs: &[ParagraphFinderCharacter]) -> bool {
    cs.iter().all(has_formula_layout)
}

fn font_ids(
    page: &ParagraphFinderIrPage,
    fonts: &FontPool,
    config: &StylesAndFormulasConfig,
) -> Result<(BTreeSet<String>, BTreeMap<u32, BTreeSet<String>>), StageError> {
    let mut page_ids = BTreeSet::new();
    for &font_id in page.fonts() {
        let Some(f) = fonts.try_get(font_id) else {
            continue;
        };
        if fh::font_with_matcher(
            &f.name,
            config.font_pattern_hits.as_ref(),
            config.formula_matcher.as_deref(),
        )? {
            page_ids.insert(f.source_key.clone());
        }
    }
    let mut xs = BTreeMap::new();
    for xo in page.xobjects() {
        let mut ids = page_ids.clone();
        for &font_id in xo.fonts() {
            let Some(f) = fonts.try_get(font_id) else {
                continue;
            };
            if fh::font_with_matcher(
                &f.name,
                config.font_pattern_hits.as_ref(),
                config.formula_matcher.as_deref(),
            )? {
                ids.insert(f.source_key.clone());
            } else {
                ids.remove(&f.source_key);
            }
        }
        xs.insert(xo.xobj_id().0, ids);
    }
    Ok((page_ids, xs))
}

fn classify(
    page: &ParagraphFinderIrPage,
    fonts: &FontPool,
    config: &StylesAndFormulasConfig,
    paragraphs: &mut [LocalParagraph],
) -> Result<(), StageError> {
    if paragraphs.is_empty() {
        return Ok(());
    }
    let (page_ids, xs) = font_ids(page, fonts, config)?;
    for p in paragraphs {
        if *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
            continue;
        }
        let mut out = Vec::new();
        let mut first_bullet = false;
        let ids = match p.source.scope() {
            RenderScope::FormXobject { xobj_id } => xs.get(&xobj_id.0).unwrap_or(&page_ids),
            RenderScope::PageMainStream => &page_ids,
        };
        let existing = std::mem::take(&mut p.compositions);
        for (index, comp) in existing.into_iter().enumerate() {
            let LocalComposition::Line {
                bounding_box,
                characters,
            } = comp
            else {
                out.push(comp);
                continue;
            };
            let (tags, bullet) = classify_characters_in_composition(
                config,
                &characters,
                page.styles(),
                ids,
                first_bullet,
            )?;
            first_bullet = bullet;
            if tags.is_empty() {
                out.push(LocalComposition::Line {
                    bounding_box,
                    characters,
                });
                continue;
            }
            let mut current = Vec::new();
            let mut corner = false;
            let mut reasons = Vec::new();
            let mut tag = tags[0].0;
            for (ch, (t, co, r)) in characters.into_iter().zip(tags) {
                if t != tag {
                    out.push(make_local_comp(
                        std::mem::take(&mut current),
                        tag,
                        Some(index as i64),
                        corner,
                        std::mem::take(&mut reasons),
                    )?);
                    corner = false;
                    tag = t;
                }
                current.push(ch);
                corner |= co;
                extend_unique_reasons(&mut reasons, &r);
            }
            if !current.is_empty() {
                out.push(make_local_comp(
                    current,
                    tag,
                    Some(index as i64),
                    corner,
                    reasons,
                )?);
            }
        }
        p.compositions = out;
    }
    Ok(())
}

fn comma_formulas(paragraphs: &mut [LocalParagraph]) -> Result<(), StageError> {
    for p in paragraphs {
        if *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
            continue;
        }
        let existing = std::mem::take(&mut p.compositions);
        let mut out = Vec::new();
        for comp in existing {
            let LocalComposition::Formula(f) = comp else {
                out.push(comp);
                continue;
            };
            let text = formula_text(&f.characters)?;
            if !f.forms.is_empty()
                || formula_layout(&f.characters)
                || !text.contains(',')
                || COMMA_FORMULA_REMOVE_PATTERN
                    .replace_all(&text, "")
                    .is_empty()
            {
                out.push(LocalComposition::Formula(f));
                continue;
            }
            let mut current = Vec::new();
            let mut level = 0usize;
            let line_id = f.line_id;
            let reasons = f.protection_reasons;
            for ch in f.characters {
                let text = ch.char_unicode_cow();
                let s = text.as_deref();
                if s.is_some_and(|s| LEFT_BRACKET.contains(&s)) {
                    level += 1;
                    current.push(ch);
                } else if s.is_some_and(|s| RIGHT_BRACKET.contains(&s)) {
                    level = level.saturating_sub(1);
                    current.push(ch);
                } else if s == Some(",") && level == 0 {
                    if !current.is_empty() {
                        out.push(make_local_comp(
                            std::mem::take(&mut current),
                            true,
                            line_id,
                            false,
                            reasons.clone(),
                        )?);
                        out.push(make_local_comp(vec![ch], false, None, false, Vec::new())?);
                    }
                } else {
                    current.push(ch);
                }
            }
            if !current.is_empty() {
                out.push(make_local_comp(current, true, line_id, false, reasons)?);
            }
        }
        p.compositions = out;
    }
    Ok(())
}

fn layout_ids(cs: &[ParagraphFinderCharacter]) -> BTreeSet<u32> {
    let mut out = BTreeSet::new();
    for c in cs {
        if c.char_unicode_cow().as_deref() != Some(" ") {
            if let Some(id) = c.formula_layout_id() {
                out.insert(id.0);
            }
        }
    }
    out
}

fn merge_formulas(paragraphs: &mut [LocalParagraph]) -> Result<(), StageError> {
    for p in paragraphs {
        if *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
            continue;
        }
        loop {
            let len = p.compositions.len();
            let mut layout_cache: Vec<Option<BTreeSet<u32>>> = vec![None; len];
            let mut merged = None;
            'outer: for i in 0..len {
                let LocalComposition::Formula(a) = &p.compositions[i] else {
                    continue;
                };
                for j in i + 1..len {
                    let LocalComposition::Formula(b) = &p.compositions[j] else {
                        continue;
                    };
                    let aa = &a.bounding_box;
                    let bb = &b.bounding_box;
                    if layout_cache[i].is_none() {
                        layout_cache[i] = Some(layout_ids(&a.characters));
                    }
                    if layout_cache[j].is_none() {
                        layout_cache[j] = Some(layout_ids(&b.characters));
                    }
                    let ai = layout_cache[i].as_ref().unwrap();
                    let bi = layout_cache[j].as_ref().unwrap();
                    if a.forms.is_empty()
                        && b.forms.is_empty()
                        && a.line_id == b.line_id
                        && ((j == i + 1
                            && ((is_x_axis_contained(aa, bb) && has_y_intersection(aa, bb))
                                || (is_x_axis_adjacent(aa, bb, 2.)
                                    && calculate_y_iou(aa, bb) > 0.5)))
                            || (ai.len() == 1 && bi.len() == 1 && ai == bi)
                            || lh::calculate_iou_for_boxes(aa, bb)? > 0.8
                            || lh::calculate_iou_for_boxes(bb, aa)? > 0.8)
                    {
                        merged = Some((i, j));
                        break 'outer;
                    }
                }
            }
            let Some((i, j)) = merged else {
                break;
            };
            let mut chars = Vec::new();
            let line_id;
            let mut reasons = Vec::new();
            {
                let LocalComposition::Formula(a) = &p.compositions[i] else {
                    unreachable!();
                };
                line_id = a.line_id;
                chars.extend(a.characters.iter().cloned());
                extend_unique_reasons(&mut reasons, &a.protection_reasons);
            }
            {
                let LocalComposition::Formula(b) = &p.compositions[j] else {
                    unreachable!();
                };
                chars.extend(b.characters.iter().cloned());
                extend_unique_reasons(&mut reasons, &b.protection_reasons);
            }
            let replacement = make_local_comp(chars, true, line_id, false, reasons)?;
            p.compositions[i] = replacement;
            p.compositions.remove(j);
        }
    }
    Ok(())
}

fn is_cid_zero_or_synthetic(c: &ParagraphFinderCharacter) -> bool {
    match c.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph { cid, .. } => *cid == 0,
        ParagraphFinderCharacterPayload::SyntheticSpace { .. } => true,
    }
}

fn offsets(paragraphs: &mut [LocalParagraph]) -> Result<(), StageError> {
    for p in paragraphs {
        if !p.has_debug_id
            || *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip
        {
            continue;
        }
        let len = p.compositions.len();
        for i in 0..len {
            let fb = match &p.compositions[i] {
                LocalComposition::Formula(f) => f.bounding_box,
                _ => continue,
            };
            let mut left = None;
            let mut right = None;
            for (side, previous) in [
                (true, i.checked_sub(1)),
                (false, if i + 1 < len { Some(i + 1) } else { None }),
            ] {
                if let Some(j) = previous {
                    if let LocalComposition::Line { characters, .. } = &p.compositions[j] {
                        let clen = characters.len();
                        for step in 0..clen {
                            let cidx = if side { clen - step - 1 } else { step };
                            let ch = &characters[cidx];
                            if is_cid_zero_or_synthetic(ch) {
                                continue;
                            }
                            let b = ch.bounding_box();
                            let iou = lh::calculate_y_true_iou_for_boxes(&fb, b)?;
                            if iou > 0.6 {
                                let value = Some(((b.x, b.y, b.x2, b.y2), iou));
                                if side {
                                    left = value;
                                } else {
                                    right = value;
                                }
                                break;
                            }
                        }
                    }
                }
            }
            if let (Some((_, li)), Some((_, ri))) = (left, right) {
                if li < ri {
                    left = None;
                } else if ri < li {
                    right = None;
                }
            }
            let xo = left.map_or(0., |((_, _, x2, _), _)| fb.x - x2);
            let xo = if xo.abs() < 0.1 || xo > 10. || xo < -5. {
                0.
            } else {
                xo
            };
            let yo = left.or(right).map_or(0., |((_, y1, _, _), _)| fb.y - y1);
            let yo = if yo.abs() < 0.1 { 0. } else { yo };
            if let LocalComposition::Formula(f) = &mut p.compositions[i] {
                f.x_offset = xo;
                f.y_offset = yo;
            }
        }
    }
    Ok(())
}

fn translatable(paragraphs: &mut [LocalParagraph]) -> Result<(), StageError> {
    for p in paragraphs {
        if *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
            continue;
        }
        let existing = std::mem::take(&mut p.compositions);
        let mut out = Vec::with_capacity(existing.len());
        for comp in existing {
            match comp {
                LocalComposition::Formula(f) => {
                    if f.forms.is_empty()
                        && !f.is_corner_mark
                        && !formula_layout(&f.characters)
                        && f.y_offset <= 0.1
                        && TRANSLATABLE_FORMULA_PATTERN.is_match(&formula_text(&f.characters)?)
                    {
                        out.push(make_local_comp(
                            f.characters,
                            false,
                            None,
                            false,
                            Vec::new(),
                        )?);
                    } else {
                        out.push(LocalComposition::Formula(f));
                    }
                }
                other => out.push(other),
            }
        }
        p.compositions = out;
    }
    Ok(())
}

fn update_all(paragraphs: &mut [LocalParagraph]) -> Result<(), StageError> {
    for p in paragraphs {
        if *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
            continue;
        }
        for comp in &mut p.compositions {
            if let LocalComposition::Formula(f) = comp {
                update_local_formula(f)?;
            }
        }
    }
    Ok(())
}

/// A solid, unfiltered 1×1 stencil can be used as a rule by PDF producers.
fn solid_stencil(payload: &FormPayload) -> bool {
    use InlineImageValue::{Array, Int, Keyword, Real};
    let FormPayload::InlineImage { params, data } = payload else {
        return false;
    };

    let (mut width, mut height, mut mask, mut bpc, mut decode) = (None, None, None, None, None);
    for (name, value) in params {
        let slot = match name.as_str() {
            "W" | "Width" => &mut width,
            "H" | "Height" => &mut height,
            "IM" | "ImageMask" => &mut mask,
            "BPC" | "BitsPerComponent" => &mut bpc,
            "D" | "Decode" => &mut decode,
            // In particular, do not interpret compressed samples as raw bits.
            _ => return false,
        };
        if slot.replace(value).is_some() {
            return false;
        }
    }
    if !matches!(width, Some(Int(1)))
        || !matches!(height, Some(Int(1)))
        || !matches!(mask, Some(Keyword(value)) if value == "true")
        || !matches!(bpc, None | Some(Int(1)))
    {
        return false;
    }
    let is_endpoint = |value: &InlineImageValue, n: i64| {
        matches!(value, Int(v) if *v == n) || matches!(value, Real(v) if *v == n as f64)
    };
    let ink_bit = match decode {
        None => 0,
        Some(Array(values)) => match values.as_slice() {
            [lo, hi] if is_endpoint(lo, 0) && is_endpoint(hi, 1) => 0,
            [hi, lo] if is_endpoint(hi, 1) && is_endpoint(lo, 0) => 0x80,
            _ => return false,
        },
        _ => return false,
    };
    // Only the high bit belongs to the single sample. The tokenizer may
    // retain the whitespace before EI in the raw payload.
    matches!(data.split_first(), Some((sample, tail))
        if sample & 0x80 == ink_bit
            && tail.iter().all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n')))
}

fn single_draw_order(order: &RenderOrder) -> Option<i64> {
    match *order {
        RenderOrder::Original { order, sub: 0 } => Some(order),
        _ => None,
    }
}

fn fraction_glyph(c: &ParagraphFinderCharacter, scope: &RenderScope) -> Option<BoundingBox> {
    match c.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph {
            scope: glyph_scope,
            visual_bbox,
            render_mode: SourceRenderMode::Fill,
            ..
        } if glyph_scope == scope && !*c.vertical() && !*c.is_debug_overlay() => Some(*visual_bbox),
        _ => None,
    }
}

fn fraction_bar_geometry(above: BoundingBox, bar: BoundingBox, below: BoundingBox) -> bool {
    let width = bar.x2 - bar.x;
    let height = bar.y2 - bar.y;
    if !(0.0 < height && height <= width * 0.2) {
        return false;
    }
    let fits = |glyph: BoundingBox, gap: f64| {
        let glyph_width = glyph.x2 - glyph.x;
        let glyph_height = glyph.y2 - glyph.y;
        let overlap = glyph.x2.min(bar.x2) - glyph.x.max(bar.x);
        glyph_width > 0.0
            && glyph_height > 0.0
            && overlap >= glyph_width * 0.7
            && overlap >= width * 0.65
            && gap >= 0.0
            && gap <= glyph_height * 0.5
    };
    fits(above, above.y - bar.y2) && fits(below, bar.y - below.y2)
}

fn stencil_visibility_known(
    state: Option<&GraphicState>,
    ops: &GraphicOpPool,
) -> Result<bool, StageError> {
    match state {
        Some(GraphicState::Absent) => Ok(true),
        // ExtGState is a named resource in this stage, not a resolved alpha
        // or soft mask. Only promote a stencil when its ink can be confirmed.
        Some(GraphicState::Chain { tail, .. }) => Ok(collect_effective_ops(*tail, ops)?
            .into_iter()
            .all(|op| !matches!(op, GraphicOp::ExtGState { .. } | GraphicOp::Passthrough(_)))),
        None => Ok(false),
    }
}

/// Protect the original glyphs and stencil as one typesetting unit.
fn protect_stencil_fractions(
    paragraphs: &mut [LocalParagraph],
    forms: &mut Vec<ParagraphFinderFormInstance>,
    graphic_states: &GraphicStatePool,
    graphic_ops: &GraphicOpPool,
) -> Result<(), StageError> {
    let mut by_order = BTreeMap::new();
    for (i, form) in forms.iter().enumerate() {
        let Some(order) = single_draw_order(form.render_order()) else {
            continue;
        };
        if form.scope() != &RenderScope::PageMainStream
            || form.clip().is_some()
            || form.text_clip().is_some()
            || !solid_stencil(form.payload())
            || !stencil_visibility_known(
                graphic_states.try_get(*form.graphic_state()),
                graphic_ops,
            )?
        {
            continue;
        }
        // Repeated drawing identities are ambiguous, so leave those forms alone.
        by_order
            .entry(order)
            .and_modify(|slot| *slot = None)
            .or_insert(Some(i));
    }
    if by_order.is_empty() {
        return Ok(());
    }

    let mut consumed = BTreeSet::new();
    for paragraph in paragraphs {
        if *paragraph.source.ocr_state() != babeldoc_ir::ParagraphOcrState::VisibleVector
            || paragraph.source.scope() != &RenderScope::PageMainStream
        {
            continue;
        }
        let mut out = Vec::new();
        for (line_id, composition) in std::mem::take(&mut paragraph.compositions)
            .into_iter()
            .enumerate()
        {
            let LocalComposition::Line { ref characters, .. } = composition else {
                out.push(composition);
                continue;
            };
            let mut candidates = Vec::new();
            for (start, numerator) in characters.iter().enumerate() {
                let Some(order) =
                    single_draw_order(numerator.render_order()).and_then(|n| n.checked_add(1))
                else {
                    continue;
                };
                let Some(&Some(i)) = by_order.get(&order) else {
                    continue;
                };
                let form = &forms[i];
                let end = characters
                    .iter()
                    .enumerate()
                    .skip(start + 1)
                    .find(|(_, ch)| {
                        !matches!(
                            ch.payload(),
                            ParagraphFinderCharacterPayload::SyntheticSpace { .. }
                        )
                    });
                let Some((end, denominator)) = end else {
                    continue;
                };
                if consumed.contains(&i)
                    || single_draw_order(denominator.render_order()) != order.checked_add(1)
                {
                    continue;
                }
                let Some(a) = fraction_glyph(numerator, form.scope()) else {
                    continue;
                };
                let Some(b) = fraction_glyph(denominator, form.scope()) else {
                    continue;
                };
                if fraction_bar_geometry(a, *form.bounding_box(), b) {
                    candidates.push((start, end, i));
                }
            }

            let mut cursor = 0;
            for (index, &(start, end, i)) in candidates.iter().enumerate() {
                if (index > 0 && candidates[index - 1].1 >= start)
                    || candidates.get(index + 1).is_some_and(|next| next.0 <= end)
                    || !consumed.insert(i)
                {
                    continue;
                }
                if cursor < start {
                    out.push(make_local_comp(
                        characters[cursor..start].to_vec(),
                        false,
                        None,
                        false,
                        Vec::new(),
                    )?);
                }
                let LocalComposition::Formula(mut f) = make_local_comp(
                    vec![characters[start].clone(), characters[end].clone()],
                    true,
                    Some(line_id as i64),
                    false,
                    Vec::new(),
                )?
                else {
                    unreachable!()
                };
                f.forms.push(forms[i].clone());
                out.push(LocalComposition::Formula(f));
                cursor = end + 1;
            }
            if cursor == 0 {
                out.push(composition);
            } else if cursor < characters.len() {
                out.push(make_local_comp(
                    characters[cursor..].to_vec(),
                    false,
                    None,
                    false,
                    Vec::new(),
                )?);
            }
        }
        paragraph.compositions = out;
    }
    let mut i = 0;
    forms.retain(|_| {
        let keep = !consumed.contains(&i);
        i += 1;
        keep
    });
    Ok(())
}

fn assign_elements(
    paragraphs: &mut [LocalParagraph],
    curves: &mut Vec<ParagraphFinderCurve>,
    forms: &mut Vec<ParagraphFinderFormInstance>,
) -> Result<(), StageError> {
    let mut formula_locs: Vec<(usize, usize, BoundingBox, RenderScope)> = Vec::new();
    for (p_idx, p) in paragraphs.iter().enumerate() {
        if *p.source.ocr_state() != babeldoc_ir::ParagraphOcrState::VisibleVector {
            continue;
        }
        for (c_idx, comp) in p.compositions.iter().enumerate() {
            if let LocalComposition::Formula(f) = comp {
                formula_locs.push((p_idx, c_idx, f.bounding_box, p.source.scope().clone()));
            }
        }
    }
    let curve_len = curves.len();
    let form_len = forms.len();
    let mut remove_curve = BTreeSet::new();
    let mut remove_form = BTreeSet::new();
    let mut assignments: BTreeMap<usize, (Vec<usize>, Vec<usize>)> = BTreeMap::new();
    let mut assignment_order = Vec::new();

    for (is_curve, n) in [(true, curve_len), (false, form_len)] {
        for i in 0..n {
            let (b, scope) = if is_curve {
                (*curves[i].bounding_box(), curves[i].scope().clone())
            } else {
                (*forms[i].bounding_box(), forms[i].scope().clone())
            };
            let mut candidates = Vec::new();
            for (j, (_, _, fb, owner_scope)) in formula_locs.iter().enumerate() {
                if scope != *owner_scope {
                    continue;
                }
                if is_element_contained_exact(&b, fb, 0.95)? {
                    candidates.push((j, 0, lh::calculate_iou_for_boxes(&b, fb)?));
                } else if is_element_contained_in_formula(&b, fb)? {
                    let distance = calculate_element_formula_distance(&b, fb);
                    candidates.push((j, 1, 0.5 + 0.4 * (1. - distance / 100.).max(0.)));
                } else if is_curve && let Some(score) = flat_curve_formula_score(&b, fb) {
                    candidates.push((j, 2, score));
                }
            }
            candidates.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| b.2.total_cmp(&a.2)));
            if let Some((j, _, _)) = candidates.first() {
                let entry = assignments.entry(*j).or_insert_with(|| {
                    assignment_order.push(*j);
                    (Vec::new(), Vec::new())
                });
                if is_curve {
                    entry.0.push(i);
                } else {
                    entry.1.push(i);
                }
            }
        }
    }

    for j in assignment_order {
        let (cis, fis) = assignments
            .remove(&j)
            .ok_or_else(|| StageError::failed("formula assignment"))?;
        let (p_idx, c_idx, _, _) = formula_locs[j];
        let LocalComposition::Formula(f) = &mut paragraphs[p_idx].compositions[c_idx] else {
            unreachable!();
        };
        for i in cis {
            f.curves.push(curves[i].clone());
            remove_curve.insert(i);
        }
        for i in fis {
            f.forms.push(forms[i].clone());
            remove_form.insert(i);
        }
    }

    let mut remaining_curves = Vec::with_capacity(curve_len - remove_curve.len());
    for (i, c) in std::mem::take(curves).into_iter().enumerate() {
        if !remove_curve.contains(&i) {
            remaining_curves.push(c);
        }
    }
    *curves = remaining_curves;

    let mut remaining_forms = Vec::with_capacity(form_len - remove_form.len());
    for (i, f) in std::mem::take(forms).into_iter().enumerate() {
        if !remove_form.contains(&i) {
            remaining_forms.push(f);
        }
    }
    *forms = remaining_forms;
    Ok(())
}

fn remove_lines(
    layouts: &[babeldoc_ir::ParagraphFinderLayoutRegion],
    paragraphs: &[LocalParagraph],
    curves: &mut Vec<ParagraphFinderCurve>,
    config: &StylesAndFormulasConfig,
) -> Result<(), StageError> {
    let (index, map) = LayoutIndex::build(layouts)?;
    let protection = config.figure_table_protection_threshold.unwrap_or(0.9);
    let threshold = config.non_formula_line_iou_threshold.unwrap_or(0.9);
    let mut boxes = Vec::new();
    for p in paragraphs {
        let comps = p
            .compositions
            .iter()
            .map(|c| match c {
                LocalComposition::Line { bounding_box, .. } => *bounding_box,
                LocalComposition::Formula(f) => f.bounding_box,
            })
            .collect::<Vec<_>>();
        if !comps.is_empty() {
            boxes.push(union_boxes(&comps)?);
        }
    }
    let mut out = Vec::new();
    let mut removed = 0;
    for curve in std::mem::take(curves) {
        let b = *curve.bounding_box();
        let protected =
            lh::is_curve_in_figure_table_layout_with_threshold(Some(&b), &index, &map, protection)?;
        let overlaps = boxes
            .iter()
            .any(|pb| lh::calculate_iou_for_boxes(&b, pb).unwrap_or(0.0) > threshold);
        if protected || !overlaps {
            out.push(curve);
        } else {
            removed += 1;
        }
    }
    *curves = out;
    if removed > 0 {
        debug!(target: LOG_TARGET, "Removed {removed} non-formula lines from paragraphs");
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum State {
    Selected(GraphicStateId),
    Absent,
}

enum Base {
    Selected(StyleId),
    New {
        font_key: Option<String>,
        font_size: Option<f64>,
        state: Option<State>,
    },
}

impl Base {
    fn font_key(&self, styles: &StylePool) -> Option<String> {
        match self {
            Self::Selected(id) => styles.get(*id).font_key.clone(),
            Self::New { font_key, .. } => font_key.clone(),
        }
    }
    fn size(&self, styles: &StylePool) -> Option<f64> {
        match self {
            Self::Selected(id) => styles.get(*id).font_size,
            Self::New { font_size, .. } => *font_size,
        }
    }
    fn state(&self, styles: &StylePool) -> Option<State> {
        match self {
            Self::Selected(id) => Some(State::Selected(styles.get(*id).graphic_state)),
            Self::New { state, .. } => *state,
        }
    }
    fn resolve_graphic_state(
        self,
        styles: &StylePool,
        graphic_states: &mut GraphicStatePool,
    ) -> GraphicStateId {
        match self {
            Self::Selected(id) => styles.get(id).graphic_state,
            Self::New { state, .. } => match state {
                Some(State::Selected(id)) => id,
                Some(State::Absent) | None => graphic_states.push(GraphicState::Absent),
            },
        }
    }
}

fn state_matches(
    left: State,
    right: State,
    graphic_states: &GraphicStatePool,
    graphic_ops: &GraphicOpPool,
) -> Result<bool, StageError> {
    let left_gs = match left {
        State::Selected(id) => graphic_states.get(id),
        State::Absent => &GraphicState::Absent,
    };
    let right_gs = match right {
        State::Selected(id) => graphic_states.get(id),
        State::Absent => &GraphicState::Absent,
    };
    Ok(graphic_states_equivalent(left_gs, right_gs, graphic_ops)?)
}

fn merge_base(
    first: Base,
    second: StyleId,
    styles: &StylePool,
    graphic_states: &GraphicStatePool,
    graphic_ops: &GraphicOpPool,
) -> Result<Base, StageError> {
    let a = first.size(styles);
    if a.is_none() {
        return Ok(Base::Selected(second));
    }
    let b = styles.get(second).font_size;
    if b.is_none() {
        return Ok(first);
    }
    let fid = first.font_key(styles);
    let sfid = styles.get(second).font_key.clone();
    let state1 = first.state(styles);
    let state2 = Some(State::Selected(styles.get(second).graphic_state));
    let state = match (state1, state2) {
        (None, s) | (s, None) => s,
        (Some(a), Some(b)) => Some(if state_matches(a, b, graphic_states, graphic_ops)? {
            a
        } else {
            State::Absent
        }),
    };
    Ok(Base::New {
        font_key: if fid == sfid { fid } else { None },
        font_size: if (a.unwrap() - b.unwrap()).abs() < 0.02 {
            a
        } else {
            None
        },
        state,
    })
}

fn mode<T: Clone + PartialEq>(values: &[T]) -> Option<T> {
    let mut best = None;
    let mut count = 0;
    for x in values {
        let n = values.iter().filter(|y| *y == x).count();
        if n > count {
            count = n;
            best = Some(x.clone());
        }
    }
    best
}

fn mode_option_string<T: std::borrow::Borrow<Option<String>>>(
    values: &[T],
) -> Option<Option<String>> {
    let mut counts = HashMap::<Option<&str>, (usize, usize)>::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        let entry = counts
            .entry(value.borrow().as_deref())
            .or_insert((0, index));
        entry.0 += 1;
    }
    counts
        .into_iter()
        .max_by_key(|(_, (count, first_index))| (*count, std::cmp::Reverse(*first_index)))
        .map(|(value, _)| value.map(str::to_owned))
}

fn style_group(
    cs: Vec<StylesAndFormulasCharacter>,
    style: StyleId,
) -> Result<StylesAndFormulasParagraphContent, StageError> {
    let boxes = cs
        .iter()
        .map(|c| need(c.char_visual_bbox(), "character.visual_bbox"))
        .collect::<Result<Vec<_>, _>>()?;
    let b = union_boxes(&boxes)?;
    Ok(StylesAndFormulasParagraphContent::StyledSourceText {
        value: StylesAndFormulasStyledSourceText::new(b, style, cs),
    })
}

fn run_styles(
    page: &mut StylesAndFormulasIrPage,
    graphic_states: &mut GraphicStatePool,
    graphic_ops: &GraphicOpPool,
) -> Result<(), StageError> {
    let para_len = page.paragraphs().len();
    for p_idx in 0..para_len {
        if page.paragraphs()[p_idx].content().is_empty()
            || *page.paragraphs()[p_idx].ocr_state()
                == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip
        {
            continue;
        }
        let mut source = Vec::new();
        for comp in page.paragraphs()[p_idx].content() {
            if let StylesAndFormulasParagraphContent::StyledSourceText { value } = comp {
                for ch in value.characters() {
                    source.push(*ch.style());
                }
            }
        }
        let base_id = if let Some(&first) = source.first() {
            let mut base = Base::Selected(first);
            for &style_id in source.iter().skip(1) {
                base = merge_base(base, style_id, page.styles(), graphic_states, graphic_ops)?;
            }
            // Resolve font_key and font_size modes before pushing into the deduplicating StylePool
            // so shared character styles are never aliased or mutated in place.
            let mut font_key = base.font_key(page.styles());
            let mut font_size = base.size(page.styles());
            let graphic_state = base.resolve_graphic_state(page.styles(), graphic_states);
            if font_key.is_none() {
                let values = source
                    .iter()
                    .map(|id| page.styles().get(*id).font_key.clone())
                    .collect::<Vec<_>>();
                font_key = mode_option_string(&values).flatten();
            }
            if font_size.is_none() {
                let values = source
                    .iter()
                    .map(|id| page.styles().get(*id).font_size)
                    .collect::<Vec<_>>();
                font_size = mode(&values).flatten();
            }
            Some(page.styles_mut().push(CharacterStyle {
                graphic_state,
                font_key,
                font_size,
            }))
        } else {
            None
        };
        page.paragraphs_mut()[p_idx].set_style(base_id);

        let existing = std::mem::take(page.paragraphs_mut()[p_idx].content_mut());
        let mut out = Vec::new();
        let mut current = Vec::new();
        let mut current_style: Option<StyleId> = None;
        for comp in existing {
            match comp {
                StylesAndFormulasParagraphContent::Formula { id } => {
                    if !current.is_empty() {
                        out.push(style_group(
                            std::mem::take(&mut current),
                            current_style.unwrap(),
                        )?);
                    }
                    out.push(StylesAndFormulasParagraphContent::Formula { id });
                }
                StylesAndFormulasParagraphContent::StyledSourceText { value } => {
                    for ch in value.characters().iter().cloned() {
                        let style = *ch.style();
                        if match current_style {
                            Some(s) => !is_same_style(
                                Some(page.styles().get(style)),
                                Some(page.styles().get(s)),
                                graphic_states,
                                graphic_ops,
                            )?,
                            None => false,
                        } {
                            if !current.is_empty() {
                                out.push(style_group(
                                    std::mem::take(&mut current),
                                    current_style.unwrap(),
                                )?);
                            }
                            current_style = Some(style);
                        } else if current_style.is_none() {
                            current_style = Some(style);
                        }
                        current.push(ch);
                    }
                }
            }
        }
        if !current.is_empty() {
            out.push(style_group(current, current_style.unwrap())?);
        }
        page.paragraphs_mut()[p_idx].set_content(out);
    }
    let _ = is_same_graphic_state;
    Ok(())
}

fn to_sf_character(c: ParagraphFinderCharacter) -> StylesAndFormulasCharacter {
    let payload = match c.payload().clone() {
        ParagraphFinderCharacterPayload::SourceGlyph {
            cid,
            decode,
            visual_bbox,
            scope,
            render_mode,
            visibility,
        } => StylesAndFormulasCharacterPayload::SourceGlyph {
            cid,
            decode,
            visual_bbox,
            scope,
            render_mode,
            visibility,
        },
        ParagraphFinderCharacterPayload::SyntheticSpace { visual_bbox } => {
            StylesAndFormulasCharacterPayload::SyntheticSpace { visual_bbox }
        }
    };
    c.into_styles_and_formulas(payload)
}

fn to_sf_curve(c: ParagraphFinderCurve) -> StylesAndFormulasCurve {
    c.into_styles_and_formulas()
}

fn to_sf_form(f: ParagraphFinderFormInstance) -> StylesAndFormulasFormInstance {
    f.into_styles_and_formulas()
}

pub fn process(
    config: &StylesAndFormulasConfig,
    mut document: ParagraphFinderIrDocument,
    context: &mut StageContext<'_>,
) -> Result<StylesAndFormulasIrDocument, StageError> {
    let mut graphic_states = std::mem::take(document.graphic_states_mut());
    let raw_pages = std::mem::take(document.pages_mut());
    let total = raw_pages.len() as u64;
    let mut sf_pages = Vec::with_capacity(raw_pages.len());

    for mut pf_page in raw_pages {
        context.check_cancelled()?;
        let mut local_paras = std::mem::take(pf_page.paragraphs_mut())
            .into_iter()
            .map(|mut p| {
                let has_debug_id = match p.origin() {
                    ParagraphOrigin::DocumentText { debug_id, .. } => !debug_id.0.is_empty(),
                    ParagraphOrigin::ContentFilterHint { .. } => false,
                };
                let comps = std::mem::take(p.content_mut())
                    .into_iter()
                    .map(
                        |ParagraphFinderParagraphContent::Line { value }| LocalComposition::Line {
                            bounding_box: *value.bounding_box(),
                            characters: value.characters().clone(),
                        },
                    )
                    .collect();
                LocalParagraph {
                    source: p,
                    has_debug_id,
                    compositions: comps,
                }
            })
            .collect::<Vec<_>>();
        let mut curves = pf_page.curves().clone();
        let mut forms = pf_page.forms().clone();

        protect_stencil_fractions(
            &mut local_paras,
            &mut forms,
            &graphic_states,
            document.graphic_ops(),
        )?;
        classify(&pf_page, document.fonts(), config, &mut local_paras)?;
        comma_formulas(&mut local_paras)?;
        merge_formulas(&mut local_paras)?;
        if !config.skip_formula_offset_calculation {
            offsets(&mut local_paras)?;
        }
        translatable(&mut local_paras)?;
        update_all(&mut local_paras)?;
        assign_elements(&mut local_paras, &mut curves, &mut forms)?;
        if config.remove_non_formula_lines {
            remove_lines(pf_page.layouts(), &local_paras, &mut curves, config)?;
        }
        if !config.skip_formula_offset_calculation {
            offsets(&mut local_paras)?;
        }
        update_all(&mut local_paras)?;

        // Freeze finalized formulas into page-local FormulaPool (`F1`, line_id kept stage-local).
        let mut formula_pool = FormulaPool::new();
        let mut sf_paragraphs = Vec::with_capacity(local_paras.len());
        for p in local_paras {
            let mut content = Vec::with_capacity(p.compositions.len());
            for comp in p.compositions {
                match comp {
                    LocalComposition::Formula(f) => {
                        let formula = Formula {
                            bounding_box: f.bounding_box,
                            characters: f.characters.into_iter().map(to_sf_character).collect(),
                            curves: f.curves.into_iter().map(to_sf_curve).collect(),
                            forms: f.forms.into_iter().map(to_sf_form).collect(),
                            x_offset: f.x_offset,
                            y_offset: f.y_offset,
                            x_advance: f.x_advance,
                            protection_reasons: f.protection_reasons,
                        };
                        let id: FormulaId = formula_pool.push(formula);
                        content.push(StylesAndFormulasParagraphContent::Formula { id });
                    }
                    LocalComposition::Line {
                        bounding_box,
                        characters,
                    } => {
                        let placeholder_style =
                            characters.first().map(|c| *c.style()).unwrap_or(StyleId(0));
                        let sf_chars = characters.into_iter().map(to_sf_character).collect();
                        content.push(StylesAndFormulasParagraphContent::StyledSourceText {
                            value: StylesAndFormulasStyledSourceText::new(
                                bounding_box,
                                placeholder_style,
                                sf_chars,
                            ),
                        });
                    }
                }
            }
            sf_paragraphs.push(p.source.into_styles_and_formulas(content));
        }

        let xobjects = pf_page
            .xobjects()
            .iter()
            .cloned()
            .map(babeldoc_ir::ParagraphFinderFormXobject::into_styles_and_formulas)
            .collect();
        let layouts = std::mem::take(pf_page.layouts_mut())
            .into_iter()
            .map(babeldoc_ir::ParagraphFinderLayoutRegion::into_styles_and_formulas)
            .collect();
        let debug_rectangles = std::mem::take(pf_page.debug_rectangles_mut())
            .into_iter()
            .map(babeldoc_ir::ParagraphFinderDebugRectangle::into_styles_and_formulas)
            .collect();
        let debug_labels = pf_page
            .debug_labels()
            .iter()
            .cloned()
            .map(babeldoc_ir::ParagraphFinderDebugLabel::into_styles_and_formulas)
            .collect();
        let ungrouped_characters = std::mem::take(pf_page.ungrouped_characters_mut())
            .into_iter()
            .map(to_sf_character)
            .collect();
        let sf_curves = curves.into_iter().map(to_sf_curve).collect();
        let sf_forms = forms.into_iter().map(to_sf_form).collect();

        let mut sf_page = pf_page.into_styles_and_formulas(
            xobjects,
            formula_pool,
            layouts,
            debug_rectangles,
            debug_labels,
            sf_paragraphs,
            ungrouped_characters,
            sf_curves,
            sf_forms,
        );

        run_styles(&mut sf_page, &mut graphic_states, document.graphic_ops())?;
        sf_pages.push(sf_page);
        context.report_progress(1, Some(total))?;
    }

    document.set_graphic_states(graphic_states);
    Ok(document.into_styles_and_formulas(sf_pages))
}

#[cfg(test)]
mod stencil_tests {
    use super::*;
    use InlineImageValue::{Array, Int, Keyword};

    fn stencil(data: &[u8], extra: Vec<(&str, InlineImageValue)>) -> FormPayload {
        let params = [
            ("IM", Keyword("true".into())),
            ("W", Int(1)),
            ("H", Int(1)),
            ("BPC", Int(1)),
        ]
        .into_iter()
        .chain(extra)
        .map(|(key, value)| (key.into(), value))
        .collect();
        FormPayload::InlineImage {
            params,
            data: data.to_vec(),
        }
    }

    #[test]
    fn stencil_requires_ink_with_the_declared_decode() {
        assert!(solid_stencil(&stencil(&[0x7f, b'\n'], vec![])));
        assert!(!solid_stencil(&stencil(&[0x80], vec![])));
        let reversed = || vec![("Decode", Array(vec![Int(1), Int(0)]))];
        assert!(!solid_stencil(&stencil(&[0x7f], reversed())));
        assert!(solid_stencil(&stencil(
            &[0x80],
            vec![("D", Array(vec![InlineImageValue::Real(1.0), Int(0)]))],
        )));
        assert!(solid_stencil(&stencil(&[0x80, b'\r', b'\n'], reversed())));
        assert!(!solid_stencil(&stencil(
            &[0],
            vec![("F", InlineImageValue::Name("Fl".into()))]
        )));
        assert!(!solid_stencil(&stencil(&[0], vec![("Width", Int(9))])));
        assert!(!solid_stencil(&stencil(&[0, 0], vec![])));
        assert!(!solid_stencil(&stencil(&[], vec![])));
    }
}
