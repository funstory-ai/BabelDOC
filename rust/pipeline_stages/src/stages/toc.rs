//! Protect the non-linguistic parts of an already segmented, single-line entry.
//! Never split paragraphs or infer entries from whitespace alone.
use super::tree_metrics::union_boxes;
use crate::shared::layout_helper::CharacterLike;
use babeldoc_ir::{
    ParagraphOcrState, ParagraphOrigin, StylesAndFormulasIrPage, StylesAndFormulasParagraph,
    StylesAndFormulasParagraphContent as Source, TranslationParagraphContent as Output,
    TranslationStyledSourceText,
};
use regex::Regex;
use std::ops::Range;
use std::sync::LazyLock;

static SECTION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:[0-9]{1,3}(?:\.[0-9]{1,3})*\.?|[A-Z])\s+").unwrap());
static LIST_PREFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:Figure|Fig\.|Table)\s+[0-9]{1,5}[.:]\s*").unwrap());
static ROMAN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})$").unwrap());

pub(super) fn page_label(s: &str) -> bool {
    !s.is_empty() && ((s.len() <= 5 && s.bytes().all(|b| b.is_ascii_digit())) || ROMAN.is_match(s))
}

fn title_span(line: &str, separate_number: bool) -> Option<Range<usize>> {
    let body = line.trim_end_matches(|c: char| c.is_ascii_alphanumeric());
    let label = &line[body.len()..];
    if !(page_label(label) || label.is_empty() && separate_number) {
        return None;
    }
    let prefix = body.trim_end_matches(|c: char| matches!(c, '.' | '·') || c.is_whitespace());
    let leader = &body[prefix.len()..];
    if leader.chars().filter(|c| matches!(c, '.' | '·')).count() < 10
        || (leader.contains('.') && leader.contains('·'))
    {
        return None;
    }
    let start = LIST_PREFIX
        .find(prefix)
        .or_else(|| SECTION.find(prefix))
        .map_or(0, |m| m.end());
    let title = &prefix[start..];
    if !title.chars().any(char::is_alphabetic)
        || title.contains(['=', '[', ']', '\n', '\r'])
        || title.contains("...")
    {
        return None;
    }
    Some(prefix[..start].chars().count()..prefix.chars().count())
}

// A ligature can decode to several Unicode scalars. Neither edge of the
// title may cut through a glyph shared with a protected fragment.
fn glyph_range(edges: &[usize], span: Range<usize>) -> Option<Range<usize>> {
    Some(edges.binary_search(&span.start).ok()?..edges.binary_search(&span.end).ok()?)
}

// Allow one complete prefix run. Never splice styles inside the title.
fn title_run(span: &Range<usize>, first_len: usize) -> (usize, Range<usize>) {
    if span.start == first_len && first_len != 0 {
        (1, 0..span.len())
    } else {
        (0, span.clone())
    }
}

fn title_run_allowed(line: &str, run: usize, local: &Range<usize>, run_len: usize) -> bool {
    run != 1
        || ((line.starts_with(|c: char| c.is_ascii_digit()) || LIST_PREFIX.is_match(line))
            && local.end <= run_len)
}

fn layout_label_allowed(label: &str) -> bool {
    matches!(
        label,
        "title" | "plain text" | "text" | "paragraph_hybrid" | "fallback_line"
    )
}

fn trailing_page_label(line: &str) -> Option<&str> {
    line.char_indices().rev().find_map(|(i, _)| {
        let body = &line[..i];
        let label = &line[i..];
        (page_label(label)
            && (body.ends_with('.')
                || body.ends_with('·')
                || body.chars().last().is_some_and(char::is_whitespace)))
        .then_some(label)
    })
}

// A caption with subscripts or extra style changes can fail the protected
// title path. Sending its entire text to ordinary reflow would move the page
// number. Require both a list prefix and a leader ending at a page label.
fn list_with_anchor(line: &str) -> bool {
    if !LIST_PREFIX.is_match(line) {
        return false;
    }
    let line = line.trim_end();
    let Some(label) = trailing_page_label(line) else {
        return false;
    };
    let body = &line[..line.len() - label.len()];
    let title = body.trim_end_matches(|c: char| matches!(c, '.' | '·') || c.is_whitespace());
    body[title.len()..].matches(['.', '·']).count() >= 10
}

pub fn preserve_list_entry(paragraph: &StylesAndFormulasParagraph) -> bool {
    matches!(paragraph.origin(), ParagraphOrigin::DocumentText { raw_layout_label, .. }
        if layout_label_allowed(raw_layout_label))
        && *paragraph.ocr_state() == ParagraphOcrState::VisibleVector
        && !*paragraph.vertical()
        && paragraph.unicode().as_deref().is_some_and(list_with_anchor)
}

/// Indices refer to source glyphs, not UTF-8 offsets or normalized paragraph text.
pub fn title(
    paragraph: &StylesAndFormulasParagraph,
    page: &StylesAndFormulasIrPage,
) -> Option<(Range<usize>, String)> {
    let ParagraphOrigin::DocumentText {
        raw_layout_label, ..
    } = paragraph.origin()
    else {
        return None;
    };
    if !layout_label_allowed(raw_layout_label)
        || *paragraph.ocr_state() != ParagraphOcrState::VisibleVector
        || *paragraph.vertical()
        || paragraph
            .unicode()
            .as_deref()?
            .matches(['.', '·'])
            .nth(9)
            .is_none()
    {
        return None;
    }
    let mut line = String::new();
    let mut edges = vec![0];
    let mut baseline = None;
    let mut first_run_len = 0;
    for (i, part) in paragraph.content().iter().enumerate() {
        let Source::StyledSourceText { value } = part else {
            return None;
        };
        if i == 0 {
            first_run_len = value.characters().len();
        }
        for ch in value.characters() {
            let text = ch.char_unicode_cow()?;
            if text.is_empty() {
                return None;
            }
            edges.push(edges.last()? + text.chars().count());
            let y = ch.bounding_box().y;
            if !ch.is_synthetic_space() && (y - *baseline.get_or_insert(y)).abs() > 1.0 {
                return None;
            }
            line.push_str(&text);
        }
    }
    let bounds = paragraph.bounding_box().as_ref()?;
    let detached = line.ends_with(['.', '·'])
        && page.paragraphs().iter().any(|p| {
            p.scope() == paragraph.scope()
                && p.bounding_box().is_some_and(|b| {
                    b.x >= bounds.x2 && b.x - bounds.x2 < 36. && (b.y - bounds.y).abs() < 4.
                })
                && p.unicode().as_deref().is_some_and(page_label)
        });
    let mut span = glyph_range(&edges, title_span(&line, detached)?)?;
    let context_rows = page
        .paragraphs()
        .iter()
        .filter(|p| {
            p.scope() == paragraph.scope()
                && p.bounding_box()
                    .is_some_and(|b| (b.x2 - bounds.x2).abs() < 3. && (b.y - bounds.y).abs() > 5.)
                && p.unicode()
                    .as_deref()
                    .is_some_and(|s| s.matches(['.', '·']).count() >= 10)
        })
        .count();
    if context_rows == 0 || (raw_layout_label == "title" && context_rows < 3) {
        return None;
    }
    let Source::StyledSourceText { value } = paragraph.content().first()? else {
        return None;
    };
    // An initial "A" can be an article. Only strip an appendix letter
    // separated by a geometric gap, not a regular word space.
    if span.start > 0
        && !LIST_PREFIX.is_match(&line)
        && line.starts_with(|c: char| c.is_ascii_uppercase())
        && (span.start < 2 || !value.characters().get(1)?.is_synthetic_space())
    {
        span.start = 0;
    }
    let (run, local) = title_run(&span, first_run_len);
    let Source::StyledSourceText { value } = paragraph.content().get(run)? else {
        return None;
    };
    // A title may fill run 1 exactly but cannot extend into the next run.
    if !title_run_allowed(&line, run, &local, value.characters().len()) {
        return None;
    }
    let parts = value.characters().get(local)?
        .iter()
        .map(crate::shared::layout_helper::UnicodePart::Character)
        .collect::<Vec<_>>();
    let text = crate::shared::layout_helper::get_char_unicode_string(&parts).ok()?;
    Some((span, text))
}

/// Reuse source glyphs including style, scope and original geometry. The complete
/// unmodified paragraph is still available in source_content for fit failures.
pub fn restore(
    source: &[Source],
    span: &Range<usize>,
    translated: Vec<Output>,
) -> Result<Vec<Output>, crate::StageError> {
    let mut result = Vec::new();
    let mut translated = translated;
    let Some(Source::StyledSourceText { value: head }) = source.first() else {
        return Err(crate::StageError::failed("missing TOC source text"));
    };
    let (run, span) = title_run(span, head.characters().len());
    for (i, part) in source.iter().enumerate() {
        let Source::StyledSourceText { value } = part else {
            return Err(crate::StageError::failed(
                "unexpected formula in protected entry",
            ));
        };
        let chars = value.characters();
        let fragment = |range: Range<usize>| {
            let slice = &chars[range];
            let boxes = slice
                .iter()
                .filter_map(CharacterLike::char_visual_bbox)
                .collect::<Vec<_>>();
            let bounds = union_boxes(&boxes)?;
            let glyphs = slice
                .iter()
                .cloned()
                .map(|ch| {
                    let payload = ch.payload().clone().into_translation();
                    ch.into_translation(payload)
                })
                .collect();
            Ok::<_, crate::StageError>(Output::StyledSourceText {
                value: TranslationStyledSourceText::new(bounds, *value.style(), glyphs),
            })
        };
        let start = if i == run {
            if span.start > 0 {
                result.push(fragment(0..span.start)?);
            }
            for part in &mut translated {
                if let Output::TranslatedText { value: title } = part {
                    title.set_style(Some(*value.style()));
                }
            }
            result.append(&mut translated);
            span.end
        } else {
            0
        };
        if start < chars.len() {
            result.push(fragment(start..chars.len())?);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use babeldoc_ir::{
        BoundingBox, RenderOrder, RenderScope, SourceRenderMode, SourceVisibilitySignals, StyleId,
        StylesAndFormulasCharacter, StylesAndFormulasCharacterPayload,
        StylesAndFormulasStyledSourceText, TranslationStyledUnicodeText, UnicodeDecodeStatus,
    };

    fn glyph(text: &str, style: StyleId, x: f64) -> StylesAndFormulasCharacter {
        let bounding_box = BoundingBox {
            x,
            y: 0.,
            x2: x + 8.,
            y2: 10.,
        };
        StylesAndFormulasCharacter::new(
            style,
            bounding_box,
            RenderOrder::Original { order: 0, sub: 0 },
            bounding_box.x2 - bounding_box.x,
            false,
            Some(1.),
            false,
            None,
            StylesAndFormulasCharacterPayload::SourceGlyph {
                cid: 0,
                decode: UnicodeDecodeStatus::Decoded {
                    text: text.to_owned(),
                },
                visual_bbox: bounding_box,
                scope: RenderScope::PageMainStream,
                render_mode: SourceRenderMode::Fill,
                visibility: SourceVisibilitySignals::default(),
            },
        )
    }

    fn styled(texts: &[&str], style: StyleId, x: f64) -> Source {
        let chars = texts
            .iter()
            .enumerate()
            .map(|(index, text)| glyph(text, style, x + index as f64 * 8.))
            .collect();
        let bounding_box = BoundingBox {
            x,
            y: 0.,
            x2: x + texts.len() as f64 * 8.,
            y2: 10.,
        };
        Source::StyledSourceText {
            value: StylesAndFormulasStyledSourceText::new(bounding_box, style, chars),
        }
    }

    fn translated(text: &str) -> Vec<Output> {
        vec![Output::TranslatedText {
            value: TranslationStyledUnicodeText::new(Some(StyleId(99)), text.to_owned()),
        }]
    }

    fn translated_style(output: &[Output]) -> Option<StyleId> {
        output.iter().find_map(|part| match part {
            Output::TranslatedText { value } => *value.style(),
            _ => None,
        })
    }

    #[test]
    fn section_run_must_end_at_the_title_boundary() {
        let span = title_span("2.1 Port ............ 36", false).unwrap();
        assert_eq!(title_run(&span, 4), (1, 0..4));
        assert_eq!(title_run(&span, 20), (0, 4..8));
        let (run, local) = title_run(&span, 6);
        assert_eq!(run, 0);
        assert!("2.1 Po".as_bytes().get(local).is_none());
    }

    #[test]
    fn complete_title_run_stays_within_the_numeric_prefix_boundary() {
        assert!(title_run_allowed("2.1 Port ............ 36", 1, &(0..4), 4));
        assert!(!title_run_allowed(
            "2.1 Port ............ 36",
            1,
            &(0..5),
            4
        ));
        assert!(!title_run_allowed(
            "A Port .............. 36",
            1,
            &(0..4),
            4
        ));
        assert!(title_run_allowed("A Port .............. 36", 0, &(0..4), 5));
    }

    #[test]
    fn restored_title_uses_its_source_run_style() {
        let first = vec![styled(&["T", "i", "t", "l", "e"], StyleId(7), 0.)];
        let output = restore(&first, &(0..5), translated("标题")).unwrap();
        assert_eq!(translated_style(&output), Some(StyleId(7)));

        let second = vec![
            styled(&["2", ".", "1", " "], StyleId(3), 0.),
            styled(&["P", "o", "r", "t"], StyleId(7), 40.),
            styled(
                &[".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
                StyleId(8),
                80.,
            ),
        ];
        let output = restore(&second, &(4..8), translated("标题")).unwrap();
        assert_eq!(translated_style(&output), Some(StyleId(7)));
    }

    #[test]
    fn title_layout_label_must_still_pass_entry_guards() {
        for label in [
            "title",
            "plain text",
            "text",
            "paragraph_hybrid",
            "fallback_line",
        ] {
            assert!(layout_label_allowed(label));
        }
        for label in ["isolated_formula", "table_cell", "abandon"] {
            assert!(!layout_label_allowed(label));
        }
    }

    #[test]
    fn keep_ligatures_whole() {
        // "1 ﬁt." decoded as "1 fit."
        let edges = [0, 1, 2, 4, 5, 6];
        assert_eq!(glyph_range(&edges, 2..5), Some(2..4));
        assert_eq!(glyph_range(&edges, 3..5), None);
        assert_eq!(glyph_range(&edges, 2..3), None);
    }

    #[test]
    fn protect_title_only() {
        for (line, title) in [
            ("Figure 12. Port status ........... 37", "Port status"),
            (
                "Table 4. Clock configuration ........... 12",
                "Clock configuration",
            ),
            ("Fig. 1: Pins ........... 5", "Pins"),
            ("2.1.3 Orchard . . . . . . . . . . 45", "Orchard"),
            ("A Introduction ············ iv", "Introduction"),
            ("4 标题\u{2009}.................... 8", "标题"),
        ] {
            let r = title_span(line, false).unwrap();
            assert_eq!(
                line.chars().skip(r.start).take(r.len()).collect::<String>(),
                title
            );
        }
        assert!(title_span("Harbors....................", true).is_some());
    }

    #[test]
    fn only_preserve_anchored_list_captions() {
        assert!(list_with_anchor(
            "Figure 13. Using the PVD to monitor VDD . . . . . . . . . . 18"
        ));
        assert!(list_with_anchor("Figure 7. Clock tree ........... iv"));
        assert!(!list_with_anchor("Figure 13. A normal caption."));
        assert!(!list_with_anchor("Table 2. A ........... continuation"));
        assert!(!list_with_anchor("Body ............... 18"));
    }

    #[test]
    fn reject_ambiguous_text() {
        for line in [
            "Body ... 42",
            "Body .....······ 42",
            "Title 123",
            "Title ....................",
            "Result = 1.2 .................... 3",
            "See [3] .................... 9",
            "Prefix .................... IIII",
            "Text .................... end",
        ] {
            assert_eq!(title_span(line, false), None);
        }
    }
}
