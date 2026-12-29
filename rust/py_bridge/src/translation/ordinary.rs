//! Ordinary paragraph translation over `StylesAndFormulasIrDocument -> TranslationIrDocument`.
use crate::{
    callbacks::{self, CancelFlag, ProgressError, PythonProgress, PythonService, Recorder},
    font_mapper::FontMapperHandle,
    translation_service::TranslatorPoolPair,
};
use babeldoc_ir::{
    BoundingBox, CharacterStyle, FormulaPool, GraphicOp, GraphicOpPool, GraphicState,
    GraphicStatePool, IneligibleReason, ParagraphId, ParagraphOrigin, PassthroughReason,
    RenderScope, SkipTranslationReason, StyleId, StylePool, StylesAndFormulasCharacter,
    StylesAndFormulasIrDocument, StylesAndFormulasIrPage, StylesAndFormulasParagraph,
    StylesAndFormulasParagraphContent, TranslationCharacter, TranslationIrDocument,
    TranslationParagraph, TranslationParagraphContent, TranslationPath,
    TranslationStyledUnicodeText, UnicodeDecodeStatus, XobjId, graphic_states_equivalent,
    push_graphic_ops,
};
use babeldoc_pipeline_stages::translation::ordinary::{
    self as stage, PlaceholderRegex, build_content_filter_hint_paragraph,
    build_passthrough_outcome, build_skipped_translation_outcome, build_translated_outcome,
    classify_passthrough_reason,
};
use babeldoc_pipeline_stages::translation::paragraph_helpers::is_pure_numeric_text;
use babeldoc_pipeline_stages::translation::python_semantics::python_isspace;
use babeldoc_pipeline_stages::{ProgressReporter, font_mapper::SourceFontStyle};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::sync::oneshot;

pub(crate) struct RegexService<'py> {
    pub(crate) service: Bound<'py, PyAny>,
}

pub(crate) fn title_hint_text(unicode: Option<String>) -> String {
    unicode.unwrap_or_else(|| "None".into())
}

fn initialize_first_title(
    first: &mut Option<(String, String)>,
    recent: &mut Option<(String, String)>,
    snapshot: babeldoc_pipeline_stages::runtime::shared_context::TitleContextSnapshot,
) -> Option<babeldoc_pipeline_stages::runtime::shared_context::TitleContextSnapshot> {
    if first.is_some() {
        return None;
    }
    let title = (
        snapshot.debug_id.clone().unwrap_or_default(),
        title_hint_text(snapshot.unicode.clone()),
    );
    *first = Some(title.clone());
    *recent = Some(title);
    Some(snapshot)
}

impl stage::PlaceholderRegex for RegexService<'_> {
    type Error = PyErr;

    fn compile(&mut self, pattern: &str, ignore_case: bool) -> PyResult<u64> {
        let flags = if ignore_case { 2 } else { 0 };
        self.service
            .call_method1("regex_compile", (pattern, flags))?
            .extract()
    }

    fn matches(&mut self, pattern: u64, text: &str) -> PyResult<bool> {
        Ok(!self
            .service
            .call_method1("regex_match", (pattern, text))?
            .is_none())
    }

    fn find_all(&mut self, pattern: u64, text: &str) -> PyResult<Vec<stage::RegexMatch>> {
        let values = self
            .service
            .call_method1("regex_finditer", (pattern, text))?;
        values
            .try_iter()?
            .map(|item| {
                let item = item?;
                let spans = item
                    .try_iter()?
                    .map(|span| {
                        let span = span?.cast_into::<PyTuple>()?;
                        let start = span.get_item(0)?.extract::<i64>()?;
                        let end = span.get_item(1)?.extract::<i64>()?;
                        Ok(if start < 0 || end < 0 {
                            None
                        } else {
                            Some((start as usize, end as usize))
                        })
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                let Some((start, end)) = spans.first().and_then(|span| *span) else {
                    return Err(PyTypeError::new_err(
                        "Python regex returned no group zero span",
                    ));
                };
                let full = text.chars().skip(start).take(end - start).collect();
                Ok(stage::RegexMatch {
                    full,
                    start,
                    end,
                    groups: spans.into_iter().skip(1).collect(),
                })
            })
            .collect()
    }
}

fn placeholder_result(
    service: &Bound<'_, PyAny>,
    method: &str,
    id: &str,
) -> PyResult<(String, String)> {
    let value = service.call_method1(method, (id,))?;
    if let Ok(tuple) = value.cast::<PyTuple>() {
        Ok((tuple.get_item(0)?.extract()?, tuple.get_item(1)?.extract()?))
    } else {
        let token = value.extract::<String>()?;
        let pattern: String = service
            .py()
            .import("re")?
            .call_method1("escape", (&token,))?
            .extract()?;
        Ok((token, pattern))
    }
}

pub(crate) fn legacy_pattern(service: &Bound<'_, PyAny>, method: &str) -> PyResult<String> {
    let value = service.call_method1(method, (r"\d+",))?;
    if let Ok(tuple) = value.cast::<PyTuple>() {
        tuple.get_item(1)?.extract()
    } else {
        let template = value.extract::<String>()?;
        if template.chars().nth(1).is_none() {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "string index out of range",
            ));
        }
        let re = service.py().import("re")?;
        let escaped_template: String = re.call_method1("escape", (&template,))?.extract()?;
        let escaped_id: String = re.call_method1("escape", (r"\d+",))?.extract()?;
        Ok(escaped_template.replacen(&escaped_id, r"\d+", 1))
    }
}

fn char_decode_text(decode: &UnicodeDecodeStatus) -> String {
    match decode {
        UnicodeDecodeStatus::Decoded { text } => text.clone(),
        UnicodeDecodeStatus::FallbackCid { cid } => format!("(cid:{cid})"),
    }
}

fn sf_char_text(ch: &StylesAndFormulasCharacter) -> String {
    match ch.payload() {
        babeldoc_ir::StylesAndFormulasCharacterPayload::SourceGlyph { decode, .. } => {
            char_decode_text(decode)
        }
        babeldoc_ir::StylesAndFormulasCharacterPayload::SyntheticSpace { .. } => " ".to_owned(),
    }
}

pub(crate) fn character_text(values: &[StylesAndFormulasCharacter]) -> String {
    let parts = character_fragments(values);
    compose_input_text(&parts)
}

fn raw_character_text(characters: &[StylesAndFormulasCharacter]) -> String {
    characters
        .iter()
        .map(sf_char_text)
        .collect::<Vec<_>>()
        .concat()
}

fn paragraph_unicode(paragraph: &StylesAndFormulasParagraph, formulas: &FormulaPool) -> String {
    let mut parts = Vec::new();
    for composition in paragraph.content() {
        match composition {
            StylesAndFormulasParagraphContent::StyledSourceText { value } => {
                parts.extend(character_fragments(value.characters()));
            }
            StylesAndFormulasParagraphContent::Formula { id } => {
                if let Some(formula) = formulas.try_get(*id) {
                    parts.extend(character_fragments(&formula.characters));
                }
            }
        }
    }
    compose_input_text(&parts)
}

fn graphic_state_equivalent(
    left: &GraphicState,
    right: &GraphicState,
    graphic_ops: &GraphicOpPool,
) -> PyResult<bool> {
    graphic_states_equivalent(left, right, graphic_ops).map_err(access)
}

#[allow(clippy::too_many_arguments)]
fn style_matches(
    left: Option<StyleId>,
    right: Option<StyleId>,
    styles: &StylePool,
    graphic_states: &GraphicStatePool,
    graphic_ops: &GraphicOpPool,
    except_size: bool,
    except_font: bool,
    mapper: &FontMapperHandle,
    font_styles: &HashMap<String, SourceFontStyle>,
) -> PyResult<bool> {
    let (Some(left_id_ref), Some(right_id_ref)) = (left, right) else {
        return Ok(left.is_none() && right.is_none());
    };
    let left_style = styles.get(left_id_ref);
    let right_style = styles.get(right_id_ref);
    let left_key = left_style.font_key.as_ref();
    let right_key = right_style.font_key.as_ref();
    let left_size = left_style.font_size.unwrap_or_default();
    let right_size = right_style.font_size.unwrap_or_default();
    let same_graphic = graphic_state_equivalent(
        graphic_states.get(left_style.graphic_state),
        graphic_states.get(right_style.graphic_state),
        graphic_ops,
    )?;
    let size_match = if except_size {
        let ratio = (left_size / right_size).abs();
        0.7 < ratio && ratio < 1.3
    } else {
        (left_size - right_size).abs() < 0.02
    };
    let font_match = if except_font {
        let source = |id: Option<&String>| {
            id.and_then(|id| font_styles.get(id).copied())
                .unwrap_or_default()
        };
        let left_mapped = mapper.mapped_font_id(
            source(left_key).bold,
            source(left_key).italic,
            source(left_key).monospaced,
            source(left_key).serif,
            '1',
        );
        let right_mapped = mapper.mapped_font_id(
            source(right_key).bold,
            source(right_key).italic,
            source(right_key).monospaced,
            source(right_key).serif,
            '1',
        );
        left_mapped.is_some() && left_mapped == right_mapped
    } else {
        left_key == right_key
    };
    Ok(font_match && size_match && same_graphic)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FontStyleLookupError {
    MissingId,
    MissingKey(String),
}

fn require_font_style(
    font_styles: &HashMap<String, SourceFontStyle>,
    font_id: Option<&str>,
) -> Result<SourceFontStyle, FontStyleLookupError> {
    let Some(font_id) = font_id else {
        return Err(FontStyleLookupError::MissingId);
    };
    font_styles
        .get(font_id)
        .copied()
        .ok_or_else(|| FontStyleLookupError::MissingKey(font_id.to_owned()))
}

fn require_rich_font_styles(
    page: &StylesAndFormulasIrPage,
    font_styles: &HashMap<String, SourceFontStyle>,
    composition_style: StyleId,
    paragraph_style: Option<StyleId>,
) -> Result<(), FontStyleLookupError> {
    for style_id in [Some(composition_style), paragraph_style]
        .into_iter()
        .flatten()
    {
        let font_key = page.styles().get(style_id).font_key.as_deref();
        require_font_style(font_styles, font_key)?;
    }
    Ok(())
}

impl FontStyleLookupError {
    pub(crate) fn key_error_message(&self) -> String {
        match self {
            Self::MissingId => "None".into(),
            Self::MissingKey(font_id) => python_string_repr(font_id),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_input(
    paragraph: &StylesAndFormulasParagraph,
    page: &StylesAndFormulasIrPage,
    document: &StylesAndFormulasIrDocument,
    service: &Bound<'_, PyAny>,
    regex: &mut RegexService<'_>,
    patterns: &stage::PlaceholderPatterns,
    allow_rich: bool,
    mapper: &FontMapperHandle,
    font_styles: &HashMap<String, SourceFontStyle>,
    unicode_override: Option<&str>,
    deferred_missing_font_style: &mut Option<FontStyleLookupError>,
    ineligible_reason: &mut Option<IneligibleReason>,
) -> PyResult<Option<stage::TranslateInput>> {
    if let Some(reason) =
        babeldoc_pipeline_stages::translation::paragraph_helpers::toc_preservation_reason(paragraph)
    {
        *ineligible_reason = Some(reason);
        return Ok(None);
    }
    let content = paragraph.content();
    let composition_len = content.len();
    if composition_len == 0 {
        *ineligible_reason = Some(IneligibleReason::EmptyComposition);
        return Ok(None);
    }
    let unicode = unicode_override
        .map(str::to_owned)
        .or_else(|| paragraph.unicode().clone())
        .unwrap_or_default();
    if is_pure_numeric_text(&unicode) {
        *ineligible_reason = Some(IneligibleReason::PureNumeric);
        return Ok(None);
    }
    let formula_only = content
        .iter()
        .all(|item| matches!(item, StylesAndFormulasParagraphContent::Formula { .. }));
    if formula_only || (!unicode.is_empty() && python_isspace(&unicode)) {
        *ineligible_reason = Some(if composition_len == 1 && formula_only {
            IneligibleReason::SingleFormulaOrUnicode
        } else {
            IneligibleReason::FormulaOrWhitespaceOnly
        });
        return Ok(None);
    }
    let originals =
        stage::original_placeholder_tokens(regex, patterns, &unicode).map_err(access)?;
    if originals.is_empty()
        && let Some((span, text)) = babeldoc_pipeline_stages::stages::toc::title(paragraph, page)
    {
        if allow_rich {
            let paragraph_style = *paragraph.style();
            for composition in content {
                if let StylesAndFormulasParagraphContent::StyledSourceText { value } = composition
                    && let Err(error) =
                        require_rich_font_styles(page, font_styles, *value.style(), paragraph_style)
                {
                    deferred_missing_font_style.get_or_insert(error);
                    return Ok(None);
                }
            }
        }
        return Ok(Some(stage::TranslateInput {
            toc_title: Some(span),
            text,
            placeholders: vec![],
            original_tokens: originals,
        }));
    }
    if babeldoc_pipeline_stages::stages::toc::preserve_list_entry(paragraph) {
        *ineligible_reason = Some(IneligibleReason::UnresolvedToc);
        return Ok(None);
    }
    if composition_len == 1 {
        match &content[0] {
            StylesAndFormulasParagraphContent::StyledSourceText { .. } => {
                return Ok(Some(stage::TranslateInput {
                    toc_title: None,
                    text: unicode,
                    placeholders: vec![],
                    original_tokens: originals,
                }));
            }
            StylesAndFormulasParagraphContent::Formula { .. } => {
                *ineligible_reason = Some(IneligibleReason::SingleFormulaOrUnicode);
                return Ok(None);
            }
        }
    }

    let mut parts = Vec::new();
    let mut placeholders = Vec::new();
    let mut next_id = 1i64;
    for (index, composition) in content.iter().enumerate() {
        match composition {
            StylesAndFormulasParagraphContent::Formula { id } => {
                let formula = page.formulas().get(*id);
                let cid_count = formula
                    .characters
                    .iter()
                    .filter(|ch| is_cid_placeholder(&sf_char_text(ch)))
                    .count();
                let hint_source = cid_count as f64 <= formula.characters.len() as f64 * 0.8;
                let source_chars = character_text(&formula.characters);
                let placeholder = stage::formula_placeholder(
                    regex,
                    &unicode,
                    next_id,
                    index,
                    |id| placeholder_result(service, "get_formular_placeholder", &id.to_string()),
                    source_chars,
                    hint_source,
                )
                .map_err(access)?;
                next_id = placeholder.id + 1;
                parts.push(InputTextPart::Text(placeholder.token.clone()));
                placeholders.push(stage::InputPlaceholder::Formula(placeholder));
            }
            StylesAndFormulasParagraphContent::StyledSourceText { value } => {
                let source_text = raw_character_text(value.characters());
                let composition_style = *value.style();
                let paragraph_style = *paragraph.style();
                if allow_rich
                    && let Err(error) = require_rich_font_styles(
                        page,
                        font_styles,
                        composition_style,
                        paragraph_style,
                    )
                {
                    deferred_missing_font_style.get_or_insert(error);
                    return Ok(None);
                }
                let equivalent = style_matches(
                    Some(composition_style),
                    paragraph_style,
                    page.styles(),
                    document.graphic_states(),
                    document.graphic_ops(),
                    false,
                    false,
                    mapper,
                    font_styles,
                )? || style_matches(
                    Some(composition_style),
                    paragraph_style,
                    page.styles(),
                    document.graphic_states(),
                    document.graphic_ops(),
                    true,
                    false,
                    mapper,
                    font_styles,
                )? || style_matches(
                    Some(composition_style),
                    paragraph_style,
                    page.styles(),
                    document.graphic_states(),
                    document.graphic_ops(),
                    false,
                    true,
                    mapper,
                    font_styles,
                )?;
                if allow_rich && !equivalent {
                    let _ = placeholder_result(
                        service,
                        "get_rich_text_left_placeholder",
                        &next_id.to_string(),
                    )?;
                    let _ = placeholder_result(
                        service,
                        "get_rich_text_right_placeholder",
                        &next_id.to_string(),
                    )?;
                    let placeholder = stage::rich_placeholder(
                        regex,
                        &unicode,
                        next_id,
                        index,
                        |id| {
                            let (left, left_pattern) = placeholder_result(
                                service,
                                "get_rich_text_left_placeholder",
                                &id.to_string(),
                            )?;
                            let (right, right_pattern) = placeholder_result(
                                service,
                                "get_rich_text_right_placeholder",
                                &id.to_string(),
                            )?;
                            Ok((left, right, left_pattern, right_pattern))
                        },
                        source_text,
                    )
                    .map_err(access)?;
                    next_id = placeholder.id + 2;
                    parts.push(InputTextPart::Text(placeholder.left.clone()));
                    parts.extend(character_fragments(value.characters()));
                    parts.push(InputTextPart::Text(placeholder.right.clone()));
                    placeholders.push(stage::InputPlaceholder::Rich(placeholder));
                } else {
                    parts.extend(character_fragments(value.characters()));
                }
            }
        }
        if placeholders.len() > 40 && allow_rich {
            return build_input(
                paragraph,
                page,
                document,
                service,
                regex,
                patterns,
                false,
                mapper,
                font_styles,
                unicode_override,
                deferred_missing_font_style,
                ineligible_reason,
            );
        }
    }
    let translated =
        stage::prepare_translated_text(&[compose_input_text(&parts)], placeholders, originals);
    Ok(Some(translated))
}

fn is_cid_placeholder(value: &str) -> bool {
    let Some(digits) = value
        .strip_prefix("(cid:")
        .and_then(|s| s.strip_suffix(')'))
    else {
        return false;
    };
    !digits.is_empty() && digits.chars().all(|ch| ch.to_digit(10).is_some())
}

fn python_string_repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut result = String::with_capacity(value.len() + 2);
    result.push(quote);
    for ch in value.chars() {
        match ch {
            '\\' => result.push_str("\\\\"),
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            ch if ch == quote => {
                result.push('\\');
                result.push(ch);
            }
            ch if ch.is_control() || ('\u{e000}'..='\u{f8ff}').contains(&ch) => {
                result.push_str(&format!("\\u{:04x}", ch as u32));
            }
            ch => result.push(ch),
        }
    }
    result.push(quote);
    result
}

pub(crate) fn formula_hint(input: &stage::TranslateInput) -> Option<String> {
    let entries = input
        .placeholders
        .iter()
        .filter_map(|placeholder| match placeholder {
            stage::InputPlaceholder::Formula(formula) if formula.hint_source => Some(format!(
                "{}: {}",
                python_string_repr(&formula.token),
                python_string_repr(&formula.source_chars)
            )),
            _ => None,
        })
        .collect::<Vec<_>>();
    (!entries.is_empty()).then(|| format!("{{{}}}", entries.join(", ")))
}

pub(crate) fn tracking_placeholders(
    input: &stage::TranslateInput,
) -> Vec<stage::PlaceholderRecord> {
    input
        .placeholders
        .iter()
        .map(|placeholder| match placeholder {
            stage::InputPlaceholder::Formula(formula) => stage::PlaceholderRecord::Formula {
                id: formula.id,
                text: formula.token.clone(),
                pattern: formula.pattern.clone(),
                chars: Some(formula.source_chars.clone()),
            },
            stage::InputPlaceholder::Rich(rich) => stage::PlaceholderRecord::RichText {
                id: rich.id,
                left: rich.left.clone(),
                right: rich.right.clone(),
                left_pattern: rich.left_pattern.clone(),
                right_pattern: rich.right_pattern.clone(),
                chars: Some(rich.source_text.clone()),
            },
        })
        .collect()
}

pub(crate) fn access(error: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

pub(crate) fn sf_char_to_tr_char(ch: StylesAndFormulasCharacter) -> TranslationCharacter {
    let payload = ch.payload().clone().into_translation();
    ch.into_translation(payload)
}

pub(crate) fn sf_content_to_tr_content(
    content: Vec<StylesAndFormulasParagraphContent>,
) -> Vec<TranslationParagraphContent> {
    content
        .into_iter()
        .map(|item| match item {
            StylesAndFormulasParagraphContent::Formula { id } => {
                TranslationParagraphContent::Formula { id }
            }
            StylesAndFormulasParagraphContent::StyledSourceText { mut value } => {
                let chars = std::mem::take(value.characters_mut())
                    .into_iter()
                    .map(sf_char_to_tr_char)
                    .collect();
                TranslationParagraphContent::StyledSourceText {
                    value: value.into_translation(chars),
                }
            }
        })
        .collect()
}

pub(crate) fn build_translated_paragraph_content(
    source_content: &[StylesAndFormulasParagraphContent],
    paragraph_style: Option<StyleId>,
    parsed: Vec<stage::ParsedPart>,
) -> PyResult<Vec<TranslationParagraphContent>> {
    let mut compositions = Vec::with_capacity(parsed.len());
    for part in parsed {
        let composition = match part {
            stage::ParsedPart::Text(value) => TranslationParagraphContent::TranslatedText {
                value: TranslationStyledUnicodeText::new(paragraph_style, value),
            },
            stage::ParsedPart::Formula { composition_index } => {
                let Some(StylesAndFormulasParagraphContent::Formula { id }) =
                    source_content.get(composition_index)
                else {
                    return Err(PyRuntimeError::new_err(
                        "formula placeholder source disappeared",
                    ));
                };
                TranslationParagraphContent::Formula { id: *id }
            }
            stage::ParsedPart::Rich {
                composition_index,
                text: value,
                matches_source,
            } => {
                let Some(StylesAndFormulasParagraphContent::StyledSourceText { value: rich }) =
                    source_content.get(composition_index)
                else {
                    return Err(PyRuntimeError::new_err(
                        "rich placeholder source disappeared",
                    ));
                };
                if !matches_source {
                    TranslationParagraphContent::TranslatedText {
                        value: TranslationStyledUnicodeText::new(Some(*rich.style()), value),
                    }
                } else {
                    let chars = rich.characters().iter().cloned().map(sf_char_to_tr_char).collect();
                    TranslationParagraphContent::StyledSourceText {
                        value: rich.clone().into_translation(chars),
                    }
                }
            }
        };
        compositions.push(composition);
    }
    Ok(compositions)
}

pub(crate) struct BuiltParagraphOutput {
    pub(crate) content: Vec<TranslationParagraphContent>,
    pub(crate) normalized_text: String,
    pub(crate) full_match: bool,
    pub(crate) removed: Vec<(String, usize)>,
}

pub(crate) fn response_matches_input(response: &str, input: &str) -> bool {
    stage::normalize_response_punctuation(response) == stage::normalize_response_punctuation(input)
}

pub(crate) fn parse_and_build_llm_output(
    source_content: &[StylesAndFormulasParagraphContent],
    paragraph_style: Option<StyleId>,
    input: &stage::TranslateInput,
    output: &str,
    regex_service: &Bound<'_, PyAny>,
    hallucination_ids: &[u64],
) -> PyResult<BuiltParagraphOutput> {
    let text = stage::normalize_response_punctuation(output);
    let mut regex = RegexService {
        service: regex_service.clone(),
    };
    let mut removed = Vec::new();
    let (parsed, full_match) =
        stage::parse_output(&mut regex, input, &text, hallucination_ids, &mut removed)?;
    let content = build_translated_paragraph_content(source_content, paragraph_style, parsed)?;
    let content = if let Some(span) = &input.toc_title {
        babeldoc_pipeline_stages::stages::toc::restore(source_content, span, content)
            .map_err(access)?
    } else {
        content
    };
    Ok(BuiltParagraphOutput {
        content,
        normalized_text: text,
        full_match,
        removed,
    })
}

fn add_page_font_styles(
    styles: &mut HashMap<String, SourceFontStyle>,
    font_ids: &[babeldoc_ir::FontId],
    font_pool: &babeldoc_ir::FontPool,
) {
    for fid in font_ids {
        let font = font_pool.get(*fid);
        styles.insert(
            font.source_key.clone(),
            SourceFontStyle {
                bold: font.style_flags.bold.unwrap_or(false),
                italic: font.style_flags.italic.unwrap_or(false),
                monospaced: font.style_flags.monospace.unwrap_or(false),
                serif: font.style_flags.serif.unwrap_or(false),
            },
        );
    }
}

pub(crate) type FontStyles = HashMap<String, SourceFontStyle>;

#[derive(Clone, Default)]
pub(crate) struct PageFontMaps {
    pub(crate) fonts: FontStyles,
    pub(crate) xobjects: HashMap<Option<i64>, FontStyles>,
}

impl PageFontMaps {
    pub(crate) fn for_xobject(&self, xobj_id: Option<i64>) -> &FontStyles {
        self.xobjects.get(&xobj_id).unwrap_or(&self.fonts)
    }
}

pub(crate) fn merge_cross_page_font_maps(curr: &PageFontMaps, next: &PageFontMaps) -> PageFontMaps {
    let mut merged = curr.clone();
    merged.fonts.extend(next.fonts.clone());
    merged.xobjects.extend(next.xobjects.clone());
    merged
}

fn scope_xobj_id(scope: &RenderScope) -> Option<i64> {
    match scope {
        RenderScope::PageMainStream => None,
        RenderScope::FormXobject { xobj_id } => Some(i64::from(xobj_id.0)),
    }
}

fn xobject_matches_scope(xobj_id: XobjId, scope: &RenderScope) -> bool {
    match scope {
        RenderScope::PageMainStream => xobj_id == XobjId(0),
        RenderScope::FormXobject { xobj_id: target } => xobj_id == *target,
    }
}

fn page_font_maps_for(
    document: &StylesAndFormulasIrDocument,
    page_index: usize,
    needed_xobjects: &HashSet<Option<i64>>,
) -> PageFontMaps {
    let page = &document.pages()[page_index];
    let mut fonts = HashMap::new();
    add_page_font_styles(&mut fonts, page.fonts(), document.fonts());
    let mut xobjects = HashMap::new();
    for xobject in page.xobjects() {
        let id = if *xobject.xobj_id() == XobjId(0) {
            None
        } else {
            Some(i64::from(xobject.xobj_id().0))
        };
        if !needed_xobjects.contains(&id) {
            continue;
        }
        let mut xobject_fonts = fonts.clone();
        add_page_font_styles(&mut xobject_fonts, xobject.fonts(), document.fonts());
        xobjects.insert(id, xobject_fonts);
    }
    PageFontMaps { fonts, xobjects }
}

/// Rebuild only inputs selected for cross-page LLM batches with the same
/// current-then-next page font maps that Python 0.6.4 passes to the batch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rebuild_cross_page_inputs(
    document: &StylesAndFormulasIrDocument,
    jobs: &mut [Job],
    pairs: &[[(usize, usize); 2]],
    service: &Bound<'_, PyAny>,
    regex: &mut RegexService<'_>,
    patterns: &stage::PlaceholderPatterns,
    allow_rich: bool,
    mapper: &FontMapperHandle,
) -> PyResult<()> {
    if pairs.is_empty() {
        return Ok(());
    }

    let job_indices = jobs
        .iter()
        .enumerate()
        .map(|(index, job)| ((job.page, job.paragraph), index))
        .collect::<HashMap<_, _>>();

    for pair in pairs {
        let mut needed_xobjects = HashSet::new();
        for (page_index, paragraph_index) in pair {
            let paragraph = &document.pages()[*page_index].paragraphs()[*paragraph_index];
            needed_xobjects.insert(scope_xobj_id(paragraph.scope()));
        }
        let current = page_font_maps_for(document, pair[0].0, &needed_xobjects);
        let next = page_font_maps_for(document, pair[1].0, &needed_xobjects);
        let merged = merge_cross_page_font_maps(&current, &next);

        for (page_index, paragraph_index) in pair {
            let page = &document.pages()[*page_index];
            let paragraph = &page.paragraphs()[*paragraph_index];
            let is_vertical = *paragraph.vertical();
            let Some(index) = job_indices.get(&(*page_index, *paragraph_index)) else {
                continue;
            };
            let xobj_id = scope_xobj_id(paragraph.scope());
            let font_styles = merged.for_xobject(xobj_id);
            let unicode = paragraph.unicode().clone();
            let tracker_unicode = jobs[*index].tracker_unicode.clone();
            let mut deferred_missing_font_style = None;
            let mut deferred_ineligible = None;
            let mut deferred_fallback_font_style = None;
            let mut deferred_fallback_ineligible = None;
            let para_allow_rich = allow_rich
                && *paragraph.ocr_state() != babeldoc_ir::ParagraphOcrState::BackgroundOcr;
            rebuild_job_inputs(&mut jobs[*index], is_vertical, || {
                let input = build_input(
                    paragraph,
                    page,
                    document,
                    service,
                    regex,
                    patterns,
                    para_allow_rich,
                    mapper,
                    font_styles,
                    unicode.as_deref(),
                    &mut deferred_missing_font_style,
                    &mut deferred_ineligible,
                )?;
                let fallback_input = build_input(
                    paragraph,
                    page,
                    document,
                    service,
                    regex,
                    patterns,
                    para_allow_rich,
                    mapper,
                    font_styles,
                    Some(&tracker_unicode),
                    &mut deferred_fallback_font_style,
                    &mut deferred_fallback_ineligible,
                )?;
                Ok((
                    input,
                    fallback_input,
                    deferred_missing_font_style,
                    deferred_fallback_font_style,
                    deferred_ineligible,
                ))
            })?;
        }
    }
    Ok(())
}

#[derive(Clone)]
pub(crate) struct Job {
    pub(crate) page: usize,
    pub(crate) paragraph: usize,
    pub(crate) debug_id: Option<String>,
    pub(crate) text: String,
    pub(crate) tracker_unicode: String,
    pub(crate) vertical: bool,
    pub(crate) unicode_present: bool,
    pub(crate) layout_label: Option<String>,
    pub(crate) cid: bool,
    pub(crate) pure_numeric: bool,
    pub(crate) placeholder_only: bool,
    pub(crate) invisible_metadata: bool,
    pub(crate) box_y2: Option<f64>,
    pub(crate) title_paragraph: bool,
    pub(crate) token_count: usize,
    pub(crate) title: Option<(String, String)>,
    pub(crate) local_title: Option<(String, String)>,
    pub(crate) eligible: bool,
    pub(crate) input: Option<stage::TranslateInput>,
    pub(crate) fallback_input: Option<stage::TranslateInput>,
    pub(crate) missing_font_style: Option<FontStyleLookupError>,
    pub(crate) fallback_missing_font_style: Option<FontStyleLookupError>,
    pub(crate) ineligible_reason: Option<IneligibleReason>,
}

fn rebuild_job_inputs(
    job: &mut Job,
    vertical: bool,
    build: impl FnOnce() -> PyResult<(
        Option<stage::TranslateInput>,
        Option<stage::TranslateInput>,
        Option<FontStyleLookupError>,
        Option<FontStyleLookupError>,
        Option<IneligibleReason>,
    )>,
) -> PyResult<()> {
    if vertical || job.vertical {
        job.eligible = false;
        job.input = None;
        job.fallback_input = None;
        job.missing_font_style = None;
        job.fallback_missing_font_style = None;
        job.ineligible_reason = Some(IneligibleReason::VerticalText);
        return Ok(());
    }
    let (input, fallback_input, missing_font_style, fallback_missing_font_style, ineligible_reason) =
        build()?;
    job.eligible = input.is_some();
    job.input = input;
    job.fallback_input = fallback_input;
    job.missing_font_style = missing_font_style;
    job.fallback_missing_font_style = fallback_missing_font_style;
    job.ineligible_reason = ineligible_reason;
    Ok(())
}

#[derive(Clone)]
enum InputTextPart {
    Character {
        text: String,
        coords: Option<(f64, f64, f64, f64)>,
    },
    Text(String),
}

fn character_fragments(characters: &[StylesAndFormulasCharacter]) -> Vec<InputTextPart> {
    characters
        .iter()
        .map(|character| {
            let b = character.bounding_box();
            InputTextPart::Character {
                text: sf_char_text(character),
                coords: Some((b.x, b.y, b.x2, b.y2)),
            }
        })
        .collect()
}

fn python_whitespace(ch: char) -> bool {
    ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch)
}

fn normalize_character_text(text: &str) -> String {
    let normalized = babeldoc_pipeline_stages::shared::layout_helper::normalize_unicode_nfkc(text);
    let mut output = String::new();
    let mut in_space = false;
    for ch in normalized.chars() {
        if python_whitespace(ch) {
            if !in_space {
                output.push(' ');
            }
            in_space = true;
        } else {
            output.push(ch);
            in_space = false;
        }
    }
    output
}

fn compose_input_text(parts: &[InputTextPart]) -> String {
    let mut distances = parts
        .windows(2)
        .filter_map(|pair| match (&pair[0], &pair[1]) {
            (
                InputTextPart::Character {
                    coords: Some((_, _, first_x2, _)),
                    ..
                },
                InputTextPart::Character {
                    coords: Some((second_x, _, _, _)),
                    ..
                },
            ) => {
                let distance = second_x - first_x2;
                (distance > 1.0).then_some(distance)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    distances.sort_by(f64::total_cmp);
    distances.dedup_by(|left, right| left == right);
    let median = match distances.as_slice() {
        [] => 1.0,
        [only] => *only,
        many => many[1],
    };
    let mut output = String::new();
    for (index, part) in parts.iter().enumerate() {
        match part {
            InputTextPart::Text(text) => output.push_str(text),
            InputTextPart::Character { text, coords } => {
                output.push_str(&normalize_character_text(text));
                if text == " " {
                    continue;
                }
                if let (
                    Some((x, y, x2, y2)),
                    Some(InputTextPart::Character {
                        coords: Some((next_x, next_y, next_x2, next_y2)),
                        ..
                    }),
                ) = (coords, parts.get(index + 1))
                {
                    let distance = next_x - x2;
                    let char_height = (y2 - y).max(next_y2 - next_y);
                    let char_width = (x2 - x).max(next_x2 - next_x);
                    let newline = *next_y2 < *y || *next_x2 < *x - char_width * 10.0;
                    let _ = char_height;
                    if distance >= median || newline {
                        output.push(' ');
                    }
                }
            }
        }
    }
    let normalized = babeldoc_pipeline_stages::shared::layout_helper::normalize_unicode_nfkc(&output);
    let mut collapsed = String::new();
    let mut in_space = false;
    for ch in normalized.chars() {
        if python_whitespace(ch) {
            if !in_space {
                collapsed.push(' ');
            }
            in_space = true;
        } else {
            collapsed.push(ch);
            in_space = false;
        }
    }
    babeldoc_pipeline_stages::translation::python_semantics::python_strip(&collapsed).to_owned()
}

fn origin_fields(origin: &ParagraphOrigin) -> (Option<String>, Option<String>, bool) {
    match origin {
        ParagraphOrigin::DocumentText {
            debug_id,
            raw_layout_label,
            ..
        } => {
            let debug_id = (!debug_id.0.is_empty()).then(|| debug_id.0.clone());
            let label = (!raw_layout_label.is_empty()).then(|| raw_layout_label.clone());
            let is_title = label.as_deref() == Some("title");
            (debug_id, label, is_title)
        }
        ParagraphOrigin::ContentFilterHint { .. } => (None, None, false),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collect(
    document: &StylesAndFormulasIrDocument,
    root: &babeldoc_pipeline_stages::runtime::shared_context::SharedContextRoot,
    service: &Bound<'_, PyAny>,
    regex: &mut RegexService<'_>,
    patterns: &stage::PlaceholderPatterns,
    allow_rich: bool,
    min_text_length: usize,
    llm_only_recent_title_admission: bool,
    mapper: &FontMapperHandle,
) -> PyResult<(Vec<Job>, Vec<usize>, usize)> {
    let mut jobs = Vec::new();
    let mut count = 0;
    let mut page_lengths = Vec::new();
    let mut first = root.first_paragraph().map(|title| {
        (
            title.debug_id.unwrap_or_default(),
            title_hint_text(title.unicode),
        )
    });
    let mut recent = root.recent_title_paragraph().map(|title| {
        (
            title.debug_id.unwrap_or_default(),
            title_hint_text(title.unicode),
        )
    });
    babeldoc_ir::known_wrong!(
        id = "H15",
        stage = "Translation",
        summary = "Matches literal layout_label == \"title\" in document order and updates SharedContextRoot first/recent title hints differently between ordinary and llm_only",
        stage2_note = "Scope document/local title hints uniformly via ParagraphLayoutRole::Title",
    );
    if first.is_none() {
        'find_first: for page in document.pages() {
            for paragraph in page.paragraphs() {
                if *paragraph.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
                    continue;
                }
                let (debug_id, label, is_title) = origin_fields(paragraph.origin());
                if is_title {
                    let snapshot =
                        babeldoc_pipeline_stages::runtime::shared_context::TitleContextSnapshot {
                            debug_id,
                            unicode: paragraph.unicode().clone(),
                            layout_label: label,
                        };
                    let title = (
                        snapshot.debug_id.clone().unwrap_or_default(),
                        title_hint_text(snapshot.unicode.clone()),
                    );
                    // The initial title belongs to the document root, not just
                    // this part's job builder. Later parts must retain it.
                    root.set_first_paragraph(Some(snapshot.clone()));
                    root.set_recent_title_paragraph(Some(snapshot));
                    first = Some(title.clone());
                    recent = Some(title);
                    break 'find_first;
                }
            }
        }
    }
    for (page_index, page) in document.pages().iter().enumerate() {
        let paragraph_len = page.paragraphs().len();
        page_lengths.push(paragraph_len);
        let mut font_styles = HashMap::new();
        add_page_font_styles(&mut font_styles, page.fonts(), document.fonts());
        for (paragraph_index, paragraph) in page.paragraphs().iter().enumerate() {
            count += 1;
            let unicode = paragraph.unicode().clone();
            let tracker_unicode = if unicode.is_some() {
                paragraph_unicode(paragraph, page.formulas())
            } else {
                String::new()
            };
            let vertical = *paragraph.vertical();
            let (debug_id, label, title_paragraph) = origin_fields(paragraph.origin());
            let box_y2 = paragraph.bounding_box().map(|b| b.y2);
            let invisible_metadata = *paragraph.ocr_state()
                == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip;
            let mut cid_count = 0usize;
            let mut cid_total = 0usize;
            let mut placeholder_only = unicode.as_deref().is_some_and(|text| !text.is_empty());
            let mut count_character = |ch: &StylesAndFormulasCharacter| {
                cid_total += 1;
                if is_cid_placeholder(&sf_char_text(ch)) {
                    cid_count += 1;
                }
            };
            for composition in paragraph.content() {
                match composition {
                    StylesAndFormulasParagraphContent::StyledSourceText { value } => {
                        for ch in value.characters() {
                            placeholder_only &= python_isspace(&sf_char_text(ch));
                            count_character(ch);
                        }
                    }
                    StylesAndFormulasParagraphContent::Formula { id } => {
                        for ch in &page.formulas().get(*id).characters {
                            count_character(ch);
                        }
                    }
                }
            }
            let cid = cid_count * 5 > cid_total * 4;
            let pure_numeric = unicode.as_deref().is_some_and(is_pure_numeric_text);
            if invisible_metadata {
                jobs.push(Job {
                    page: page_index,
                    paragraph: paragraph_index,
                    debug_id,
                    token_count: 0,
                    unicode_present: unicode.is_some(),
                    layout_label: label,
                    cid,
                    pure_numeric,
                    placeholder_only,
                    invisible_metadata: true,
                    box_y2,
                    title_paragraph,
                    text: unicode.unwrap_or_default(),
                    tracker_unicode,
                    vertical,
                    title: first.clone(),
                    local_title: recent.clone(),
                    eligible: false,
                    input: None,
                    fallback_input: None,
                    missing_font_style: None,
                    fallback_missing_font_style: None,
                    ineligible_reason: None,
                });
                continue;
            }
            let para_allow_rich = allow_rich
                && *paragraph.ocr_state() != babeldoc_ir::ParagraphOcrState::BackgroundOcr;
            let mut deferred_missing_font_style = None;
            let mut ineligible_reason = None;
            if title_paragraph && !llm_only_recent_title_admission {
                let title_id = debug_id.clone().unwrap_or_default();
                recent = Some((title_id.clone(), title_hint_text(unicode.clone())));
                root.set_recent_title_paragraph(Some(
                    babeldoc_pipeline_stages::runtime::shared_context::TitleContextSnapshot {
                        debug_id: Some(title_id),
                        unicode: unicode.clone(),
                        layout_label: label.clone(),
                    },
                ));
            }
            if first.is_none() && title_paragraph {
                let snapshot = babeldoc_pipeline_stages::runtime::shared_context::TitleContextSnapshot {
                    debug_id: debug_id.clone(),
                    unicode: unicode.clone(),
                    layout_label: label.clone(),
                };
                if let Some(first_snapshot) =
                    initialize_first_title(&mut first, &mut recent, snapshot)
                {
                    root.set_first_paragraph(Some(first_snapshot.clone()));
                    root.set_recent_title_paragraph(Some(first_snapshot));
                }
            }
            if let Some(text) = unicode.clone() {
                let (input, fallback_input, fallback_missing_font_style) = if vertical {
                    ineligible_reason = Some(IneligibleReason::VerticalText);
                    (None, None, None)
                } else {
                    let mut paragraph_font_styles = font_styles.clone();
                    for xobj in page.xobjects() {
                        if xobject_matches_scope(*xobj.xobj_id(), paragraph.scope()) {
                            add_page_font_styles(
                                &mut paragraph_font_styles,
                                xobj.fonts(),
                                document.fonts(),
                            );
                            break;
                        }
                    }
                    let input = build_input(
                        paragraph,
                        page,
                        document,
                        service,
                        regex,
                        patterns,
                        para_allow_rich,
                        mapper,
                        &paragraph_font_styles,
                        Some(&text),
                        &mut deferred_missing_font_style,
                        &mut ineligible_reason,
                    )?;
                    let mut deferred_fallback_font_style = None;
                    let mut ignored_fallback_reason = None;
                    let fallback_input = build_input(
                        paragraph,
                        page,
                        document,
                        service,
                        regex,
                        patterns,
                        para_allow_rich,
                        mapper,
                        &paragraph_font_styles,
                        Some(&tracker_unicode),
                        &mut deferred_fallback_font_style,
                        &mut ignored_fallback_reason,
                    )?;
                    (input, fallback_input, deferred_fallback_font_style)
                };
                let eligible = input.is_some();
                let passes_llm_filters = debug_id.is_some()
                    && text.chars().count() >= min_text_length
                    && !cid
                    && !pure_numeric
                    && !placeholder_only;
                let admitted = passes_llm_filters;
                if title_paragraph && llm_only_recent_title_admission && admitted {
                    recent = Some((debug_id.clone().unwrap_or_default(), text.clone()));
                    root.set_recent_title_paragraph(Some(
                        babeldoc_pipeline_stages::runtime::shared_context::TitleContextSnapshot {
                            debug_id: debug_id.clone(),
                            unicode: Some(text.clone()),
                            layout_label: label.clone(),
                        },
                    ));
                }
                jobs.push(Job {
                    page: page_index,
                    paragraph: paragraph_index,
                    debug_id,
                    token_count: babeldoc_pipeline_stages::translation::token_count::count_tokens(&text),
                    unicode_present: true,
                    layout_label: label,
                    cid,
                    pure_numeric,
                    placeholder_only,
                    invisible_metadata: false,
                    box_y2,
                    title_paragraph,
                    text,
                    tracker_unicode,
                    vertical,
                    title: first.clone(),
                    local_title: recent.clone(),
                    eligible,
                    input,
                    fallback_input,
                    missing_font_style: deferred_missing_font_style,
                    fallback_missing_font_style,
                    ineligible_reason,
                });
            } else {
                jobs.push(Job {
                    page: page_index,
                    paragraph: paragraph_index,
                    debug_id,
                    token_count: 0,
                    unicode_present: false,
                    layout_label: label,
                    cid,
                    pure_numeric: false,
                    placeholder_only,
                    invisible_metadata: false,
                    box_y2,
                    title_paragraph,
                    text: String::new(),
                    tracker_unicode: String::new(),
                    vertical,
                    title: first.clone(),
                    local_title: recent.clone(),
                    eligible: false,
                    input: None,
                    fallback_input: None,
                    missing_font_style: None,
                    fallback_missing_font_style: None,
                    ineligible_reason: Some(IneligibleReason::EmptyComposition),
                });
            }
        }
    }
    Ok((jobs, page_lengths, count))
}

#[allow(clippy::too_many_arguments)]
pub fn process(
    py: Python<'_>,
    mut document: StylesAndFormulasIrDocument,
    config: &Bound<'_, PyAny>,
    shared_context: &Bound<'_, PyAny>,
    mapper: &FontMapperHandle,
    dispatcher: Py<PyAny>,
    translator_service: Py<PyAny>,
    flag: CancelFlag,
    monitor: Py<PyAny>,
) -> PyResult<TranslationIrDocument> {
    let _native_font_mapper = &mapper.mapper;
    let root = crate::shared_context::root_from_handle(shared_context)?;
    let translator = translator_service.bind(py).clone();
    let supports_llm = translator
        .call_method0("probe_il_translator")?
        .extract::<bool>()?;
    let disable_rich = config
        .getattr("disable_rich_text_translate")?
        .extract::<bool>()?;
    let allow_rich = supports_llm && !disable_rich;
    let mut regex = RegexService {
        service: translator.clone(),
    };
    let formula_pattern = legacy_pattern(&translator, "get_formular_placeholder")?;
    let left_pattern = legacy_pattern(&translator, "get_rich_text_left_placeholder")?;
    let right_pattern = legacy_pattern(&translator, "get_rich_text_right_placeholder")?;
    let patterns = stage::PlaceholderPatterns {
        formula: formula_pattern,
        rich_left: left_pattern,
        rich_right: right_pattern,
    };
    let hallucination_ids = [
        regex.compile(&patterns.formula, true)?,
        regex.compile(&patterns.rich_left, true)?,
        regex.compile(&patterns.rich_right, true)?,
    ];
    let min_length = config.getattr("min_text_length")?.extract::<usize>()?;
    let (jobs, page_lengths, total) = collect(
        &document,
        &root,
        &translator,
        &mut regex,
        &patterns,
        allow_rich,
        min_length,
        false,
        mapper,
    )?;
    let workers = config
        .getattr("pool_max_workers")?
        .extract::<usize>()?
        .max(1);
    let lang_out = config.getattr("lang_out")?.extract::<String>()?;
    let custom_prompt = config
        .getattr("custom_system_prompt")
        .ok()
        .and_then(|v| v.extract::<String>().ok());
    let add_formula_hint = config
        .getattr("add_formula_placehold_hint")
        .and_then(|value| value.extract::<bool>())
        .unwrap_or(false);
    let auto_extract = config
        .getattr("auto_extract_glossary")?
        .extract::<bool>()
        .unwrap_or(false);
    let tracking_path = config
        .call_method1("get_working_file_path", ("translate_tracking.json",))?
        .str()?
        .to_str()?
        .to_owned();
    let write_tracking =
        config.getattr("debug")?.extract::<bool>()? || !config.getattr("working_dir")?.is_none();
    let glossaries = root.get_glossaries_for_translation(auto_extract);
    let roles = stage::role_block(custom_prompt.as_deref(), &lang_out);
    let regex_service_for_parse = translator_service.clone_ref(py);
    let recorder = Recorder::for_dispatcher(py, dispatcher.bind(py));
    let service = PythonService {
        dispatcher,
        recorder,
    };
    let pool = Arc::new(TranslatorPoolPair::new(
        service,
        stage::STAGE_NAME,
        workers,
        root,
    ));

    let mut job_meta: HashMap<(usize, usize), Job> = HashMap::new();
    for job in &jobs {
        job_meta.insert((job.page, job.paragraph), job.clone());
    }

    let (translated, tracking) = callbacks::run(py, workers, move |runtime, progress_run| {
        let progress = progress_run
            .start(
                monitor,
                stage::STAGE_NAME,
                total as u64,
                Duration::from_millis(30),
            )
            .map_err(ProgressError::into_python)?;
        let result = runtime.block_on(async {
            let mut tasks = tokio::task::JoinSet::new();
            let mut tracking = stage::TranslationTracking {
                page: page_lengths
                    .iter()
                    .map(|count| stage::PageTracking {
                        paragraph: vec![stage::ParagraphTracking::default(); *count],
                    })
                    .collect(),
            };
            let mut page_error = None;
            let mut current_page = None;
            let mut submitted = 0usize;
            let mut translated = Vec::new();
            let mut admitted_tracking = Vec::new();
            for job in jobs {
                if current_page != Some(job.page) {
                    current_page = Some(job.page);
                    if let Err(error) = flag.checkpoint() {
                        page_error = Some(error);
                        break;
                    }
                }
                let page = job.page;
                let slot = &mut tracking.page[page].paragraph[job.paragraph];
                if job.missing_font_style.is_some() {
                    progress.report(1, None).map_err(|e| e.into_python())?;
                    continue;
                }
                if !job.eligible {
                    progress.report(1, None).map_err(|e| e.into_python())?;
                    continue;
                }
                let input = job
                    .input
                    .as_ref()
                    .expect("eligible job has a translate input");
                if input.eligibility_chars(&job.text) < min_length {
                    slot.pdf_unicode = Some(job.text.clone());
                    slot.input = Some(input.text.clone());
                    slot.original_placeholders = input.original_tokens.clone();
                    slot.placeholders = tracking_placeholders(input);
                    progress.report(1, None).map_err(|e| e.into_python())?;
                    continue;
                }
                let admitted = Arc::new(AtomicBool::new(false));
                admitted_tracking.push((
                    job.page,
                    job.paragraph,
                    job.text.clone(),
                    input.text.clone(),
                    input.original_tokens.clone(),
                    tracking_placeholders(input),
                    Arc::clone(&admitted),
                ));
                slot.llm_translate_trackers
                    .push(stage::LlmTracking::default());
                if supports_llm {
                    let context = stage::context_block(
                        job.title
                            .as_ref()
                            .map(|(id, text)| (id.as_str(), text.as_str())),
                        job.local_title
                            .as_ref()
                            .map(|(id, text)| (id.as_str(), text.as_str())),
                        add_formula_hint
                            .then(|| formula_hint(input))
                            .flatten()
                            .as_deref(),
                    );
                    let prompt = stage::render_prompt(
                        &roles,
                        &lang_out,
                        &stage::glossary_block(&input.text, &glossaries),
                        &context,
                        &input.text,
                    );
                    if let Some(track) = slot.llm_translate_trackers.last_mut() {
                        track.input = prompt.clone();
                    }
                    let admitted = spawn_request(
                        &mut tasks,
                        Arc::clone(&pool),
                        job,
                        prompt,
                        true,
                        flag.clone(),
                        progress.clone(),
                        admitted,
                    );
                    submitted += 1;
                    if submitted <= workers {
                        let _ = admitted.await;
                    }
                    tokio::task::yield_now().await;
                } else {
                    let admitted = spawn_request(
                        &mut tasks,
                        Arc::clone(&pool),
                        job.clone(),
                        input.text.clone(),
                        false,
                        flag.clone(),
                        progress.clone(),
                        admitted,
                    );
                    submitted += 1;
                    if submitted <= workers {
                        let _ = admitted.await;
                    }
                    tokio::task::yield_now().await;
                }
            }
            while let Some(joined) = tasks.join_next().await {
                match joined {
                    Ok(Ok(Some((job, response, content_filter)))) => {
                        translated.push((job, response, content_filter))
                    }
                    Ok(Ok(None)) => continue,
                    Ok(Err(error)) => return Err(error),
                    Err(error) => return Err(PyRuntimeError::new_err(error.to_string())),
                }
            }
            for (page, paragraph, pdf_unicode, input, originals, placeholders, admitted) in
                admitted_tracking
            {
                if admitted.load(Ordering::Acquire) {
                    let slot = &mut tracking.page[page].paragraph[paragraph];
                    slot.pdf_unicode = Some(pdf_unicode);
                    slot.input = Some(input);
                    slot.original_placeholders = originals;
                    slot.placeholders = placeholders;
                }
            }
            if let Some(error) = page_error {
                return Err(error);
            }
            Ok((translated, tracking))
        });
        match result {
            Ok((translated, tracking)) => {
                progress.end(None).map_err(ProgressError::into_python)?;
                Ok((translated, tracking))
            }
            Err(error) => {
                let _ = progress.end(None);
                Err(error)
            }
        }
    })?;

    enum AppliedOutcome {
        ContentFilter,
        Response(PyResult<String>),
    }
    let mut response_by_id: HashMap<(usize, usize), AppliedOutcome> = HashMap::new();
    for (job, response, content_filter) in translated {
        response_by_id.insert(
            (job.page, job.paragraph),
            if content_filter {
                AppliedOutcome::ContentFilter
            } else {
                AppliedOutcome::Response(response)
            },
        );
    }

    let mut tracking = tracking;
    let mut graphic_ops = std::mem::take(document.graphic_ops_mut());
    let mut graphic_states = std::mem::take(document.graphic_states_mut());
    let sf_pages = std::mem::take(document.pages_mut());
    let mut tr_pages = Vec::with_capacity(sf_pages.len());

    for (page_idx, mut sf_page) in sf_pages.into_iter().enumerate() {
        let mut next_para_id = sf_page
            .paragraphs()
            .iter()
            .map(|p| p.id().0)
            .max()
            .map_or(0, |m| m + 1);
        let mut styles = sf_page.styles().clone();
        let src_paragraphs = std::mem::take(sf_page.paragraphs_mut());
        let mut out_paragraphs: Vec<TranslationParagraph> = Vec::with_capacity(src_paragraphs.len());
        let mut hint_paragraphs: Vec<TranslationParagraph> = Vec::new();

        for (para_idx, mut src_para) in src_paragraphs.into_iter().enumerate() {
            let key = (page_idx, para_idx);
            let job = job_meta.get(&key);
            match response_by_id.remove(&key) {
                Some(AppliedOutcome::ContentFilter) => {
                    let original_box = src_para.bounding_box().ok_or_else(|| {
                        PyRuntimeError::new_err("content-filtered paragraph has no box")
                    })?;
                    let hint_box = BoundingBox {
                        x: original_box.x,
                        y: original_box.y2,
                        x2: original_box.x2,
                        y2: original_box.y2 + 1.1,
                    };
                    let gs_id = push_graphic_ops(
                        &mut graphic_ops,
                        &mut graphic_states,
                        [GraphicOp::FillGray(0.8), GraphicOp::StrokeGray(0.8)],
                    );
                    let hint_style_id = styles.push(CharacterStyle {
                        graphic_state: gs_id,
                        font_key: Some("base".into()),
                        font_size: Some(1.0),
                    });
                    let hint_id = ParagraphId(next_para_id);
                    next_para_id += 1;
                    hint_paragraphs.push(build_content_filter_hint_paragraph(
                        hint_id,
                        *src_para.id(),
                        Some(hint_box),
                        hint_style_id,
                    ));
                    let outcome = build_passthrough_outcome(
                        src_para.content(),
                        PassthroughReason::Failed {
                            failure: babeldoc_ir::TranslationFailureKind::ContentFilter {
                                hint_paragraph_id: Some(hint_id),
                            },
                        },
                    );
                    let content = sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                    out_paragraphs.push(src_para.into_translation(content, Vec::new(), outcome));
                }
                Some(AppliedOutcome::Response(Ok(raw_text))) => {
                    let text = stage::normalize_response_punctuation(&raw_text);
                    if let Some(input) = job.and_then(|j| j.input.as_ref()) {
                        let translation_unchanged = response_matches_input(&text, &input.text);
                        let built = parse_and_build_llm_output(
                            src_para.content(),
                            *src_para.style(),
                            input,
                            &raw_text,
                            regex_service_for_parse.bind(py),
                            &hallucination_ids,
                        )?;
                        let placeholder_full_match = built.full_match;
                        let removed = built.removed;
                        let passthrough_reason = classify_passthrough_reason(
                            &built.content,
                            translation_unchanged,
                            TranslationPath::Ordinary,
                        );
                        if let Some(slot) = tracking
                            .page
                            .get_mut(page_idx)
                            .and_then(|p| p.paragraph.get_mut(para_idx))
                        {
                            slot.output = Some(text.clone());
                            slot.removed_hallucinated_placeholders = removed;
                            if let Some(last) = slot.llm_translate_trackers.last_mut() {
                                if supports_llm {
                                    last.output = text.clone();
                                }
                                last.placeholder_full_match =
                                    placeholder_full_match || translation_unchanged;
                            }
                        }
                        if let Some(reason) = passthrough_reason {
                            let outcome = build_passthrough_outcome(src_para.content(), reason);
                            let content =
                                sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                            out_paragraphs.push(src_para.into_translation(
                                content,
                                Vec::new(),
                                outcome,
                            ));
                        } else {
                            let outcome = build_translated_outcome(
                                src_para.content(),
                                &built.content,
                                TranslationPath::Ordinary,
                            );
                            let source_content =
                                sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                            let mut tr_para = src_para.into_translation(
                                built.content,
                                source_content,
                                outcome,
                            );
                            tr_para.set_unicode(Some(text));
                            out_paragraphs.push(tr_para);
                        }
                    } else {
                        let outcome = build_passthrough_outcome(
                            src_para.content(),
                            PassthroughReason::ReturnedUnchanged,
                        );
                        let content =
                            sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                        out_paragraphs.push(src_para.into_translation(
                            content,
                            Vec::new(),
                            outcome,
                        ));
                    }
                }
                Some(AppliedOutcome::Response(Err(err))) => {
                    let outcome = build_passthrough_outcome(
                        src_para.content(),
                        PassthroughReason::Failed {
                            failure: babeldoc_ir::TranslationFailureKind::TranslatorError {
                                path: TranslationPath::Ordinary,
                                error: err.to_string(),
                            },
                        },
                    );
                    let content = sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                    out_paragraphs.push(src_para.into_translation(content, Vec::new(), outcome));
                }
                None => {
                    if job.is_some_and(|j| j.invisible_metadata) {
                        let outcome = build_passthrough_outcome(
                            src_para.content(),
                            PassthroughReason::InvisibleMetadata,
                        );
                        let content =
                            sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                        out_paragraphs.push(src_para.into_translation(content, Vec::new(), outcome));
                        continue;
                    }
                    let skip_reason = if let Some(err) =
                        job.and_then(|j| j.missing_font_style.as_ref())
                    {
                        SkipTranslationReason::MissingFontStyle {
                            error: err.key_error_message(),
                        }
                    } else if let Some(reason) = job.and_then(|j| j.ineligible_reason.clone()) {
                        SkipTranslationReason::NotEligible { reason }
                    } else if let Some(input) = job.and_then(|j| j.input.as_ref()) {
                        SkipTranslationReason::NotEligible {
                            reason: IneligibleReason::BelowMinLength {
                                chars: input.eligibility_chars(src_para.unicode().as_deref().unwrap_or_default()),
                                min_length,
                            },
                        }
                    } else {
                        SkipTranslationReason::NotEligible {
                            reason: IneligibleReason::EmptyComposition,
                        }
                    };
                    let outcome =
                        build_skipped_translation_outcome(src_para.content(), skip_reason);
                    let content = sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                    out_paragraphs.push(src_para.into_translation(content, Vec::new(), outcome));
                }
            }
        }
        out_paragraphs.extend(hint_paragraphs);
        *sf_page.styles_mut() = styles;
        let xobjects = sf_page
            .xobjects()
            .iter()
            .cloned()
            .map(babeldoc_ir::StylesAndFormulasFormXobject::into_translation)
            .collect();
        let layouts = sf_page
            .layouts()
            .iter()
            .cloned()
            .map(babeldoc_ir::StylesAndFormulasLayoutRegion::into_translation)
            .collect();
        let debug_rectangles = sf_page
            .debug_rectangles()
            .iter()
            .cloned()
            .map(babeldoc_ir::StylesAndFormulasDebugRectangle::into_translation)
            .collect();
        let debug_labels = sf_page
            .debug_labels()
            .iter()
            .cloned()
            .map(babeldoc_ir::StylesAndFormulasDebugLabel::into_translation)
            .collect();
        let ungrouped_characters = sf_page
            .ungrouped_characters()
            .iter()
            .cloned()
            .map(sf_char_to_tr_char)
            .collect();
        let curves = sf_page
            .curves()
            .iter()
            .cloned()
            .map(babeldoc_ir::StylesAndFormulasCurve::into_translation)
            .collect();
        let forms = sf_page
            .forms()
            .iter()
            .cloned()
            .map(babeldoc_ir::StylesAndFormulasFormInstance::into_translation)
            .collect();
        tr_pages.push(sf_page.into_translation(
            xobjects,
            layouts,
            debug_rectangles,
            debug_labels,
            out_paragraphs,
            ungrouped_characters,
            curves,
            forms,
        ));
    }

    if write_tracking {
        if let Some(parent) = std::path::Path::new(&tracking_path).parent() {
            std::fs::create_dir_all(parent).map_err(access)?;
        }
        std::fs::write(&tracking_path, tracking.to_json()).map_err(access)?;
    }

    document.set_graphic_ops(graphic_ops);
    document.set_graphic_states(graphic_states);
    Ok(document.into_translation(tr_pages))
}


fn spawn_request(
    tasks: &mut tokio::task::JoinSet<PyResult<Option<(Job, PyResult<String>, bool)>>>,
    pool: Arc<TranslatorPoolPair>,
    job: Job,
    input: String,
    llm: bool,
    flag: CancelFlag,
    progress: PythonProgress,
    recorded: Arc<AtomicBool>,
) -> oneshot::Receiver<()> {
    let (admitted_tx, admitted_rx) = oneshot::channel();
    tasks.spawn(async move {
        let method = if llm { "llm_translate" } else { "translate" };
        let (args, kwargs) = Python::attach(|py| -> PyResult<_> {
            let args = PyTuple::new(py, [input.clone()])?.unbind();
            let params = PyDict::new(py);
            params.set_item("paragraph_token_count", job.token_count)?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("rate_limit_params", params)?;
            Ok((args, kwargs.unbind()))
        })?;
        let priority = 1_048_576 - job.token_count as i64;
        let request_flag = flag.clone();
        let response = pool
            .request(
                method,
                format!("translate:{}:{}", job.page, job.paragraph),
                args,
                Some(kwargs),
                priority,
                move || {
                    let _ = admitted_tx.send(());
                    let allowed = !request_flag.is_cancelled();
                    if allowed {
                        recorded.store(true, Ordering::Release);
                    }
                    allowed
                },
            )
            .await;
        match response {
            Ok(Some(value)) => {
                progress
                    .report(1, None)
                    .map_err(|error| error.into_python())?;
                let result = Python::attach(|py| {
                    value
                        .bind(py)
                        .extract::<String>()
                        .map_err(|_| PyTypeError::new_err("translation response must be a string"))
                });
                Ok(Some((job, result, false)))
            }
            Ok(None) => Ok(None),
            Err(crate::callbacks::CallbackError::Python(error)) => {
                progress
                    .report(1, None)
                    .map_err(|error| error.into_python())?;
                let is_content_filter = Python::attach(|py| -> PyResult<bool> {
                    let class = py
                        .import("babeldoc.babeldoc_exception.BabelDOCException")?
                        .getattr("ContentFilterError")?;
                    Ok(error.is_instance(py, &class))
                })?;
                Ok(Some((job, Err(error), is_content_filter)))
            }
            Err(crate::callbacks::CallbackError::Bridge(message)) => {
                Err(crate::callbacks::BridgeError::new_err(message))
            }
        }
    });
    admitted_rx
}
