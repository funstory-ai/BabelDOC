//! Serial typesetting over `babeldoc-ir`. Geometry trials use private numeric caches.
mod toc_layout;
use crate::shared::layout_helper::decode_status_text;
use crate::translation::ordinary::{skip_translation_to_add_debug_information, tr_content_to_adi_content};
use crate::translation::python_semantics::python_strip;
use crate::{StageContext, StageError};
use babeldoc_font_core::{FontFace, FontMapper, SourceFontStyle};
use babeldoc_ir::{
    AddDebugInformationIrDocument, AddDebugInformationParagraph,
    AddDebugInformationParagraphContent, BoundingBox, CharacterStyle, DebugRectangleGeometry,
    FontPool, FormulaPool, GraphicOp, GraphicState, GraphicStateId, ParagraphId, ParagraphOrigin,
    ParagraphTranslationOutcome, ParagraphTypesettingOutcome, RenderOrder, RenderScope, StyleId,
    StylePool, StylesAndFormulasCharacter, StylesAndFormulasCharacterPayload,
    StylesAndFormulasCurve, StylesAndFormulasFormInstance, StylesAndFormulasIrDocument,
    TranslationIrDocument, TypesettingCharacter, TypesettingCharacterPayload, TypesettingCurve,
    TypesettingFormInstance, TypesettingIrDocument, TypesettingIrPage, TypesettingParagraph,
    TypesettingParagraphContent, push_graphic_op_chain,
};
use log::{error, warn};
use regex::Regex;
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    sync::Arc,
};

const LOG_TARGET: &str = "babeldoc.format.pdf.document_il.midend.typesetting";

fn need<T>(v: Option<T>, s: &str) -> Result<T, StageError> {
    v.ok_or_else(|| StageError::failed(s))
}

#[derive(Clone)]
struct LocalStyle {
    font_key: Option<String>,
    font_size: Option<f64>,
    graphic_state: GraphicStateId,
}

#[derive(Clone)]
enum LocalCharSource {
    Source {
        original_style: StyleId,
        cid: i64,
        decode: babeldoc_ir::UnicodeDecodeStatus,
        visual_bbox: BoundingBox,
        scope: RenderScope,
        render_mode: babeldoc_ir::SourceRenderMode,
        visibility: babeldoc_ir::SourceVisibilitySignals,
    },
    Synthetic {
        original_style: StyleId,
        visual_bbox: BoundingBox,
    },
}

#[derive(Clone)]
struct LocalCharacter {
    source: LocalCharSource,
    r#box: BoundingBox,
    visual_bbox: Option<BoundingBox>,
    pdf_style: LocalStyle,
    char_unicode: Option<String>,
    scale: Option<f64>,
    vertical: bool,
    advance: f64,
    is_debug_overlay: bool,
    is_passthrough_unit: bool,
}

#[derive(Clone)]
struct LocalFormula {
    r#box: BoundingBox,
    pdf_character: Vec<LocalCharacter>,
    pdf_curve: Vec<LocalCurve>,
    pdf_form: Vec<LocalForm>,
    x_offset: f64,
    y_offset: f64,
    x_advance: f64,
}

#[derive(Clone)]
struct LocalCurve {
    source: StylesAndFormulasCurve,
    r#box: BoundingBox,
    relocation_transform: Option<[f64; 6]>,
}

#[derive(Clone)]
struct LocalForm {
    source: StylesAndFormulasFormInstance,
    r#box: BoundingBox,
    relocation_transform: Option<[f64; 6]>,
}

fn read_sf_character(
    c: &StylesAndFormulasCharacter,
    styles: &StylePool,
    is_debug_overlay: bool,
) -> LocalCharacter {
    let style = styles.get(*c.style());
    let local_style = LocalStyle {
        font_key: style.font_key.clone(),
        font_size: style.font_size,
        graphic_state: style.graphic_state,
    };
    let (source, visual_bbox, char_unicode) = match c.payload() {
        StylesAndFormulasCharacterPayload::SourceGlyph {
            cid,
            decode,
            visual_bbox,
            scope,
            render_mode,
            visibility,
        } => (
            LocalCharSource::Source {
                original_style: *c.style(),
                cid: *cid,
                decode: decode.clone(),
                visual_bbox: *visual_bbox,
                scope: scope.clone(),
                render_mode: *render_mode,
                visibility: *visibility,
            },
            Some(*visual_bbox),
            Some(decode_status_text(decode).into_owned()),
        ),
        StylesAndFormulasCharacterPayload::SyntheticSpace { visual_bbox } => (
            LocalCharSource::Synthetic {
                original_style: *c.style(),
                visual_bbox: *visual_bbox,
            },
            Some(*visual_bbox),
            Some(" ".into()),
        ),
    };
    LocalCharacter {
        source,
        r#box: *c.bounding_box(),
        visual_bbox,
        pdf_style: local_style,
        char_unicode,
        scale: *c.scale(),
        vertical: *c.vertical(),
        advance: *c.advance(),
        is_debug_overlay,
        is_passthrough_unit: true,
    }
}

fn read_formula(f: &babeldoc_ir::Formula, styles: &StylePool) -> LocalFormula {
    let characters = f
        .characters
        .iter()
        .map(|c| read_sf_character(c, styles, false))
        .collect();
    let curves = f
        .curves
        .iter()
        .map(|c| LocalCurve {
            r#box: *c.bounding_box(),
            relocation_transform: None,
            source: c.clone(),
        })
        .collect();
    let forms = f
        .forms
        .iter()
        .map(|form| LocalForm {
            r#box: *form.bounding_box(),
            relocation_transform: None,
            source: form.clone(),
        })
        .collect();
    LocalFormula {
        r#box: f.bounding_box,
        pdf_character: characters,
        pdf_curve: curves,
        pdf_form: forms,
        x_offset: f.x_offset,
        y_offset: f.y_offset,
        x_advance: f.x_advance,
    }
}

fn update_formula_data(f: &mut LocalFormula) -> Result<(), StageError> {
    let ignored = |c: &LocalCharacter| {
        matches!(c.source, LocalCharSource::Synthetic { .. })
            || crate::shared::layout_helper::HEIGHT_NOT_USFUL_CHAR_IN_CHAR
                .iter()
                .any(|s| s.is_some_and(|s| c.char_unicode.as_deref() == Some(s)))
    };
    if f.pdf_character.is_empty() {
        return Err(StageError::failed("min() iterable argument is empty"));
    }
    let eligible = f.pdf_character.iter().any(|c| !ignored(c));
    let (mut x, mut y, mut x2, mut y2) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for c in &f.pdf_character {
        let vb = need(c.visual_bbox, "formula character has no visual box")?;
        x = x.min(vb.x);
        x2 = x2.max(vb.x2);
        if !eligible || !ignored(c) {
            y = y.min(vb.y);
            y2 = y2.max(vb.y2);
        }
    }
    f.r#box = BoundingBox { x, y, x2, y2 };
    Ok(())
}

// Note `'-·` spans ASCII/Latin codepoints 0x27..=0xb7 (`F4-regex`).
const LINE_BREAK_PATTERN: &str = r"^[a-zA-Z0-9\x{00c0}-\x{00ff}\x{0100}-\x{017f}\x{0180}-\x{024f}\x{1e00}-\x{1eff}\x{2c60}-\x{2c7f}\x{a720}-\x{a7ff}\x{ab30}-\x{ab6f}\x{0250}-\x{02a0}\x{0400}-\x{04ff}\x{0300}-\x{036f}\x{0500}-\x{052f}\x{0370}-\x{03ff}\x{2de0}-\x{2dff}\x{a650}-\x{a69f}\x{1200}-\x{137f}\x{1380}-\x{139f}\x{2d80}-\x{2ddf}\x{ab00}-\x{ab2f}\x{1e7e0}-\x{1e7ff}\x{0e80}-\x{0eff}\x{0d00}-\x{0d7f}\x{0a80}-\x{0aff}\x{0e00}-\x{0e7f}\x{1000}-\x{109f}\x{aa60}-\x{aa7f}\x{a9e0}-\x{a9ff}\x{116d0}-\x{116ff}\x{0b80}-\x{0bff}\x{0c00}-\x{0c7f}\x{0b00}-\x{0b7f}\x{0530}-\x{058f}\x{10a0}-\x{10ff}\x{1c90}-\x{1cbf}\x{2d00}-\x{2d2f}\x{1780}-\x{17ff}\x{19e0}-\x{19ff}\x{10b00}-\x{10b3f}\x{1d00}-\x{1d7f}\x{1400}-\x{167f}\x{0b00}-\x{0b7f}\x{0780}-\x{07bf}\x{1e900}-\x{1e95f}\x{1c80}-\x{1c8f}\x{1e030}-\x{1e08f}\x{a000}-\x{a48f}\x{a490}-\x{a4cf}'-·ʻ]+$";

#[derive(Clone)]
struct TypesettingUnit {
    pub character: Option<LocalCharacter>,
    pub formula: Option<LocalFormula>,
    pub unicode: Option<String>,
    pub font: Option<Arc<FontFace>>,
    pub font_size: Option<f64>,
    pub style: Option<LocalStyle>,
    pub scope: RenderScope,
    pub debug_info: bool,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub scale: Option<f64>,
    box_cache: Option<BoundingBox>,
    width_cache: Option<f64>,
    height_cache: Option<f64>,
    can_break_line_cache: Option<bool>,
    is_cjk_char_cache: Option<bool>,
    mixed_character_blacklist_cache: Option<bool>,
    is_space_cache: Option<bool>,
    is_hung_punctuation_cache: Option<bool>,
    cannot_end_cache: Option<bool>,
    can_passthrough_cache: Option<bool>,
}

impl TypesettingUnit {
    pub fn from_character(character: LocalCharacter, scope: RenderScope, debug_info: bool) -> Self {
        Self::empty(
            Some(character),
            None,
            None,
            None,
            None,
            None,
            scope,
            debug_info,
        )
    }

    pub fn from_formula(formula: LocalFormula, scope: RenderScope) -> Self {
        Self::empty(None, Some(formula), None, None, None, None, scope, false)
    }

    fn from_unicode(
        unicode: String,
        font: Arc<FontFace>,
        font_size: f64,
        style: LocalStyle,
        scope: RenderScope,
        debug_info: bool,
    ) -> Self {
        Self::empty(
            None,
            None,
            Some(unicode),
            Some(font),
            Some(font_size),
            Some(style),
            scope,
            debug_info,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn empty(
        character: Option<LocalCharacter>,
        formula: Option<LocalFormula>,
        unicode: Option<String>,
        font: Option<Arc<FontFace>>,
        font_size: Option<f64>,
        style: Option<LocalStyle>,
        scope: RenderScope,
        debug_info: bool,
    ) -> Self {
        Self {
            character,
            formula,
            unicode,
            font,
            font_size,
            style,
            scope,
            debug_info,
            x: None,
            y: None,
            scale: None,
            box_cache: None,
            width_cache: None,
            height_cache: None,
            can_break_line_cache: None,
            is_cjk_char_cache: None,
            mixed_character_blacklist_cache: None,
            is_space_cache: None,
            is_hung_punctuation_cache: None,
            cannot_end_cache: None,
            can_passthrough_cache: None,
        }
    }

    pub fn try_get_unicode(&self) -> Option<&str> {
        if let Some(ch) = &self.character {
            ch.char_unicode.as_deref()
        } else if self.formula.is_some() {
            None
        } else {
            self.unicode.as_deref()
        }
    }

    fn cached<T: Copy>(cache: &mut Option<T>, value: impl FnOnce() -> T) -> T {
        *cache.get_or_insert_with(value)
    }

    pub fn calc_mixed_character_blacklist(&self) -> bool {
        matches!(
            self.try_get_unicode(),
            Some("。" | "，" | "：" | "？" | "！")
        )
    }

    pub fn mixed_character_blacklist(&mut self) -> bool {
        let value = self.calc_mixed_character_blacklist();
        Self::cached(&mut self.mixed_character_blacklist_cache, || value)
    }

    pub fn calc_can_break_line(&self) -> bool {
        babeldoc_ir::known_wrong!(
            id = "F4-regex",
            stage = "Typesetting",
            summary = "Uses unescaped character range `'-·` (U+0027..=U+00B7) in LINE_BREAK_PATTERN, misclassifying punctuation/digits as Latin word continuations",
            stage2_note = "Escape hyphen in LINE_BREAK_PATTERN character class in M4",
        );
        let Some(text) = self.try_get_unicode() else {
            return true;
        };
        static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
        !RE.get_or_init(|| Regex::new(LINE_BREAK_PATTERN).expect("literal line-break regex"))
            .is_match(text)
    }

    pub fn can_break_line(&mut self) -> bool {
        let value = self.calc_can_break_line();
        Self::cached(&mut self.can_break_line_cache, || value)
    }

    pub fn calc_is_cjk_char(&self) -> bool {
        if self.formula.is_some() {
            return false;
        }
        let Some(text) = self.try_get_unicode() else {
            return false;
        };
        if text.contains("(cid") || text.chars().count() != 1 {
            return false;
        }
        let ch = text.chars().next().unwrap();
        if "（）【】《》〔〕〈〉〖〗「」『』、。：？！，".contains(ch) {
            return true;
        }
        let cp = ch as u32;
        (0x3000..=0x303f).contains(&cp)
            || (0x3040..=0x309f).contains(&cp)
            || (0x30a0..=0x30ff).contains(&cp)
            || (0x3100..=0x312f).contains(&cp)
            || (0xac00..=0xd7af).contains(&cp)
            || (0x1100..=0x11ff).contains(&cp)
            || (0x3130..=0x318f).contains(&cp)
            || (0xa960..=0xa97f).contains(&cp)
            || (0xd7b0..=0xd7ff).contains(&cp)
            || (0x3190..=0x319f).contains(&cp)
            || (0x3200..=0x32ff).contains(&cp)
            || (0x3300..=0x33ff).contains(&cp)
            || (0x3400..=0x4dbf).contains(&cp)
            || (0x4e00..=0x9fff).contains(&cp)
            || (0x20000..=0x2a6df).contains(&cp)
            || (0x2a700..=0x2b73f).contains(&cp)
            || (0x2b740..=0x2b81f).contains(&cp)
            || (0x2b820..=0x2ceaf).contains(&cp)
            || (0x2ceb0..=0x2ebef).contains(&cp)
            || (0x2ebf0..=0x2ee5f).contains(&cp)
            || (0x30000..=0x3134f).contains(&cp)
            || (0x31350..=0x323af).contains(&cp)
            || (0xff01..=0xff60).contains(&cp)
            || (0xffe0..=0xffe6).contains(&cp)
            || (0x2e80..=0x2eff).contains(&cp)
            || (0x31c0..=0x31ef).contains(&cp)
            || (0x2f00..=0x2fdf).contains(&cp)
            || (0xfe10..=0xfe1f).contains(&cp)
            || (0xfe30..=0xfe4f).contains(&cp)
    }

    pub fn is_cjk_char(&mut self) -> bool {
        let value = self.calc_is_cjk_char();
        Self::cached(&mut self.is_cjk_char_cache, || value)
    }

    pub fn calc_is_space(&self) -> bool {
        self.formula.is_none() && self.try_get_unicode() == Some(" ")
    }

    pub fn is_space(&mut self) -> bool {
        let value = self.calc_is_space();
        Self::cached(&mut self.is_space_cache, || value)
    }

    pub fn calc_is_hung_punctuation(&self) -> bool {
        self.formula.is_none()
            && self.try_get_unicode().is_some_and(|s| {
                matches!(
                    s,
                    "," | "."
                        | ":"
                        | ";"
                        | "?"
                        | "!"
                        | "，"
                        | "。"
                        | "．"
                        | "、"
                        | "："
                        | "；"
                        | "！"
                        | "‼"
                        | "？"
                        | "⁇"
                        | "”"
                        | "’"
                        | "」"
                        | "』"
                        | ")"
                        | "]"
                        | "}"
                        | "）"
                        | "〕"
                        | "〉"
                        | "】"
                        | "〗"
                        | "］"
                        | "｝"
                        | "》"
                        | "～"
                        | "-"
                        | "–"
                        | "—"
                        | "·"
                        | "・"
                        | "‧"
                        | "/"
                        | "／"
                        | "⁄"
                )
            })
    }

    pub fn is_hung_punctuation(&mut self) -> bool {
        let value = self.calc_is_hung_punctuation();
        Self::cached(&mut self.is_hung_punctuation_cache, || value)
    }

    pub fn calc_is_cannot_appear_in_line_end_punctuation(&self) -> bool {
        self.formula.is_none()
            && self.try_get_unicode().is_some_and(|s| {
                matches!(
                    s,
                    "“" | "‘"
                        | "「"
                        | "『"
                        | "("
                        | "["
                        | "{"
                        | "（"
                        | "〔"
                        | "〈"
                        | "《"
                        | "〖"
                        | "〘"
                        | "〚"
                )
            })
    }

    pub fn is_cannot_appear_in_line_end_punctuation(&mut self) -> bool {
        let value = self.calc_is_cannot_appear_in_line_end_punctuation();
        Self::cached(&mut self.cannot_end_cache, || value)
    }

    pub fn box_value(&mut self) -> Result<BoundingBox, StageError> {
        if let Some(b) = self.box_cache {
            return Ok(b);
        }
        let b = if let Some(ch) = &self.character {
            let mut b = ch.r#box;
            if let Some(v) = ch.visual_bbox {
                b.y = v.y;
                b.y2 = v.y2;
            }
            b
        } else if let Some(f) = &self.formula {
            f.r#box
        } else {
            let width = self
                .font
                .as_ref()
                .and_then(|f| {
                    f.char_lengths(
                        self.unicode.as_deref().unwrap_or_default(),
                        self.font_size.unwrap_or_default(),
                    )
                    .first()
                    .copied()
                })
                .ok_or_else(|| StageError::Failed("font char_lengths returned no widths".into()))?;
            if self.x.is_none() || self.y.is_none() || self.scale.is_none() {
                BoundingBox {
                    x: 0.0,
                    y: 0.0,
                    x2: width,
                    y2: self.font_size.unwrap_or_default(),
                }
            } else {
                let x = self.x.expect("checked");
                let y = self.y.expect("checked");
                BoundingBox {
                    x,
                    y,
                    x2: x + width,
                    y2: y + self.font_size.unwrap_or_default(),
                }
            }
        };
        self.box_cache = Some(b);
        Ok(b)
    }

    pub fn width(&mut self) -> Result<f64, StageError> {
        if let Some(v) = self.width_cache {
            return Ok(v);
        }
        let b = self.box_value()?;
        let v = b.x2 - b.x;
        self.width_cache = Some(v);
        Ok(v)
    }

    pub fn height(&mut self) -> Result<f64, StageError> {
        if let Some(v) = self.height_cache {
            return Ok(v);
        }
        let b = self.box_value()?;
        let v = b.y2 - b.y;
        self.height_cache = Some(v);
        Ok(v)
    }

    pub fn try_resue_cache(&mut self, old: &TypesettingUnit) {
        self.is_cjk_char_cache = old.is_cjk_char_cache;
        self.can_break_line_cache = old.can_break_line_cache;
        self.is_space_cache = old.is_space_cache;
        self.is_hung_punctuation_cache = old.is_hung_punctuation_cache;
        self.cannot_end_cache = old.cannot_end_cache;
        self.can_passthrough_cache = old.can_passthrough_cache;
        self.mixed_character_blacklist_cache = old.mixed_character_blacklist_cache;
    }

    pub fn passthrough(&self) -> (Vec<LocalCharacter>, Vec<LocalCurve>, Vec<LocalForm>) {
        if let Some(c) = &self.character {
            (vec![c.clone()], vec![], vec![])
        } else if let Some(f) = &self.formula {
            (
                f.pdf_character.clone(),
                f.pdf_curve.clone(),
                f.pdf_form.clone(),
            )
        } else {
            error!(target: LOG_TARGET, "Cannot passthrough unicode. TypesettingUnit: {self}. ");
            error!(target: LOG_TARGET, "Cannot passthrough unicode. TypesettingUnit: {self}. ");
            (vec![], vec![], vec![])
        }
    }

    pub fn relocate(
        &mut self,
        x: f64,
        y: f64,
        scale: f64,
        debug_info: bool,
    ) -> Result<TypesettingUnit, StageError> {
        if self.character.is_some() {
            let width = self.width()?;
            let height = self.height()?;
            let ch = self.character.as_ref().unwrap();
            let source_size = ch.pdf_style.font_size.ok_or_else(|| {
                StageError::Failed(
                    "unsupported operand type(s) for *: 'NoneType' and 'float'".into(),
                )
            })?;
            let new = LocalCharacter {
                source: ch.source.clone(),
                r#box: BoundingBox {
                    x,
                    y,
                    x2: x + width * scale,
                    y2: y + height * scale,
                },
                visual_bbox: None,
                pdf_style: LocalStyle {
                    font_key: ch.pdf_style.font_key.clone(),
                    font_size: Some(source_size * scale),
                    graphic_state: ch.pdf_style.graphic_state,
                },
                char_unicode: ch.char_unicode.clone(),
                scale: Some(scale),
                vertical: ch.vertical,
                advance: if ch.advance != 0.0 {
                    ch.advance * scale
                } else {
                    0.0
                },
                is_debug_overlay: debug_info,
                is_passthrough_unit: false,
            };
            let mut u = TypesettingUnit::from_character(new, self.scope.clone(), debug_info);
            u.try_resue_cache(self);
            Ok(u)
        } else if let Some(f) = &self.formula {
            let fx = f.r#box.x;
            let fy = f.r#box.y;
            let xo = f.x_offset;
            let yo = f.y_offset;
            let x_advance = f.x_advance;
            let mut chars = Vec::new();
            for ch in &f.pdf_character {
                let b = ch.r#box;
                let vb = need(ch.visual_bbox, "formula character has no visual box")?;
                let source_size = ch.pdf_style.font_size.ok_or_else(|| {
                    StageError::Failed(
                        "unsupported operand type(s) for *: 'NoneType' and 'float'".into(),
                    )
                })?;
                let relocated_box = BoundingBox {
                    x: x + (b.x - fx + xo) * scale,
                    y: y + (b.y - fy + yo) * scale,
                    x2: x + (b.x - fx + (b.x2 - b.x) + xo) * scale,
                    y2: y + (b.y - fy + (b.y2 - b.y) + yo) * scale,
                };
                let visual_box = BoundingBox {
                    x: x + (vb.x - fx + xo) * scale,
                    y: y + (vb.y - fy + yo) * scale,
                    x2: x + (vb.x - fx + (vb.x2 - vb.x) + xo) * scale,
                    y2: y + (vb.y - fy + (vb.y2 - vb.y) + yo) * scale,
                };
                let new_source = match &ch.source {
                    LocalCharSource::Source {
                        original_style,
                        cid,
                        decode,
                        scope,
                        render_mode,
                        visibility,
                        ..
                    } => LocalCharSource::Source {
                        original_style: *original_style,
                        cid: *cid,
                        decode: decode.clone(),
                        visual_bbox: visual_box,
                        scope: scope.clone(),
                        render_mode: *render_mode,
                        visibility: *visibility,
                    },
                    LocalCharSource::Synthetic { original_style, .. } => {
                        LocalCharSource::Synthetic {
                            original_style: *original_style,
                            visual_bbox: visual_box,
                        }
                    }
                };
                chars.push(LocalCharacter {
                    source: new_source,
                    r#box: relocated_box,
                    visual_bbox: Some(visual_box),
                    pdf_style: LocalStyle {
                        font_key: ch.pdf_style.font_key.clone(),
                        font_size: Some(source_size * scale),
                        graphic_state: ch.pdf_style.graphic_state,
                    },
                    char_unicode: ch.char_unicode.clone(),
                    scale: Some(scale),
                    vertical: ch.vertical,
                    advance: if ch.advance != 0.0 {
                        ch.advance * scale
                    } else {
                        0.0
                    },
                    is_debug_overlay: ch.is_debug_overlay,
                    is_passthrough_unit: false,
                });
            }
            let (minx, miny, maxx, maxy) =
                bounds(chars.iter().filter_map(|c| c.visual_bbox.as_ref()))?;
            let mut nf = LocalFormula {
                r#box: BoundingBox {
                    x: minx,
                    y: miny,
                    x2: maxx,
                    y2: maxy,
                },
                pdf_character: chars,
                pdf_curve: Vec::new(),
                pdf_form: Vec::new(),
                x_offset: xo * scale,
                y_offset: yo * scale,
                x_advance: x_advance * scale,
            };
            for curve in &f.pdf_curve {
                nf.pdf_curve
                    .push(relocate_curve(curve, fx, fy, x, y, scale, xo, yo));
            }
            for form in &f.pdf_form {
                nf.pdf_form
                    .push(relocate_form(form, fx, fy, x, y, scale, xo, yo));
            }
            update_formula_data(&mut nf)?;
            let mut u = TypesettingUnit::from_formula(nf, self.scope.clone());
            u.try_resue_cache(self);
            Ok(u)
        } else {
            let mut u = TypesettingUnit::from_unicode(
                self.unicode.clone().unwrap_or_default(),
                self.font
                    .clone()
                    .ok_or_else(|| StageError::Failed("unicode unit has no mapped font".into()))?,
                self.font_size.unwrap_or_default() * scale,
                self.style
                    .clone()
                    .ok_or_else(|| StageError::Failed("unicode unit has no style".into()))?,
                self.scope.clone(),
                self.debug_info,
            );
            u.x = Some(x);
            u.y = Some(y);
            u.scale = Some(scale);
            u.try_resue_cache(self);
            Ok(u)
        }
    }

    pub fn render(
        &mut self,
        styles: &mut StylePool,
    ) -> Result<(Vec<TypesettingCharacter>, Vec<LocalCurve>, Vec<LocalForm>), StageError> {
        if self.unicode.is_none() {
            let (cs, curves, forms) = self.passthrough();
            let rendered = cs
                .into_iter()
                .map(|c| materialize_local_char(&c, styles))
                .collect();
            return Ok((rendered, curves, forms));
        }
        let x = self.x.ok_or_else(|| {
            StageError::Failed("x position must be set, should be set by relocate".into())
        })?;
        let y = self.y.ok_or_else(|| {
            StageError::Failed("y position must be set, should be set by relocate".into())
        })?;
        let scale = self.scale.ok_or_else(|| {
            StageError::Failed("scale must be set, should be set by relocate".into())
        })?;
        let width = self.width()?;
        let size = self.font_size.unwrap_or_default();
        let font = self
            .font
            .as_ref()
            .ok_or_else(|| StageError::Failed("unicode unit has no mapped font".into()))?;
        let text = self.unicode.clone().unwrap_or_default();
        let gid = font.has_glyph(text.chars().next().unwrap_or('\0') as u32) as i64;
        let gs = self
            .style
            .as_ref()
            .ok_or_else(|| StageError::Failed("unicode unit has no style".into()))?
            .graphic_state;
        let style_id = styles.push(CharacterStyle {
            graphic_state: gs,
            font_key: Some(font.id().to_owned()),
            font_size: Some(size),
        });
        let ch = TypesettingCharacter::new(
            style_id,
            BoundingBox {
                x,
                y,
                x2: x + width,
                y2: y + size,
            },
            // Match 0.7.1 `sub_render_order: None -> LAST`: rendered OCR glyphs sort after `ocr_masks` `(LAST, i)`.
            RenderOrder::OcrForeground { sub: i64::MAX },
            width,
            false,
            Some(scale),
            self.debug_info,
            TypesettingCharacterPayload::RenderedGlyph {
                gid,
                char_unicode: text,
                scope: self.scope.clone(),
            },
        );
        Ok((vec![ch], vec![], vec![]))
    }
}

impl std::fmt::Display for TypesettingUnit {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.try_get_unicode().unwrap_or_default())
    }
}

fn materialize_local_char(c: &LocalCharacter, styles: &mut StylePool) -> TypesettingCharacter {
    let style_id = if c.is_passthrough_unit {
        match c.source {
            LocalCharSource::Source { original_style, .. }
            | LocalCharSource::Synthetic { original_style, .. } => original_style,
        }
    } else {
        styles.push(CharacterStyle {
            graphic_state: c.pdf_style.graphic_state,
            font_key: c.pdf_style.font_key.clone(),
            font_size: c.pdf_style.font_size,
        })
    };
    let payload = match &c.source {
        LocalCharSource::Source {
            cid,
            decode,
            visual_bbox,
            scope,
            render_mode,
            visibility,
            ..
        } => TypesettingCharacterPayload::SourceGlyph {
            cid: *cid,
            decode: decode.clone(),
            visual_bbox: *visual_bbox,
            scope: scope.clone(),
            render_mode: *render_mode,
            visibility: *visibility,
        },
        LocalCharSource::Synthetic { visual_bbox, .. } => {
            TypesettingCharacterPayload::SyntheticSpace {
                visual_bbox: *visual_bbox,
            }
        }
    };
    TypesettingCharacter::new(
        style_id,
        c.r#box,
        // Match 0.7.1 relocated `PdfCharacter::default()` (`sub_render_order: None -> LAST`).
        RenderOrder::OcrForeground { sub: i64::MAX },
        c.advance,
        c.vertical,
        c.scale,
        c.is_debug_overlay,
        payload,
    )
}

fn bounds<'a>(
    boxes: impl Iterator<Item = &'a BoundingBox>,
) -> Result<(f64, f64, f64, f64), StageError> {
    let mut b = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    let mut n = 0;
    for x in boxes {
        b.0 = b.0.min(x.x);
        b.1 = b.1.min(x.y);
        b.2 = b.2.max(x.x2);
        b.3 = b.3.max(x.y2);
        n += 1;
    }
    if n == 0 {
        Err(StageError::Failed("min() arg is an empty sequence".into()))
    } else {
        Ok(b)
    }
}

fn same_box(left: &BoundingBox, right: &BoundingBox) -> bool {
    left.x == right.x && left.y == right.y && left.x2 == right.x2 && left.y2 == right.y2
}

fn relocate_curve(
    c: &LocalCurve,
    fx: f64,
    fy: f64,
    x: f64,
    y: f64,
    s: f64,
    xo: f64,
    yo: f64,
) -> LocalCurve {
    let b = c.r#box;
    let relocated_box = BoundingBox {
        x: x + (b.x - fx + xo) * s,
        y: y + (b.y - fy + yo) * s,
        x2: x + (b.x - fx + (b.x2 - b.x) + xo) * s,
        y2: y + (b.y - fy + (b.y2 - b.y) + yo) * s,
    };
    let tx = x + xo * s - fx * s;
    let ty = y + yo * s - fy * s;
    LocalCurve {
        source: c.source.clone(),
        r#box: relocated_box,
        relocation_transform: Some([s, 0.0, 0.0, s, tx, ty]),
    }
}

fn relocate_form(
    f: &LocalForm,
    fx: f64,
    fy: f64,
    x: f64,
    y: f64,
    s: f64,
    xo: f64,
    yo: f64,
) -> LocalForm {
    let b = f.r#box;
    let relocated_box = BoundingBox {
        x: x + (b.x - fx + xo) * s,
        y: y + (b.y - fy + yo) * s,
        x2: x + (b.x - fx + (b.x2 - b.x) + xo) * s,
        y2: y + (b.y - fy + (b.y2 - b.y) + yo) * s,
    };
    let tx = x + xo * s - fx * s;
    let ty = y + yo * s - fy * s;
    LocalForm {
        source: f.source.clone(),
        r#box: relocated_box,
        relocation_transform: Some([s, 0.0, 0.0, s, tx, ty]),
    }
}

fn into_typesetting_curve(c: LocalCurve) -> TypesettingCurve {
    let s = c.source;
    TypesettingCurve::new(
        c.r#box,
        *s.graphic_state(),
        *s.clip(),
        s.scope().clone(),
        s.render_order().clone(),
        *s.ctm(),
        c.relocation_transform,
        s.kind().clone(),
    )
}

fn into_typesetting_form(f: LocalForm) -> TypesettingFormInstance {
    let s = f.source;
    TypesettingFormInstance::new(
        f.r#box,
        *s.graphic_state(),
        *s.clip(),
        s.text_clip().clone(),
        *s.matrix(),
        s.payload().clone(),
        s.scope().clone(),
        s.render_order().clone(),
        f.relocation_transform,
    )
}

pub(crate) fn font_flag(value: Option<bool>) -> bool {
    value.unwrap_or(false)
}

#[derive(Default)]
struct FontTable {
    fonts: HashMap<(Option<u32>, String), SourceFontStyle>,
    xobjects: HashSet<u32>,
}

pub struct Typesetting {
    mapper: Arc<FontMapper>,
    is_cjk: bool,
    report_progress: bool,
    font_source_styles: HashMap<String, SourceFontStyle>,
}

struct PreparedParagraphUnits {
    entry: Option<toc_layout::Entry>,
    units: Vec<TypesettingUnit>,
    rich_lines: Option<Vec<RichTextLine>>,
    fallback_source_content: Vec<AddDebugInformationParagraphContent>,
    missing_style_skipped: bool,
    is_non_retryable: bool,
}

#[derive(Clone, Debug)]
struct RichTextLine {
    range: Range<usize>,
    bounding_box: BoundingBox,
    align_right: bool,
    preserve_source: bool,
    left_limit: f64,
}

fn next_rich_scale(scale: f64) -> Option<f64> {
    let step = if scale > 0.6 { 0.05 } else { 0.1 };
    let next = ((scale - step) * 100.).round() / 100.;
    (next >= 0.1 - 1e-9).then_some(next)
}

fn find_rich_scale<T>(
    initial: f64,
    mut attempt: impl FnMut(f64) -> Result<Option<T>, StageError>,
) -> Result<Option<(f64, T)>, StageError> {
    let mut scale = initial;
    loop {
        if let Some(value) = attempt(scale)? {
            return Ok(Some((scale, value)));
        }
        let Some(next) = next_rich_scale(scale) else {
            return Ok(None);
        };
        scale = next;
    }
}

fn preserved_rich_lines(
    paragraph: &AddDebugInformationParagraph,
    part_ranges: &[Range<usize>],
) -> Option<Vec<RichTextLine>> {
    if *paragraph.vertical() || part_ranges.len() != 2 {
        return None;
    }
    let [
        AddDebugInformationParagraphContent::StyledSourceText {
            value: original_top,
        },
        AddDebugInformationParagraphContent::StyledSourceText {
            value: original_bottom,
        },
    ] = paragraph.source_content().as_slice()
    else {
        return None;
    };
    let [
        AddDebugInformationParagraphContent::StyledSourceText { .. },
        AddDebugInformationParagraphContent::TranslatedText { .. },
    ] = paragraph.content().as_slice()
    else {
        return None;
    };
    let paragraph_box = (*paragraph.bounding_box())?;
    let top = *original_top.bounding_box();
    let bottom = *original_bottom.bounding_box();
    if top.y < bottom.y2 {
        return None;
    }
    const RIGHT_ALIGN_TOLERANCE: f64 = 1.0;
    if (paragraph_box.x2 - top.x2).abs() > RIGHT_ALIGN_TOLERANCE
        || (paragraph_box.x2 - bottom.x2).abs() > RIGHT_ALIGN_TOLERANCE
    {
        return None;
    }
    if part_ranges.iter().any(|range| range.is_empty()) {
        return None;
    }
    Some(vec![
        RichTextLine {
            range: part_ranges[0].clone(),
            bounding_box: top,
            align_right: true,
            preserve_source: true,
            left_limit: paragraph_box.x,
        },
        RichTextLine {
            range: part_ranges[1].clone(),
            bounding_box: bottom,
            align_right: true,
            preserve_source: false,
            left_limit: paragraph_box.x,
        },
    ])
}

impl Typesetting {
    pub fn new(
        lang: &str,
        mapper: Arc<FontMapper>,
        report_progress: bool,
        font_source_styles: HashMap<String, SourceFontStyle>,
    ) -> Self {
        let l = lang.to_uppercase();
        Self {
            mapper,
            is_cjk: ["ZH", "JA", "JP", "KR", "CN", "HK", "TW"]
                .iter()
                .any(|s| l.contains(s)),
            report_progress,
            font_source_styles,
        }
    }

    fn font_map(&self, page: &TypesettingIrPage, pool: &FontPool) -> FontTable {
        let read = |f: &babeldoc_ir::FontResource| SourceFontStyle {
            bold: font_flag(f.style_flags.bold),
            italic: font_flag(f.style_flags.italic),
            monospaced: font_flag(f.style_flags.monospace),
            serif: font_flag(f.style_flags.serif),
        };
        let mut out = FontTable::default();
        let mut fonts = Vec::new();
        for &fid in page.fonts() {
            if let Some(f) = pool.try_get(fid) {
                fonts.push((f.source_key.clone(), read(f)));
            }
        }
        for (id, s) in &fonts {
            out.fonts.insert((None, id.clone()), *s);
        }
        for obj in page.xobjects() {
            let xid = obj.xobj_id().0;
            out.xobjects.insert(xid);
            for (fid, s) in &fonts {
                out.fonts.insert((Some(xid), fid.clone()), *s);
            }
            for &fid in obj.fonts() {
                if let Some(f) = pool.try_get(fid) {
                    out.fonts.insert((Some(xid), f.source_key.clone()), read(f));
                }
            }
        }
        out
    }

    fn map_unicode_units(
        &self,
        unicode: &str,
        style_id: StyleId,
        scope: &RenderScope,
        styles: &StylePool,
        fonts: &FontTable,
        debug_info: bool,
    ) -> Result<Vec<TypesettingUnit>, StageError> {
        let style = styles.get(style_id);
        let Some(font_key) = style.font_key.clone() else {
            return Ok(Vec::new());
        };
        let xobj_u32 = match scope {
            RenderScope::PageMainStream => None,
            RenderScope::FormXobject { xobj_id } => Some(xobj_id.0),
        };
        let asset = xobj_u32
            .is_none_or(|id| !fonts.xobjects.contains(&id))
            .then(|| self.mapper.font_by_id(&font_key))
            .flatten();
        let sf = if let Some(face) = asset {
            let t = face.traits();
            self.font_source_styles
                .get(&font_key)
                .or_else(|| self.font_source_styles.get(face.id()))
                .copied()
                .unwrap_or_else(|| {
                    let lower_id = font_key.to_lowercase();
                    SourceFontStyle {
                        bold: t.bold,
                        italic: t.italic,
                        monospaced: t.monospaced,
                        serif: lower_id.contains("serif") && !lower_id.contains("sans"),
                    }
                })
        } else {
            *fonts
                .fonts
                .get(&(
                    xobj_u32.filter(|id| fonts.xobjects.contains(id)),
                    font_key.clone(),
                ))
                .ok_or_else(|| StageError::failed(format!("font id {font_key:?} not found")))?
        };
        let size = style.font_size.unwrap_or_default();
        if size == 0. {
            return Err(StageError::failed(
                "Font size must be provided when unicode is provided",
            ));
        }
        let cached = LocalStyle {
            font_key: Some(font_key),
            font_size: Some(size),
            graphic_state: style.graphic_state,
        };
        let mut out = Vec::new();
        for ch in unicode.chars().filter(|c| *c != '\n') {
            if let Some(font) = self.mapper.map(sf, ch) {
                out.push(TypesettingUnit::from_unicode(
                    ch.to_string(),
                    font,
                    size,
                    cached.clone(),
                    scope.clone(),
                    debug_info,
                ));
            } else {
                babeldoc_ir::known_wrong!(
                    id = "H12",
                    stage = "Typesetting",
                    summary = "Silently drops translated characters whose glyph lookup via FontMapper::map returns None",
                    stage2_note = "Record or fall back missing target glyphs explicitly in M4",
                );
            }
        }
        Ok(out)
    }

    fn prepare_paragraph_units(
        &self,
        p: &AddDebugInformationParagraph,
        formulas: &FormulaPool,
        styles: &StylePool,
        fonts: &FontTable,
    ) -> Result<PreparedParagraphUnits, StageError> {
        let is_debug_overlay = matches!(p.origin(), ParagraphOrigin::ContentFilterHint { .. });
        let is_non_retryable = match p.origin() {
            ParagraphOrigin::DocumentText { debug_id, .. } => debug_id.0.is_empty(),
            ParagraphOrigin::ContentFilterHint { .. } => true,
        };
        let mut out = Vec::new();
        let mut part_ranges = Vec::new();
        let mut missing_style_skipped = false;
        for comp in p.content() {
            let start = out.len();
            match comp {
                AddDebugInformationParagraphContent::StyledSourceText { value } => {
                    for ch in value.characters() {
                        let sf_ch = to_sf_from_add_debug_char(ch);
                        out.push(TypesettingUnit::from_character(
                            read_sf_character(&sf_ch, styles, is_debug_overlay),
                            p.scope().clone(),
                            is_debug_overlay,
                        ));
                    }
                }
                AddDebugInformationParagraphContent::TranslatedText { value } => {
                    let Some(style_id) = value.style() else {
                        missing_style_skipped = true;
                        continue;
                    };
                    if styles.get(*style_id).font_key.is_none() {
                        missing_style_skipped = true;
                        continue;
                    }
                    out.extend(self.map_unicode_units(
                        value.unicode(),
                        *style_id,
                        p.scope(),
                        styles,
                        fonts,
                        is_debug_overlay,
                    )?);
                }
                AddDebugInformationParagraphContent::Formula { id } => {
                    let f = formulas
                        .try_get(*id)
                        .ok_or_else(|| StageError::failed("formula missing in FormulaPool"))?;
                    out.push(TypesettingUnit::from_formula(
                        read_formula(f, styles),
                        p.scope().clone(),
                    ));
                }
            }
            part_ranges.push(start..out.len());
        }
        let rich_lines = preserved_rich_lines(p, &part_ranges);
        let fallback_source_content = match p.translation_outcome() {
            ParagraphTranslationOutcome::Translated { .. } => p.source_content().clone(),
            ParagraphTranslationOutcome::Passthrough { .. } => Vec::new(),
        };
        Ok(PreparedParagraphUnits {
            entry: toc_layout::Entry::from_paragraph(p, &out),
            units: out,
            rich_lines,
            fallback_source_content,
            missing_style_skipped,
            is_non_retryable,
        })
    }

    fn layout(
        &self,
        units: &mut [TypesettingUnit],
        b: &BoundingBox,
        scale: f64,
        line_skip: f64,
        first_line_indent: bool,
        english: bool,
    ) -> Result<(Vec<TypesettingUnit>, bool), StageError> {
        let mut sizes = Vec::new();
        for u in units.iter() {
            if let Some(s) = u.font_size.filter(|x| *x != 0.0) {
                sizes.push(s);
            }
            if let Some(s) = u
                .character
                .as_ref()
                .and_then(|c| c.pdf_style.font_size)
                .filter(|x| *x != 0.0)
            {
                sizes.push(s);
            }
        }
        sizes.sort_by(f64::total_cmp);
        let dominant = mode(&sizes)?;
        let space = self
            .mapper
            .base_font()
            .char_lengths("你", dominant * scale)
            .first()
            .copied()
            .ok_or_else(|| StageError::Failed("font char_lengths returned no widths".into()))?
            * 0.5;
        sizes.clear();
        for u in units.iter_mut() {
            sizes.push(u.height()?);
        }
        let avg = if sizes.is_empty() {
            0.0
        } else {
            mode(&sizes).unwrap_or_else(|_| sizes.iter().sum::<f64>() / sizes.len() as f64) * scale
        };
        let (bx, by, right, top) = (b.x, b.y, b.x2, b.y2);
        let mut x = bx;
        let mut y = top - avg;
        let mut line_height: f64 = 0.;
        let mut line_heights = sizes;
        line_heights.clear();
        let mut out: Vec<TypesettingUnit> = Vec::new();
        let mut fit = true;
        if first_line_indent {
            x += space * 4.;
        }
        for i in 0..units.len() {
            let w = units[i].width()? * scale;
            let h = units[i].height()? * scale;
            if x == bx && units[i].is_space() {
                continue;
            }
            if let Some(prev) = out.last_mut() {
                let cjk = prev.is_cjk_char() ^ units[i].is_cjk_char();
                let pb = prev.box_value()?;
                let same = if pb.y != 0.0 {
                    pb.y2 >= y - 0.1 && pb.y2 <= y + line_height + 0.1
                } else {
                    false
                };
                let blacklist =
                    prev.mixed_character_blacklist() || units[i].mixed_character_blacklist();
                if cjk
                    && same
                    && !blacklist
                    && x > bx
                    && units[i].try_get_unicode() != Some(" ")
                    && prev.try_get_unicode() != Some(" ")
                    && !matches!(
                        prev.try_get_unicode(),
                        Some("。" | "！" | "？" | "；" | "：" | "，")
                    )
                {
                    x += space * 0.5;
                }
            }
            let before = if english {
                width_before(&mut units[i..], scale)?
            } else {
                0.
            };
            babeldoc_ir::known_wrong!(
                id = "F4-wrap",
                stage = "Typesetting",
                summary = "Line-wrap guard checks `x + w + before > right`, double-counting the current unit width `w` already included in `width_before`",
                stage2_note = "Fix `x + before > right` wrap double-count in M4",
            );
            if !units[i].is_hung_punctuation()
                && (x + w > right
                    || (english && x + w + before > right)
                    || (units[i].is_cannot_appear_in_line_end_punctuation() && x + w * 2. > right))
            {
                x = bx;
                if line_heights.is_empty() {
                    return Ok((vec![], false));
                }
                let maxh = line_heights
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let modeh = mode(&line_heights)?;
                y -= (dominant * scale * line_skip)
                    .max(modeh * line_skip)
                    .max(maxh * 1.05);
                line_height = 0.;
                line_heights.clear();
                if y < by {
                    fit = false;
                }
                if units[i].is_space() {
                    line_height = line_height.max(h);
                    continue;
                }
            }
            let debug_info = units[i].debug_info;
            let mut relocated = units[i].relocate(x, y, scale, debug_info)?;
            let rb = relocated.box_value()?;
            let previous_x = x;
            x = rb.x2;
            if previous_x > x {
                warn!(target: LOG_TARGET, "坐标回绕！！！TypesettingUnit: {}，", units[i]);
            }
            if !units[i].is_space() {
                line_heights.push(h);
            }
            out.push(relocated);
        }
        Ok((out, fit))
    }

    fn render_rich_lines(
        &self,
        units: &mut [TypesettingUnit],
        lines: &[RichTextLine],
        page: &mut TypesettingIrPage,
        scale: f64,
    ) -> Result<(f64, Vec<TypesettingCharacter>, bool), StageError> {
        let mut rendered_all = Vec::new();
        let mut selected_scale = scale;
        for line in lines {
            let line_units = &mut units[line.range.clone()];
            if line.preserve_source {
                for unit in line_units {
                    let (characters, curves, forms) = unit.passthrough();
                    if !curves.is_empty() || !forms.is_empty() {
                        return Ok((scale, Vec::new(), false));
                    }
                    for character in characters {
                        rendered_all.push(materialize_local_char(&character, page.styles_mut()));
                    }
                }
                continue;
            }

            let mut width = 0.;
            if line.align_right {
                for unit in line_units.iter_mut() {
                    width += unit.width()?;
                }
            }
            let Some((chosen, placed)) = find_rich_scale(scale, |candidate| {
                let mut b = line.bounding_box;
                if line.align_right {
                    b.x = b.x2 - width * candidate;
                    if b.x < line.left_limit - 0.01 {
                        return Ok(None);
                    }
                }
                b.x2 += 0.05;
                let (placed, fit) = self.layout(line_units, &b, candidate, 1.3, false, false)?;
                Ok(fit.then_some(placed))
            })?
            else {
                return Ok((scale, Vec::new(), false));
            };
            for mut unit in placed {
                let (characters, curves, forms) = unit.render(page.styles_mut())?;
                if !curves.is_empty() || !forms.is_empty() {
                    return Ok((scale, Vec::new(), false));
                }
                rendered_all.extend(characters);
            }
            selected_scale = chosen;
        }
        let fitted = !rendered_all.is_empty();
        Ok((selected_scale, rendered_all, fitted))
    }

    fn conflict(&self, b: &BoundingBox, page: &TypesettingIrPage, exclude_para_idx: usize, bottom: bool) -> f64 {
        let crop = page.cropbox();
        let mut limit = if bottom { crop.y * 1.1 } else { crop.x2 * 0.9 };
        let mut boxes = Vec::new();
        for (i, p) in page.paragraphs().iter().enumerate() {
            if i == exclude_para_idx {
                continue;
            }
            if let Some(c) = p.bounding_box() {
                if !same_box(c, b) {
                    boxes.push(*c);
                }
            }
        }
        for l in page.debug_labels() {
            let c = l.bounding_box();
            if !same_box(c, b) {
                boxes.push(*c);
            }
        }
        for c in page.ungrouped_characters() {
            let is_invisible_tr3 = matches!(
                c.payload(),
                TypesettingCharacterPayload::SourceGlyph {
                    render_mode: babeldoc_ir::SourceRenderMode::Invisible,
                    ..
                }
            );
            if !is_invisible_tr3 {
                boxes.push(*c.bounding_box());
            }
        }
        let (cx, cy, cx2, cy2) = (b.x, b.y, b.x2, b.y2);
        for candidate in boxes {
            let (x, y, x2, y2) = (candidate.x, candidate.y, candidate.x2, candidate.y2);
            if bottom {
                if y2 < cy && x < cx2 && x2 > cx {
                    limit = limit.max(y2);
                }
            } else if x > cx && y < cy2 && y2 > cy {
                limit = limit.min(x);
            }
        }
        limit
    }

    #[allow(clippy::too_many_arguments)]
    fn optimal_on_box(
        &self,
        page: &mut TypesettingIrPage,
        exclude_para_idx: usize,
        initial_box: Option<BoundingBox>,
        first_line_indent: bool,
        is_non_retryable: bool,
        units: &mut [TypesettingUnit],
        initial: f64,
        english: bool,
        apply: bool,
        expanded_box: &mut bool,
        ever_failed_render: &mut bool,
    ) -> Result<(f64, Vec<TypesettingCharacter>, bool), StageError> {
        let Some(mut b) = initial_box else {
            return Ok((initial, Vec::new(), false));
        };
        let mut scale = initial;
        let skip = if self.is_cjk { 1.5 } else { 1.3 };
        let mut expand = 0;
        while scale >= 0.1 {
            if let Ok((placed, fit)) =
                self.layout(units, &b, scale, skip, first_line_indent, english)
            {
                if fit {
                    let mut failed = false;
                    let mut out_chars = Vec::new();
                    let mut out_curves = Vec::new();
                    let mut out_forms = Vec::new();
                    if apply {
                        for mut u in placed {
                            match u.render(page.styles_mut()) {
                                Ok((cs, curves, forms)) => {
                                    out_chars.extend(cs);
                                    for c in curves {
                                        out_curves.push(into_typesetting_curve(c));
                                    }
                                    for f in forms {
                                        out_forms.push(into_typesetting_form(f));
                                    }
                                }
                                Err(_) => {
                                    failed = true;
                                    *ever_failed_render = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !failed {
                        if apply {
                            page.curves_mut().extend(out_curves);
                            page.forms_mut().extend(out_forms);
                            if exclude_para_idx < page.paragraphs().len() {
                                page.paragraphs_mut()[exclude_para_idx]
                                    .set_optimal_scale(Some(scale));
                                if *expanded_box {
                                    page.paragraphs_mut()[exclude_para_idx]
                                        .set_bounding_box(Some(b));
                                }
                            }
                        }
                        return Ok((scale, out_chars, true));
                    }
                }
            }
            if is_non_retryable {
                return Ok((scale, Vec::new(), false));
            }
            scale -= if scale > 0.6 { 0.05 } else { 0.1 };
            if scale < 0.7 {
                let mut expanded = false;
                if expand == 0 {
                    let y = self.conflict(&b, page, exclude_para_idx, true) + 2.;
                    if y < b.y {
                        b.y = y;
                        *expanded_box = true;
                        expanded = true;
                    }
                    expand = 1;
                } else if expand == 1 {
                    let x = self.conflict(&b, page, exclude_para_idx, false) - 5.;
                    if x > b.x2 {
                        b.x2 = x;
                        *expanded_box = true;
                        expanded = true;
                    }
                    expand = 2;
                }
                if expanded {
                    continue;
                }
                if expand < 2 {
                    scale = 1.;
                }
            }
        }
        if english {
            // Retry non-English wrapping from the locally expanded trial box without
            // committing failed box/scale/curve/form mutations onto `page`.
            let next_box = if apply { Some(b) } else { initial_box };
            self.optimal_on_box(
                page,
                exclude_para_idx,
                next_box,
                first_line_indent,
                is_non_retryable,
                units,
                initial,
                false,
                apply,
                expanded_box,
                ever_failed_render,
            )
        } else {
            Ok((0.1, Vec::new(), false))
        }
    }

    fn restore_source_content(
        page: &mut TypesettingIrPage,
        index: usize,
        prepared: &PreparedParagraphUnits,
    ) {
        page.paragraphs_mut()[index]
            .set_content(adi_content_to_ts_content(&prepared.fallback_source_content));
    }

    fn render_paragraph(
        &self,
        page: &mut TypesettingIrPage,
        index: usize,
        prepared: &mut PreparedParagraphUnits,
        ocr_visible_gs: GraphicStateId,
    ) -> Result<(), StageError> {
        let is_passthrough = matches!(
            page.paragraphs()[index].translation_outcome(),
            ParagraphTranslationOutcome::Passthrough { .. }
        );
        if is_passthrough {
            page.paragraphs_mut()[index]
                .set_typesetting_outcome(ParagraphTypesettingOutcome::PassthroughPreserved);
            return Ok(());
        }

        let initial = page.paragraphs()[index].optimal_scale().unwrap_or(1.);
        if !has_translated_unicode_unit(&prepared.units) {
            Self::restore_source_content(page, index, prepared);
            page.paragraphs_mut()[index].set_typesetting_outcome(
                if prepared.missing_style_skipped {
                    ParagraphTypesettingOutcome::MissingStyleSkipped
                } else {
                    ParagraphTypesettingOutcome::PartialRenderFailed { scale: initial }
                },
            );
            return Ok(());
        }

        let initial_box = *page.paragraphs()[index].bounding_box();
        let first_line_indent = *page.paragraphs()[index].first_line_indent();
        let render_order = *page.paragraphs()[index].render_order();
        let is_background_ocr = *page.paragraphs()[index].ocr_state()
            == babeldoc_ir::ParagraphOcrState::BackgroundOcr;

        if initial_box.is_none() {
            Self::restore_source_content(page, index, prepared);
            page.paragraphs_mut()[index].set_typesetting_outcome(
                ParagraphTypesettingOutcome::MissingBoxFallback { scale: initial },
            );
            return Ok(());
        }

        let mut expanded_box = false;
        let mut ever_failed_render = false;
        let (scale, rendered_chars, fitted) = if let Some(entry) = &prepared.entry {
            entry.render(&mut prepared.units, page.styles_mut())?
        } else if let Some(lines) = prepared.rich_lines.clone() {
            let (scale, rendered, fitted) =
                self.render_rich_lines(&mut prepared.units, &lines, page, initial)?;
            if fitted {
                page.paragraphs_mut()[index].set_optimal_scale(Some(scale));
            }
            (scale, rendered, fitted)
        } else {
            self.optimal_on_box(
                page,
                index,
                initial_box,
                first_line_indent,
                prepared.is_non_retryable,
                &mut prepared.units,
                initial,
                true,
                true,
                &mut expanded_box,
                &mut ever_failed_render,
            )?
        };

        if fitted {
            let mut comps = rendered_chars
                .into_iter()
                .map(|c| TypesettingParagraphContent::RenderedCharacter { value: c })
                .collect::<Vec<_>>();
            if is_background_ocr {
                let mut sub = 1i64;
                for comp in &mut comps {
                    if let TypesettingParagraphContent::RenderedCharacter { value } = comp {
                        let old_style = page.styles().get(*value.style()).clone();
                        let visible_style = page.styles_mut().push(CharacterStyle {
                            graphic_state: ocr_visible_gs,
                            font_key: old_style.font_key,
                            font_size: old_style.font_size,
                        });
                        value.set_style(visible_style);
                        value.set_render_order(RenderOrder::OcrForeground { sub });
                        if let TypesettingCharacterPayload::SourceGlyph { render_mode, .. } =
                            value.payload_mut()
                        {
                            *render_mode = babeldoc_ir::SourceRenderMode::Fill;
                        }
                        sub += 1;
                    }
                }
            } else if let Some(order) = render_order {
                let mut sub = 1;
                for comp in &mut comps {
                    if let TypesettingParagraphContent::RenderedCharacter { value } = comp {
                        value.set_render_order(RenderOrder::Original { order, sub });
                        sub += 1;
                    }
                }
            }
            page.paragraphs_mut()[index].set_content(comps);
            page.paragraphs_mut()[index].set_typesetting_outcome(
                ParagraphTypesettingOutcome::Fitted {
                    scale,
                    expanded_box,
                },
            );
        } else {
            Self::restore_source_content(page, index, prepared);
            page.paragraphs_mut()[index].set_typesetting_outcome(if ever_failed_render {
                ParagraphTypesettingOutcome::PartialRenderFailed { scale }
            } else {
                ParagraphTypesettingOutcome::ExhaustedNoFit {
                    fallback_scale: scale,
                }
            });
        }
        Ok(())
    }

    fn render_label(
        &self,
        page: &mut TypesettingIrPage,
        label_idx: usize,
        fonts: &FontTable,
    ) -> Result<(), StageError> {
        let initial_scale = page.debug_labels()[label_idx].optimal_scale().unwrap_or(1.);
        let label_box = *page.debug_labels()[label_idx].bounding_box();
        let label_style = *page.debug_labels()[label_idx].style();
        let label_text = page.debug_labels()[label_idx].text().clone();
        let mut units = self.map_unicode_units(
            &label_text,
            label_style,
            &RenderScope::PageMainStream,
            page.styles(),
            fonts,
            true,
        )?;
        if units.is_empty() {
            return Ok(());
        }
        let mut expanded_box = false;
        let mut ever_failed_render = false;
        let (_, rendered_chars, fitted) = self.optimal_on_box(
            page,
            usize::MAX,
            Some(label_box),
            false,
            true,
            &mut units,
            initial_scale,
            true,
            true,
            &mut expanded_box,
            &mut ever_failed_render,
        )?;
        if fitted {
            page.debug_labels_mut()[label_idx].set_rendered_characters(rendered_chars);
        }
        Ok(())
    }

    fn preprocess(
        &self,
        pages: &mut [TypesettingIrPage],
        prepared_pages: &mut [Vec<PreparedParagraphUnits>],
        font_pool: &FontPool,
        ctx: &mut StageContext<'_>,
    ) -> Result<Vec<FontTable>, StageError> {
        let mut weighted_scales = HashMap::<u64, (f64, usize)>::new();
        let mut nan_min = None;
        let mut has_weighted_scale = false;
        let total = pages.len() as u64 * 2;
        let mut font_tables = Vec::with_capacity(pages.len());

        for (page_idx, page) in pages.iter_mut().enumerate() {
            if self.report_progress {
                ctx.report_progress(1, Some(total))?;
            }
            let fonts = self.font_map(page, font_pool);
            for index in 0..page.paragraphs().len() {
                let prepared = &mut prepared_pages[page_idx][index];
                // Fixed-position leaders should not vote on the body font scale.
                if prepared.entry.is_some() || prepared.rich_lines.is_some() {
                    page.paragraphs_mut()[index].set_optimal_scale(Some(1.));
                    continue;
                }
                let is_passthrough = matches!(
                    page.paragraphs()[index].translation_outcome(),
                    ParagraphTranslationOutcome::Passthrough { .. }
                );
                let has_translated_units = has_translated_unicode_unit(&prepared.units);
                let result = (|| {
                    let raw_count = if !is_passthrough && !has_translated_units {
                        0
                    } else {
                        prepared
                            .units
                            .iter()
                            .map(|u| u.formula.as_ref().map_or(1, |f| f.pdf_character.len()))
                            .sum::<usize>()
                    };
                    let (scale, count) = if is_passthrough || !has_translated_units {
                        (1., raw_count)
                    } else {
                        let initial_box = *page.paragraphs()[index].bounding_box();
                        let first_line_indent = *page.paragraphs()[index].first_line_indent();
                        let mut dummy_expanded = false;
                        let mut dummy_failed = false;
                        let (scale, _, fitted) = self.optimal_on_box(
                            page,
                            index,
                            initial_box,
                            first_line_indent,
                            prepared.is_non_retryable,
                            &mut prepared.units,
                            1.,
                            true,
                            false,
                            &mut dummy_expanded,
                            &mut dummy_failed,
                        )?;
                        (scale, if fitted { raw_count } else { 0 })
                    };
                    page.paragraphs_mut()[index].set_optimal_scale(Some(scale));
                    Ok::<_, StageError>(count)
                })();
                let count = match result {
                    Ok(n) => n,
                    Err(e) => {
                        warn!(target: LOG_TARGET, "预处理段落时出错：{e}");
                        page.paragraphs_mut()[index].set_optimal_scale(Some(1.));
                        0
                    }
                };
                if let Some(scale) = *page.paragraphs()[index].optimal_scale() {
                    if count > 0 {
                        has_weighted_scale = true;
                        record_scale(scale, count, &mut weighted_scales, &mut nan_min);
                    }
                }
            }

            babeldoc_ir::known_wrong!(
                id = "H11",
                stage = "Typesetting",
                summary = "Includes DebugLabel items alongside real paragraphs when computing the per-part weighted optimal_scale mode",
                stage2_note = "Exclude DebugLabel overlays from document scale mode in M4",
            );
            for label_idx in 0..page.debug_labels().len() {
                let label_box = *page.debug_labels()[label_idx].bounding_box();
                let label_style = *page.debug_labels()[label_idx].style();
                let label_text = page.debug_labels()[label_idx].text().clone();
                let result = (|| {
                    let mut units = self.map_unicode_units(
                        &label_text,
                        label_style,
                        &RenderScope::PageMainStream,
                        page.styles(),
                        &fonts,
                        true,
                    )?;
                    let count = units.len();
                    let scale = if units.is_empty() {
                        1.
                    } else {
                        let mut dummy_expanded = false;
                        let mut dummy_failed = false;
                        self.optimal_on_box(
                            page,
                            usize::MAX,
                            Some(label_box),
                            false,
                            true,
                            &mut units,
                            1.,
                            true,
                            false,
                            &mut dummy_expanded,
                            &mut dummy_failed,
                        )?
                        .0
                    };
                    page.debug_labels_mut()[label_idx].set_optimal_scale(Some(scale));
                    Ok::<_, StageError>(count)
                })();
                let count = match result {
                    Ok(n) => n,
                    Err(e) => {
                        warn!(target: LOG_TARGET, "预处理段落时出错：{e}");
                        page.debug_labels_mut()[label_idx].set_optimal_scale(Some(1.));
                        0
                    }
                };
                if let Some(scale) = *page.debug_labels()[label_idx].optimal_scale() {
                    if count > 0 {
                        has_weighted_scale = true;
                        record_scale(scale, count, &mut weighted_scales, &mut nan_min);
                    }
                }
            }
            font_tables.push(fonts);
        }

        if !has_weighted_scale {
            if prepared_pages
                .iter()
                .flatten()
                .any(|p| p.entry.is_some() || p.rich_lines.is_some())
            {
                return Ok(font_tables);
            }
            error!(
                target: LOG_TARGET,
                "document_scales is empty, there seems no paragraph in this PDF"
            );
        } else {
            let max_count = weighted_scales.values().map(|(_, count)| *count).max();
            let limit = max_count
                .and_then(|max| {
                    weighted_scales
                        .values()
                        .filter(|(_, count)| *count == max)
                        .map(|(scale, _)| *scale)
                        .min_by(f64::total_cmp)
                })
                .or(nan_min)
                .expect("a non-empty weighted scale distribution has a mode");
            for page in pages.iter_mut() {
                for p in page.paragraphs_mut() {
                    if let Some(scale) = *p.optimal_scale() {
                        let clamped = clamp_scale_to_mode(scale, limit);
                        if clamped.to_bits() != scale.to_bits() {
                            p.set_optimal_scale(Some(clamped));
                        }
                    }
                }
                for l in page.debug_labels_mut() {
                    if let Some(scale) = *l.optimal_scale() {
                        let clamped = clamp_scale_to_mode(scale, limit);
                        if clamped.to_bits() != scale.to_bits() {
                            l.set_optimal_scale(Some(clamped));
                        }
                    }
                }
            }
        }
        Ok(font_tables)
    }

    fn render_page(
        &self,
        page: &mut TypesettingIrPage,
        prepared_paragraphs: &mut [PreparedParagraphUnits],
        fonts: &FontTable,
        ocr_visible_gs: GraphicStateId,
    ) -> Result<(), StageError> {
        let paragraph_len = page.paragraphs().len();
        let label_len = page.debug_labels().len();
        let mut indexed: Vec<(bool, usize, (f64, f64, f64, f64))> = Vec::new();
        for (i, p) in page.paragraphs().iter().enumerate() {
            if let Some(b) = p.bounding_box() {
                indexed.push((false, i, (b.x, b.y, b.x2, b.y2)));
            }
        }
        for (i, l) in page.debug_labels().iter().enumerate() {
            let b = l.bounding_box();
            indexed.push((true, i, (b.x, b.y, b.x2, b.y2)));
        }

        for &(is_label_i, i, _) in &indexed {
            let upper_box = if is_label_i {
                *page.debug_labels()[i].bounding_box()
            } else {
                let Some(b) = *page.paragraphs()[i].bounding_box() else {
                    continue;
                };
                b
            };
            let upper = (upper_box.x, upper_box.y, upper_box.x2, upper_box.y2);
            let gap = if upper.3 - upper.1 < 36. { 0.5 } else { 3. };
            let query = (upper.0, upper.1 - gap, upper.2, upper.1);
            let mut max: Option<f64> = None;
            for &(is_label_j, j, c) in &indexed {
                if (is_label_j == is_label_i && j == i)
                    || !(c.0 < query.2 && c.2 > query.0 && c.1 <= query.3 && c.3 >= query.1)
                {
                    continue;
                }
                let lower_box = if is_label_j {
                    *page.debug_labels()[j].bounding_box()
                } else {
                    let Some(b) = *page.paragraphs()[j].bounding_box() else {
                        continue;
                    };
                    b
                };
                if lower_box.x2 > upper.0 && lower_box.x < upper.2 {
                    max = Some(max.map_or(lower_box.y2, |m| m.max(lower_box.y2)));
                }
            }
            if let Some(y) = max {
                let y = y + gap;
                if y < upper.3 {
                    if is_label_i {
                        page.debug_labels_mut()[i].bounding_box_mut().y = y;
                    } else if let Some(pb) = page.paragraphs_mut()[i].bounding_box_mut() {
                        pb.y = y;
                    }
                }
            }
        }

        // Freeze TrackParagraphY debug rectangles right after overlap adjustment and before optimal() box expansion.
        let para_boxes: HashMap<ParagraphId, BoundingBox> = page
            .paragraphs()
            .iter()
            .filter_map(|p| p.bounding_box().map(|b| (*p.id(), b)))
            .collect();
        for rect in page.debug_rectangles_mut() {
            if let DebugRectangleGeometry::TrackParagraphY { paragraph_id } = *rect.geometry() {
                if let Some(&bounding_box) = para_boxes.get(&paragraph_id) {
                    rect.set_geometry(DebugRectangleGeometry::Fixed { bounding_box });
                }
            }
        }

        for index in 0..paragraph_len {
            self.render_paragraph(
                page,
                index,
                &mut prepared_paragraphs[index],
                ocr_visible_gs,
            )?;
        }
        for label_idx in 0..label_len {
            self.render_label(page, label_idx, fonts)?;
        }
        Ok(())
    }

    pub fn process_from_translation(
        &self,
        mut document: TranslationIrDocument,
        ctx: &mut StageContext<'_>,
    ) -> Result<TypesettingIrDocument, StageError> {
        let pages = std::mem::take(document.pages_mut());
        let adi_pages = pages
            .into_iter()
            .map(|mut page| {
                let xobjects = page
                    .xobjects()
                    .iter()
                    .cloned()
                    .map(babeldoc_ir::TranslationFormXobject::into_add_debug_information)
                    .collect();
                let layouts = page
                    .layouts()
                    .iter()
                    .cloned()
                    .map(babeldoc_ir::TranslationLayoutRegion::into_add_debug_information)
                    .collect();
                let debug_rectangles = page
                    .debug_rectangles()
                    .iter()
                    .cloned()
                    .map(babeldoc_ir::TranslationDebugRectangle::into_add_debug_information)
                    .collect();
                let debug_labels = page
                    .debug_labels()
                    .iter()
                    .cloned()
                    .map(babeldoc_ir::TranslationDebugLabel::into_add_debug_information)
                    .collect();
                let paragraphs = std::mem::take(page.paragraphs_mut())
                    .into_iter()
                    .map(|mut p| {
                        let content = tr_content_to_adi_content(std::mem::take(p.content_mut()));
                        let source_content =
                            tr_content_to_adi_content(std::mem::take(p.source_content_mut()));
                        p.into_add_debug_information(content, source_content)
                    })
                    .collect();
                let ungrouped_characters = page
                    .ungrouped_characters()
                    .iter()
                    .cloned()
                    .map(|ch| {
                        let payload = ch.payload().clone().into_add_debug_information();
                        ch.into_add_debug_information(payload)
                    })
                    .collect();
                let curves = page
                    .curves()
                    .iter()
                    .cloned()
                    .map(babeldoc_ir::TranslationCurve::into_add_debug_information)
                    .collect();
                let forms = page
                    .forms()
                    .iter()
                    .cloned()
                    .map(babeldoc_ir::TranslationFormInstance::into_add_debug_information)
                    .collect();
                page.into_add_debug_information(
                    xobjects,
                    layouts,
                    debug_rectangles,
                    debug_labels,
                    paragraphs,
                    ungrouped_characters,
                    curves,
                    forms,
                )
            })
            .collect();
        let adi_doc = document.into_add_debug_information(adi_pages);
        self.process(adi_doc, ctx)
    }

    pub fn process_from_styles_and_formulas(
        &self,
        document: StylesAndFormulasIrDocument,
        ctx: &mut StageContext<'_>,
    ) -> Result<TypesettingIrDocument, StageError> {
        let adi_doc = skip_translation_to_add_debug_information(document);
        self.process(adi_doc, ctx)
    }

    pub fn process(
        &self,
        mut document: AddDebugInformationIrDocument,
        ctx: &mut StageContext<'_>,
    ) -> Result<TypesettingIrDocument, StageError> {
        let ocr_tail = push_graphic_op_chain(
            document.graphic_ops_mut(),
            [
                GraphicOp::TextRenderingMode(0),
                GraphicOp::FillGray(0.0),
                GraphicOp::StrokeGray(0.0),
            ],
        );
        let ocr_visible_gs = document.graphic_states_mut().push(GraphicState::Chain {
            tail: ocr_tail,
            target_ctm: None,
        });
        let raw_pages = std::mem::take(document.pages_mut());
        let mut ts_pages = Vec::with_capacity(raw_pages.len());
        let mut prepared_pages = Vec::with_capacity(raw_pages.len());

        for mut adi_page in raw_pages {
            let mut ts_page = adi_to_typesetting_page(&mut adi_page);
            let fonts = self.font_map(&ts_page.page, document.fonts());
            let mut page_prepared = Vec::with_capacity(ts_page.source_paragraphs.len());
            let mut ts_paragraphs = Vec::with_capacity(ts_page.source_paragraphs.len());
            for adi_p in std::mem::take(&mut ts_page.source_paragraphs) {
                let prepared = self.prepare_paragraph_units(
                    &adi_p,
                    ts_page.page.formulas(),
                    ts_page.page.styles(),
                    &fonts,
                )?;
                page_prepared.push(prepared);
                ts_paragraphs.push(into_typesetting_paragraph(adi_p));
            }
            ts_page.page.set_paragraphs(ts_paragraphs);
            ts_pages.push(ts_page.page);
            prepared_pages.push(page_prepared);
        }

        let font_tables =
            self.preprocess(&mut ts_pages, &mut prepared_pages, document.fonts(), ctx)?;
        let total = ts_pages.len() as u64 * 2;
        for (page_idx, page) in ts_pages.iter_mut().enumerate() {
            ctx.check_cancelled()?;
            self.render_page(
                page,
                &mut prepared_pages[page_idx],
                &font_tables[page_idx],
                ocr_visible_gs,
            )?;
            if self.report_progress {
                ctx.report_progress(1, Some(total))?;
            }
        }
        Ok(document.into_typesetting(ts_pages))
    }
}

struct SplitTypesettingPage {
    page: TypesettingIrPage,
    source_paragraphs: Vec<AddDebugInformationParagraph>,
}

fn adi_to_typesetting_page(
    page: &mut babeldoc_ir::AddDebugInformationIrPage,
) -> SplitTypesettingPage {
    let page_number = *page.page_number();
    let page_object_id = *page.page_object_id();
    let cropbox = *page.cropbox();
    let ocr_signals = *page.ocr_signals();
    let xobjects = page
        .xobjects()
        .iter()
        .cloned()
        .map(babeldoc_ir::AddDebugInformationFormXobject::into_typesetting)
        .collect();
    let fonts = page.fonts().clone();
    let styles = std::mem::take(page.styles_mut());
    let formulas = page.formulas().clone();
    let layouts = page
        .layouts()
        .iter()
        .cloned()
        .map(babeldoc_ir::AddDebugInformationLayoutRegion::into_typesetting)
        .collect();
    let debug_rectangles = std::mem::take(page.debug_rectangles_mut())
        .into_iter()
        .map(babeldoc_ir::AddDebugInformationDebugRectangle::into_typesetting)
        .collect();
    let debug_labels = std::mem::take(page.debug_labels_mut())
        .into_iter()
        .map(|l| l.into_typesetting(None, Vec::new()))
        .collect();
    let source_paragraphs = page.paragraphs().clone();
    let ungrouped_characters = page
        .ungrouped_characters()
        .iter()
        .cloned()
        .map(to_ts_from_adi_char)
        .collect();
    let curves = page
        .curves()
        .iter()
        .cloned()
        .map(|c| c.into_typesetting(None))
        .collect();
    let forms = page
        .forms()
        .iter()
        .cloned()
        .map(|f| f.into_typesetting(None))
        .collect();
    SplitTypesettingPage {
        page: TypesettingIrPage::new(
            page_number,
            page_object_id,
            cropbox,
            ocr_signals,
            xobjects,
            fonts,
            styles,
            formulas,
            layouts,
            debug_rectangles,
            debug_labels,
            Vec::new(),
            ungrouped_characters,
            curves,
            forms,
        ),
        source_paragraphs,
    }
}

fn has_translated_unicode_unit(units: &[TypesettingUnit]) -> bool {
    units.iter().any(|u| {
        u.unicode
            .as_deref()
            .is_some_and(|text| !python_strip(text).is_empty())
    })
}

fn adi_content_to_ts_content(
    content: &[AddDebugInformationParagraphContent],
) -> Vec<TypesettingParagraphContent> {
    let mut out = Vec::new();
    for comp in content {
        match comp {
            AddDebugInformationParagraphContent::Formula { id } => {
                out.push(TypesettingParagraphContent::Formula { id: *id });
            }
            AddDebugInformationParagraphContent::StyledSourceText { value } => {
                for ch in value.characters() {
                    out.push(TypesettingParagraphContent::RenderedCharacter {
                        value: to_ts_from_adi_char(ch.clone()),
                    });
                }
            }
            AddDebugInformationParagraphContent::TranslatedText { .. } => {}
        }
    }
    out
}

fn into_typesetting_paragraph(adi_p: AddDebugInformationParagraph) -> TypesettingParagraph {
    let source_bounding_box = *adi_p.bounding_box();
    let initial_content = match adi_p.translation_outcome() {
        ParagraphTranslationOutcome::Passthrough { .. } => adi_content_to_ts_content(adi_p.content()),
        ParagraphTranslationOutcome::Translated { .. } => Vec::new(),
    };
    adi_p.into_typesetting(
        source_bounding_box,
        initial_content,
        None,
        ParagraphTypesettingOutcome::PassthroughPreserved,
    )
}

fn to_sf_from_add_debug_char(
    ch: &babeldoc_ir::AddDebugInformationCharacter,
) -> StylesAndFormulasCharacter {
    let payload = match ch.payload() {
        babeldoc_ir::AddDebugInformationCharacterPayload::SourceGlyph {
            cid,
            decode,
            visual_bbox,
            scope,
            render_mode,
            visibility,
        } => StylesAndFormulasCharacterPayload::SourceGlyph {
            cid: *cid,
            decode: decode.clone(),
            visual_bbox: *visual_bbox,
            scope: scope.clone(),
            render_mode: *render_mode,
            visibility: *visibility,
        },
        babeldoc_ir::AddDebugInformationCharacterPayload::SyntheticSpace { visual_bbox } => {
            StylesAndFormulasCharacterPayload::SyntheticSpace {
                visual_bbox: *visual_bbox,
            }
        }
    };
    StylesAndFormulasCharacter::new(
        *ch.style(),
        *ch.bounding_box(),
        ch.render_order().clone(),
        *ch.advance(),
        *ch.vertical(),
        *ch.scale(),
        *ch.is_debug_overlay(),
        None,
        payload,
    )
}

fn to_ts_from_adi_char(ch: babeldoc_ir::AddDebugInformationCharacter) -> TypesettingCharacter {
    let payload = ch.payload().clone().into_typesetting();
    ch.into_typesetting(payload)
}

fn record_scale(
    scale: f64,
    count: usize,
    weighted_scales: &mut HashMap<u64, (f64, usize)>,
    nan_min: &mut Option<f64>,
) {
    if scale.is_nan() {
        *nan_min = Some(match *nan_min {
            None => scale,
            Some(previous) if scale.total_cmp(&previous).is_lt() => scale,
            Some(previous) => previous,
        });
    } else {
        let key = if scale == 0.0 { 0 } else { scale.to_bits() };
        let entry = weighted_scales.entry(key).or_insert((scale, 0));
        entry.1 += count;
    }
}

fn clamp_scale_to_mode(scale: f64, limit: f64) -> f64 {
    if scale > limit { limit } else { scale }
}

#[cfg(test)]
mod tests {
    use super::*;
    use babeldoc_ir::{
        AddDebugInformationStyledSourceText, AddDebugInformationStyledUnicodeText,
        FormulaReport, ParagraphOcrState, ParagraphOrigin, ParagraphTranslationOutcome,
        TranslationPath,
    };

    fn header_paragraph(bottom_y: f64) -> AddDebugInformationParagraph {
        let top = BoundingBox {
            x: 508.72458,
            y: 775.02210,
            x2: 552.18577,
            y2: 783.79944,
        };
        let bottom = BoundingBox {
            x: 518.47151,
            y: bottom_y,
            x2: 552.37110,
            y2: bottom_y + 5.92188,
        };
        let source = vec![
            AddDebugInformationParagraphContent::StyledSourceText {
                value: AddDebugInformationStyledSourceText::new(top, StyleId(2), vec![]),
            },
            AddDebugInformationParagraphContent::StyledSourceText {
                value: AddDebugInformationStyledSourceText::new(bottom, StyleId(6), vec![]),
            },
        ];
        let content = vec![
            AddDebugInformationParagraphContent::StyledSourceText {
                value: AddDebugInformationStyledSourceText::new(top, StyleId(2), vec![]),
            },
            AddDebugInformationParagraphContent::TranslatedText {
                value: AddDebugInformationStyledUnicodeText::new(
                    Some(StyleId(6)),
                    "目录".to_owned(),
                ),
            },
        ];
        AddDebugInformationParagraph::new(
            ParagraphId(1),
            ParagraphOrigin::ContentFilterHint {
                source_paragraph_id: ParagraphId(0),
            },
            Some(BoundingBox {
                x: 508.72458,
                y: bottom_y,
                x2: 552.37110,
                y2: 783.79944,
            }),
            None,
            content,
            source,
            RenderScope::PageMainStream,
            Some("<style id='1'>AN4759</style>目录".to_owned()),
            false,
            false,
            None,
            ParagraphOcrState::VisibleVector,
            None,
            ParagraphTranslationOutcome::Translated {
                path: TranslationPath::LlmOnly,
                formulas: FormulaReport::empty(),
            },
        )
    }

    #[test]
    fn preserves_two_right_aligned_source_lines() {
        let paragraph = header_paragraph(763.82128);
        let lines = preserved_rich_lines(&paragraph, &[0..6, 6..8]).unwrap();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].preserve_source);
        assert!(lines[1].align_right);
        assert!(!lines[1].preserve_source);
        assert!((lines[1].bounding_box.x2 - 552.37110).abs() < 1e-6);

        let same_baseline = header_paragraph(775.02210);
        assert!(preserved_rich_lines(&same_baseline, &[0..6, 6..8]).is_none());
    }

    #[test]
    fn rich_line_scaling_retries_down_to_the_fit_floor() {
        let mut scales = vec![1.];
        while let Some(next) = next_rich_scale(*scales.last().unwrap()) {
            scales.push(next);
        }
        assert_eq!(scales.len(), 14);
        assert!(scales.contains(&0.6));
        assert!((scales.last().copied().unwrap() - 0.1).abs() < 1e-9);
        assert_eq!(next_rich_scale(0.1), None);

        let mut attempts = Vec::new();
        let (scale, fitted) = find_rich_scale(1., |candidate| {
            attempts.push(candidate);
            Ok((50. * candidate <= 43.4).then_some("fitted"))
        })
        .unwrap()
        .unwrap();
        assert_eq!(fitted, "fitted");
        assert!((scale - 0.85).abs() < 1e-9);
        assert_eq!(attempts, vec![1., 0.95, 0.9, 0.85]);
    }
}

fn width_before(units: &mut [TypesettingUnit], scale: f64) -> Result<f64, StageError> {
    if units.is_empty() || units[0].can_break_line() {
        return Ok(0.);
    }
    let mut width = 0.;
    for u in units {
        if u.can_break_line() {
            return Ok(width * scale);
        }
        width += u.width()?;
    }
    Ok(width * scale)
}

fn mode(values: &[f64]) -> Result<f64, StageError> {
    if values.is_empty() {
        return Err(StageError::Failed(
            "statistics.mode: no mode for empty data".into(),
        ));
    }
    let mut counts = Vec::<(f64, usize)>::new();
    for v in values {
        if let Some(e) = counts.iter_mut().find(|(x, _)| x == v) {
            e.1 += 1;
        } else {
            counts.push((*v, 1));
        }
    }
    let max = counts.iter().map(|e| e.1).max().unwrap();
    Ok(counts.into_iter().find(|e| e.1 == max).unwrap().0)
}

