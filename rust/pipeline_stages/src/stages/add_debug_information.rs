//! Debug annotations preserve Python box, style and palette identities.
use std::collections::HashMap;

use crate::StageError;
use crate::shared::style::{BLUE, ORANGE, PINK, PaletteColor, TEAL, YELLOW};
use crate::translation::ordinary::{skip_translation_to_translation, tr_content_to_adi_content};
use babeldoc_ir::{
    AddDebugInformationDebugLabel, AddDebugInformationDebugRectangle,
    AddDebugInformationIrDocument, BoundingBox, CharacterStyle, DebugRectangleGeometry, FormPayload,
    GraphicOpPool, GraphicStateId, GraphicStatePool, ParagraphOrigin, RenderOrder, RenderScope,
    StylePool, StylesAndFormulasIrDocument, TranslationIrDocument, TranslationParagraphContent,
};

struct Palette {
    selections: HashMap<usize, GraphicStateId>,
}

impl Palette {
    fn graphic_state(
        &mut self,
        color: &'static PaletteColor,
        ops: &mut GraphicOpPool,
        pool: &mut GraphicStatePool,
    ) -> GraphicStateId {
        *self
            .selections
            .entry(color as *const _ as usize)
            .or_insert_with(|| color.push_graphic_state(ops, pool))
    }
}

fn push_label(
    labels: &mut Vec<AddDebugInformationDebugLabel>,
    styles: &mut StylePool,
    graphic_ops: &mut GraphicOpPool,
    graphic_states: &mut GraphicStatePool,
    palette: &mut Palette,
    value: String,
    color: &'static PaletteColor,
    b: BoundingBox,
    font_size: f64,
) {
    let gs = palette.graphic_state(color, graphic_ops, graphic_states);
    let style = styles.push(CharacterStyle {
        graphic_state: gs,
        font_key: Some("base".into()),
        font_size: Some(font_size),
    });
    labels.push(AddDebugInformationDebugLabel::new(
        BoundingBox {
            x: b.x,
            y: b.y2,
            x2: b.x2,
            y2: b.y2 + 5.,
        },
        style,
        value,
    ));
}

fn push_rectangle(
    rects: &mut Vec<AddDebugInformationDebugRectangle>,
    graphic_ops: &mut GraphicOpPool,
    graphic_states: &mut GraphicStatePool,
    palette: &mut Palette,
    geometry: DebugRectangleGeometry,
    color: &'static PaletteColor,
    width: Option<f64>,
) {
    let gs = palette.graphic_state(color, graphic_ops, graphic_states);
    rects.push(AddDebugInformationDebugRectangle::new(
        geometry,
        gs,
        width,
        RenderScope::PageMainStream,
        RenderOrder::OcrForeground { sub: 0 },
    ));
}

pub fn process_from_styles_and_formulas(
    debug: bool,
    document: StylesAndFormulasIrDocument,
) -> Result<AddDebugInformationIrDocument, StageError> {
    process(debug, skip_translation_to_translation(document))
}

pub fn process(
    debug: bool,
    mut document: TranslationIrDocument,
) -> Result<AddDebugInformationIrDocument, StageError> {
    let mut palette = Palette {
        selections: HashMap::new(),
    };
    let mut graphic_ops = std::mem::take(document.graphic_ops_mut());
    let mut graphic_states = std::mem::take(document.graphic_states_mut());
    let mut pages = std::mem::take(document.pages_mut());
    let mut out_pages = Vec::with_capacity(pages.len());
    for mut page in pages.drain(..) {
        if debug {
            let b = *page.cropbox();
            let number = page.page_number().0 + 1;
            let mut styles = std::mem::take(page.styles_mut());
            let mut new_labels = Vec::new();
            let mut new_rects = Vec::new();
            let page_y2 = b.y2 - (b.y2 - b.y) * 0.02;
            push_label(
                &mut new_labels,
                &mut styles,
                &mut graphic_ops,
                &mut graphic_states,
                &mut palette,
                format!("pagenumber: {number}"),
                &BLUE,
                BoundingBox {
                    x: b.x + (b.x2 - b.x) * 0.02,
                    y: page_y2,
                    x2: b.x2,
                    y2: page_y2,
                },
                4.,
            );
            for paragraph in page.paragraphs() {
                if paragraph.content().is_empty()
                    || matches!(paragraph.origin(), ParagraphOrigin::ContentFilterHint { .. })
                {
                    continue;
                }
                let pb = paragraph
                    .bounding_box()
                    .ok_or_else(|| StageError::failed("paragraph.box"))?;
                push_rectangle(
                    &mut new_rects,
                    &mut graphic_ops,
                    &mut graphic_states,
                    &mut palette,
                    DebugRectangleGeometry::TrackParagraphY {
                        paragraph_id: *paragraph.id(),
                    },
                    &BLUE,
                    None,
                );
                let label = match paragraph.origin() {
                    ParagraphOrigin::DocumentText {
                        debug_id,
                        raw_layout_label,
                        ..
                    } if !debug_id.0.is_empty() => {
                        format!("paragraph[{}]-[{}]", debug_id.0, raw_layout_label)
                    }
                    _ => "paragraph".into(),
                };
                push_label(
                    &mut new_labels,
                    &mut styles,
                    &mut graphic_ops,
                    &mut graphic_states,
                    &mut palette,
                    label,
                    &BLUE,
                    pb,
                    4.,
                );
                for comp in paragraph.content() {
                    if let TranslationParagraphContent::Formula { id } = comp {
                        let formula = page
                            .formulas()
                            .try_get(*id)
                            .ok_or_else(|| StageError::failed("formula missing in FormulaPool"))?;
                        let fb = formula.bounding_box;
                        push_label(
                            &mut new_labels,
                            &mut styles,
                            &mut graphic_ops,
                            &mut graphic_states,
                            &mut palette,
                            "formula".into(),
                            &ORANGE,
                            fb,
                            4.,
                        );
                        push_rectangle(
                            &mut new_rects,
                            &mut graphic_ops,
                            &mut graphic_states,
                            &mut palette,
                            DebugRectangleGeometry::Fixed { bounding_box: fb },
                            &ORANGE,
                            None,
                        );
                        for ch in &formula.characters {
                            let vb = match ch.payload() {
                                babeldoc_ir::StylesAndFormulasCharacterPayload::SourceGlyph {
                                    visual_bbox,
                                    ..
                                }
                                | babeldoc_ir::StylesAndFormulasCharacterPayload::SyntheticSpace {
                                    visual_bbox,
                                } => *visual_bbox,
                            };
                            push_rectangle(
                                &mut new_rects,
                                &mut graphic_ops,
                                &mut graphic_states,
                                &mut palette,
                                DebugRectangleGeometry::Fixed { bounding_box: vb },
                                &TEAL,
                                Some(0.2),
                            );
                        }
                    }
                }
                for xo in page.xobjects() {
                    let xb = xo
                        .bounding_box()
                        .ok_or_else(|| StageError::failed("xobject.box"))?;
                    push_rectangle(
                        &mut new_rects,
                        &mut graphic_ops,
                        &mut graphic_states,
                        &mut palette,
                        DebugRectangleGeometry::Fixed { bounding_box: xb },
                        &YELLOW,
                        None,
                    );
                }
                for form in page.forms() {
                    let label = match form.payload() {
                        FormPayload::XobjRef { name, .. } => {
                            format!("Form[{name}]")
                        }
                        FormPayload::InlineImage { .. } => "Form[inline]".into(),
                    };
                    let fb = *form.bounding_box();
                    push_label(
                        &mut new_labels,
                        &mut styles,
                        &mut graphic_ops,
                        &mut graphic_states,
                        &mut palette,
                        label,
                        &PINK,
                        fb,
                        0.4,
                    );
                    push_rectangle(
                        &mut new_rects,
                        &mut graphic_ops,
                        &mut graphic_states,
                        &mut palette,
                        DebugRectangleGeometry::Fixed { bounding_box: fb },
                        &PINK,
                        None,
                    );
                }
            }
            page.set_styles(styles);
            let mut rects: Vec<_> = page
                .debug_rectangles()
                .iter()
                .cloned()
                .map(|r| r.into_add_debug_information())
                .collect();
            rects.extend(new_rects);
            let mut labels: Vec<_> = page
                .debug_labels()
                .iter()
                .cloned()
                .map(|l| l.into_add_debug_information())
                .collect();
            labels.extend(new_labels);

            let xobjects = page
                .xobjects()
                .iter()
                .cloned()
                .map(|x| x.into_add_debug_information())
                .collect();
            let layouts = page
                .layouts()
                .iter()
                .cloned()
                .map(|l| l.into_add_debug_information())
                .collect();
            let chars = page
                .ungrouped_characters()
                .iter()
                .cloned()
                .map(|c| {
                    let payload = c.payload().clone().into_add_debug_information();
                    c.into_add_debug_information(payload)
                })
                .collect();
            let curves = page
                .curves()
                .iter()
                .cloned()
                .map(|c| c.into_add_debug_information())
                .collect();
            let forms = page
                .forms()
                .iter()
                .cloned()
                .map(|f| f.into_add_debug_information())
                .collect();
            let paragraphs = std::mem::take(page.paragraphs_mut())
                .into_iter()
                .map(|mut para| {
                    let content = tr_content_to_adi_content(std::mem::take(para.content_mut()));
                    let source_content =
                        tr_content_to_adi_content(std::mem::take(para.source_content_mut()));
                    para.into_add_debug_information(content, source_content)
                })
                .collect();
            out_pages.push(page.into_add_debug_information(
                xobjects, layouts, rects, labels, paragraphs, chars, curves, forms,
            ));
        } else {
            let xobjects = page
                .xobjects()
                .iter()
                .cloned()
                .map(|x| x.into_add_debug_information())
                .collect();
            let layouts = page
                .layouts()
                .iter()
                .cloned()
                .map(|l| l.into_add_debug_information())
                .collect();
            let rects = page
                .debug_rectangles()
                .iter()
                .cloned()
                .map(|r| r.into_add_debug_information())
                .collect();
            let labels = page
                .debug_labels()
                .iter()
                .cloned()
                .map(|l| l.into_add_debug_information())
                .collect();
            let chars = page
                .ungrouped_characters()
                .iter()
                .cloned()
                .map(|c| {
                    let payload = c.payload().clone().into_add_debug_information();
                    c.into_add_debug_information(payload)
                })
                .collect();
            let curves = page
                .curves()
                .iter()
                .cloned()
                .map(|c| c.into_add_debug_information())
                .collect();
            let forms = page
                .forms()
                .iter()
                .cloned()
                .map(|f| f.into_add_debug_information())
                .collect();
            let paragraphs = std::mem::take(page.paragraphs_mut())
                .into_iter()
                .map(|mut para| {
                    let content = tr_content_to_adi_content(std::mem::take(para.content_mut()));
                    let source_content =
                        tr_content_to_adi_content(std::mem::take(para.source_content_mut()));
                    para.into_add_debug_information(content, source_content)
                })
                .collect();
            out_pages.push(page.into_add_debug_information(
                xobjects, layouts, rects, labels, paragraphs, chars, curves, forms,
            ));
        }
    }
    document.set_graphic_ops(graphic_ops);
    document.set_graphic_states(graphic_states);
    Ok(document.into_add_debug_information(out_pages))
}
