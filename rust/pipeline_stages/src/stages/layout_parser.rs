//! 0.6.4 model-box conversion and fallback lines. No Python objects or callbacks.
use crate::shared::layout_helper::decode_status_text;
use crate::{ProgressReporter, StageError};
use babeldoc_ir::{
    BoundingBox, CharacterStyle, DebugRectangleGeometry, GraphicState, GraphicStateId, LayoutId,
    LayoutParserCharacterPayload, LayoutParserDebugLabel, LayoutParserDebugRectangle,
    LayoutParserIrDocument, LayoutParserIrPage, LayoutParserLayoutRegion,
    ParagraphFinderIrDocument, ParserIrDocument, RenderOrder, RenderScope, ScanDetectionIrDocument,
    push_graphic_op_chain,
};

#[derive(Clone, Debug)]
pub struct Character {
    pub visual_bbox_present: bool,
    pub bounds: Option<[Option<f64>; 4]>,
    pub unicode: Option<String>,
    pub vertical: Option<bool>,
}
#[derive(Clone, Debug)]
pub struct PageInput {
    pub page_number: Option<i64>,
    pub characters: Vec<Character>,
}
#[derive(Clone, Copy, Debug)]
pub enum Coordinate {
    F32(f32),
    F64(f64),
}
#[derive(Clone, Debug)]
pub struct ModelBox {
    pub xyxy: [Coordinate; 4],
    pub conf: f64,
    pub class_name: String,
}
#[derive(Clone, Debug)]
pub struct PageResult {
    pub index: Option<usize>,
    pub mediabox: Option<[f64; 2]>,
    pub boxes: Vec<ModelBox>,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConversionError {
    Nan,
    Infinite,
}
impl Coordinate {
    fn calc(self, h: f64, mode: usize) -> f64 {
        match self {
            Self::F32(v) => {
                (match mode {
                    0 => v - 1.,
                    1 => h as f32 - v - 1.,
                    2 => v + 1.,
                    _ => h as f32 - v + 1.,
                }) as f64
            }
            Self::F64(v) => match mode {
                0 => v - 1.,
                1 => h - v - 1.,
                2 => v + 1.,
                _ => h - v + 1.,
            },
        }
    }
}
pub fn convert_box(xyxy: [Coordinate; 4], size: [f64; 2]) -> Result<[f64; 4], ConversionError> {
    let [w, h] = size.map(f64::ceil);
    let a = [
        xyxy[0].calc(h, 0),
        xyxy[3].calc(h, 1),
        xyxy[2].calc(h, 2),
        xyxy[1].calc(h, 3),
    ];
    if a.iter().chain([&w, &h]).any(|v| v.is_nan()) {
        return Err(ConversionError::Nan);
    }
    if a.iter().chain([&w, &h]).any(|v| v.is_infinite()) {
        return Err(ConversionError::Infinite);
    }
    // numpy.clip applies the upper bound last, including inverted bounds.
    Ok(std::array::from_fn(|i| {
        a[i].trunc()
            .max(0.)
            .min(if i % 2 == 0 { w - 1. } else { h - 1. })
    }))
}
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(-0.0, |r, x| r + x);
    }
    if n <= 128 {
        let mut r: [f64; 8] = a[..8].try_into().unwrap();
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut out = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            out += a[i];
            i += 1;
        }
        return out;
    }
    let mid = (n / 2) / 8 * 8;
    pairwise_sum(&a[..mid]) + pairwise_sum(&a[mid..])
}
pub fn mean(a: &[f64]) -> f64 {
    pairwise_sum(a) / a.len() as f64
}
fn mean_or(a: &[f64], fallback: f64) -> f64 {
    if a.is_empty() { fallback } else { mean(a) }
}
fn groups(n: usize, neighbor: impl Fn(usize, usize) -> bool) -> Vec<Vec<usize>> {
    let mut labels = vec![usize::MAX; n];
    let mut label = 0;
    for i in 0..n {
        if labels[i] != usize::MAX {
            continue;
        }
        let mut stack = vec![i];
        while let Some(k) = stack.pop() {
            if labels[k] != usize::MAX {
                continue;
            }
            labels[k] = label;
            for q in 0..n {
                if labels[q] == usize::MAX && neighbor(k, q) {
                    stack.push(q);
                }
            }
        }
        label += 1;
    }
    let mut result = vec![Vec::new(); label];
    for (i, l) in labels.into_iter().enumerate() {
        result[l].push(i);
    }
    result
}
pub fn euclidean_groups(points: &[f64], eps: f64) -> Vec<Vec<usize>> {
    groups(points.len(), |k, q| {
        let (x, y) = (points[k], points[q]);
        if points.len() <= 11 {
            k == q || x * x - 2. * x * y + y * y <= eps * eps
        } else {
            (x - y).abs() <= eps
        }
    })
}
#[derive(Clone, Debug)]
struct Char {
    b: [f64; 4],
    vertical: bool,
}
type Line = Vec<Char>;
fn bbox(line: &Line) -> [f64; 4] {
    [
        line.iter().map(|c| c.b[0]).fold(f64::INFINITY, f64::min),
        line.iter().map(|c| c.b[1]).fold(f64::INFINITY, f64::min),
        line.iter()
            .map(|c| c.b[2])
            .fold(f64::NEG_INFINITY, f64::max),
        line.iter()
            .map(|c| c.b[3])
            .fold(f64::NEG_INFINITY, f64::max),
    ]
}
fn sorted(line: &mut Line, axis: usize) {
    line.sort_by(|a, b| a.b[axis].partial_cmp(&b.b[axis]).unwrap());
}
fn cluster(mut chars: Line, vertical: bool) -> Result<Vec<Line>, StageError> {
    let main = usize::from(vertical);
    let secondary = 1 - main;
    sorted(&mut chars, secondary);
    let mut bands: Vec<(Line, f64, f64)> = vec![];
    for c in chars {
        let start = c.b[secondary];
        let end = c.b[secondary + 2];
        let size = end - start;
        let mut best = None;
        let mut ratio = 0.5;
        for i in (0..bands.len()).rev() {
            if bands[i].2 < start {
                break;
            }
            let overlap = (end.min(bands[i].2) - start.max(bands[i].1)).max(0.);
            if size > 0. && overlap / size > ratio {
                ratio = overlap / size;
                best = Some(i);
            }
        }
        if let Some(i) = best {
            let mut band = bands.remove(i);
            band.0.push(c);
            band.1 = band.1.min(start);
            band.2 = band.2.max(end);
            bands.push(band);
        } else {
            bands.push((vec![c], start, end));
        }
    }
    let mut lines = vec![];
    for (band, _, _) in bands {
        let sizes: Vec<_> = band
            .iter()
            .map(|c| c.b[main + 2] - c.b[main])
            .filter(|s| *s > 0.)
            .collect();
        let eps = mean_or(&sizes, 10.) * 3.5;
        let centers: Vec<_> = band
            .iter()
            .map(|c| [(c.b[0] + c.b[2]) / 2., (c.b[1] + c.b[3]) / 2.])
            .collect();
        if !eps.is_finite() || eps <= 0. || centers.iter().flatten().any(|x| !x.is_finite()) {
            return Err(StageError::failed("invalid DBSCAN input"));
        }
        for g in groups(band.len(), |i, j| {
            (centers[i][0] - centers[j][0]).abs() + (centers[i][1] - centers[j][1]).abs() <= eps
        }) {
            let mut line: Line = g.iter().map(|i| band[*i].clone()).collect();
            sorted(&mut line, main);
            lines.push(line);
        }
    }
    let mut out = vec![];
    for line in lines {
        let b = bbox(&line);
        let sizes: Vec<_> = line
            .iter()
            .map(|c| c.b[secondary + 2] - c.b[secondary])
            .filter(|s| *s > 0.)
            .collect();
        let max_size = sizes.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !sizes.is_empty() && b[secondary + 2] - b[secondary] > max_size * 1.5 && line.len() > 1 {
            let centers: Vec<_> = line
                .iter()
                .map(|c| (c.b[secondary] + c.b[secondary + 2]) / 2.)
                .collect();
            let eps = max_size * 0.5;
            if !eps.is_finite() || eps <= 0. || centers.iter().any(|x| !x.is_finite()) {
                return Err(StageError::failed("invalid split DBSCAN input"));
            }
            for g in euclidean_groups(&centers, eps) {
                let mut sub: Line = g.iter().map(|i| line[*i].clone()).collect();
                sorted(&mut sub, main);
                out.push(sub);
            }
        } else {
            out.push(line);
        }
    }
    Ok(out)
}
fn merge(mut lines: Vec<Line>) -> Vec<Line> {
    let mut out = vec![];
    let mut skip = vec![false; lines.len()];
    for i in 0..lines.len() {
        if skip[i] {
            continue;
        }
        let mut b1 = bbox(&lines[i]);
        let heights: Vec<_> = lines[i]
            .iter()
            .map(|c| c.b[3] - c.b[1])
            .filter(|s| *s > 0.)
            .collect();
        let max_gap = mean_or(&heights, 0.) * 1.5;
        let mut merged = false;
        for j in i + 1..lines.len() {
            if skip[j] {
                continue;
            }
            let b2 = bbox(&lines[j]);
            if b1[1] - b2[3] > max_gap {
                break;
            }
            let inter = (b1[2].min(b2[2]) - b1[0].max(b2[0])).max(0.)
                * (b1[3].min(b2[3]) - b1[1].max(b2[1])).max(0.);
            let area = |b: [f64; 4]| {
                if b[2] > b[0] && b[3] > b[1] {
                    (b[2] - b[0]) * (b[3] - b[1])
                } else {
                    0.
                }
            };
            let (a1, a2) = (area(b1), area(b2));
            let mut join = false;
            if a2 > 0. && a1 >= a2 && inter / a2 > 0.6 {
                join = true;
            } else if a1 > 0. && a2 > a1 && inter / a1 > 0.6 {
                let old = lines[i].clone();
                lines[j].extend(old);
                lines.swap(i, j);
                skip[j] = true;
                merged = true;
                b1 = [
                    b1[0].min(b2[0]),
                    b1[1].min(b2[1]),
                    b1[2].max(b2[2]),
                    b1[3].max(b2[3]),
                ];
                continue;
            } else {
                let main = usize::from(lines[i][0].vertical);
                let secondary = 1 - main;
                let s1 = b1[secondary + 2] - b1[secondary];
                let s2 = b2[secondary + 2] - b2[secondary];
                if s1 > 0. && s2 > 0. {
                    let overlap = (b1[secondary + 2].min(b2[secondary + 2])
                        - b1[secondary].max(b2[secondary]))
                    .max(0.);
                    if overlap / s1 > 0.7 && overlap / s2 > 0.7 {
                        let gap = b1[main].max(b2[main]) - b1[main + 2].min(b2[main + 2]);
                        if gap >= 0. {
                            let sizes: Vec<_> = lines[i]
                                .iter()
                                .chain(&lines[j])
                                .map(|c| c.b[main + 2] - c.b[main])
                                .filter(|s| *s > 0.)
                                .collect();
                            let avg = mean_or(&sizes, 0.);
                            join = avg > 0. && gap < avg * 1.5;
                        }
                    }
                }
            }
            if join {
                let other = lines[j].clone();
                lines[i].extend(other);
                skip[j] = true;
                merged = true;
                b1 = [
                    b1[0].min(b2[0]),
                    b1[1].min(b2[1]),
                    b1[2].max(b2[2]),
                    b1[3].max(b2[3]),
                ];
            }
        }
        if merged {
            let axis = usize::from(lines[i][0].vertical);
            sorted(&mut lines[i], axis);
        }
        out.push(lines[i].clone());
    }
    out
}
pub fn fallback_lines(chars: &[Character]) -> Result<Vec<[f64; 4]>, StageError> {
    let mut horizontal = vec![];
    let mut vertical = vec![];
    for c in chars {
        let b = c
            .bounds
            .ok_or_else(|| StageError::failed("missing visual bbox or box"))?;
        let mut values = [0.; 4];
        for i in 0..4 {
            values[i] = b[i]
                .filter(|x| x.is_finite())
                .ok_or_else(|| StageError::failed("invalid coordinate"))?;
        }
        if c.unicode.is_none() {
            return Err(StageError::failed("missing unicode"));
        }
        let char = Char {
            b: values,
            vertical: c.vertical.unwrap_or(false),
        };
        if char.vertical {
            vertical.push(char);
        } else {
            horizontal.push(char);
        }
    }
    let mut lines = cluster(horizontal, false)?;
    lines.extend(cluster(vertical, true)?);
    let position = |line: &Line| {
        let y: Vec<_> = line.iter().map(|c| (c.b[1] + c.b[3]) / 2.).collect();
        let x: Vec<_> = line.iter().map(|c| (c.b[0] + c.b[2]) / 2.).collect();
        (-mean(&y), mean(&x))
    };
    lines.sort_by(|a, b| position(a).partial_cmp(&position(b)).unwrap());
    Ok(merge(lines).iter().map(bbox).collect())
}

pub fn from_parser(mut document: ParserIrDocument) -> LayoutParserIrDocument {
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
            let curves = std::mem::take(page.curves_mut())
                .into_iter()
                .map(|c| c.into_layout_parser())
                .collect();
            let forms = std::mem::take(page.forms_mut())
                .into_iter()
                .map(|f| f.into_layout_parser())
                .collect();
            page.into_layout_parser(
                xobjects,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                chars,
                curves,
                forms,
            )
        })
        .collect();
    document.into_layout_parser(pages)
}

pub fn from_scan_detection(document: ScanDetectionIrDocument) -> LayoutParserIrDocument {
    super::scan_detection::into_layout_parser(document)
}

pub fn into_paragraph_finder(mut document: LayoutParserIrDocument) -> ParagraphFinderIrDocument {
    let pages = std::mem::take(document.pages_mut())
        .into_iter()
        .map(|mut page| {
            let xobjects = page
                .xobjects()
                .iter()
                .cloned()
                .map(|x| x.into_paragraph_finder())
                .collect();
            let layouts = std::mem::take(page.layouts_mut())
                .into_iter()
                .map(|l| l.into_paragraph_finder())
                .collect();
            let rects = std::mem::take(page.debug_rectangles_mut())
                .into_iter()
                .map(|r| r.into_paragraph_finder())
                .collect();
            let labels = std::mem::take(page.debug_labels_mut())
                .into_iter()
                .map(|l| l.into_paragraph_finder())
                .collect();
            let chars = page
                .ungrouped_characters()
                .iter()
                .cloned()
                .map(|c| {
                    let payload = c.payload().clone().into_paragraph_finder();
                    c.into_paragraph_finder(None, payload)
                })
                .collect();
            let curves = page
                .curves()
                .iter()
                .cloned()
                .map(|c| c.into_paragraph_finder())
                .collect();
            let forms = page
                .forms()
                .iter()
                .cloned()
                .map(|f| f.into_paragraph_finder())
                .collect();
            page.into_paragraph_finder(
                xobjects,
                layouts,
                rects,
                labels,
                Vec::new(),
                chars,
                curves,
                forms,
            )
        })
        .collect();
    document.into_paragraph_finder(pages)
}

pub fn page_inputs(
    document: &LayoutParserIrDocument,
    characters: bool,
) -> Result<Vec<PageInput>, StageError> {
    let mut out = vec![];
    for page in document.pages() {
        let mut chars = vec![];
        if characters {
            for c in page.ungrouped_characters() {
                let LayoutParserCharacterPayload::SourceGlyph {
                    decode,
                    visual_bbox,
                    ..
                } = c.payload();
                chars.push(Character {
                    visual_bbox_present: true,
                    bounds: Some([
                        Some(visual_bbox.x),
                        Some(visual_bbox.y),
                        Some(visual_bbox.x2),
                        Some(visual_bbox.y2),
                    ]),
                    unicode: Some(decode_status_text(decode).into_owned()),
                    vertical: Some(*c.vertical()),
                });
            }
        }
        out.push(PageInput {
            page_number: Some(page.page_number().0 as i64),
            characters: chars,
        });
    }
    Ok(out)
}

fn box_value(b: [f64; 4]) -> BoundingBox {
    BoundingBox {
        x: b[0],
        y: b[1],
        x2: b[2],
        y2: b[3],
    }
}

pub fn apply_model(
    document: &mut LayoutParserIrDocument,
    result: &PageResult,
) -> Result<(), StageError> {
    // Conversion is deliberately complete before publication, including foreign pages.
    let mut layouts = vec![];
    for (i, b) in result.boxes.iter().enumerate() {
        let bounds = convert_box(
            b.xyxy,
            result
                .mediabox
                .ok_or_else(|| StageError::failed("missing mediabox"))?,
        )
        .map_err(|e| StageError::failed(format!("{e:?}")))?;
        layouts.push(LayoutParserLayoutRegion::new(
            LayoutId(i as u32 + 1),
            box_value(bounds),
            b.class_name.clone(),
        ));
    }
    if let Some(index) = result.index {
        let page = document
            .pages_mut()
            .get_mut(index)
            .ok_or_else(|| StageError::failed("layout page index out of bounds"))?;
        page.set_layouts(layouts);
    }
    Ok(())
}

fn debug_boxes(page: &mut LayoutParserIrPage, green: GraphicStateId) -> Result<(), StageError> {
    let layouts: Vec<(BoundingBox, String)> = page
        .layouts()
        .iter()
        .map(|layout| (*layout.bounding_box(), layout.class_name().clone()))
        .collect();
    for (b, class) in layouts {
        let scale = if class == "fallback_line" { 0.1 } else { 1. };
        page.debug_rectangles_mut().push(LayoutParserDebugRectangle::new(
            DebugRectangleGeometry::Fixed { bounding_box: b },
            green,
            Some(0.4 * scale),
            RenderScope::PageMainStream,
            RenderOrder::OcrForeground { sub: 0 },
        ));
        let style_id = page.styles_mut().push(CharacterStyle {
            graphic_state: green,
            font_key: Some("base".into()),
            font_size: Some(4. * scale),
        });
        page.debug_labels_mut().push(LayoutParserDebugLabel::new(
            BoundingBox {
                x: b.x,
                y: b.y2,
                x2: b.x2,
                y2: b.y2 + 5.,
            },
            style_id,
            class,
        ));
    }
    Ok(())
}

fn fallback_page(
    page: &mut LayoutParserIrPage,
    green: Option<GraphicStateId>,
) -> Result<(), StageError> {
    let chars: Vec<Character> = page
        .ungrouped_characters()
        .iter()
        .map(|c| {
            let LayoutParserCharacterPayload::SourceGlyph {
                decode,
                visual_bbox,
                ..
            } = c.payload();
            Character {
                visual_bbox_present: true,
                bounds: Some([
                    Some(visual_bbox.x),
                    Some(visual_bbox.y),
                    Some(visual_bbox.x2),
                    Some(visual_bbox.y2),
                ]),
                unicode: Some(decode_status_text(decode).into_owned()),
                vertical: Some(*c.vertical()),
            }
        })
        .collect();
    if chars.is_empty() {
        return Ok(());
    }
    let mut layout_len = page.layouts().len();
    for b in fallback_lines(&chars)? {
        let id = LayoutId(layout_len as u32 + 1);
        page.layouts_mut().push(LayoutParserLayoutRegion::new(
            id,
            box_value(b),
            "fallback_line".into(),
        ));
        layout_len += 1;
    }
    if let Some(green) = green {
        debug_boxes(page, green)?;
    }
    Ok(())
}

pub fn fallback_in_place<P: ProgressReporter>(
    document: &mut LayoutParserIrDocument,
    debug: bool,
    progress: &P,
) -> Result<(), StageError> {
    let green = if debug {
        let tail = push_graphic_op_chain(
            document.graphic_ops_mut(),
            crate::shared::style::GREEN.graphic_ops(),
        );
        Some(document.graphic_states_mut().push(GraphicState::Chain {
            tail,
            target_ctm: None,
        }))
    } else {
        None
    };
    for page in document.pages_mut() {
        let _ = fallback_page(page, green);
        let _ = progress.report(1, None);
    }
    Ok(())
}

pub fn fallback<P: ProgressReporter>(
    mut document: LayoutParserIrDocument,
    debug: bool,
    progress: &P,
) -> Result<ParagraphFinderIrDocument, StageError> {
    fallback_in_place(&mut document, debug, progress)?;
    Ok(into_paragraph_finder(document))
}

