use std::{collections::HashSet, fmt};

use crate::{
    generated::{
        ClipId, ClipNode, ColorArg, GraphicOp, GraphicOpId, GraphicOpNode, GraphicState,
        GraphicStateId, PdfMatrix,
    },
    pools::{ClipPool, GraphicOpPool, GraphicStatePool},
};

type Matrix6 = [f64; 6];
const MATRIX_IDENTITY: Matrix6 = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

#[inline]
pub fn norm_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0f64.to_bits()
    } else {
        x.to_bits()
    }
}

pub fn matrix_bits(m: PdfMatrix) -> [u64; 6] {
    [
        norm_f64_bits(m.a),
        norm_f64_bits(m.b),
        norm_f64_bits(m.c),
        norm_f64_bits(m.d),
        norm_f64_bits(m.e),
        norm_f64_bits(m.f),
    ]
}

fn to_matrix6(m: PdfMatrix) -> Matrix6 {
    [m.a, m.b, m.c, m.d, m.e, m.f]
}

fn mul_matrix(l: Matrix6, r: Matrix6) -> Matrix6 {
    let [a1, b1, c1, d1, e1, f1] = l;
    let [a0, b0, c0, d0, e0, f0] = r;
    [
        a0 * a1 + c0 * b1,
        b0 * a1 + d0 * b1,
        a0 * c1 + c0 * d1,
        b0 * c1 + d0 * d1,
        a0 * e1 + c0 * f1 + e0,
        b0 * e1 + d0 * f1 + f0,
    ]
}

fn try_invert_matrix(m: Matrix6) -> Option<Matrix6> {
    if m.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let [a, b, c, d, e, f] = m;
    let det = a * d - b * c;
    if !det.is_finite() || det.abs() < 1e-10 {
        return None;
    }
    let inv = [
        d / det,
        -b / det,
        -c / det,
        a / det,
        (c * f - d * e) / det,
        (b * e - a * f) / det,
    ];
    inv.iter().all(|x| x.is_finite()).then_some(inv)
}

fn format_compact_9(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x == f64::INFINITY {
        return "inf".into();
    }
    if x == f64::NEG_INFINITY {
        return "-inf".into();
    }
    let clean = if x.abs() < 1e-12 { 0.0 } else { x };
    let formatted = format!("{clean:.9}");
    let trimmed = if formatted.contains('.') {
        formatted.trim_end_matches('0').trim_end_matches('.')
    } else {
        formatted.as_str()
    };
    if trimmed == "-0" {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn format_cm_matrix(m: Matrix6) -> String {
    m.iter()
        .map(|&x| format_compact_9(x))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Computes `(M, M_inv)` to temporarily execute a CTM-aware operator under `source`
/// when the active stream CTM is `target`. Returns `None` if `source == target`,
/// the relative transform is identity within `1e-9`, or inversion fails.
pub fn relative_ctm_transform(
    source: PdfMatrix,
    target: PdfMatrix,
) -> Option<(Matrix6, Matrix6)> {
    let source = to_matrix6(source);
    let target = to_matrix6(target);
    if source == target {
        return None;
    }
    let target_inv = try_invert_matrix(target)?;
    let m = mul_matrix(source, target_inv);
    if m.iter()
        .zip(MATRIX_IDENTITY)
        .all(|(x, y)| (x - y).abs() <= 1e-9)
    {
        return None;
    }
    let m_inv = try_invert_matrix(m)?;
    Some((m, m_inv))
}

/// Wraps a CTM-aware graphics operator (`gs`) so it executes under `source` CTM
/// when the active stream CTM is `target`, then restores `target`.
///
/// Falls back to unwrapped `op_text` if `source == target`, the relative
/// transform is identity, or either `target` or the relative transform is
/// singular / non-finite.
pub fn format_ctm_aware_op(op_text: &str, source: PdfMatrix, target: PdfMatrix) -> String {
    match relative_ctm_transform(source, target) {
        Some((m, m_inv)) => format!(
            "{} cm {op_text} {} cm",
            format_cm_matrix(m),
            format_cm_matrix(m_inv)
        ),
        None => op_text.to_owned(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphicOpError {
    InvalidNodeId(GraphicOpId),
    CycleDetected(GraphicOpId),
    InvalidClipId(ClipId),
    ClipCycleDetected(ClipId),
}

impl fmt::Display for GraphicOpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidNodeId(id) => write!(f, "invalid GraphicOpId({})", id.0),
            Self::CycleDetected(id) => write!(f, "cycle detected at GraphicOpId({})", id.0),
            Self::InvalidClipId(id) => write!(f, "invalid ClipId({})", id.0),
            Self::ClipCycleDetected(id) => write!(f, "cycle detected at ClipId({})", id.0),
        }
    }
}

impl std::error::Error for GraphicOpError {}

/// Replacement-key identity for last-occurrence deduplication within a `q`/`Q` scope.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GraphicReplaceKey {
    LineWidth,
    Flatness,
    LineCap,
    LineJoin,
    MiterLimit,
    LineDash,
    RenderingIntent,
    FillColorSpace,
    StrokeColorSpace,
    FillGray,
    StrokeGray,
    FillRgb,
    StrokeRgb,
    FillCmyk,
    StrokeCmyk,
    FillSc,
    StrokeSc,
    FillScn,
    StrokeScn,
    ExtGState { name: String, ctm_bits: [u64; 6] },
    TextRenderingMode,
}

pub fn graphic_op_replace_key(op: &GraphicOp) -> Option<GraphicReplaceKey> {
    Some(match op {
        GraphicOp::LineWidth(_) => GraphicReplaceKey::LineWidth,
        GraphicOp::Flatness(_) => GraphicReplaceKey::Flatness,
        GraphicOp::LineCap(_) => GraphicReplaceKey::LineCap,
        GraphicOp::LineJoin(_) => GraphicReplaceKey::LineJoin,
        GraphicOp::MiterLimit(_) => GraphicReplaceKey::MiterLimit,
        GraphicOp::LineDash { .. } => GraphicReplaceKey::LineDash,
        GraphicOp::RenderingIntent(_) => GraphicReplaceKey::RenderingIntent,
        GraphicOp::FillColorSpace(_) => GraphicReplaceKey::FillColorSpace,
        GraphicOp::StrokeColorSpace(_) => GraphicReplaceKey::StrokeColorSpace,
        GraphicOp::FillGray(_) => GraphicReplaceKey::FillGray,
        GraphicOp::StrokeGray(_) => GraphicReplaceKey::StrokeGray,
        GraphicOp::FillRgb { .. } => GraphicReplaceKey::FillRgb,
        GraphicOp::StrokeRgb { .. } => GraphicReplaceKey::StrokeRgb,
        GraphicOp::FillCmyk { .. } => GraphicReplaceKey::FillCmyk,
        GraphicOp::StrokeCmyk { .. } => GraphicReplaceKey::StrokeCmyk,
        GraphicOp::FillSc(_) => GraphicReplaceKey::FillSc,
        GraphicOp::StrokeSc(_) => GraphicReplaceKey::StrokeSc,
        GraphicOp::FillScn(_) => GraphicReplaceKey::FillScn,
        GraphicOp::StrokeScn(_) => GraphicReplaceKey::StrokeScn,
        GraphicOp::ExtGState { name, ctm } => GraphicReplaceKey::ExtGState {
            name: name.clone(),
            ctm_bits: matrix_bits(*ctm),
        },
        GraphicOp::TextRenderingMode(_) => GraphicReplaceKey::TextRenderingMode,
        GraphicOp::Passthrough(_) => return None,
    })
}

/// Collects the effective chronological sequence of [`GraphicOp`]s from `tail`,
/// applying last-occurrence deduplication for keyed ops (including `(name, ctm)` for `ExtGState`).
pub fn collect_effective_ops<'a>(
    tail: Option<GraphicOpId>,
    pool: &'a GraphicOpPool,
) -> Result<Vec<&'a GraphicOp>, GraphicOpError> {
    let mut rev_ops = Vec::new();
    let mut seen_keys = HashSet::new();
    let mut current = tail;
    let mut steps = 0usize;
    let limit = pool.len();
    while let Some(id) = current {
        let node = pool
            .try_get(id)
            .ok_or(GraphicOpError::InvalidNodeId(id))?;
        if steps >= limit {
            return Err(GraphicOpError::CycleDetected(id));
        }
        let keep = match graphic_op_replace_key(&node.op) {
            Some(key) => seen_keys.insert(key),
            None => true,
        };
        if keep {
            rev_ops.push(&node.op);
        }
        current = node.parent;
        steps += 1;
    }
    rev_ops.reverse();
    Ok(rev_ops)
}

/// Collects the chronological chain of [`ClipNode`]s from `tail`.
pub fn collect_clips<'a>(
    tail: Option<ClipId>,
    pool: &'a ClipPool,
) -> Result<Vec<&'a ClipNode>, GraphicOpError> {
    let mut rev_clips = Vec::new();
    let mut current = tail;
    let mut steps = 0usize;
    let limit = pool.len();
    while let Some(id) = current {
        let node = pool
            .try_get(id)
            .ok_or(GraphicOpError::InvalidClipId(id))?;
        if steps >= limit {
            return Err(GraphicOpError::ClipCycleDetected(id));
        }
        rev_clips.push(node);
        current = node.parent;
        steps += 1;
    }
    rev_clips.reverse();
    Ok(rev_clips)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuantizedFloat {
    Finite { int_bits: u64, frac: i64 },
    PosInf,
    NegInf,
    Nan,
}

fn quantize_f64(x: f64, scale: i64) -> QuantizedFloat {
    if x.is_nan() {
        return QuantizedFloat::Nan;
    }
    if x == f64::INFINITY {
        return QuantizedFloat::PosInf;
    }
    if x == f64::NEG_INFINITY {
        return QuantizedFloat::NegInf;
    }
    let mut int_part = x.trunc();
    let mut frac = (x.fract() * (scale as f64)).round() as i64;
    if frac >= scale {
        int_part += 1.0;
        frac -= scale;
    } else if frac <= -scale {
        int_part -= 1.0;
        frac += scale;
    }
    QuantizedFloat::Finite {
        int_bits: norm_f64_bits(int_part),
        frac,
    }
}

fn quantize_op_f64(x: f64) -> QuantizedFloat {
    quantize_f64(x, 1_000_000)
}

fn quantize_matrix6(m: Matrix6, scale: i64) -> [QuantizedFloat; 6] {
    [
        quantize_f64(m[0], scale),
        quantize_f64(m[1], scale),
        quantize_f64(m[2], scale),
        quantize_f64(m[3], scale),
        quantize_f64(m[4], scale),
        quantize_f64(m[5], scale),
    ]
}

#[derive(Debug, PartialEq, Eq)]
enum ComparableColorArg<'a> {
    Number(QuantizedFloat),
    Name(&'a str),
}

#[derive(Debug, PartialEq, Eq)]
enum ComparableOp<'a> {
    LineWidth(QuantizedFloat),
    Flatness(QuantizedFloat),
    LineCap(i64),
    LineJoin(i64),
    MiterLimit(QuantizedFloat),
    LineDash {
        array: Vec<QuantizedFloat>,
        phase: QuantizedFloat,
    },
    RenderingIntent(&'a str),
    FillColorSpace(&'a str),
    StrokeColorSpace(&'a str),
    FillGray(QuantizedFloat),
    StrokeGray(QuantizedFloat),
    FillRgb {
        r: QuantizedFloat,
        g: QuantizedFloat,
        b: QuantizedFloat,
    },
    StrokeRgb {
        r: QuantizedFloat,
        g: QuantizedFloat,
        b: QuantizedFloat,
    },
    FillCmyk {
        c: QuantizedFloat,
        m: QuantizedFloat,
        y: QuantizedFloat,
        k: QuantizedFloat,
    },
    StrokeCmyk {
        c: QuantizedFloat,
        m: QuantizedFloat,
        y: QuantizedFloat,
        k: QuantizedFloat,
    },
    FillSc(Vec<ComparableColorArg<'a>>),
    StrokeSc(Vec<ComparableColorArg<'a>>),
    FillScn(Vec<ComparableColorArg<'a>>),
    StrokeScn(Vec<ComparableColorArg<'a>>),
    ExtGState {
        name: &'a str,
        rel_cm: Option<([QuantizedFloat; 6], [QuantizedFloat; 6])>,
    },
    TextRenderingMode(u8),
    Passthrough(&'a str),
}

fn comparable_color_args(args: &[ColorArg]) -> Vec<ComparableColorArg<'_>> {
    args.iter()
        .map(|arg| match arg {
            ColorArg::Number(v) => ComparableColorArg::Number(quantize_op_f64(*v)),
            ColorArg::Name(name) => ComparableColorArg::Name(name.as_str()),
        })
        .collect()
}

fn to_comparable<'a>(op: &'a GraphicOp, target_ctm: Option<PdfMatrix>) -> ComparableOp<'a> {
    match op {
        GraphicOp::LineWidth(v) => ComparableOp::LineWidth(quantize_op_f64(*v)),
        GraphicOp::Flatness(v) => ComparableOp::Flatness(quantize_op_f64(*v)),
        GraphicOp::LineCap(v) => ComparableOp::LineCap(*v),
        GraphicOp::LineJoin(v) => ComparableOp::LineJoin(*v),
        GraphicOp::MiterLimit(v) => ComparableOp::MiterLimit(quantize_op_f64(*v)),
        GraphicOp::LineDash { array, phase } => ComparableOp::LineDash {
            array: array.iter().copied().map(quantize_op_f64).collect(),
            phase: quantize_op_f64(*phase),
        },
        GraphicOp::RenderingIntent(s) => ComparableOp::RenderingIntent(s.as_str()),
        GraphicOp::FillColorSpace(s) => ComparableOp::FillColorSpace(s.as_str()),
        GraphicOp::StrokeColorSpace(s) => ComparableOp::StrokeColorSpace(s.as_str()),
        GraphicOp::FillGray(v) => ComparableOp::FillGray(quantize_op_f64(*v)),
        GraphicOp::StrokeGray(v) => ComparableOp::StrokeGray(quantize_op_f64(*v)),
        GraphicOp::FillRgb { r, g, b } => ComparableOp::FillRgb {
            r: quantize_op_f64(*r),
            g: quantize_op_f64(*g),
            b: quantize_op_f64(*b),
        },
        GraphicOp::StrokeRgb { r, g, b } => ComparableOp::StrokeRgb {
            r: quantize_op_f64(*r),
            g: quantize_op_f64(*g),
            b: quantize_op_f64(*b),
        },
        GraphicOp::FillCmyk { c, m, y, k } => ComparableOp::FillCmyk {
            c: quantize_op_f64(*c),
            m: quantize_op_f64(*m),
            y: quantize_op_f64(*y),
            k: quantize_op_f64(*k),
        },
        GraphicOp::StrokeCmyk { c, m, y, k } => ComparableOp::StrokeCmyk {
            c: quantize_op_f64(*c),
            m: quantize_op_f64(*m),
            y: quantize_op_f64(*y),
            k: quantize_op_f64(*k),
        },
        GraphicOp::FillSc(args) => ComparableOp::FillSc(comparable_color_args(args)),
        GraphicOp::StrokeSc(args) => ComparableOp::StrokeSc(comparable_color_args(args)),
        GraphicOp::FillScn(args) => ComparableOp::FillScn(comparable_color_args(args)),
        GraphicOp::StrokeScn(args) => ComparableOp::StrokeScn(comparable_color_args(args)),
        GraphicOp::ExtGState { name, ctm } => ComparableOp::ExtGState {
            name: name.as_str(),
            rel_cm: target_ctm
                .and_then(|target| relative_ctm_transform(*ctm, target))
                .map(|(m, m_inv)| {
                    (
                        quantize_matrix6(m, 1_000_000_000),
                        quantize_matrix6(m_inv, 1_000_000_000),
                    )
                }),
        },
        GraphicOp::TextRenderingMode(mode) => ComparableOp::TextRenderingMode(*mode),
        GraphicOp::Passthrough(s) => ComparableOp::Passthrough(s.as_str()),
    }
}

/// Structural equivalence between two [`GraphicState`] values (`Absent` != `Empty`).
pub fn graphic_states_equivalent(
    left: &GraphicState,
    right: &GraphicState,
    ops: &GraphicOpPool,
) -> Result<bool, GraphicOpError> {
    match (left, right) {
        (GraphicState::Absent, GraphicState::Absent) => Ok(true),
        (GraphicState::Absent, GraphicState::Chain { .. })
        | (GraphicState::Chain { .. }, GraphicState::Absent) => Ok(false),
        (
            GraphicState::Chain {
                tail: t1,
                target_ctm: c1,
            },
            GraphicState::Chain {
                tail: t2,
                target_ctm: c2,
            },
        ) => {
            if t1 == t2 && c1.map(matrix_bits) == c2.map(matrix_bits) {
                return Ok(true);
            }
            let ops1 = collect_effective_ops(*t1, ops)?;
            let ops2 = collect_effective_ops(*t2, ops)?;
            if ops1.len() != ops2.len() {
                return Ok(false);
            }
            Ok(ops1
                .iter()
                .zip(ops2.iter())
                .all(|(a, b)| to_comparable(a, *c1) == to_comparable(b, *c2)))
        }
    }
}

/// Appends a sequence of [`GraphicOp`]s to `ops` and returns the new chain tail.
pub fn push_graphic_op_chain(
    ops: &mut GraphicOpPool,
    sequence: impl IntoIterator<Item = GraphicOp>,
) -> Option<GraphicOpId> {
    let mut tail = None;
    for op in sequence {
        tail = Some(ops.push(GraphicOpNode { parent: tail, op }));
    }
    tail
}

/// Appends a short sequence of [`GraphicOp`]s to `ops` and registers a [`GraphicState::Chain`].
pub fn push_graphic_ops(
    ops: &mut GraphicOpPool,
    states: &mut GraphicStatePool,
    sequence: impl IntoIterator<Item = GraphicOp>,
) -> GraphicStateId {
    let tail = push_graphic_op_chain(ops, sequence);
    states.push(GraphicState::Chain {
        tail,
        target_ctm: None,
    })
}

pub fn push_empty_graphic_state(states: &mut GraphicStatePool) -> GraphicStateId {
    states.push(GraphicState::Chain {
        tail: None,
        target_ctm: None,
    })
}

pub fn push_absent_graphic_state(states: &mut GraphicStatePool) -> GraphicStateId {
    states.push(GraphicState::Absent)
}
