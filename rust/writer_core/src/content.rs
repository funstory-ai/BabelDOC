use crate::{FontWidthMap, Result, WriterError, required};
use babeldoc_ir::{
    BoundingBox, ClipId, ClipPool, ColorArg, CurveCtmPool, CurveKind, CtmId,
    DebugRectangleGeometry, FontId, FontPool, FormPayload, GraphicOp, GraphicOpPool,
    GraphicState, GraphicStateId, GraphicStatePool, InlineImageValue, LayoutParserCharacterPayload,
    LayoutParserIrDocument, LayoutParserIrPage, PageNumber, ParagraphFinderCharacterPayload,
    ParagraphFinderIrDocument, ParagraphFinderIrPage, ParagraphFinderParagraphContent,
    ParagraphOcrState, ParagraphOrigin,
    ParagraphTranslationOutcome, ParagraphTypesettingOutcome, PathOp, PdfMatrix, Point2D,
    RenderOrder, RenderScope, ScanDetectionCharacterPayload, ScanDetectionIrDocument,
    ScanDetectionIrPage, SourceRenderMode, StyleId, StylePool, StylesAndFormulasCharacterPayload,
    TextClip, UnicodeDecodeStatus, WriterCharacterPayload, WriterIrDocument, WriterIrPage,
    WriterParagraph, WriterParagraphContent, XobjId, XrefId, collect_clips, collect_effective_ops,
    format_ctm_aware_op, matrix_bits, norm_f64_bits,
};
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

type Fonts = HashMap<String, Font>;
#[derive(Clone, Debug)]
struct Font {
    encoding: i64,
    subtype: Option<String>,
    em: Option<f64>,
}
#[derive(Clone, Debug, Default)]
pub struct AvailableFonts {
    pub page: BTreeSet<String>,
    /// Form entries are the union of page and local resource names, as in Python.
    pub forms: HashMap<XobjId, BTreeSet<String>>,
}
#[derive(Clone, Debug, Default)]
pub struct BuildOptions {
    pub skip_char: bool,
    pub check_font_exists: bool,
    pub available: Option<AvailableFonts>,
    pub debug: bool,
    pub ocr_workaround: bool,
    pub skip_form_render: bool,
    pub skip_curve_render: bool,
    pub merge_text_blocks: bool,
    pub font_widths: Option<Arc<FontWidthMap>>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DoCallSite {
    pub target_xobj_id: XobjId,
    pub name_start: usize,
    pub name_end: usize,
}
#[derive(Clone, Debug)]
pub struct FormOutput {
    pub xobj_id: XobjId,
    pub xref_id: XrefId,
    pub stream: Vec<u8>,
    pub used_extgstates: BTreeSet<String>,
    pub used_shadings: BTreeSet<String>,
    pub parent_xobj_id: Option<XobjId>,
    pub source_name: String,
    pub call_name: String,
    pub do_sites: Vec<DoCallSite>,
}

impl Default for FormOutput {
    fn default() -> Self {
        Self {
            xobj_id: XobjId(0),
            xref_id: XrefId(0),
            stream: Vec::new(),
            used_extgstates: BTreeSet::new(),
            used_shadings: BTreeSet::new(),
            parent_xobj_id: None,
            source_name: String::new(),
            call_name: String::new(),
            do_sites: Vec::new(),
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct BuildCounts {
    pub units: usize,
    pub form_units: usize,
    pub inline_images: usize,
}
#[derive(Clone, Debug)]
pub struct PageOutput {
    pub page_number: PageNumber,
    pub stream: Vec<u8>,
    pub forms: Vec<FormOutput>,
    pub counts: BuildCounts,
    pub used_extgstates: BTreeSet<String>,
    pub used_shadings: BTreeSet<String>,
    pub do_sites: Vec<DoCallSite>,
}

impl Default for PageOutput {
    fn default() -> Self {
        Self {
            page_number: PageNumber(0),
            stream: Vec::new(),
            forms: Vec::new(),
            counts: BuildCounts::default(),
            used_extgstates: BTreeSet::new(),
            used_shadings: BTreeSet::new(),
            do_sites: Vec::new(),
        }
    }
}

#[derive(Default)]
struct StreamResources {
    extgstates: BTreeSet<String>,
    shadings: BTreeSet<String>,
}

#[derive(Clone)]
enum CharacterPayloadRef<'a> {
    SourceGlyph {
        cid: i64,
        is_newline: bool,
        scope: RenderScope,
        render_mode: SourceRenderMode,
    },
    SyntheticSpace,
    RenderedGlyph {
        gid: i64,
        is_newline: bool,
        scope: RenderScope,
    },
    _Marker(std::marker::PhantomData<&'a ()>),
}

impl CharacterPayloadRef<'_> {
    fn from_source_glyph(
        cid: i64,
        decode: &UnicodeDecodeStatus,
        scope: &RenderScope,
        render_mode: SourceRenderMode,
    ) -> Self {
        Self::SourceGlyph {
            cid,
            is_newline: matches!(decode, UnicodeDecodeStatus::Decoded { text } if text == "\n"),
            scope: scope.clone(),
            render_mode,
        }
    }

    fn from_writer(payload: &WriterCharacterPayload) -> Self {
        match payload {
            WriterCharacterPayload::SourceGlyph {
                cid,
                decode,
                scope,
                render_mode,
                ..
            } => Self::from_source_glyph(*cid, decode, scope, *render_mode),
            WriterCharacterPayload::SyntheticSpace { .. } => Self::SyntheticSpace,
            WriterCharacterPayload::RenderedGlyph {
                gid,
                char_unicode,
                scope,
            } => Self::RenderedGlyph {
                gid: *gid,
                is_newline: char_unicode == "\n",
                scope: scope.clone(),
            },
        }
    }

    fn from_scan(payload: &ScanDetectionCharacterPayload) -> Self {
        match payload {
            ScanDetectionCharacterPayload::SourceGlyph {
                cid,
                decode,
                scope,
                render_mode,
                ..
            } => Self::from_source_glyph(*cid, decode, scope, *render_mode),
        }
    }

    fn from_layout_parser(payload: &LayoutParserCharacterPayload) -> Self {
        match payload {
            LayoutParserCharacterPayload::SourceGlyph {
                cid,
                decode,
                scope,
                render_mode,
                ..
            } => Self::from_source_glyph(*cid, decode, scope, *render_mode),
        }
    }

    fn from_paragraph_finder(payload: &ParagraphFinderCharacterPayload) -> Self {
        match payload {
            ParagraphFinderCharacterPayload::SourceGlyph {
                cid,
                decode,
                scope,
                render_mode,
                ..
            } => Self::from_source_glyph(*cid, decode, scope, *render_mode),
            ParagraphFinderCharacterPayload::SyntheticSpace { .. } => Self::SyntheticSpace,
        }
    }

    fn from_styles_and_formulas(payload: &StylesAndFormulasCharacterPayload) -> Self {
        match payload {
            StylesAndFormulasCharacterPayload::SourceGlyph {
                cid,
                decode,
                scope,
                render_mode,
                ..
            } => Self::from_source_glyph(*cid, decode, scope, *render_mode),
            StylesAndFormulasCharacterPayload::SyntheticSpace { .. } => Self::SyntheticSpace,
        }
    }

    fn scope(&self) -> RenderScope {
        match self {
            Self::SourceGlyph { scope, .. } | Self::RenderedGlyph { scope, .. } => scope.clone(),
            Self::SyntheticSpace | Self::_Marker(_) => RenderScope::PageMainStream,
        }
    }
}

struct CharacterRef<'a> {
    style: StyleId,
    bounding_box: BoundingBox,
    render_order: RenderOrder,
    vertical: bool,
    rotation: f64,
    is_debug_overlay: bool,
    override_graphic_state: Option<&'static str>,
    payload: CharacterPayloadRef<'a>,
}

#[derive(Clone)]
enum RectGraphicState {
    Pool(GraphicStateId),
    Raw(std::borrow::Cow<'static, str>),
}

struct RectRef {
    bounding_box: BoundingBox,
    graphic_state: RectGraphicState,
    line_width: Option<f64>,
    fill_background: bool,
    scope: RenderScope,
    render_order: RenderOrder,
    fallback_width: f64,
}

struct CurveRef<'a> {
    graphic_state: GraphicStateId,
    clip: Option<ClipId>,
    scope: RenderScope,
    render_order: RenderOrder,
    ctm: CtmId,
    relocation_transform: Option<&'a [f64; 6]>,
    kind: &'a CurveKind,
}

struct FormRef<'a> {
    graphic_state: GraphicStateId,
    clip: Option<ClipId>,
    text_clip: Option<&'a TextClip>,
    matrix: PdfMatrix,
    payload: &'a FormPayload,
    scope: RenderScope,
    render_order: RenderOrder,
    relocation_transform: Option<&'a [f64; 6]>,
}

struct XobjectRef<'a> {
    xobj_id: XobjId,
    xref_id: XrefId,
    inverse_ctm: Option<PdfMatrix>,
    fonts: &'a [FontId],
}

struct RenderPools<'a> {
    graphic_states: &'a GraphicStatePool,
    fonts: &'a FontPool,
    curve_ctms: &'a CurveCtmPool,
    graphic_ops: &'a GraphicOpPool,
    clips: &'a ClipPool,
}

struct RenderPage<'a> {
    page_number: PageNumber,
    cropbox: BoundingBox,
    xobjects: Vec<XobjectRef<'a>>,
    page_fonts: &'a [FontId],
    styles: &'a StylePool,
    characters: Vec<CharacterRef<'a>>,
    rectangles: Vec<RectRef>,
    curves: Vec<CurveRef<'a>>,
    forms: Vec<FormRef<'a>>,
}

enum Unit<'a> {
    Character(CharacterRef<'a>),
    Form(FormRef<'a>),
    Rectangle(RectRef),
    Curve(CurveRef<'a>),
}
struct Ordered<'a> {
    order: i64,
    layer: u8,
    sub: i64,
    scope: RenderScope,
    unit: Unit<'a>,
}
const LAST: i64 = 9_999_999_999_999_999;

fn unpack_render_order(order: &RenderOrder) -> (i64, i64) {
    match order {
        RenderOrder::Original { order, sub } => (*order, *sub),
        RenderOrder::OcrForeground { sub } => (LAST, *sub),
    }
}

struct FmtBytes<'a>(&'a mut Vec<u8>);

impl std::fmt::Write for FmtBytes<'_> {
    fn write_str(&mut self, value: &str) -> std::fmt::Result {
        self.0.extend_from_slice(value.as_bytes());
        Ok(())
    }
}

fn append_fmt(out: &mut Vec<u8>, args: std::fmt::Arguments<'_>) {
    std::fmt::write(&mut FmtBytes(out), args).expect("writing to Vec<u8> cannot fail");
}

fn append_fixed_compact(out: &mut Vec<u8>, n: f64, decimals: usize) {
    if n.is_nan() {
        out.extend_from_slice(b"nan");
        return;
    }
    if n == f64::INFINITY {
        out.extend_from_slice(b"inf");
        return;
    }
    if n == f64::NEG_INFINITY {
        out.extend_from_slice(b"-inf");
        return;
    }
    let clean = if n == 0.0 { 0.0 } else { n };
    let mut buf = [0u8; 64];
    let written_len = {
        struct BufWriter<'a> {
            buf: &'a mut [u8],
            pos: usize,
        }
        impl std::fmt::Write for BufWriter<'_> {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                let bytes = s.as_bytes();
                if self.pos + bytes.len() > self.buf.len() {
                    return Err(std::fmt::Error);
                }
                self.buf[self.pos..self.pos + bytes.len()].copy_from_slice(bytes);
                self.pos += bytes.len();
                Ok(())
            }
        }
        let mut w = BufWriter {
            buf: &mut buf,
            pos: 0,
        };
        use std::fmt::Write;
        write!(w, "{clean:.decimals$}").ok().map(|()| w.pos)
    };
    let owned;
    let slice: &[u8] = match written_len {
        Some(len) => &buf[..len],
        None => {
            owned = format!("{clean:.decimals$}");
            owned.as_bytes()
        }
    };
    let mut end = slice.len();
    if slice.contains(&b'.') {
        while end > 0 && slice[end - 1] == b'0' {
            end -= 1;
        }
        if end > 0 && slice[end - 1] == b'.' {
            end -= 1;
        }
    }
    let trimmed = &slice[..end];
    if trimmed == b"-0" {
        out.push(b'0');
    } else {
        out.extend_from_slice(trimmed);
    }
}

fn append_number(out: &mut Vec<u8>, n: f64) {
    append_fixed_compact(out, n, 6);
}

fn format_number_6_with_val(n: f64) -> (Vec<u8>, f64) {
    let mut out = Vec::with_capacity(24);
    append_number(&mut out, n);
    let val = std::str::from_utf8(&out)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(f64::NAN);
    (out, val)
}

fn is_pdf_name_escaped_byte(byte: u8) -> bool {
    // Match PDF 1.7 §7.3.5 / lopdf::Writer::write_name escaping rules.
    b" \t\n\r\x0C()<>[]{}/%#".contains(&byte) || !(33..=126).contains(&byte)
}

fn append_pdf_name_body(out: &mut Vec<u8>, name: &str) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for &byte in name.as_bytes() {
        if is_pdf_name_escaped_byte(byte) {
            out.push(b'#');
            out.push(HEX[(byte >> 4) as usize]);
            out.push(HEX[(byte & 0x0F) as usize]);
        } else {
            out.push(byte);
        }
    }
}

fn append_pdf_name(out: &mut Vec<u8>, name: &str) {
    out.push(b'/');
    append_pdf_name_body(out, name);
}

fn encode_pdf_name(name: &str) -> String {
    let mut out = Vec::with_capacity(name.len() + 1);
    append_pdf_name(&mut out, name);
    String::from_utf8(out).expect("encoded PDF name is ASCII")
}

fn decode_pdf_name_bytes(raw: &[u8]) -> Vec<u8> {
    let hex = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    };
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'#'
            && i + 2 < raw.len()
            && let (Some(hi), Some(lo)) = (hex(raw[i + 1]), hex(raw[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(raw[i]);
        i += 1;
    }
    out
}

fn append_character_prefix(
    out: &mut Vec<u8>,
    font_id: &str,
    size: f64,
    orient: &str,
    x: f64,
    y: f64,
) {
    out.extend_from_slice(b"BT ");
    append_pdf_name(out, font_id);
    out.extend_from_slice(b" ");
    append_number(out, size);
    out.extend_from_slice(b" Tf ");
    out.extend_from_slice(orient.as_bytes());
    out.extend_from_slice(b" ");
    append_number(out, x);
    out.extend_from_slice(b" ");
    append_number(out, y);
    out.extend_from_slice(b" Tm ");
}

fn append_hex_id(out: &mut Vec<u8>, id: i64, width: usize) {
    if id < 0 {
        out.push(b'-');
        append_fmt(
            out,
            format_args!(
                "{:0width$X}",
                id.unsigned_abs(),
                width = width.saturating_sub(1)
            ),
        );
    } else {
        append_fmt(out, format_args!("{id:0width$X}"));
    }
}

fn append_character_glyph_bytes(out: &mut Vec<u8>, id: i64, width: usize) {
    out.push(b'<');
    append_hex_id(out, id, width);
    out.extend_from_slice(b"> Tj ET");
}

pub fn number(n: f64, upper: bool) -> String {
    let mut out = Vec::with_capacity(24);
    append_fixed_compact(&mut out, n, 6);
    let s = String::from_utf8(out).expect("numeric formatting is ASCII");
    if upper { s.to_uppercase() } else { s }
}

fn is_identity_cm(m: &[f64; 6]) -> bool {
    (m[0] - 1.0).abs() <= 1e-9
        && m[1].abs() <= 1e-9
        && m[2].abs() <= 1e-9
        && (m[3] - 1.0).abs() <= 1e-9
        && m[4].abs() <= 1e-9
        && m[5].abs() <= 1e-9
}

fn norm_matrix_bits(m: &[f64; 6]) -> [u64; 6] {
    [
        norm_f64_bits(m[0]),
        norm_f64_bits(m[1]),
        norm_f64_bits(m[2]),
        norm_f64_bits(m[3]),
        norm_f64_bits(m[4]),
        norm_f64_bits(m[5]),
    ]
}

fn push_space_if_needed(out: &mut Vec<u8>) {
    if out.last().is_some_and(|b| !matches!(*b, b' ' | b'\n')) {
        out.push(b' ');
    }
}

fn append_matrix_cm(out: &mut Vec<u8>, m: &[f64; 6]) -> bool {
    if is_identity_cm(m) {
        return false;
    }
    push_space_if_needed(out);
    for (i, &v) in m.iter().enumerate() {
        if i > 0 {
            out.push(b' ');
        }
        append_number(out, v);
    }
    out.extend_from_slice(b" cm");
    true
}

fn relocation(out: &mut Vec<u8>, m: Option<&[f64; 6]>) -> bool {
    match m {
        Some(m) => append_matrix_cm(out, m),
        None => false,
    }
}

fn append_op_float(out: &mut Vec<u8>, n: f64) {
    append_fixed_compact(out, n, 6);
}

fn is_pdf_whitespace_byte(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'\x0C' | 0)
}

fn is_pdf_delimiter_byte(b: u8) -> bool {
    b"()<>[]{}/%".contains(&b)
}

fn skip_pdf_ws_and_comments(stream: &[u8], mut pos: usize) -> usize {
    while let Some(&b) = stream.get(pos) {
        if is_pdf_whitespace_byte(b) {
            pos += 1;
        } else if b == b'%' {
            pos += 1;
            while let Some(&cb) = stream.get(pos) {
                pos += 1;
                if cb == b'\n' || cb == b'\r' {
                    break;
                }
            }
        } else {
            break;
        }
    }
    pos
}

fn scan_pdf_number(stream: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    if matches!(stream.get(i), Some(b'+' | b'-')) {
        i += 1;
    }
    let mut has_digit = false;
    let mut has_dot = false;
    while let Some(&b) = stream.get(i) {
        if b.is_ascii_digit() {
            has_digit = true;
            i += 1;
        } else if b == b'.' && !has_dot {
            has_dot = true;
            i += 1;
        } else {
            break;
        }
    }
    if has_digit
        && stream
            .get(i)
            .is_none_or(|&c| is_pdf_whitespace_byte(c) || is_pdf_delimiter_byte(c))
    {
        Some(i)
    } else {
        None
    }
}

fn skip_pdf_literal_string(stream: &[u8], start: usize) -> Option<usize> {
    let mut j = start + 1;
    let mut depth = 1usize;
    while j < stream.len() && depth > 0 {
        match stream[j] {
            b'\\' => j = (j + 2).min(stream.len()),
            b'(' => {
                depth += 1;
                j += 1;
            }
            b')' => {
                depth -= 1;
                j += 1;
            }
            _ => j += 1,
        }
    }
    if depth == 0 { Some(j) } else { None }
}

fn skip_pdf_hex_string(stream: &[u8], start: usize) -> Option<usize> {
    let mut j = start + 1;
    while j < stream.len() {
        let ch = stream[j];
        j += 1;
        if ch == b'>' {
            return Some(j);
        }
    }
    None
}

fn skip_pdf_name(stream: &[u8], start: usize) -> usize {
    let mut j = start + 1;
    while stream
        .get(j)
        .is_some_and(|&c| !is_pdf_whitespace_byte(c) && !is_pdf_delimiter_byte(c))
    {
        j += 1;
    }
    j
}

fn is_bi_token_at(stream: &[u8], start: usize) -> bool {
    stream.get(start..start + 2) == Some(b"BI")
        && (start == 0
            || is_pdf_whitespace_byte(stream[start - 1])
            || is_pdf_delimiter_byte(stream[start - 1]))
        && stream
            .get(start + 2)
            .is_some_and(|&c| is_pdf_whitespace_byte(c) || is_pdf_delimiter_byte(c))
}

fn try_skip_inline_image(stream: &[u8], start: usize) -> Option<usize> {
    if !is_bi_token_at(stream, start) {
        return None;
    }
    let mut j = start + 2;
    while j < stream.len() {
        let b = stream[j];
        if is_pdf_whitespace_byte(b) || b == b'%' {
            j = skip_pdf_ws_and_comments(stream, j);
            continue;
        }
        match b {
            b'(' => j = skip_pdf_literal_string(stream, j)?,
            b'<' => {
                if stream.get(j + 1) == Some(&b'<') {
                    j += 2;
                } else {
                    j = skip_pdf_hex_string(stream, j)?;
                }
            }
            b'/' => j = skip_pdf_name(stream, j),
            b'I' if stream.get(j..j + 2) == Some(b"ID")
                && (j == 0
                    || is_pdf_whitespace_byte(stream[j - 1])
                    || is_pdf_delimiter_byte(stream[j - 1]))
                && stream
                    .get(j + 2)
                    .is_some_and(|&c| is_pdf_whitespace_byte(c)) =>
            {
                let mut k = j + 3;
                while k + 1 < stream.len() {
                    if stream.get(k..k + 2) == Some(b"EI")
                        && is_pdf_whitespace_byte(stream[k - 1])
                        && stream
                            .get(k + 2)
                            .is_none_or(|&c| is_pdf_whitespace_byte(c))
                    {
                        return Some(k + 2);
                    }
                    k += 1;
                }
                return None;
            }
            _ => j += 1,
        }
    }
    None
}

fn scan_passthrough_names_core(
    stream: &[u8],
    op: &[u8],
    strict: bool,
    target: &mut BTreeSet<Vec<u8>>,
) -> bool {
    let mut i = 0usize;
    while i < stream.len() {
        let b = stream[i];
        if is_pdf_whitespace_byte(b) || b == b'%' {
            i = skip_pdf_ws_and_comments(stream, i);
            continue;
        }
        if b == b'B' && is_bi_token_at(stream, i) {
            if strict {
                return false;
            }
            if let Some(after_ei) = try_skip_inline_image(stream, i) {
                i = after_ei;
                continue;
            }
        }
        match b {
            b'(' => match skip_pdf_literal_string(stream, i) {
                Some(next) => i = next,
                None => {
                    if strict {
                        return false;
                    }
                    i += 1;
                }
            },
            b'<' => {
                if stream.get(i + 1) == Some(&b'<') {
                    i += 2;
                } else {
                    match skip_pdf_hex_string(stream, i) {
                        Some(next) => i = next,
                        None => {
                            if strict {
                                return false;
                            }
                            i += 1;
                        }
                    }
                }
            }
            b'/' => {
                let name_start = i + 1;
                let end = skip_pdf_name(stream, i);
                let at = skip_pdf_ws_and_comments(stream, end);
                if op == b"Tf" {
                    if at > end
                        && let Some(num_end) = scan_pdf_number(stream, at)
                    {
                        let at2 = skip_pdf_ws_and_comments(stream, num_end);
                        if at2 > num_end
                            && stream.get(at2..at2 + op.len()) == Some(op)
                            && stream
                                .get(at2 + op.len())
                                .is_none_or(|&c| is_pdf_whitespace_byte(c) || is_pdf_delimiter_byte(c))
                        {
                            target.insert(decode_pdf_name_bytes(&stream[name_start..end]));
                            i = at2 + op.len();
                            continue;
                        }
                    }
                    i = at;
                } else if at > end
                    && stream.get(at..at + op.len()) == Some(op)
                    && stream
                        .get(at + op.len())
                        .is_none_or(|&c| is_pdf_whitespace_byte(c) || is_pdf_delimiter_byte(c))
                {
                    target.insert(decode_pdf_name_bytes(&stream[name_start..end]));
                    i = at + op.len();
                } else {
                    i = at;
                }
            }
            _ => i += 1,
        }
    }
    true
}

pub(crate) fn scan_passthrough_names_bytes_strict(
    stream: &[u8],
    op: &[u8],
    target: &mut BTreeSet<Vec<u8>>,
) -> bool {
    scan_passthrough_names_core(stream, op, true, target)
}

fn scan_passthrough_names(stream: &[u8], op: &[u8], target: &mut BTreeSet<String>) {
    let mut raw_names = BTreeSet::new();
    let _ = scan_passthrough_names_core(stream, op, false, &mut raw_names);
    for raw in raw_names {
        target.insert(String::from_utf8_lossy(&raw).into_owned());
    }
}

fn emit_color_args(out: &mut Vec<u8>, args: &[ColorArg]) {
    for (i, arg) in args.iter().enumerate() {
        if i > 0 {
            out.push(b' ');
        }
        match arg {
            ColorArg::Number(v) => append_op_float(out, *v),
            ColorArg::Name(name) => append_pdf_name(out, name),
        }
    }
    if !args.is_empty() {
        out.push(b' ');
    }
}

fn emit_graphic_op(
    out: &mut Vec<u8>,
    res: &mut StreamResources,
    op: &GraphicOp,
    target_ctm: Option<PdfMatrix>,
) {
    match op {
        GraphicOp::LineWidth(v) => {
            append_op_float(out, *v);
            out.extend_from_slice(b" w");
        }
        GraphicOp::Flatness(v) => {
            append_op_float(out, *v);
            out.extend_from_slice(b" i");
        }
        GraphicOp::LineCap(v) => append_fmt(out, format_args!("{v} J")),
        GraphicOp::LineJoin(v) => append_fmt(out, format_args!("{v} j")),
        GraphicOp::MiterLimit(v) => {
            append_op_float(out, *v);
            out.extend_from_slice(b" M");
        }
        GraphicOp::LineDash { array, phase } => {
            out.push(b'[');
            for (i, v) in array.iter().enumerate() {
                if i > 0 {
                    out.push(b' ');
                }
                append_op_float(out, *v);
            }
            out.extend_from_slice(b"] ");
            append_op_float(out, *phase);
            out.extend_from_slice(b" d");
        }
        GraphicOp::RenderingIntent(name) => {
            append_pdf_name(out, name);
            out.extend_from_slice(b" ri");
        }
        GraphicOp::FillColorSpace(name) => {
            append_pdf_name(out, name);
            out.extend_from_slice(b" cs");
        }
        GraphicOp::StrokeColorSpace(name) => {
            append_pdf_name(out, name);
            out.extend_from_slice(b" CS");
        }
        GraphicOp::FillGray(v) => {
            append_op_float(out, *v);
            out.extend_from_slice(b" g");
        }
        GraphicOp::StrokeGray(v) => {
            append_op_float(out, *v);
            out.extend_from_slice(b" G");
        }
        GraphicOp::FillRgb { r, g, b } => {
            append_op_float(out, *r);
            out.push(b' ');
            append_op_float(out, *g);
            out.push(b' ');
            append_op_float(out, *b);
            out.extend_from_slice(b" rg");
        }
        GraphicOp::StrokeRgb { r, g, b } => {
            append_op_float(out, *r);
            out.push(b' ');
            append_op_float(out, *g);
            out.push(b' ');
            append_op_float(out, *b);
            out.extend_from_slice(b" RG");
        }
        GraphicOp::FillCmyk { c, m, y, k } => {
            append_op_float(out, *c);
            out.push(b' ');
            append_op_float(out, *m);
            out.push(b' ');
            append_op_float(out, *y);
            out.push(b' ');
            append_op_float(out, *k);
            out.extend_from_slice(b" k");
        }
        GraphicOp::StrokeCmyk { c, m, y, k } => {
            append_op_float(out, *c);
            out.push(b' ');
            append_op_float(out, *m);
            out.push(b' ');
            append_op_float(out, *y);
            out.push(b' ');
            append_op_float(out, *k);
            out.extend_from_slice(b" K");
        }
        GraphicOp::FillSc(args) => {
            emit_color_args(out, args);
            out.extend_from_slice(b"sc");
        }
        GraphicOp::StrokeSc(args) => {
            emit_color_args(out, args);
            out.extend_from_slice(b"SC");
        }
        GraphicOp::FillScn(args) => {
            emit_color_args(out, args);
            out.extend_from_slice(b"scn");
        }
        GraphicOp::StrokeScn(args) => {
            emit_color_args(out, args);
            out.extend_from_slice(b"SCN");
        }
        GraphicOp::ExtGState { name, ctm } => {
            res.extgstates.insert(name.clone());
            let raw_op = format!("{} gs", encode_pdf_name(name));
            match target_ctm {
                Some(target) => {
                    out.extend_from_slice(format_ctm_aware_op(&raw_op, *ctm, target).as_bytes());
                }
                None => out.extend_from_slice(raw_op.as_bytes()),
            }
        }
        GraphicOp::TextRenderingMode(mode) => append_fmt(out, format_args!("{mode} Tr")),
        GraphicOp::Passthrough(raw) => {
            out.extend_from_slice(raw.as_bytes());
            scan_passthrough_names(raw.as_bytes(), b"gs", &mut res.extgstates);
            scan_passthrough_names(raw.as_bytes(), b"sh", &mut res.shadings);
        }
    }
}

#[derive(Clone)]
struct CachedGs {
    bytes: Vec<u8>,
    extgstates: Vec<String>,
    shadings: Vec<String>,
    has_passthrough: bool,
}

#[derive(Default)]
struct GsCache {
    entries: HashMap<GraphicStateId, CachedGs>,
}

impl GsCache {
    fn get_or_build(&mut self, pools: &RenderPools<'_>, id: GraphicStateId) -> Result<&CachedGs> {
        if !self.entries.contains_key(&id) {
            let gs = pools
                .graphic_states
                .try_get(id)
                .ok_or_else(|| WriterError::Invalid("missing graphic state".into()))?;
            let mut bytes = Vec::new();
            let mut local_res = StreamResources::default();
            let mut has_passthrough = false;
            if let GraphicState::Chain { tail, target_ctm } = gs {
                let ops = collect_effective_ops(*tail, pools.graphic_ops)?;
                for (i, op) in ops.iter().enumerate() {
                    if i > 0 {
                        bytes.push(b' ');
                    }
                    if matches!(op, GraphicOp::Passthrough(_)) {
                        has_passthrough = true;
                    }
                    emit_graphic_op(&mut bytes, &mut local_res, op, *target_ctm);
                }
            }
            let cached = CachedGs {
                bytes,
                extgstates: local_res.extgstates.into_iter().collect(),
                shadings: local_res.shadings.into_iter().collect(),
                has_passthrough,
            };
            self.entries.insert(id, cached);
        }
        Ok(self
            .entries
            .get(&id)
            .expect("inserted above when missing"))
    }
}

fn extend_resources(res: &mut StreamResources, cached: &CachedGs) {
    for name in &cached.extgstates {
        res.extgstates.insert(name.clone());
    }
    for name in &cached.shadings {
        res.shadings.insert(name.clone());
    }
}



fn to_matrix6(m: PdfMatrix) -> [f64; 6] {
    [m.a, m.b, m.c, m.d, m.e, m.f]
}

fn mul_matrix(l: [f64; 6], r: [f64; 6]) -> [f64; 6] {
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

fn inv_matrix_or_identity(m: [f64; 6]) -> [f64; 6] {
    let [a, b, c, d, e, f] = m;
    let det = a * d - b * c;
    if det.abs() < 1e-10 {
        return [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    }
    [
        d / det,
        -b / det,
        -c / det,
        a / det,
        (c * f - d * e) / det,
        (b * e - a * f) / det,
    ]
}

fn append_pt(out: &mut Vec<u8>, p: Point2D, transform: Option<[f64; 6]>) {
    let [x, y] = match transform {
        Some(m) => [m[0] * p.x + m[2] * p.y + m[4], m[1] * p.x + m[3] * p.y + m[5]],
        None => [p.x, p.y],
    };
    append_number(out, x);
    out.push(b' ');
    append_number(out, y);
}

fn append_path_ops(out: &mut Vec<u8>, ops: &[PathOp], transform: Option<[f64; 6]>) {
    for op in ops {
        match *op {
            PathOp::MoveTo(p) => {
                append_pt(out, p, transform);
                out.extend_from_slice(b" m ");
            }
            PathOp::LineTo(p) => {
                append_pt(out, p, transform);
                out.extend_from_slice(b" l ");
            }
            PathOp::CurveTo { c1, c2, to } => {
                append_pt(out, c1, transform);
                out.push(b' ');
                append_pt(out, c2, transform);
                out.push(b' ');
                append_pt(out, to, transform);
                out.extend_from_slice(b" c ");
            }
            PathOp::CurveToV { c2, to } => {
                append_pt(out, c2, transform);
                out.push(b' ');
                append_pt(out, to, transform);
                out.extend_from_slice(b" v ");
            }
            PathOp::CurveToY { c1, to } => {
                append_pt(out, c1, transform);
                out.push(b' ');
                append_pt(out, to, transform);
                out.extend_from_slice(b" y ");
            }
            PathOp::ClosePath => {
                out.extend_from_slice(b"h ");
            }
        }
    }
}

fn append_clip_chain(
    out: &mut Vec<u8>,
    clip_id: Option<ClipId>,
    clips: &ClipPool,
    target_ctm: PdfMatrix,
) -> Result<bool> {
    let nodes = collect_clips(clip_id, clips)?;
    let mut emitted = false;
    for node in nodes {
        if node.path.is_empty() {
            continue;
        }
        let transform = if matrix_bits(node.ctm) == matrix_bits(target_ctm) {
            None
        } else {
            Some(mul_matrix(
                to_matrix6(node.ctm),
                inv_matrix_or_identity(to_matrix6(target_ctm)),
            ))
        };
        if emitted {
            out.push(b' ');
        }
        append_path_ops(out, &node.path, transform);
        out.extend_from_slice(if node.evenodd { b"W* n" } else { b"W n" });
        emitted = true;
    }
    Ok(emitted)
}
fn collect_fonts(pool: &FontPool, ids: &[FontId]) -> Result<Fonts> {
    let mut map = HashMap::new();
    for &id in ids {
        let f = pool
            .try_get(id)
            .ok_or_else(|| WriterError::Invalid(format!("missing FontId({})", id.0)))?;
        map.insert(
            f.source_key.clone(),
            Font {
                encoding: f.encoding_length,
                subtype: f.font_subtype.clone(),
                em: f.type3_em_height,
            },
        );
    }
    Ok(map)
}

fn union_bbox(left: BoundingBox, right: BoundingBox) -> BoundingBox {
    BoundingBox {
        x: left.x.min(right.x),
        y: left.y.min(right.y),
        x2: left.x2.max(right.x2),
        y2: left.y2.max(right.y2),
    }
}

fn wcag_relative_luminance(rgb: [u8; 3]) -> f64 {
    let linear = |c: u8| -> f64 {
        let x = f64::from(c) / 255.0;
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * linear(rgb[0]) + 0.7152 * linear(rgb[1]) + 0.0722 * linear(rgb[2])
}

fn is_dark_mask_bg(rgb: [u8; 3]) -> bool {
    wcag_relative_luminance(rgb) < 0.1791
}

fn ocr_mask_graphic_state(rgb: Option<[u8; 3]>) -> std::borrow::Cow<'static, str> {
    match rgb {
        Some([r, g, b]) if [r, g, b] != [255, 255, 255] => {
            let mut buf = Vec::with_capacity(48);
            let rf = f64::from(r) / 255.0;
            let gf = f64::from(g) / 255.0;
            let bf = f64::from(b) / 255.0;
            append_fixed_compact(&mut buf, rf, 4);
            buf.push(b' ');
            append_fixed_compact(&mut buf, gf, 4);
            buf.push(b' ');
            append_fixed_compact(&mut buf, bf, 4);
            let color = String::from_utf8(buf).expect("ASCII float");
            std::borrow::Cow::Owned(format!("{color} rg {color} RG"))
        }
        _ => std::borrow::Cow::Borrowed("1 g 1 G"),
    }
}

fn replaced_mask_bbox(para: &WriterParagraph) -> Option<BoundingBox> {
    match (*para.source_bounding_box(), *para.bounding_box()) {
        (Some(src), Some(fit)) => Some(union_bbox(src, fit)),
        (None, Some(fit)) => Some(fit),
        (Some(src), None) => Some(src),
        (None, None) => None,
    }
}

fn is_replaced_background_ocr(para: &WriterParagraph) -> bool {
    *para.ocr_state() == ParagraphOcrState::BackgroundOcr
        && matches!(
            para.translation_outcome(),
            ParagraphTranslationOutcome::Translated { .. }
        )
        && matches!(
            para.typesetting_outcome(),
            ParagraphTypesettingOutcome::Fitted { .. }
        )
}

fn aggregate_bg_rgb(
    entries: &[(usize, BoundingBox, RenderScope, Option<[u8; 3]>)],
) -> Option<[u8; 3]> {
    let samples: Vec<([u8; 3], f64)> = entries
        .iter()
        .filter_map(|(_, bbox, _, rgb)| {
            rgb.map(|c| {
                let w = (bbox.x2 - bbox.x).max(0.0);
                let h = (bbox.y2 - bbox.y).max(0.0);
                (c, (w * h).max(1.0))
            })
        })
        .collect();
    match samples.len() {
        0 => None,
        1 => Some(samples[0].0),
        _ => {
            let mut best_idx = 0usize;
            let mut best_cost = f64::INFINITY;
            let mut best_support_area = -1.0f64;
            let mut best_lum = -1.0f64;
            for (i, &(ci, area_i)) in samples.iter().enumerate() {
                let cost: f64 = samples
                    .iter()
                    .map(|&(cj, area_j)| {
                        let dist = (i16::from(ci[0]) - i16::from(cj[0])).abs()
                            + (i16::from(ci[1]) - i16::from(cj[1])).abs()
                            + (i16::from(ci[2]) - i16::from(cj[2])).abs();
                        area_j * f64::from(dist)
                    })
                    .sum();
                let support_area: f64 = samples
                    .iter()
                    .filter(|&&(cj, _)| cj == ci)
                    .map(|&(_, a)| a)
                    .sum::<f64>()
                    .max(area_i);
                let lum = wcag_relative_luminance(ci);
                let better = cost + 1e-6 < best_cost
                    || ((cost - best_cost).abs() <= 1e-6
                        && (support_area > best_support_area + 1e-6
                            || ((support_area - best_support_area).abs() <= 1e-6
                                && lum > best_lum + 1e-9)));
                if better {
                    best_idx = i;
                    best_cost = cost;
                    best_support_area = support_area;
                    best_lum = lum;
                }
            }
            Some(samples[best_idx].0)
        }
    }
}

fn push_ocr_mask(
    rectangles: &mut Vec<RectRef>,
    bounding_box: BoundingBox,
    effective_rgb: Option<[u8; 3]>,
    scope: RenderScope,
) {
    rectangles.push(RectRef {
        bounding_box,
        graphic_state: RectGraphicState::Raw(ocr_mask_graphic_state(effective_rgb)),
        line_width: None,
        fill_background: true,
        scope,
        render_order: RenderOrder::OcrForeground { sub: 0 },
        fallback_width: 0.1,
    });
}

fn writer_render_page<'a>(page: &'a WriterIrPage, o: &BuildOptions) -> Result<RenderPage<'a>> {
    let mut characters = Vec::new();
    for ch in page.ungrouped_characters() {
        characters.push(CharacterRef {
            style: *ch.style(),
            bounding_box: *ch.bounding_box(),
            render_order: ch.render_order().clone(),
            vertical: *ch.vertical(),
            rotation: *ch.rotation(),
            is_debug_overlay: *ch.is_debug_overlay(),
            override_graphic_state: None,
            payload: CharacterPayloadRef::from_writer(ch.payload()),
        });
    }
    let mut forms = page
        .forms()
        .iter()
        .map(|f| FormRef {
            graphic_state: *f.graphic_state(),
            clip: *f.clip(),
            text_clip: f.text_clip().as_ref(),
            matrix: *f.matrix(),
            payload: f.payload(),
            scope: f.scope().clone(),
            render_order: f.render_order().clone(),
            relocation_transform: f.relocation_transform().as_ref(),
        })
        .collect::<Vec<_>>();
    let mut curves = page
        .curves()
        .iter()
        .map(|c| CurveRef {
            graphic_state: *c.graphic_state(),
            clip: *c.clip(),
            scope: c.scope().clone(),
            render_order: c.render_order().clone(),
            ctm: *c.ctm(),
            relocation_transform: c.relocation_transform().as_ref(),
            kind: c.kind(),
        })
        .collect::<Vec<_>>();

    type ReplacedMaskEntry = (usize, BoundingBox, RenderScope, Option<[u8; 3]>);
    let mut layout_groups: BTreeMap<u32, (usize, Vec<ReplacedMaskEntry>)> = BTreeMap::new();
    let mut unscoped_replaced: Vec<ReplacedMaskEntry> = Vec::new();

    for (para_idx, para) in page.paragraphs().iter().enumerate() {
        let replaced_bg_ocr = is_replaced_background_ocr(para);
        match para.origin() {
            ParagraphOrigin::DocumentText { layout_id, .. } => {
                let entry = layout_groups.entry(layout_id.0).or_insert((0, Vec::new()));
                entry.0 += 1;
                if replaced_bg_ocr {
                    if let Some(b) = replaced_mask_bbox(para) {
                        entry
                            .1
                            .push((para_idx, b, para.scope().clone(), *para.bg_rgb()));
                    }
                }
            }
            ParagraphOrigin::ContentFilterHint { .. } => {
                if replaced_bg_ocr {
                    if let Some(b) = replaced_mask_bbox(para) {
                        unscoped_replaced.push((
                            para_idx,
                            b,
                            para.scope().clone(),
                            *para.bg_rgb(),
                        ));
                    }
                }
            }
        }
    }

    let mut rectangles = Vec::new();
    let mut para_white_fg = vec![false; page.paragraphs().len()];
    let mut partial_masks = Vec::new();
    for (raw_layout_id, (total_in_layout, replaced)) in layout_groups {
        if replaced.is_empty() {
            continue;
        }
        let layout = page
            .layouts()
            .iter()
            .find(|l| l.id().0 == raw_layout_id);
        if let Some(layout) = layout.filter(|_| replaced.len() == total_in_layout) {
            let mut union = *layout.bounding_box();
            for (_, b, _, _) in &replaced {
                union = union_bbox(union, *b);
            }
            let effective_rgb = aggregate_bg_rgb(&replaced);
            let use_white = effective_rgb.is_some_and(is_dark_mask_bg);
            for (para_idx, _, _, _) in &replaced {
                para_white_fg[*para_idx] = use_white;
            }
            push_ocr_mask(
                &mut rectangles,
                union,
                effective_rgb,
                replaced[0].2.clone(),
            );
        } else {
            partial_masks.extend(replaced);
        }
    }
    for (para_idx, b, scope, effective_rgb) in partial_masks.into_iter().chain(unscoped_replaced) {
        para_white_fg[para_idx] = effective_rgb.is_some_and(is_dark_mask_bg);
        push_ocr_mask(&mut rectangles, b, effective_rgb, scope);
    }

    for (para_idx, para) in page.paragraphs().iter().enumerate() {
        let replaced_bg_ocr = is_replaced_background_ocr(para);
        let fg_override = (replaced_bg_ocr && para_white_fg[para_idx]).then_some("0 Tr 1 g 1 G");
        let formula_override = if replaced_bg_ocr {
            Some(if para_white_fg[para_idx] {
                "0 Tr 1 g 1 G"
            } else {
                "0 Tr 0 g 0 G"
            })
        } else {
            None
        };
        for comp in para.content() {
            match comp {
                WriterParagraphContent::RenderedCharacter { value } => {
                    characters.push(CharacterRef {
                        style: *value.style(),
                        bounding_box: *value.bounding_box(),
                        render_order: value.render_order().clone(),
                        vertical: *value.vertical(),
                        rotation: *value.rotation(),
                        is_debug_overlay: *value.is_debug_overlay(),
                        override_graphic_state: fg_override,
                        payload: CharacterPayloadRef::from_writer(value.payload()),
                    });
                }
                WriterParagraphContent::Formula { id } => {
                    let formula = page.formulas().try_get(*id).ok_or_else(|| {
                        WriterError::Invalid(format!("missing FormulaId({})", id.0))
                    })?;
                    for ch in &formula.characters {
                        characters.push(CharacterRef {
                            style: *ch.style(),
                            bounding_box: *ch.bounding_box(),
                            render_order: if replaced_bg_ocr {
                                RenderOrder::OcrForeground { sub: i64::MAX }
                            } else {
                                ch.render_order().clone()
                            },
                            vertical: *ch.vertical(),
            rotation: *ch.rotation(),
                            is_debug_overlay: *ch.is_debug_overlay(),
                            override_graphic_state: formula_override,
                            payload: CharacterPayloadRef::from_styles_and_formulas(ch.payload()),
                        });
                    }
                    for f in &formula.forms {
                        forms.push(FormRef {
                            graphic_state: *f.graphic_state(),
                            clip: *f.clip(),
                            text_clip: f.text_clip().as_ref(),
                            matrix: *f.matrix(),
                            payload: f.payload(),
                            scope: f.scope().clone(),
                            render_order: if replaced_bg_ocr {
                                RenderOrder::OcrForeground { sub: i64::MAX }
                            } else {
                                f.render_order().clone()
                            },
                            relocation_transform: None,
                        });
                    }
                    for c in &formula.curves {
                        curves.push(CurveRef {
                            graphic_state: *c.graphic_state(),
                            clip: *c.clip(),
                            scope: c.scope().clone(),
                            render_order: if replaced_bg_ocr {
                                RenderOrder::OcrForeground { sub: i64::MAX }
                            } else {
                                c.render_order().clone()
                            },
                            ctm: *c.ctm(),
                            relocation_transform: None,
                            kind: c.kind(),
                        });
                    }
                }
            }
        }
    }
    if o.debug {
        for label in page.debug_labels() {
            for ch in label.rendered_characters() {
                characters.push(CharacterRef {
                    style: *ch.style(),
                    bounding_box: *ch.bounding_box(),
                    render_order: ch.render_order().clone(),
                    vertical: *ch.vertical(),
            rotation: *ch.rotation(),
                    is_debug_overlay: *ch.is_debug_overlay(),
                    override_graphic_state: None,
                    payload: CharacterPayloadRef::from_writer(ch.payload()),
                });
            }
        }
    }
    if o.debug {
        let rect_fallback = if o.ocr_workaround { 0.1 } else { 0.4 };
        for rect in page.debug_rectangles() {
            let bounding_box = match rect.geometry() {
                DebugRectangleGeometry::Fixed { bounding_box } => *bounding_box,
                DebugRectangleGeometry::TrackParagraphY { paragraph_id } => page
                    .paragraphs()
                    .iter()
                    .find(|p| p.id() == paragraph_id)
                    .and_then(|p| *p.bounding_box())
                    .ok_or_else(|| WriterError::Invalid("missing rectangle.box".into()))?,
            };
            rectangles.push(RectRef {
                bounding_box,
                graphic_state: RectGraphicState::Pool(*rect.graphic_state()),
                line_width: *rect.line_width(),
                fill_background: false,
                scope: rect.scope().clone(),
                render_order: rect.render_order().clone(),
                fallback_width: rect_fallback,
            });
        }
    }

    let xobjects = page
        .xobjects()
        .iter()
        .map(|x| XobjectRef {
            xobj_id: *x.xobj_id(),
            xref_id: *x.xref_id(),
            inverse_ctm: *x.inverse_ctm(),
            fonts: x.fonts(),
        })
        .collect();

    Ok(RenderPage {
        page_number: *page.page_number(),
        cropbox: *page.cropbox(),
        xobjects,
        page_fonts: page.fonts(),
        styles: page.styles(),
        characters,
        rectangles,
        curves,
        forms,
    })
}

fn scan_render_page<'a>(page: &'a ScanDetectionIrPage) -> RenderPage<'a> {
    let characters = page
        .ungrouped_characters()
        .iter()
        .map(|ch| CharacterRef {
            style: *ch.style(),
            bounding_box: *ch.bounding_box(),
            render_order: ch.render_order().clone(),
            vertical: *ch.vertical(),
            rotation: *ch.rotation(),
            is_debug_overlay: *ch.is_debug_overlay(),
            override_graphic_state: None,
            payload: CharacterPayloadRef::from_scan(ch.payload()),
        })
        .collect();
    let forms = page
        .forms()
        .iter()
        .map(|f| FormRef {
            graphic_state: *f.graphic_state(),
            clip: *f.clip(),
            text_clip: f.text_clip().as_ref(),
            matrix: *f.matrix(),
            payload: f.payload(),
            scope: f.scope().clone(),
            render_order: f.render_order().clone(),
            relocation_transform: None,
        })
        .collect();
    let curves = page
        .curves()
        .iter()
        .map(|c| CurveRef {
            graphic_state: *c.graphic_state(),
            clip: *c.clip(),
            scope: c.scope().clone(),
            render_order: c.render_order().clone(),
            ctm: *c.ctm(),
            relocation_transform: None,
            kind: c.kind(),
        })
        .collect();
    let xobjects = page
        .xobjects()
        .iter()
        .map(|x| XobjectRef {
            xobj_id: *x.xobj_id(),
            xref_id: *x.xref_id(),
            inverse_ctm: *x.inverse_ctm(),
            fonts: x.fonts(),
        })
        .collect();
    RenderPage {
        page_number: *page.page_number(),
        cropbox: *page.cropbox(),
        xobjects,
        page_fonts: page.fonts(),
        styles: page.styles(),
        characters,
        rectangles: Vec::new(),
        curves,
        forms,
    }
}

fn layout_parser_render_page<'a>(
    page: &'a LayoutParserIrPage,
    skip_char_indices: Option<&[bool]>,
) -> RenderPage<'a> {
    let characters = page
        .ungrouped_characters()
        .iter()
        .enumerate()
        .filter(|(idx, _)| !skip_char_indices.is_some_and(|mask| mask.get(*idx).copied().unwrap_or(false)))
        .map(|(_, ch)| CharacterRef {
            style: *ch.style(),
            bounding_box: *ch.bounding_box(),
            render_order: ch.render_order().clone(),
            vertical: *ch.vertical(),
            rotation: *ch.rotation(),
            is_debug_overlay: *ch.is_debug_overlay(),
            override_graphic_state: None,
            payload: CharacterPayloadRef::from_layout_parser(ch.payload()),
        })
        .collect();
    let forms = page
        .forms()
        .iter()
        .map(|f| FormRef {
            graphic_state: *f.graphic_state(),
            clip: *f.clip(),
            text_clip: f.text_clip().as_ref(),
            matrix: *f.matrix(),
            payload: f.payload(),
            scope: f.scope().clone(),
            render_order: f.render_order().clone(),
            relocation_transform: None,
        })
        .collect();
    let curves = page
        .curves()
        .iter()
        .map(|c| CurveRef {
            graphic_state: *c.graphic_state(),
            clip: *c.clip(),
            scope: c.scope().clone(),
            render_order: c.render_order().clone(),
            ctm: *c.ctm(),
            relocation_transform: None,
            kind: c.kind(),
        })
        .collect();
    let xobjects = page
        .xobjects()
        .iter()
        .map(|x| XobjectRef {
            xobj_id: *x.xobj_id(),
            xref_id: *x.xref_id(),
            inverse_ctm: *x.inverse_ctm(),
            fonts: x.fonts(),
        })
        .collect();
    RenderPage {
        page_number: *page.page_number(),
        cropbox: *page.cropbox(),
        xobjects,
        page_fonts: page.fonts(),
        styles: page.styles(),
        characters,
        rectangles: Vec::new(),
        curves,
        forms,
    }
}

fn paragraph_finder_render_page<'a>(page: &'a ParagraphFinderIrPage) -> RenderPage<'a> {
    let mut characters = page
        .ungrouped_characters()
        .iter()
        .map(|ch| CharacterRef {
            style: *ch.style(),
            bounding_box: *ch.bounding_box(),
            render_order: ch.render_order().clone(),
            vertical: *ch.vertical(),
            rotation: *ch.rotation(),
            is_debug_overlay: *ch.is_debug_overlay(),
            override_graphic_state: None,
            payload: CharacterPayloadRef::from_paragraph_finder(ch.payload()),
        })
        .collect::<Vec<_>>();
    for para in page.paragraphs() {
        for comp in para.content() {
            let ParagraphFinderParagraphContent::Line { value } = comp;
            for ch in value.characters() {
                characters.push(CharacterRef {
                    style: *ch.style(),
                    bounding_box: *ch.bounding_box(),
                    render_order: ch.render_order().clone(),
                    vertical: *ch.vertical(),
            rotation: *ch.rotation(),
                    is_debug_overlay: *ch.is_debug_overlay(),
                    override_graphic_state: None,
                    payload: CharacterPayloadRef::from_paragraph_finder(ch.payload()),
                });
            }
        }
    }
    let forms = page
        .forms()
        .iter()
        .map(|f| FormRef {
            graphic_state: *f.graphic_state(),
            clip: *f.clip(),
            text_clip: f.text_clip().as_ref(),
            matrix: *f.matrix(),
            payload: f.payload(),
            scope: f.scope().clone(),
            render_order: f.render_order().clone(),
            relocation_transform: None,
        })
        .collect();
    let curves = page
        .curves()
        .iter()
        .map(|c| CurveRef {
            graphic_state: *c.graphic_state(),
            clip: *c.clip(),
            scope: c.scope().clone(),
            render_order: c.render_order().clone(),
            ctm: *c.ctm(),
            relocation_transform: None,
            kind: c.kind(),
        })
        .collect();
    let xobjects = page
        .xobjects()
        .iter()
        .map(|x| XobjectRef {
            xobj_id: *x.xobj_id(),
            xref_id: *x.xref_id(),
            inverse_ctm: *x.inverse_ctm(),
            fonts: x.fonts(),
        })
        .collect();
    RenderPage {
        page_number: *page.page_number(),
        cropbox: *page.cropbox(),
        xobjects,
        page_fonts: page.fonts(),
        styles: page.styles(),
        characters,
        rectangles: Vec::new(),
        curves,
        forms,
    }
}

fn units<'a>(page: RenderPage<'a>, o: &BuildOptions) -> Vec<Ordered<'a>> {
    let mut units = vec![];
    if !o.skip_char {
        for c in page.characters {
            let (order, sub) = unpack_render_order(&c.render_order);
            let scope = c.payload.scope();
            let layer = if order == LAST { 1 } else { 0 };
            units.push(Ordered {
                order,
                layer,
                sub,
                scope,
                unit: Unit::Character(c),
            });
        }
    }
    if !o.skip_form_render {
        for (i, f) in page.forms.into_iter().enumerate() {
            let (order, _) = unpack_render_order(&f.render_order);
            let layer = if order == LAST { 1 } else { 0 };
            units.push(Ordered {
                order,
                layer,
                sub: i as i64,
                scope: f.scope.clone(),
                unit: Unit::Form(f),
            });
        }
    }
    for (i, r) in page.rectangles.into_iter().enumerate() {
        let (order, _) = unpack_render_order(&r.render_order);
        let layer = if order == LAST && !r.fill_background {
            2
        } else {
            0
        };
        units.push(Ordered {
            order,
            layer,
            sub: i as i64,
            scope: r.scope.clone(),
            unit: Unit::Rectangle(r),
        });
    }
    if !o.skip_curve_render {
        for (i, c) in page.curves.into_iter().enumerate() {
            let draw = match c.kind {
                CurveKind::Path {
                    render_in_normal_mode,
                    ..
                } => *render_in_normal_mode || o.debug,
                CurveKind::Shading { .. } => true,
            };
            if draw {
                let (order, _) = unpack_render_order(&c.render_order);
                let layer = if order == LAST { 1 } else { 0 };
                units.push(Ordered {
                    order,
                    layer,
                    sub: i as i64,
                    scope: c.scope.clone(),
                    unit: Unit::Curve(c),
                });
            }
        }
    }
    units.sort_by_key(|u| (u.order, u.layer, u.sub));
    units
}

/// Pure IR navigation and stream construction. No PDF mutations or Python calls.
pub fn build_page_output(
    doc: &WriterIrDocument,
    page: &WriterIrPage,
    o: &BuildOptions,
) -> Result<PageOutput> {
    let pools = RenderPools {
        graphic_states: doc.graphic_states(),
        fonts: doc.fonts(),
        curve_ctms: doc.curve_ctms(),
        graphic_ops: doc.graphic_ops(),
        clips: doc.clips(),
    };
    let render_page = writer_render_page(page, o)?;
    build_page_output_inner(&pools, render_page, o)
}

/// Pure IR stream construction for `ScanDetection` (`skip_char: true` rebuild)
/// without cloning or faking a `WriterIrPage`.
pub fn build_scan_detection_page_output(
    doc: &ScanDetectionIrDocument,
    page: &ScanDetectionIrPage,
    o: &BuildOptions,
) -> Result<PageOutput> {
    let pools = RenderPools {
        graphic_states: doc.graphic_states(),
        fonts: doc.fonts(),
        curve_ctms: doc.curve_ctms(),
        graphic_ops: doc.graphic_ops(),
        clips: doc.clips(),
    };
    let render_page = scan_render_page(page);
    build_page_output_inner(&pools, render_page, o)
}

/// Pure IR stream construction for post-`ParagraphFinder` middle-gate rendering.
pub fn build_paragraph_finder_page_output(
    doc: &ParagraphFinderIrDocument,
    page: &ParagraphFinderIrPage,
    o: &BuildOptions,
) -> Result<PageOutput> {
    let pools = RenderPools {
        graphic_states: doc.graphic_states(),
        fonts: doc.fonts(),
        curve_ctms: doc.curve_ctms(),
        graphic_ops: doc.graphic_ops(),
        clips: doc.clips(),
    };
    let render_page = paragraph_finder_render_page(page);
    build_page_output_inner(&pools, render_page, o)
}

/// Pure IR stream construction for pre-`ParagraphFinder` Case 3 `keep_all` / `drop_S` rendering.
pub fn build_layout_parser_page_output(
    doc: &LayoutParserIrDocument,
    page: &LayoutParserIrPage,
    o: &BuildOptions,
    skip_char_indices: Option<&[bool]>,
) -> Result<PageOutput> {
    let pools = RenderPools {
        graphic_states: doc.graphic_states(),
        fonts: doc.fonts(),
        curve_ctms: doc.curve_ctms(),
        graphic_ops: doc.graphic_ops(),
        clips: doc.clips(),
    };
    let render_page = layout_parser_render_page(page, skip_char_indices);
    build_page_output_inner(&pools, render_page, o)
}

#[derive(Clone, PartialEq, Eq)]
enum ActiveGroup {
    Character {
        preamble: Vec<u8>,
        merge_bt: bool,
    },
    FillRect {
        preamble: Vec<u8>,
    },
    PathCurve {
        relocation_bits: Option<[u64; 6]>,
        ctm_bits: [u64; 6],
        gs_bytes: Vec<u8>,
        clip_id: Option<ClipId>,
    },
}

struct PendingTj {
    font_id: String,
    size_bytes: Vec<u8>,
    size_val: f64,
    anchor_y_bytes: Vec<u8>,
    cursor_x: f64,
    hex_bytes: Vec<u8>,
}

#[derive(Default)]
struct TextObjectState {
    last_font: Option<(String, Vec<u8>)>,
    has_emitted: bool,
    pending_tj: Option<PendingTj>,
}

#[derive(Default)]
struct StreamEmitter {
    stream: Vec<u8>,
    res: StreamResources,
    active: Option<ActiveGroup>,
    text_state: Option<TextObjectState>,
    do_sites: Vec<DoCallSite>,
}

impl StreamEmitter {
    fn flush_pending_tj(&mut self) {
        if let Some(state) = self.text_state.as_mut() {
            if let Some(ptj) = state.pending_tj.take() {
                self.stream.push(b'<');
                self.stream.extend_from_slice(&ptj.hex_bytes);
                self.stream.extend_from_slice(b"> Tj");
            }
        }
    }

    fn close_group(&mut self) {
        self.flush_pending_tj();
        if let Some(prev) = self.active.take() {
            if matches!(prev, ActiveGroup::Character { merge_bt: true, .. }) {
                self.text_state = None;
                self.stream.extend_from_slice(b" ET\nQ\n");
            } else {
                self.stream.extend_from_slice(b"Q\n");
            }
        }
    }

    fn ensure_character_group(&mut self, preamble: &[u8], merge_bt: bool) {
        if matches!(
            &self.active,
            Some(ActiveGroup::Character {
                preamble: cur,
                merge_bt: cur_merge,
            }) if cur.as_slice() == preamble && *cur_merge == merge_bt
        ) {
            return;
        }
        self.close_group();
        self.stream.extend_from_slice(b"q ");
        if !preamble.is_empty() {
            self.stream.extend_from_slice(preamble);
            self.stream.push(b'\n');
        }
        if merge_bt {
            self.stream.extend_from_slice(b"BT ");
            self.text_state = Some(TextObjectState::default());
        }
        self.active = Some(ActiveGroup::Character {
            preamble: preamble.to_vec(),
            merge_bt,
        });
    }

    fn ensure_group(&mut self, key: ActiveGroup, write_preamble: impl FnOnce(&mut Vec<u8>)) {
        if self.active.as_ref() == Some(&key) {
            return;
        }
        self.close_group();
        self.stream.extend_from_slice(b"q ");
        let before = self.stream.len();
        write_preamble(&mut self.stream);
        if self.stream.len() > before {
            self.stream.push(b'\n');
        }
        self.active = Some(key);
    }
}

pub(crate) fn rewrite_do_names(
    stream: &mut Vec<u8>,
    do_sites: &mut [DoCallSite],
    renames: &[(XobjId, String)],
) {
    if renames.is_empty() || do_sites.is_empty() {
        return;
    }
    let rename_map: HashMap<XobjId, &str> = renames
        .iter()
        .map(|(id, name)| (*id, name.as_str()))
        .collect();
    if !do_sites
        .iter()
        .any(|site| rename_map.contains_key(&site.target_xobj_id))
    {
        return;
    }

    let is_sorted = do_sites
        .windows(2)
        .all(|w| w[0].name_start <= w[1].name_start);
    let mut out = Vec::with_capacity(stream.len() + renames.len() * 8);
    let mut cursor = 0usize;
    let mut delta: isize = 0;

    let mut apply_site = |site: &mut DoCallSite| {
        let orig_start = site.name_start;
        let orig_end = site.name_end;
        if let Some(&new_name) = rename_map.get(&site.target_xobj_id) {
            out.extend_from_slice(&stream[cursor..orig_start]);
            let new_start = out.len();
            append_pdf_name_body(&mut out, new_name);
            let new_end = out.len();
            cursor = orig_end;
            delta += (new_end - new_start) as isize - (orig_end - orig_start) as isize;
            site.name_start = new_start;
            site.name_end = new_end;
        } else {
            site.name_start = (orig_start as isize + delta) as usize;
            site.name_end = (orig_end as isize + delta) as usize;
        }
    };

    if is_sorted {
        for site in do_sites.iter_mut() {
            apply_site(site);
        }
    } else {
        let mut order: Vec<usize> = (0..do_sites.len()).collect();
        order.sort_by_key(|&i| do_sites[i].name_start);
        for site_idx in order {
            apply_site(&mut do_sites[site_idx]);
        }
    }
    out.extend_from_slice(&stream[cursor..]);
    *stream = out;
}

fn unique_r6_name(base: &str, tag: u32, used_in_scope: &mut HashSet<String>) -> String {
    let first = format!("{base}__r6_{tag}");
    if used_in_scope.insert(first.clone()) {
        return first;
    }
    let mut suffix = 1usize;
    loop {
        let cand = format!("{base}__r6_{tag}_{suffix}");
        if used_in_scope.insert(cand.clone()) {
            return cand;
        }
        suffix += 1;
    }
}

fn resolve_same_page_r6(
    main: &mut StreamEmitter,
    forms: &mut [FormOutput],
    scope_used_names: &mut HashMap<Option<XobjId>, HashSet<String>>,
) {
    if forms.len() <= 1 {
        return;
    }
    let form_idx_by_id: HashMap<XobjId, usize> = forms
        .iter()
        .enumerate()
        .map(|(i, f)| (f.xobj_id, i))
        .collect();
    let depths: Vec<usize> = forms
        .iter()
        .map(|f| {
            let mut d = 0usize;
            let mut cur = f.parent_xobj_id;
            while let Some(pid) = cur {
                if d >= forms.len() {
                    break;
                }
                d += 1;
                cur = form_idx_by_id.get(&pid).and_then(|&idx| forms[idx].parent_xobj_id);
            }
            d
        })
        .collect();
    let max_depth = depths.iter().copied().max().unwrap_or(0);

    struct Variant {
        rep_form_idx: usize,
        clone_tag: Option<u32>,
        canonical_alias: Option<String>,
        scope_aliases: HashMap<(Option<XobjId>, String), String>,
    }
    let mut variants: Vec<Variant> = Vec::new();
    let mut variant_index: HashMap<(XrefId, u64, usize), Vec<usize>> = HashMap::new();
    let mut seen_xrefs: HashSet<XrefId> = HashSet::new();

    for depth in (0..=max_depth).rev() {
        let mut pending_renames: HashMap<Option<XobjId>, Vec<(XobjId, String)>> = HashMap::new();
        for idx in 0..forms.len() {
            if depths[idx] != depth {
                continue;
            }
            let (xref_id, xobj_id, parent_xobj_id, source_name, stream_hash, stream_len) = {
                let f = &forms[idx];
                (
                    f.xref_id,
                    f.xobj_id,
                    f.parent_xobj_id,
                    f.source_name.clone(),
                    hash_bytes(&f.stream),
                    f.stream.len(),
                )
            };
            let matched_v_idx = variant_index
                .get(&(xref_id, stream_hash, stream_len))
                .and_then(|bucket| {
                    let cand_stream = &forms[idx].stream;
                    bucket
                        .iter()
                        .copied()
                        .find(|&v_idx| &forms[variants[v_idx].rep_form_idx].stream == cand_stream)
                });

            if let Some(v_idx) = matched_v_idx {
                let v = &mut variants[v_idx];
                if let Some(tag) = v.clone_tag {
                    let scope_key = (parent_xobj_id, source_name.clone());
                    let alias = if let Some(remembered) = v.scope_aliases.get(&scope_key) {
                        remembered.clone()
                    } else {
                        let used = scope_used_names.entry(parent_xobj_id).or_default();
                        let picked = if let Some(canon) = &v.canonical_alias {
                            if used.insert(canon.clone()) {
                                canon.clone()
                            } else {
                                unique_r6_name(&source_name, tag, used)
                            }
                        } else {
                            unique_r6_name(&source_name, tag, used)
                        };
                        v.scope_aliases.insert(scope_key, picked.clone());
                        picked
                    };
                    forms[idx].call_name = alias.clone();
                    pending_renames
                        .entry(parent_xobj_id)
                        .or_default()
                        .push((xobj_id, alias));
                }
            } else if seen_xrefs.insert(xref_id) {
                let v_idx = variants.len();
                variants.push(Variant {
                    rep_form_idx: idx,
                    clone_tag: None,
                    canonical_alias: None,
                    scope_aliases: HashMap::new(),
                });
                variant_index
                    .entry((xref_id, stream_hash, stream_len))
                    .or_default()
                    .push(v_idx);
            } else {
                let tag = xobj_id.0;
                let used = scope_used_names.entry(parent_xobj_id).or_default();
                let alias = unique_r6_name(&source_name, tag, used);
                let mut scope_aliases = HashMap::new();
                scope_aliases.insert((parent_xobj_id, source_name), alias.clone());
                let v_idx = variants.len();
                variants.push(Variant {
                    rep_form_idx: idx,
                    clone_tag: Some(tag),
                    canonical_alias: Some(alias.clone()),
                    scope_aliases,
                });
                variant_index
                    .entry((xref_id, stream_hash, stream_len))
                    .or_default()
                    .push(v_idx);
                forms[idx].call_name = alias.clone();
                pending_renames
                    .entry(parent_xobj_id)
                    .or_default()
                    .push((xobj_id, alias));
            }
        }
        for (caller_xid, renames) in pending_renames {
            match caller_xid {
                None => {
                    rewrite_do_names(&mut main.stream, &mut main.do_sites, &renames);
                }
                Some(pxid) => {
                    if let Some(&pidx) = form_idx_by_id.get(&pxid) {
                        let parent = &mut forms[pidx];
                        rewrite_do_names(&mut parent.stream, &mut parent.do_sites, &renames);
                    }
                }
            }
        }
    }
}

fn build_page_output_inner<'a>(
    pools: &RenderPools<'_>,
    page: RenderPage<'a>,
    o: &BuildOptions,
) -> Result<PageOutput> {
    let crop = page.cropbox;
    let mut main = StreamEmitter::default();
    let crop_m = [1., 0., 0., 1., -crop.x, -crop.y];
    if append_matrix_cm(&mut main.stream, &crop_m) {
        main.stream.push(b'\n');
    }
    let page_fonts = collect_fonts(pools.fonts, page.page_fonts)?;
    let mut all_encoding: HashMap<String, i64> = page_fonts
        .iter()
        .map(|(k, f)| (k.clone(), f.encoding))
        .collect();
    let mut scoped = HashMap::new();
    let mut form_acc: BTreeMap<XobjId, StreamEmitter> = BTreeMap::new();
    let mut form_refs = vec![];
    let mut inv_ctm_candidates: HashMap<XobjId, [f64; 6]> = HashMap::new();
    let mut fold_eligible: HashMap<XobjId, bool> = HashMap::new();
    for x in &page.xobjects {
        let id = x.xobj_id;
        let local = collect_fonts(pools.fonts, x.fonts)?;
        all_encoding.extend(local.iter().map(|(k, f)| (k.clone(), f.encoding)));
        let mut fonts = page_fonts.clone();
        fonts.extend(local.clone());
        // Encoding lengths intentionally merge in the opposite order to font metrics.
        let mut encoding: HashMap<String, i64> =
            local.iter().map(|(k, f)| (k.clone(), f.encoding)).collect();
        encoding.extend(page_fonts.iter().map(|(k, f)| (k.clone(), f.encoding)));
        scoped.insert(id, (fonts, encoding));
        if let Some(m) = x.inverse_ctm {
            let inv = [m.a, m.b, m.c, m.d, m.e, m.f];
            let det = m.a * m.d - m.b * m.c;
            if inv.iter().all(|v| v.is_finite()) && det.is_finite() && det.abs() > 1e-18 {
                inv_ctm_candidates.insert(id, inv);
                fold_eligible.insert(id, true);
            }
        }
        form_refs.push((id, x.xref_id, x.inverse_ctm));
    }
    let page_number = page.page_number;
    let styles = page.styles;
    let unit_list = units(page, o);
    let mut counts = BuildCounts::default();
    let mut gs_cache = GsCache::default();

    for u in &unit_list {
        if let RenderScope::FormXobject { xobj_id } = &u.scope {
            if let Some(elig) = fold_eligible.get_mut(xobj_id) {
                if !*elig {
                    continue;
                }
                match &u.unit {
                    Unit::Character(_) | Unit::Rectangle(_) | Unit::Form(_) => *elig = false,
                    Unit::Curve(c) => {
                        if !matches!(c.kind, CurveKind::Path { .. })
                            || c.relocation_transform.is_some_and(|rm| !is_identity_cm(rm))
                            || c.clip.is_some()
                        {
                            *elig = false;
                        } else {
                            let cached = gs_cache.get_or_build(pools, c.graphic_state)?;
                            if cached.has_passthrough || !cached.extgstates.is_empty() {
                                *elig = false;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut fold_inv_ctms: HashMap<XobjId, [f64; 6]> = HashMap::new();
    for &(id, _, inverse_ctm) in &form_refs {
        let mut emitter = StreamEmitter::default();
        if fold_eligible.get(&id).copied().unwrap_or(false) {
            if let Some(inv) = inv_ctm_candidates.get(&id).copied() {
                fold_inv_ctms.insert(id, inv);
            }
        } else if let Some(m) = inverse_ctm {
            let inv = [m.a, m.b, m.c, m.d, m.e, m.f];
            if append_matrix_cm(&mut emitter.stream, &inv) {
                emitter.stream.push(b'\n');
            }
        }
        form_acc.insert(id, emitter);
    }

    let mut xobj_callers: HashMap<XobjId, (Option<XobjId>, String)> = HashMap::new();
    let mut scope_used_names: HashMap<Option<XobjId>, HashSet<String>> = HashMap::new();

    for u in unit_list {
        counts.units += 1;
        let caller_xobj_id = match &u.scope {
            RenderScope::FormXobject { xobj_id } if form_acc.contains_key(xobj_id) => Some(*xobj_id),
            _ => None,
        };
        let emitter = match caller_xobj_id {
            Some(xobj_id) => {
                counts.form_units += 1;
                form_acc.get_mut(&xobj_id).expect("checked contains_key")
            }
            None => &mut main,
        };
        match u.unit {
            Unit::Character(c) => render_character(
                pools,
                &mut gs_cache,
                styles,
                &c,
                &u.scope,
                emitter,
                &page_fonts,
                &scoped,
                &all_encoding,
                o,
                false,
            )?,
            Unit::Form(f) => {
                if let FormPayload::XobjRef {
                    name,
                    target_xobj_id,
                } = f.payload
                {
                    let call_name = (*name).to_owned();
                    scope_used_names
                        .entry(caller_xobj_id)
                        .or_default()
                        .insert(call_name.clone());
                    if let Some(txid) = *target_xobj_id {
                        xobj_callers.insert(txid, (caller_xobj_id, call_name));
                    }
                }
                if render_form(pools, &mut gs_cache, &f, emitter)? {
                    counts.inline_images += 1;
                }
            }
            Unit::Rectangle(r) => render_rectangle(pools, &mut gs_cache, &r, emitter, false)?,
            Unit::Curve(c) => {
                let form_inv_ctm = caller_xobj_id.and_then(|id| fold_inv_ctms.get(&id).copied());
                render_curve(pools, &mut gs_cache, &c, emitter, form_inv_ctm)?;
            }
        }
    }
    main.close_group();
    let mut forms: Vec<FormOutput> = form_refs
        .into_iter()
        .map(|(xobj_id, xref_id, _)| {
            let mut acc = form_acc.remove(&xobj_id).unwrap_or_default();
            acc.close_group();
            let (parent_xobj_id, source_name) = xobj_callers
                .remove(&xobj_id)
                .unwrap_or((None, String::new()));
            FormOutput {
                xobj_id,
                xref_id,
                stream: acc.stream,
                used_extgstates: acc.res.extgstates,
                used_shadings: acc.res.shadings,
                parent_xobj_id,
                source_name: source_name.clone(),
                call_name: source_name,
                do_sites: acc.do_sites,
            }
        })
        .collect();

    resolve_same_page_r6(&mut main, &mut forms, &mut scope_used_names);

    Ok(PageOutput {
        page_number,
        stream: main.stream,
        forms,
        counts,
        used_extgstates: main.res.extgstates,
        used_shadings: main.res.shadings,
        do_sites: main.do_sites,
    })
}

#[allow(clippy::too_many_arguments)]
fn render_character(
    pools: &RenderPools<'_>,
    gs_cache: &mut GsCache,
    styles: &StylePool,
    c: &CharacterRef<'_>,
    scope: &RenderScope,
    emitter: &mut StreamEmitter,
    page: &Fonts,
    scoped: &HashMap<XobjId, (Fonts, HashMap<String, i64>)>,
    all: &HashMap<String, i64>,
    o: &BuildOptions,
    debug: bool,
) -> Result<()> {
    let (id, is_newline, source_render_mode) = match c.payload {
        CharacterPayloadRef::SyntheticSpace | CharacterPayloadRef::_Marker(_) => {
            emitter.flush_pending_tj();
            return Ok(());
        }
        CharacterPayloadRef::SourceGlyph {
            cid,
            is_newline,
            render_mode,
            ..
        } => (cid, is_newline, Some(render_mode)),
        CharacterPayloadRef::RenderedGlyph {
            gid, is_newline, ..
        } => (gid, is_newline, None),
    };
    if is_newline {
        emitter.flush_pending_tj();
        return Ok(());
    }
    let style = styles
        .iter()
        .nth(c.style.0)
        .ok_or_else(|| WriterError::Invalid(format!("missing StyleId({})", c.style.0)))?;
    let font_id = style.font_key.as_deref();
    let mut size = required(style.font_size, "font_size")?;
    if o.check_font_exists || debug {
        let available = required(o.available.as_ref(), "available font names")?;
        let names = match scope {
            RenderScope::PageMainStream => &available.page,
            RenderScope::FormXobject { xobj_id } => {
                available.forms.get(xobj_id).unwrap_or(&available.page)
            }
        };
        if !font_id.is_some_and(|f| names.contains(f)) {
            emitter.flush_pending_tj();
            return Ok(());
        }
    }
    let encoding = if debug {
        font_id.and_then(|k| page.get(k)).map(|f| f.encoding)
    } else {
        let scoped_enc = match scope {
            RenderScope::FormXobject { xobj_id } => scoped
                .get(xobj_id)
                .map(|(_, e)| font_id.and_then(|k| e.get(k).copied())),
            RenderScope::PageMainStream => None,
        };
        scoped_enc
            .unwrap_or_else(|| font_id.and_then(|k| page.get(k)).map(|f| f.encoding))
            .or_else(|| font_id.and_then(|k| all.get(k).copied()))
    };
    // Validate encoding and width before emitting any PDF text operators (`H50`).
    let Some(encoding) = encoding else {
        if debug {
            return Err(WriterError::Invalid("missing debug encoding length".into()));
        }
        emitter.flush_pending_tj();
        return Ok(());
    };
    let width = usize::try_from((encoding * 2).max(0))
        .map_err(|_| WriterError::Invalid("encoding width".into()))?;

    let mut owned_preamble = Vec::new();
    let mut has_passthrough = false;
    let mut has_extgstate = false;
    let preamble: &[u8] = if let Some(gs_override) = c.override_graphic_state {
        gs_override.as_bytes()
    } else {
        let cached = gs_cache.get_or_build(pools, style.graphic_state)?;
        extend_resources(&mut emitter.res, cached);
        has_passthrough = cached.has_passthrough;
        has_extgstate = !cached.extgstates.is_empty();
        if let Some(mode) = source_render_mode.filter(|m| *m != SourceRenderMode::Fill) {
            owned_preamble.extend_from_slice(&cached.bytes);
            if !owned_preamble.is_empty() {
                owned_preamble.push(b' ');
            }
            append_fmt(&mut owned_preamble, format_args!("{} Tr", mode.pdf_mode()));
            &owned_preamble
        } else {
            &cached.bytes
        }
    };

    let resolved_font = if debug {
        None
    } else {
        let scoped_font = match scope {
            RenderScope::FormXobject { xobj_id } => {
                font_id.and_then(|k| scoped.get(xobj_id).and_then(|(m, _)| m.get(k)))
            }
            RenderScope::PageMainStream => None,
        };
        let font = scoped_font.or_else(|| font_id.and_then(|k| page.get(k)));
        if let Some(font) = font {
            if font.subtype.as_deref() == Some("Type3") {
                if let Some(em) = font.em.filter(|e| e.is_finite() && *e > 0.) {
                    size /= em;
                }
            }
        }
        font
    };
    let is_clip_mode = matches!(
        source_render_mode,
        Some(
            SourceRenderMode::FillClip
                | SourceRenderMode::StrokeClip
                | SourceRenderMode::FillThenStrokeClip
                | SourceRenderMode::ClipOnly
        )
    );
    let isolate = has_passthrough || debug || is_clip_mode;
    let b = c.bounding_box;
    // Text rotated -90 (270) reads top-to-bottom: it needs the opposite
    // orientation and anchoring from 90-degree vertical text.
    let flipped = c.vertical && c.rotation < 0.;
    let x = if c.vertical {
        if flipped {
            b.x
        } else {
            b.x2
        }
    } else {
        b.x
    };
    let y = if flipped { b.y2 } else { b.y };
    let font_name = font_id.unwrap_or("None");
    let orient = if flipped {
        "0 -1 1 0"
    } else if c.vertical {
        "0 1 -1 0"
    } else {
        "1 0 0 1"
    };
    if isolate {
        emitter.close_group();
        emitter.stream.extend_from_slice(b"q ");
        if !preamble.is_empty() {
            emitter.stream.extend_from_slice(preamble);
            emitter.stream.push(b'\n');
        }
        append_character_prefix(&mut emitter.stream, font_name, size, orient, x, y);
        append_character_glyph_bytes(&mut emitter.stream, id, width);
        emitter.stream.extend_from_slice(b" Q\n");
        return Ok(());
    }

    // Only share BT..ET when enabled for production output and no ExtGState is active
    // (PDF 32000-1:2008 §9.3.8: default TK=true knocks out overlapping glyphs within one BT..ET).
    let merge_bt = o.merge_text_blocks && !has_extgstate;
    emitter.ensure_character_group(preamble, merge_bt);
    if !merge_bt {
        append_character_prefix(&mut emitter.stream, font_name, size, orient, x, y);
        append_character_glyph_bytes(&mut emitter.stream, id, width);
        emitter.stream.push(b'\n');
        return Ok(());
    }

    // Multi-glyph Tj is restricted to PageMainStream RenderedGlyph (gid > 0) with a
    // per-page verified newly-embedded CID width array (never FormXobject or SourceGlyph).
    let raw_width = if matches!(scope, RenderScope::PageMainStream)
        && !c.vertical
        && width == 4
        && (1..=0xFFFF).contains(&id)
        && resolved_font.is_some_and(|f| f.encoding == 2 && f.subtype.as_deref() != Some("Type3"))
        && matches!(c.payload, CharacterPayloadRef::RenderedGlyph { gid, .. } if gid > 0)
    {
        o.font_widths
            .as_ref()
            .and_then(|map| map.get(font_name))
            .and_then(|widths| widths.get(id as usize).copied())
    } else {
        None
    };

    let mut size_bytes = Vec::with_capacity(24);
    append_number(&mut size_bytes, size);

    let mut formatted_xy: Option<(Vec<u8>, f64, Vec<u8>, f64, f64, i64)> = None;
    if let Some(w_thousandths) = raw_width {
        let size_val = std::str::from_utf8(&size_bytes)
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(f64::NAN);
        let (x_bytes, x_val) = format_number_6_with_val(x);
        let (y_bytes, y_val) = format_number_6_with_val(y);
        if size_val.is_finite() && x_val.is_finite() && y_val.is_finite() {
            if let Some(ptj) = emitter
                .text_state
                .as_mut()
                .and_then(|s| s.pending_tj.as_mut())
            {
                let tol = (1e-4_f64).min(ptj.size_val.abs() * 5e-4).max(2e-6);
                if ptj.font_id == font_name
                    && ptj.size_bytes == size_bytes
                    && ptj.anchor_y_bytes == y_bytes
                    && ptj.cursor_x.is_finite()
                    && (x_val - ptj.cursor_x).abs() <= tol
                    && ptj.hex_bytes.len() + 4 <= 4096
                {
                    append_hex_id(&mut ptj.hex_bytes, id, 4);
                    ptj.cursor_x += (w_thousandths as f64 / 1000.0) * ptj.size_val;
                    return Ok(());
                }
            }
            formatted_xy = Some((x_bytes, x_val, y_bytes, y_val, size_val, w_thousandths));
        }
    }

    emitter.flush_pending_tj();
    let state = emitter
        .text_state
        .as_mut()
        .expect("ActiveGroup::Character { merge_bt: true } initializes text_state");
    if state.has_emitted {
        emitter.stream.push(b'\n');
    }
    if state
        .last_font
        .as_ref()
        .is_none_or(|(f, sb)| f != font_name || sb != &size_bytes)
    {
        append_pdf_name(&mut emitter.stream, font_name);
        emitter.stream.push(b' ');
        emitter.stream.extend_from_slice(&size_bytes);
        emitter.stream.extend_from_slice(b" Tf ");
        state.last_font = Some((font_name.to_owned(), size_bytes.clone()));
    }

    emitter.stream.extend_from_slice(orient.as_bytes());
    emitter.stream.push(b' ');
    if let Some((x_bytes, x_val, y_bytes, _, size_val, w_thousandths)) = formatted_xy {
        emitter.stream.extend_from_slice(&x_bytes);
        emitter.stream.push(b' ');
        emitter.stream.extend_from_slice(&y_bytes);
        emitter.stream.extend_from_slice(b" Tm ");
        state.has_emitted = true;
        let mut hex_bytes = Vec::with_capacity(32);
        append_hex_id(&mut hex_bytes, id, 4);
        state.pending_tj = Some(PendingTj {
            font_id: font_name.to_owned(),
            size_bytes,
            size_val,
            anchor_y_bytes: y_bytes,
            cursor_x: x_val + (w_thousandths as f64 / 1000.0) * size_val,
            hex_bytes,
        });
    } else {
        append_number(&mut emitter.stream, x);
        emitter.stream.push(b' ');
        append_number(&mut emitter.stream, y);
        emitter.stream.extend_from_slice(b" Tm ");
        state.has_emitted = true;
        emitter.stream.push(b'<');
        append_hex_id(&mut emitter.stream, id, width);
        emitter.stream.extend_from_slice(b"> Tj");
    }
    Ok(())
}

fn render_rectangle(
    pools: &RenderPools<'_>,
    gs_cache: &mut GsCache,
    r: &RectRef,
    emitter: &mut StreamEmitter,
    debug: bool,
) -> Result<()> {
    let b = r.bounding_box;
    let x = b.x;
    let y = b.y;
    let width = b.x2 - x;
    let height = b.y2 - y;

    let mut gs_bytes = Vec::new();
    let mut has_passthrough = false;
    match &r.graphic_state {
        RectGraphicState::Pool(id) => {
            let cached = gs_cache.get_or_build(pools, *id)?;
            extend_resources(&mut emitter.res, cached);
            has_passthrough = cached.has_passthrough;
            gs_bytes.extend_from_slice(&cached.bytes);
        }
        RectGraphicState::Raw(raw) => {
            scan_passthrough_names(raw.as_bytes(), b"gs", &mut emitter.res.extgstates);
            scan_passthrough_names(raw.as_bytes(), b"sh", &mut emitter.res.shadings);
            gs_bytes.extend_from_slice(raw.as_bytes());
        }
    }

    if !debug && r.fill_background && !has_passthrough {
        emitter.ensure_group(
            ActiveGroup::FillRect {
                preamble: gs_bytes.clone(),
            },
            |out| out.extend_from_slice(&gs_bytes),
        );
        append_number(&mut emitter.stream, x);
        emitter.stream.push(b' ');
        append_number(&mut emitter.stream, y);
        emitter.stream.push(b' ');
        append_number(&mut emitter.stream, width);
        emitter.stream.push(b' ');
        append_number(&mut emitter.stream, height);
        emitter.stream.extend_from_slice(b" re f\n");
        return Ok(());
    }

    emitter.close_group();
    emitter.stream.extend_from_slice(b"q");
    if !gs_bytes.is_empty() {
        emitter.stream.push(b' ');
        emitter.stream.extend_from_slice(&gs_bytes);
    }
    if !r.fill_background {
        let line = r.line_width.unwrap_or(r.fallback_width);
        if line > 0. {
            emitter.stream.push(b' ');
            append_number(&mut emitter.stream, line);
            emitter.stream.extend_from_slice(b" w");
        }
    }
    emitter.stream.push(b' ');
    append_number(&mut emitter.stream, x);
    emitter.stream.push(b' ');
    append_number(&mut emitter.stream, y);
    emitter.stream.push(b' ');
    append_number(&mut emitter.stream, width);
    emitter.stream.push(b' ');
    append_number(&mut emitter.stream, height);
    emitter
        .stream
        .extend_from_slice(if r.fill_background { b" re f" } else { b" re S" });
    emitter.stream.extend_from_slice(if debug {
        b" n Q\n"
    } else {
        b" Q\n"
    });
    Ok(())
}

fn append_curve_path(
    path_buf: &mut Vec<u8>,
    primitive_rect: Option<&[f64; 4]>,
    segments: &[PathOp],
) {
    if let Some(a) = primitive_rect {
        if a.iter().all(|x| x.is_finite()) {
            append_number(path_buf, a[0]);
            path_buf.push(b' ');
            append_number(path_buf, a[1]);
            path_buf.push(b' ');
            append_number(path_buf, a[2]);
            path_buf.push(b' ');
            append_number(path_buf, a[3]);
            path_buf.extend_from_slice(b" re");
            return;
        }
    }
    append_path_ops(path_buf, segments, None);
    if path_buf.last() == Some(&b' ') {
        path_buf.pop();
    }
}

fn curve_paint_op(fill_background: bool, stroke_path: bool, evenodd: bool) -> &'static [u8] {
    match (fill_background, stroke_path, evenodd) {
        (true, true, false) => b"B",
        (true, true, true) => b"B*",
        (true, false, false) => b"f",
        (true, false, true) => b"f*",
        (false, true, _) => b"S",
        (false, false, _) => b"n",
    }
}

fn render_curve(
    pools: &RenderPools<'_>,
    gs_cache: &mut GsCache,
    c: &CurveRef<'_>,
    emitter: &mut StreamEmitter,
    form_inv_ctm: Option<[f64; 6]>,
) -> Result<()> {
    let raw_m = *pools
        .curve_ctms
        .try_get(c.ctm)
        .ok_or_else(|| WriterError::Invalid(format!("missing CtmId({})", c.ctm.0)))?;
    let m = match form_inv_ctm {
        Some(inv) => mul_matrix(raw_m, inv),
        None => raw_m,
    };
    let reloc = c.relocation_transform.filter(|rm| !is_identity_cm(rm));
    let ctm_is_id = is_identity_cm(&m);
    let target_ctm = PdfMatrix {
        a: m[0],
        b: m[1],
        c: m[2],
        d: m[3],
        e: m[4],
        f: m[5],
    };

    let cached = gs_cache.get_or_build(pools, c.graphic_state)?;
    extend_resources(&mut emitter.res, cached);
    let has_passthrough = cached.has_passthrough;
    let gs_bytes = cached.bytes.clone();

    match c.kind {
        CurveKind::Shading { name } => {
            emitter.close_group();
            emitter.res.shadings.insert((*name).to_owned());
            let mut clip_buf = Vec::new();
            append_clip_chain(&mut clip_buf, c.clip, pools.clips, target_ctm)?;

            emitter.stream.extend_from_slice(b"q");
            relocation(&mut emitter.stream, reloc);
            if !ctm_is_id {
                append_matrix_cm(&mut emitter.stream, &m);
            }
            if !gs_bytes.is_empty() {
                push_space_if_needed(&mut emitter.stream);
                emitter.stream.extend_from_slice(&gs_bytes);
            }
            if !clip_buf.is_empty() {
                push_space_if_needed(&mut emitter.stream);
                emitter.stream.extend_from_slice(&clip_buf);
            }
            push_space_if_needed(&mut emitter.stream);
            append_pdf_name(&mut emitter.stream, name);
            emitter.stream.extend_from_slice(b" sh Q\n");
        }
        CurveKind::Path {
            fill_background,
            stroke_path,
            evenodd,
            primitive_rect,
            segments,
            ..
        } => {
            let mut path_buf = Vec::new();
            append_curve_path(&mut path_buf, primitive_rect.as_ref(), segments);
            if path_buf.is_empty() {
                return Ok(());
            }
            let paint_op = curve_paint_op(*fill_background, *stroke_path, *evenodd);

            if has_passthrough {
                emitter.close_group();
                let mut clip_buf = Vec::new();
                append_clip_chain(&mut clip_buf, c.clip, pools.clips, target_ctm)?;
                emitter.stream.extend_from_slice(b"q");
                relocation(&mut emitter.stream, reloc);
                if !ctm_is_id {
                    append_matrix_cm(&mut emitter.stream, &m);
                }
                if !gs_bytes.is_empty() {
                    push_space_if_needed(&mut emitter.stream);
                    emitter.stream.extend_from_slice(&gs_bytes);
                }
                if !clip_buf.is_empty() {
                    push_space_if_needed(&mut emitter.stream);
                    emitter.stream.extend_from_slice(&clip_buf);
                }
                push_space_if_needed(&mut emitter.stream);
                emitter.stream.extend_from_slice(&path_buf);
                emitter.stream.push(b' ');
                emitter.stream.extend_from_slice(paint_op);
                emitter.stream.extend_from_slice(b" Q\n");
                return Ok(());
            }

            let relocation_bits = reloc.map(norm_matrix_bits);
            let ctm_bits = if ctm_is_id && c.clip.is_none() {
                norm_matrix_bits(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
            } else {
                norm_matrix_bits(&m)
            };
            let key = ActiveGroup::PathCurve {
                relocation_bits,
                ctm_bits,
                gs_bytes: gs_bytes.clone(),
                clip_id: c.clip,
            };
            if emitter.active.as_ref() != Some(&key) {
                let mut clip_buf = Vec::new();
                append_clip_chain(&mut clip_buf, c.clip, pools.clips, target_ctm)?;
                emitter.ensure_group(key, |out| {
                    relocation(out, reloc);
                    if !ctm_is_id {
                        append_matrix_cm(out, &m);
                    }
                    if !gs_bytes.is_empty() {
                        push_space_if_needed(out);
                        out.extend_from_slice(&gs_bytes);
                    }
                    if !clip_buf.is_empty() {
                        push_space_if_needed(out);
                        out.extend_from_slice(&clip_buf);
                    }
                });
            }
            emitter.stream.extend_from_slice(&path_buf);
            emitter.stream.push(b' ');
            emitter.stream.extend_from_slice(paint_op);
            emitter.stream.push(b'\n');
        }
    }
    Ok(())
}

fn format_inline_image_value(value: &InlineImageValue, depth: usize) -> Result<String> {
    if depth > 128 {
        return Err(WriterError::Invalid(
            "PDF inline image value exceeded max depth 128".into(),
        ));
    }
    Ok(match value {
        InlineImageValue::Int(n) => n.to_string(),
        InlineImageValue::Real(f) => number(*f, false),
        InlineImageValue::Name(name) => encode_pdf_name(name),
        InlineImageValue::Bytes(data) => {
            let mut hex = String::with_capacity(data.len() * 2 + 2);
            hex.push('<');
            for b in data {
                use std::fmt::Write;
                let _ = write!(hex, "{b:02X}");
            }
            hex.push('>');
            hex
        }
        InlineImageValue::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(|v| format_inline_image_value(v, depth + 1))
                .collect::<Result<Vec<_>>>()?
                .join(" ")
        ),
        InlineImageValue::Dict(entries) => format!(
            "<< {} >>",
            entries
                .iter()
                .map(|(k, v)| {
                    Ok(format!(
                        "{} {}",
                        encode_pdf_name(k),
                        format_inline_image_value(v, depth + 1)?
                    ))
                })
                .collect::<Result<Vec<_>>>()?
                .join(" ")
        ),
        InlineImageValue::Keyword(kw) => kw.clone(),
    })
}

fn render_form(
    pools: &RenderPools<'_>,
    gs_cache: &mut GsCache,
    f: &FormRef<'_>,
    emitter: &mut StreamEmitter,
) -> Result<bool> {
    emitter.close_group();
    emitter.stream.extend_from_slice(b"q");
    let m = f.matrix;
    relocation(&mut emitter.stream, f.relocation_transform);
    append_matrix_cm(&mut emitter.stream, &[m.a, m.b, m.c, m.d, m.e, m.f]);

    let cached = gs_cache.get_or_build(pools, f.graphic_state)?;
    extend_resources(&mut emitter.res, cached);
    if !cached.bytes.is_empty() {
        push_space_if_needed(&mut emitter.stream);
        emitter.stream.extend_from_slice(&cached.bytes);
    }

    let mut clip_buf = Vec::new();
    if append_clip_chain(&mut clip_buf, f.clip, pools.clips, m)? {
        push_space_if_needed(&mut emitter.stream);
        emitter.stream.extend_from_slice(&clip_buf);
    }
    if let Some(tc) = f.text_clip {
        scan_passthrough_names(tc.ops.as_bytes(), b"gs", &mut emitter.res.extgstates);
        scan_passthrough_names(tc.ops.as_bytes(), b"sh", &mut emitter.res.shadings);
        let target_m = to_matrix6(m);
        let clip_m = to_matrix6(tc.ctm);
        let enter = mul_matrix(clip_m, inv_matrix_or_identity(target_m));
        let exit = mul_matrix(target_m, inv_matrix_or_identity(clip_m));
        append_matrix_cm(&mut emitter.stream, &enter);
        push_space_if_needed(&mut emitter.stream);
        emitter.stream.extend_from_slice(tc.ops.as_bytes());
        append_matrix_cm(&mut emitter.stream, &exit);
    }
    let mut inline = false;
    match f.payload {
        FormPayload::XobjRef {
            name,
            target_xobj_id,
        } => {
            push_space_if_needed(&mut emitter.stream);
            emitter.stream.push(b'/');
            let name_start = emitter.stream.len();
            append_pdf_name_body(&mut emitter.stream, name);
            let name_end = emitter.stream.len();
            emitter.stream.extend_from_slice(b" Do");
            if let Some(txid) = *target_xobj_id {
                emitter.do_sites.push(DoCallSite {
                    target_xobj_id: txid,
                    name_start,
                    name_end,
                });
            }
        }
        FormPayload::InlineImage { params, data } => {
            inline = true;
            push_space_if_needed(&mut emitter.stream);
            emitter.stream.extend_from_slice(b"BI ");
            for (key, value) in params {
                let val = format_inline_image_value(value, 0)?;
                append_pdf_name(&mut emitter.stream, key);
                emitter.stream.push(b' ');
                emitter.stream.extend_from_slice(val.as_bytes());
                emitter.stream.push(b' ');
            }
            emitter.stream.extend_from_slice(b"ID ");
            emitter.stream.extend_from_slice(data);
            emitter.stream.extend_from_slice(b" EI");
        }
    }
    emitter.stream.extend_from_slice(b" Q\n");
    Ok(inline)
}

/// Debug drawing uses the existing first stream, unadjusted Type3 sizes and no sort.
pub fn build_debug_stream(
    doc: &WriterIrDocument,
    page: &WriterIrPage,
    base: &[u8],
    available: AvailableFonts,
) -> Result<Vec<u8>> {
    let pools = RenderPools {
        graphic_states: doc.graphic_states(),
        fonts: doc.fonts(),
        curve_ctms: doc.curve_ctms(),
        graphic_ops: doc.graphic_ops(),
        clips: doc.clips(),
    };
    let mut emitter = StreamEmitter::default();
    emitter.stream.extend_from_slice(b"q ");
    emitter.stream.extend_from_slice(base);
    emitter.stream.extend_from_slice(b" Q q Q ");
    let b = page.cropbox();
    let dbg_m = [1.0, 0.0, 0.0, 1.0, b.x, b.y];
    if append_matrix_cm(&mut emitter.stream, &dbg_m) {
        emitter.stream.push(b'\n');
    }
    let fonts = collect_fonts(pools.fonts, page.fonts())?;
    let o = BuildOptions {
        available: Some(available),
        debug: true,
        ..Default::default()
    };
    let mut gs_cache = GsCache::default();
    let render_page = writer_render_page(page, &o)?;
    for c in &render_page.characters {
        if c.is_debug_overlay {
            render_character(
                &pools,
                &mut gs_cache,
                render_page.styles,
                c,
                &RenderScope::PageMainStream,
                &mut emitter,
                &fonts,
                &HashMap::new(),
                &HashMap::new(),
                &o,
                true,
            )?;
        }
    }
    for r in &render_page.rectangles {
        if !r.fill_background {
            render_rectangle(&pools, &mut gs_cache, r, &mut emitter, true)?;
        }
    }
    emitter.close_group();
    Ok(emitter.stream)
}


