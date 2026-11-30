//! Prepared-PDF parser. Reading uses lopdf; projection creates owned Rust IR directly.
// Keep leftovers in place: zero-operand operations never move the prefix.
fn operation_args(stack: &mut Vec<Token>, op: &str, operands: Vec<Token>) -> Result<Option<Vec<Token>>> {
    stack.extend(operands);
    let expected = match op {
        "q" | "Q" | "h" | "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "n"
        | "W" | "W*" | "BT" | "ET" | "T*" => Some(0),
        "cm" | "Tm" | "c" => Some(6),
        "m" | "l" | "Td" | "TD" | "Tf" | "d" => Some(2),
        "re" | "v" | "y" => Some(4),
        "w" | "i" | "J" | "j" | "M" | "ri" | "gs" | "sh" | "CS" | "cs" | "Do" | "Tc"
        | "Tw" | "Tz" | "TL" | "Ts" | "Tr" | "Tj" | "TJ" | "'" | "INLINE_IMAGE" => Some(1),
        "\"" => Some(3),
        _ => None,
    };
    let Some(n) = expected else { return Ok(Some(std::mem::take(stack))); };
    if stack.len() < n {
        let got = stack.len();
        stack.clear();
        if ["m", "l", "c", "v", "y", "re"].contains(&op) { return Ok(None); }
        return Err(Error::new("ValueError", format!("{op} expected {n} operands, got {got}.")));
    }
    if stack.len() == n { return Ok(Some(std::mem::take(stack))); }
    Ok(Some(stack.split_off(stack.len() - n)))
}


pub mod fonts;
pub mod object_numbers;
mod ocr_signals;
mod page_access;
mod expansion;
mod pool;
mod projection;
mod tokens;
mod type3;
pub mod valid_text;
use babeldoc_ir as ir;
use lopdf::{Dictionary, Document as Pdf, Object, ObjectId};
pub use lopdf::resource::ParserDiagnostics;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use tokens::{Lexer, Token};
#[cfg(feature = "memory-profile")]
pub fn memory_checkpoint(phase: &str, details: serde_json::Value) {
    #[cfg(target_env = "gnu")]
    {
        #[repr(C)]
        struct AllocatorInfo {
            values: [usize; 10],
        }
        unsafe extern "C" {
            fn mallinfo2() -> AllocatorInfo;
        }
        // glibc's diagnostic API only reads allocator counters. Non-default
        // profiling feature; never changes allocator settings or parse output.
        let info = unsafe { mallinfo2() }.values;
        eprintln!(
            "ALLOC_PROFILE {}",
            serde_json::json!({"phase":phase,"arena":info[0],"mmap":info[4],"live_heap":info[7],"free_heap":info[8]})
        );
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mut values = serde_json::Map::new();
    for key in ["VmRSS:", "VmHWM:"] {
        if let Some(line) = status.lines().find(|line| line.starts_with(key)) {
            values.insert(
                key.trim_end_matches(':').into(),
                serde_json::json!(
                    line.split_whitespace()
                        .nth(1)
                        .unwrap()
                        .parse::<u64>()
                        .unwrap()
                        * 1024
                ),
            );
        }
    }
    eprintln!(
        "MEMORY_PROFILE {}",
        serde_json::json!({"phase":phase,"memory":values,"details":details})
    );
}
pub use lopdf::resource::{Policy, ResourceLimitExceeded, DISABLED_WARNING};
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Debug)]
pub struct Error {
    pub resource: Option<Box<ResourceLimitExceeded>>,
    pub kind: String,
    pub message: String,
}
impl Error {
    fn at_page(mut self, page: usize) -> Self {
        if let Some(resource) = &mut self.resource { resource.page.get_or_insert(page); }
        self
    }
    pub fn new(kind: &str, message: impl Into<String>) -> Self {
        Self {
            resource: None,
            kind: kind.into(),
            message: message.into(),
        }
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}
impl std::error::Error for Error {}
impl From<fonts::FontError> for Error {
    fn from(e: fonts::FontError) -> Self {
        match e {
            fonts::FontError::Resource(e) => e.into(),
            other => Self::new(other.kind(), other.to_string()),
        }
    }
}
impl From<lopdf::Error> for Error {
    fn from(e: lopdf::Error) -> Self {
        if let Some(resource) = e.resource_limit() { return resource.clone().into(); }
        Self::new("PDFError", e.to_string())
    }
}
impl From<ResourceLimitExceeded> for Error {
    fn from(resource: ResourceLimitExceeded) -> Self {
        Box::new(resource).into()
    }
}
impl From<Box<ResourceLimitExceeded>> for Error {
    fn from(resource: Box<ResourceLimitExceeded>) -> Self {
        Self { kind: "ParserResourceLimitError".into(), message: resource.to_string(), resource: Some(resource) }
    }
}
pub fn catch_parser_unwind<T>(run: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or_else(|panic| {
        let text = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("Rust parser panicked");
        Err(Error::new("RuntimeError", text))
    })
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub disable_parser_resource_limits: bool,
    pub pages: Option<Vec<usize>>,
    pub enable_graphic_element_process: bool,
    pub ocr_workaround: bool,
    pub visual_roundtrip_mode: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            disable_parser_resource_limits: false,
            pages: None,
            enable_graphic_element_process: true,
            ocr_workaround: false,
            visual_roundtrip_mode: false,
        }
    }
}
pub type Matrix = [f64; 6];
pub const ID: Matrix = [1., 0., 0., 1., 0., 0.];
pub fn mul(l: Matrix, r: Matrix) -> Matrix {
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
pub fn inv(m: Matrix) -> Matrix {
    let [a, b, c, d, e, f] = m;
    let det = a * d - b * c;
    if det.abs() < 1e-10 {
        return ID;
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
pub fn pt(m: Matrix, p: [f64; 2]) -> [f64; 2] {
    [
        m[0] * p[0] + m[2] * p[1] + m[4],
        m[1] * p[0] + m[3] * p[1] + m[5],
    ]
}
pub fn translate(m: Matrix, p: [f64; 2]) -> Matrix {
    [
        m[0],
        m[1],
        m[2],
        m[3],
        p[0] * m[0] + p[1] * m[2] + m[4],
        p[0] * m[1] + p[1] * m[3] + m[5],
    ]
}
pub fn to_bbox(b: [f64; 4]) -> ir::BoundingBox {
    ir::BoundingBox {
        x: b[0],
        y: b[1],
        x2: b[2],
        y2: b[3],
    }
}
pub fn to_pdf_matrix(m: Matrix) -> ir::PdfMatrix {
    ir::PdfMatrix {
        a: m[0],
        b: m[1],
        c: m[2],
        d: m[3],
        e: m[4],
        f: m[5],
    }
}
pub fn to_render_scope(xid: i64) -> ir::RenderScope {
    if xid == 0 {
        ir::RenderScope::PageMainStream
    } else {
        ir::RenderScope::FormXobject {
            xobj_id: ir::XobjId(xid as u32),
        }
    }
}
pub fn bounds(points: impl Iterator<Item = [f64; 2]>) -> [f64; 4] {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for p in points {
        b[0] = b[0].min(p[0]);
        b[1] = b[1].min(p[1]);
        b[2] = b[2].max(p[0]);
        b[3] = b[3].max(p[1])
    }
    if b[0] == f64::INFINITY { [0.; 4] } else { b }
}
fn path_bounds(ctm: Matrix, path: &[ir::PathOp]) -> Option<[f64; 4]> {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut any = false;
    let mut push_pt = |p: ir::Point2D| {
        let q = pt(ctm, [p.x, p.y]);
        b[0] = b[0].min(q[0]);
        b[1] = b[1].min(q[1]);
        b[2] = b[2].max(q[0]);
        b[3] = b[3].max(q[1]);
        any = true;
    };
    for op in path {
        match *op {
            ir::PathOp::MoveTo(p) | ir::PathOp::LineTo(p) => push_pt(p),
            ir::PathOp::CurveTo { c1, c2, to } => {
                push_pt(c1);
                push_pt(c2);
                push_pt(to);
            }
            ir::PathOp::CurveToV { c2, to } => {
                push_pt(c2);
                push_pt(to);
            }
            ir::PathOp::CurveToY { c1, to } => {
                push_pt(c1);
                push_pt(to);
            }
            ir::PathOp::ClosePath => {}
        }
    }
    any.then_some(b)
}
pub fn cm(m: Matrix) -> String {
    m.iter()
        .map(|x| format!("{x:.6}"))
        .collect::<Vec<_>>()
        .join(" ")
}
pub fn resolve<'a>(pdf: &'a Pdf, o: &'a Object) -> Result<&'a Object> {
    let mut o = o;
    let mut seen = HashSet::new();
    while let Object::Reference(id) = o {
        if !seen.insert(*id) {
            return Err(Error::new("PDFError", "Cyclic indirect reference"));
        }
        o = pdf.get_object(*id)?
    }
    Ok(o)
}
pub fn dict<'a>(pdf: &'a Pdf, o: &'a Object) -> Result<&'a Dictionary> {
    let o = resolve(pdf, o)?;
    match o {
        Object::Dictionary(d) => Ok(d),
        Object::Stream(s) => Ok(&s.dict),
        _ => Err(Error::new("PDFError", "Expected dictionary")),
    }
}
pub fn numeric(o: &Object) -> Option<f64> {
    match o {
        Object::Integer(n) => Some(*n as f64),
        Object::Real(x) => Some(object_numbers::printed_real(*x)),
        _ => None,
    }
}
pub fn array<const N: usize>(pdf: &Pdf, o: &Object) -> Option<[f64; N]> {
    let a = resolve(pdf, o).ok()?.as_array().ok()?;
    if a.len() < N {
        return None;
    }
    let mut b = [0.; N];
    for i in 0..N {
        b[i] = numeric(resolve(pdf, &a[i]).ok()?)?
    }
    Some(b)
}
fn object_truthy(o: &Object) -> bool {
    match o {
        Object::Null => false,
        Object::Boolean(b) => *b,
        Object::Integer(n) => *n != 0,
        Object::Real(n) => *n != 0.,
        Object::Array(a) => !a.is_empty(),
        Object::Dictionary(d) => !d.is_empty(),
        Object::String(s, _) => !s.is_empty(),
        _ => true,
    }
}

#[derive(Default)]
struct InheritedObjectCache {
    values: HashMap<(ObjectId, Vec<u8>), Option<std::sync::Arc<Object>>>,
    objects: HashMap<ObjectId, std::sync::Arc<Object>>,
    object_ids: HashMap<usize, ObjectId>,
}

fn inherited_cached(
    pdf: &Pdf,
    id: ObjectId,
    key: &[u8],
    cache: &mut InheritedObjectCache,
) -> Result<Option<std::sync::Arc<Object>>> {
    let mut id = id;
    let mut path = Vec::new();
    let mut seen = HashSet::new();
    let result = loop {
        if let Some(cached) = cache.values.get(&(id, key.to_vec())) {
            break cached.clone();
        }
        if !seen.insert(id) {
            break None;
        }
        path.push(id);
        let dictionary = pdf.get_dictionary(id)?;
        if let Ok(object) = dictionary.get(key)
            && !matches!(object, Object::Null)
        {
            break Some(match object {
                Object::Reference(object_id) => {
                    if let Some(object) = cache.objects.get(object_id) {
                        std::sync::Arc::clone(object)
                    } else {
                        let object = match pdf.get_object(*object_id) {
                            Ok(object) => std::sync::Arc::new(object.clone()),
                            Err(error) if error.is_resource_limit() => return Err(error.into()),
                            Err(_) => std::sync::Arc::new(Object::Reference(*object_id)),
                        };
                        cache
                            .objects
                            .insert(*object_id, std::sync::Arc::clone(&object));
                        cache.object_ids.insert(
                            std::sync::Arc::as_ptr(&object) as usize,
                            *object_id,
                        );
                        object
                    }
                }
                _ => std::sync::Arc::new(object.clone()),
            });
        }
        if let Ok(Object::Reference(parent)) = dictionary.get(b"Parent") {
            id = *parent;
        } else {
            break None;
        }
    };
    for node in path {
        cache.values.insert((node, key.to_vec()), result.clone());
    }
    Ok(result)
}

#[cfg(test)]
fn inherited<'a>(pdf: &'a Pdf, id: ObjectId, key: &[u8]) -> Result<Option<&'a Object>> {
    let mut id = id;
    let mut seen = HashSet::new();
    while seen.insert(id) {
        let d = pdf.get_dictionary(id)?;
        if let Ok(o) = d.get(key)
            && !matches!(o, Object::Null)
        {
            return Ok(Some(o));
        }
        if let Ok(Object::Reference(p)) = d.get(b"Parent") {
            id = *p
        } else {
            break;
        }
    }
    Ok(None)
}
fn streams(pdf: &Pdf, o: &Object, out: &mut Vec<u8>) -> Result<()> {
    if matches!(o, Object::Null) {
        return Ok(());
    }
    // Current pymupdf_page_view_access.read_many recursively flattens arrays.
    // An explicit stack retains that behavior without risking a process abort.
    let mut stack = vec![(o, false)];
    let mut active = HashSet::new();
    let mut expansion = expansion::Expansion::new(pdf.parser_policy, "contents");
    let mut decoded: HashMap<usize, std::ops::Range<usize>> = HashMap::new();
    let mut first = true;
    while let Some((value, leaving)) = stack.pop() {
        let source_id = if let Object::Reference(id) = value { Some(*id) } else { None };
        let indirect = source_id.is_some();
        let value = resolve(pdf, value).map_err(|error| {
            // MuPDF returns null for free/missing entries inside the xref table.
            // stream_value then raises TypeError; an out-of-table xref still
            // raises the object reader's RuntimeError.
            if matches!(value, Object::Reference(id) if id.0 <= pdf.max_id)
                && error.message.contains("not found")
            {
                Error::new(
                    "TypeError",
                    "Expected stream-like object, got <class 'NoneType'>",
                )
            } else {
                error
            }
        })?;
        let key = value as *const Object as usize;
        if leaving {
            active.remove(&key);
            continue;
        }
        match value {
            Object::Array(items) => {
                if !active.insert(key) {
                    return Err(Error::new(
                        "RecursionError",
                        "maximum recursion depth exceeded",
                    ));
                }
                expansion.structural_program(key, items.len(), source_id)?;
                expansion.work(1, source_id)?;
                stack.push((value, true));
                if !items.is_empty() {
                    stack.extend(items.iter().rev().map(|item| (item, false)));
                }
            }
            Object::Stream(s) => {
                if !first {
                    out.push(b'\n');
                }
                first = false;
                if let Some(range) = decoded.get(&key).cloned() {
                    expansion.enter_program(key, range.end - range.start, source_id)?;
                    out.extend_from_within(range);
                } else {
                    let bytes = pdf.decode_stream(s).map_err(|e| match source_id { Some(id) => e.at_object(id), None => e })?;
                    expansion.enter_program(key, bytes.len(), source_id)?;
                    let start = out.len();
                    out.extend_from_slice(&bytes);
                    decoded.insert(key, start..out.len());
                }
            }
            other => {
                let kind = match other {
                    Object::Null => "NoneType",
                    Object::Boolean(_) => "bool",
                    Object::Integer(_) => "int",
                    Object::Real(_) => "float",
                    Object::Name(_) => "str",
                    Object::String(..) => "bytes",
                    Object::Dictionary(_) if indirect => {
                        "babeldoc.format.pdf.new_parser.object_model.PdfObjectDict"
                    }
                    Object::Dictionary(_) => "dict",
                    _ => unreachable!(),
                };
                return Err(Error::new(
                    "TypeError",
                    format!("Expected stream-like object, got <class '{kind}'>"),
                ));
            }
        }
    }
    Ok(())
}
#[derive(Clone, Copy, Default)]
struct Snapshot {
    tail: Option<ir::GraphicOpId>,
    has_ctm_aware: bool,
}
struct PendingClipNode {
    parent: Option<std::rc::Rc<PendingClipNode>>,
    path: Vec<ir::PathOp>,
    ctm: ir::PdfMatrix,
    evenodd: bool,
    materialized: std::cell::Cell<Option<ir::ClipId>>,
}
#[derive(Clone)]
struct State {
    ctm: Matrix,
    ca: f64,
    ca_stroke: f64,
    fill_cs: ocr_signals::ColorSpaceKind,
    fill_color: ocr_signals::ColorVal,
    stroke_cs: ocr_signals::ColorSpaceKind,
    stroke_color: ocr_signals::ColorVal,
    clip_bbox: Option<[f64; 4]>,
    has_clip: bool,
    graphic_clip: Option<[f64; 4]>,
    font: Option<String>,
    size: f64,
    tc: f64,
    tw: f64,
    tz: f64,
    leading: f64,
    rise: f64,
    mode: i64,
    tm: Matrix,
    line: [f64; 2],
    in_text: bool,
    text_clip: Option<std::sync::Arc<ir::TextClip>>,
}
impl Default for State {
    fn default() -> Self {
        Self {
            ctm: ID,
            ca: 1.0,
            ca_stroke: 1.0,
            fill_cs: ocr_signals::ColorSpaceKind::Gray,
            fill_color: ocr_signals::ColorVal::Gray(0.0),
            stroke_cs: ocr_signals::ColorSpaceKind::Gray,
            stroke_color: ocr_signals::ColorVal::Gray(0.0),
            clip_bbox: None,
            has_clip: false,
            graphic_clip: None,
            font: None,
            size: 0.,
            tc: 0.,
            tw: 0.,
            tz: 100.,
            leading: 0.,
            rise: 0.,
            mode: 0,
            tm: ID,
            line: [0.; 2],
            in_text: false,
            text_clip: None,
        }
    }
}
#[derive(Clone)]
struct FontEntry {
    name: String,
    xref: i64,
    identity: i64,
    backend: std::sync::Arc<fonts::FontBackend>,
    legacy_descent: f64,
}
#[derive(Clone)]
struct ScopeFonts {
    entries: Vec<FontEntry>,
    exact: HashMap<String, usize>,
    resolved: HashMap<String, Option<usize>>,
}
struct Parser {
    pdf: Pdf,
    config: Config,
    graphic_states: ir::GraphicStatePool,
    doc_fonts: ir::FontPool,
    curve_ctm_pool: ir::CurveCtmPool,
    graphic_ops: ir::GraphicOpPool,
    clips: ir::ClipPool,
    op_intern: HashMap<u64, Vec<ir::GraphicOpId>>,
    pool: pool::GraphicPool,
    curve_ctms: HashMap<[u64; 6], ir::CtmId>,
    font_cache: HashMap<ObjectId, std::sync::Arc<fonts::FontBackend>>,
    font_resources: fonts::FontResourceCache,
    diagnostics: ParserDiagnostics,
    fallback_fonts: HashMap<String, FontEntry>,
    next_direct_font: i64,
    inherited_objects: InheritedObjectCache,
    root_resources: std::sync::Arc<Object>,
    prepared_form_resources:
        std::sync::Arc<HashMap<ObjectId, std::sync::Arc<Object>>>,
    prepared_resource_graphs:
        HashMap<ObjectId, std::sync::Arc<HashMap<ObjectId, std::sync::Arc<Object>>>>,
    scope_font_cache: HashMap<Vec<String>, ScopeFonts>,
    emitted_fonts: HashSet<(i64, String)>,
    projected_descents: HashMap<(i64, String), f64>,
    bbox_maps: Vec<projection::BboxMap>,
    bbox_map_cache: HashMap<(i64, String, u64), usize>,
    page_bbox_maps: HashMap<Option<i64>, usize>,
    legacy_cache: HashMap<(i64, String), f64>,
    font_names: Vec<Vec<String>>,
    available_fonts: Vec<(String, ir::FontId)>,
    render: i64,
    xinc: i64,
    page_number: ir::PageNumber,
    page_object_id: ir::PageObjectId,
    cropbox: ir::BoundingBox,
    page_fonts: Vec<ir::FontId>,
    styles: ir::StylePool,
    ungrouped_characters: Vec<ir::ParserCharacter>,
    curves: Vec<ir::ParserCurve>,
    forms: Vec<ir::ParserFormInstance>,
    xobjects: Vec<ir::ParserFormXobject>,
    scope_path: Vec<String>,
    valid_text: Vec<Vec<String>>,
    ocr_tracker: ocr_signals::PageOcrTracker,
}
pub struct Parsed {
    pub document: ir::ParserIrDocument,
    pub page_text: Vec<Vec<String>>,
    pub diagnostics: ParserDiagnostics,
    /// Parser-selected source-page objects in full-document ordinal order.
    ///
    /// Runtime writer metadata only; this is intentionally excluded from the
    /// IR document and artifact/hash.
    pub page_objects: Vec<ObjectId>,
    #[cfg(test)]
    pub(crate) resource_graph_cache_len: usize,
}
/// Serial page lifecycle shared by the harness and product adapter.
pub trait ParseObserver {
    fn resource_limits_disabled(&mut self) -> Result<()> {
        log::warn!(target: "babeldoc.parser", "{}", lopdf::resource::DISABLED_WARNING);
        Ok(())
    }

    fn start(&mut self, _selected_pages: usize) -> Result<()> {
        Ok(())
    }
    fn page_start(&mut self) -> Result<()> {
        Ok(())
    }
    fn page_end(&mut self, _text: &[String]) -> Result<()> {
        Ok(())
    }
    fn retain_page_text(&self) -> bool {
        true
    }
}
struct NoObserver;
impl ParseObserver for NoObserver {}

pub fn parse(path: impl AsRef<Path>, config: Config) -> Result<Parsed> {
    parse_observed(path, config, &mut NoObserver)
}

pub fn parse_observed(
    path: impl AsRef<Path>,
    config: Config,
    observer: &mut impl ParseObserver,
) -> Result<Parsed> {
    if config.disable_parser_resource_limits {
        observer.resource_limits_disabled()?;
    }
    let policy = if config.disable_parser_resource_limits { Policy::disabled() } else { Policy::default() };
    let pdf = Pdf::load_with_object_loader(
        path,
        lopdf::LoadOptions {
            real_parser: Some(object_numbers::lex_real),
            parser_policy: Some(policy),
            ..Default::default()
        },
        |reader| page_access::load_selected(reader, config.pages.as_deref()),
    )
    .map_err(|e| if e.is_resource_limit() { e.into() } else { Error::new("FileDataError", e.to_string()) })?;
    let diagnostics = pdf.parser_diagnostics;
    parse_loaded_with_diagnostics(pdf, config, observer, diagnostics)
}
#[cfg(test)]
fn parse_loaded(pdf: Pdf, config: Config, observer: &mut impl ParseObserver) -> Result<Parsed> {
    parse_loaded_with_diagnostics(pdf, config, observer, ParserDiagnostics::default())
}
fn parse_loaded_with_diagnostics(
    pdf: Pdf,
    config: Config,
    observer: &mut impl ParseObserver,
    diagnostics: ParserDiagnostics,
) -> Result<Parsed> {
    #[cfg(feature = "memory-profile")]
    {
        let mut slots = 0usize;
        let mut unused_slots = 0usize;
        let mut stream_bytes = 0usize;
        let mut stack: Vec<_> = pdf.objects.values().collect();
        while let Some(object) = stack.pop() {
            let dictionary = match object {
                Object::Array(values) => {
                    slots += values.capacity();
                    unused_slots += values.capacity() - values.len();
                    stack.extend(values);
                    None
                }
                Object::Dictionary(d) => Some(d),
                Object::Stream(s) => {
                    stream_bytes += s.content.capacity();
                    Some(&s.dict)
                }
                _ => None,
            };
            if let Some(d) = dictionary {
                slots += d.as_hashmap().capacity();
                unused_slots += d.as_hashmap().capacity() - d.len();
                stack.extend(d.iter().map(|(_, v)| v));
            }
        }
        memory_checkpoint(
            "loaded_pdf",
            serde_json::json!({"objects":pdf.objects.len(),"object_size":std::mem::size_of::<Object>(),"container_slots":slots,"unused_slots":unused_slots,"stream_bytes":stream_bytes}),
        );
    }
    let mut p = Parser {
        pdf,
        config,
        graphic_states: ir::GraphicStatePool::new(),
        doc_fonts: ir::FontPool::new(),
        curve_ctm_pool: ir::CurveCtmPool::new(),
        graphic_ops: ir::GraphicOpPool::new(),
        clips: ir::ClipPool::new(),
        op_intern: HashMap::new(),
        pool: pool::GraphicPool::default(),
        curve_ctms: HashMap::new(),
        font_cache: HashMap::new(),
        font_resources: fonts::FontResourceCache::default(),
        diagnostics,
        fallback_fonts: HashMap::new(),
        next_direct_font: 0,
        inherited_objects: InheritedObjectCache::default(),
        root_resources: std::sync::Arc::new(Object::Null),
        prepared_form_resources: std::sync::Arc::new(HashMap::new()),
        prepared_resource_graphs: HashMap::new(),
        scope_font_cache: HashMap::new(),
        emitted_fonts: HashSet::new(),
        projected_descents: HashMap::new(),
        bbox_maps: Vec::new(),
        bbox_map_cache: HashMap::new(),
        page_bbox_maps: HashMap::new(),
        legacy_cache: HashMap::new(),
        font_names: vec![],
        available_fonts: vec![],
        render: 0,
        xinc: 0,
        page_number: ir::PageNumber(0),
        page_object_id: ir::PageObjectId(0),
        cropbox: to_bbox([0.; 4]),
        page_fonts: vec![],
        styles: ir::StylePool::new(),
        ungrouped_characters: vec![],
        curves: vec![],
        forms: vec![],
        xobjects: vec![],
        scope_path: vec![],
        valid_text: vec![],
        ocr_tracker: ocr_signals::PageOcrTracker::default(),
    };
    let result = p.run(observer);
    #[cfg(test)]
    let resource_graph_cache_len = p.prepared_resource_graphs.len();
    let diagnostics = p.diagnostics;
    drop(p);
    #[cfg(feature = "memory-profile")]
    memory_checkpoint("after_parser_drop", serde_json::json!({}));
    let (document, page_text, page_objects) = result?;
    #[cfg(feature = "memory-profile")]
    memory_checkpoint(
        "after_attach",
        serde_json::json!({
            "pages": document.pages().len(),
            "graphic_states": document.graphic_states().len(),
            "fonts": document.fonts().len(),
            "curve_ctms": document.curve_ctms().len(),
            "history": document.history().len(),
        }),
    );
    Ok(Parsed {
        document,
        page_text,
        diagnostics,
        page_objects,
        #[cfg(test)]
        resource_graph_cache_len,
    })
}
impl Parser {
    fn materialize_clip(
        &mut self,
        clip: Option<&std::rc::Rc<PendingClipNode>>,
    ) -> Option<ir::ClipId> {
        let mut chain = Vec::new();
        let mut cur = clip;
        let mut parent_id = None;
        while let Some(node) = cur {
            if let Some(id) = node.materialized.get() {
                parent_id = Some(id);
                break;
            }
            chain.push(node);
            cur = node.parent.as_ref();
        }
        for node in chain.into_iter().rev() {
            let id = self.clips.push(ir::ClipNode {
                parent: parent_id,
                path: node.path.clone(),
                ctm: node.ctm,
                evenodd: node.evenodd,
            });
            node.materialized.set(Some(id));
            parent_id = Some(id);
        }
        parent_id
    }

    fn charge_clip_output(
        &self,
        clip_id: Option<ir::ClipId>,
        expansion: &mut expansion::Expansion,
        object: Option<ObjectId>,
    ) -> Result<()> {
        let mut current = clip_id;
        while let Some(id) = current {
            let node = self.clips.get(id);
            expansion.clip_node(
                id.0,
                node.path.len().saturating_add(1),
                object,
            )?;
            current = node.parent;
        }
        Ok(())
    }
    fn order(&mut self) -> i64 {
        self.render += 1;
        self.render
    }
    fn run(
        &mut self,
        observer: &mut impl ParseObserver,
    ) -> Result<(ir::ParserIrDocument, Vec<Vec<String>>, Vec<ObjectId>)> {
        let ids = page_access::page_ids(&self.pdf)?;
        let page_objects: Vec<ObjectId> = ids.iter().map(|(_, id)| *id).collect();
        let ir_page_objects: Vec<ir::PageObjectId> = page_objects
            .iter()
            .map(|id| ir::PageObjectId(id.0))
            .collect();
        let mut views = Vec::new();
        for (one, id) in ids {
            let n = (one - 1) as usize;
            if self.config.pages.as_ref().is_some_and(|p| !p.contains(&n)) {
                continue;
            }
            if id.0 > self.pdf.max_id {
                return Err(Error::new("ValueError", "bad xref"));
            }
            let resources = inherited_cached(
                &self.pdf,
                id,
                b"Resources",
                &mut self.inherited_objects,
            )?
            .unwrap_or_else(|| {
                std::sync::Arc::new(Object::Dictionary(Dictionary::new()))
            });
            let raw =
                page_access::cropbox(&self.pdf, id, &mut self.inherited_objects)?;
            let rotate = inherited_cached(
                &self.pdf,
                id,
                b"Rotate",
                &mut self.inherited_objects,
            )?
                .and_then(|o| resolve(&self.pdf, o.as_ref()).ok().and_then(numeric))
                .unwrap_or(0.) as i64;
            let mut data = Vec::new();
            if let Ok(o) = self.pdf.get_dictionary(id)?.get(b"Contents") {
                streams(&self.pdf, o, &mut data).map_err(|e| e.at_page(n))?
            }
            views.push((n, id, raw, rotate, resources, data));
        }
        // load_page_views materializes every selected page before any backend
        // construction. Preserve its failure precedence on malformed documents.
        if views.is_empty() {
            return Err(Error::new("AssertionError", "total_pages > 0"));
        }
        observer.start(views.len())?;
        let mut pages = Vec::new();
        for (n, id, raw, rotate, resources, data) in views {
            observer.page_start()?;
            let crop = if !self
                .config
                .visual_roundtrip_mode
                && [90, 270].contains(&rotate.rem_euclid(360))
            {
                [raw[1], raw[2], raw[3], raw[0]]
            } else {
                raw
            };
            self.page_number = ir::PageNumber(n as u32);
            self.page_object_id = ir::PageObjectId(id.0);
            self.cropbox = to_bbox(crop);
            self.page_fonts.clear();
            self.styles = ir::StylePool::new();
            self.ungrouped_characters.clear();
            self.curves.clear();
            self.forms.clear();
            self.xobjects.clear();
            self.scope_path.clear();
            self.legacy_cache.clear();
            self.emitted_fonts.clear();
            self.projected_descents.clear();
            self.page_bbox_maps.clear();
            self.font_names = vec![vec![]];
            self.valid_text.push(vec![]);
            self.root_resources = std::sync::Arc::clone(&resources);
            self.prepare_form_resources(&resources);
            self.scope_font_cache.clear();
            self.fallback_fonts.clear();
            self.ocr_tracker = ocr_signals::PageOcrTracker::new(raw);
            ir::known_wrong!(
                id = "available_fonts",
                stage = "Parser",
                summary = "Parser::available_fonts is not cleared across pages, leaking prior pages' top-level fonts into subsequent pages' FormXobject.fonts",
                stage2_note = "Scope available_fonts per page or track resource inheritance explicitly per scope",
            );
            let fs = self.fonts(resources.as_ref())?;
            self.install_fonts(&fs, None, false)?;
            let mut active = HashSet::new();
            let mut expansion = expansion::Expansion::new(self.pdf.parser_policy, "form");
            self.scope(
                &data,
                resources.as_ref(),
                fs,
                State::default(),
                0,
                None,
                &mut active,
                &mut expansion,
                0,
                None,
            ).map_err(|e| e.at_page(n))?;
            let ocr_signals = self.ocr_tracker.page_signals();
            let bg_images = self.ocr_tracker.bg_images_for_occlusion();
            if !bg_images.is_empty() {
                for ch in &mut self.ungrouped_characters {
                    let ir::RenderOrder::Original { order, .. } = *ch.render_order() else {
                        continue;
                    };
                    let b = *ch.bounding_box();
                    let ch_box = [b.x, b.y, b.x2, b.y2];
                    let occluded = bg_images.iter().any(|im| {
                        im.order > order && ocr_signals::boxes_intersect(im.bbox, ch_box)
                    });
                    if occluded {
                        let ir::ParserCharacterPayload::SourceGlyph { visibility, .. } =
                            ch.payload_mut();
                        visibility.occluded_by_bg = true;
                    }
                }
            }
            let case3_candidates = ocr_signals::find_case3_candidates(
                self.ocr_tracker.crop(),
                &self.ungrouped_characters,
                self.ocr_tracker.opaque_graphics(),
            );
            let page = ir::ParserIrPage::new(
                self.page_number,
                self.page_object_id,
                self.cropbox,
                ocr_signals,
                case3_candidates,
                std::mem::take(&mut self.xobjects),
                std::mem::take(&mut self.page_fonts),
                std::mem::take(&mut self.styles),
                std::mem::take(&mut self.ungrouped_characters),
                std::mem::take(&mut self.curves),
                std::mem::take(&mut self.forms),
            );
            pages.push(page);
            observer.page_end(self.valid_text.last().unwrap())?;
            if !observer.retain_page_text() {
                self.valid_text.pop();
            }
            #[cfg(feature = "memory-profile")]
            memory_checkpoint(
                "page_assembled",
                serde_json::json!({"page":n,"characters":self.valid_text.last().map(Vec::len),"graphic_states":self.graphic_states.len(),"fonts":self.doc_fonts.len(),"bbox_maps":self.bbox_maps.iter().map(|m|m.memory_profile()).collect::<Vec<_>>()}),
            );
        }
        if pages.is_empty() {
            return Err(Error::new("AssertionError", "total_pages > 0"));
        }
        #[cfg(feature = "memory-profile")]
        memory_checkpoint(
            "before_attach",
            serde_json::json!({"pages":pages.len(),"graphic_states":self.graphic_states.len(),"fonts":self.doc_fonts.len()}),
        );
        #[cfg(feature = "memory-profile")]
        memory_checkpoint(
            "history_before_attach",
            serde_json::json!({"nodes":self.history.len()}),
        );
        let document = ir::ParserIrDocument::new(
            pages,
            ir_page_objects,
            std::mem::take(&mut self.graphic_states),
            std::mem::take(&mut self.doc_fonts),
            std::mem::take(&mut self.curve_ctm_pool),
            std::mem::take(&mut self.graphic_ops),
            std::mem::take(&mut self.clips),
        );
        Ok((
            document,
            std::mem::take(&mut self.valid_text),
            page_objects,
        ))
    }

    fn intern_graphic_op(
        &mut self,
        parent: Option<ir::GraphicOpId>,
        op: ir::GraphicOp,
    ) -> ir::GraphicOpId {
        use std::hash::{Hash, Hasher};
        fn hash_op(parent: Option<ir::GraphicOpId>, op: &ir::GraphicOp) -> u64 {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            parent.hash(&mut h);
            std::mem::discriminant(op).hash(&mut h);
            match op {
                ir::GraphicOp::LineWidth(v)
                | ir::GraphicOp::Flatness(v)
                | ir::GraphicOp::MiterLimit(v)
                | ir::GraphicOp::FillGray(v)
                | ir::GraphicOp::StrokeGray(v) => ir::norm_f64_bits(*v).hash(&mut h),
                ir::GraphicOp::LineCap(v) | ir::GraphicOp::LineJoin(v) => v.hash(&mut h),
                ir::GraphicOp::LineDash { array, phase } => {
                    array.len().hash(&mut h);
                    for v in array {
                        ir::norm_f64_bits(*v).hash(&mut h);
                    }
                    ir::norm_f64_bits(*phase).hash(&mut h);
                }
                ir::GraphicOp::RenderingIntent(s)
                | ir::GraphicOp::FillColorSpace(s)
                | ir::GraphicOp::StrokeColorSpace(s)
                | ir::GraphicOp::Passthrough(s) => s.hash(&mut h),
                ir::GraphicOp::FillRgb { r, g, b } | ir::GraphicOp::StrokeRgb { r, g, b } => {
                    ir::norm_f64_bits(*r).hash(&mut h);
                    ir::norm_f64_bits(*g).hash(&mut h);
                    ir::norm_f64_bits(*b).hash(&mut h);
                }
                ir::GraphicOp::FillCmyk { c, m, y, k }
                | ir::GraphicOp::StrokeCmyk { c, m, y, k } => {
                    ir::norm_f64_bits(*c).hash(&mut h);
                    ir::norm_f64_bits(*m).hash(&mut h);
                    ir::norm_f64_bits(*y).hash(&mut h);
                    ir::norm_f64_bits(*k).hash(&mut h);
                }
                ir::GraphicOp::FillSc(args)
                | ir::GraphicOp::StrokeSc(args)
                | ir::GraphicOp::FillScn(args)
                | ir::GraphicOp::StrokeScn(args) => {
                    args.len().hash(&mut h);
                    for arg in args {
                        match arg {
                            ir::ColorArg::Number(v) => {
                                0u8.hash(&mut h);
                                ir::norm_f64_bits(*v).hash(&mut h);
                            }
                            ir::ColorArg::Name(n) => {
                                1u8.hash(&mut h);
                                n.hash(&mut h);
                            }
                        }
                    }
                }
                ir::GraphicOp::ExtGState { name, ctm } => {
                    name.hash(&mut h);
                    ir::matrix_bits(*ctm).hash(&mut h);
                }
                ir::GraphicOp::TextRenderingMode(m) => m.hash(&mut h),
            }
            h.finish()
        }
        let hash = hash_op(parent, &op);
        if let Some(bucket) = self.op_intern.get(&hash) {
            for &id in bucket {
                let node = self.graphic_ops.get(id);
                if node.parent == parent && node.op == op {
                    return id;
                }
            }
        }
        let id = self.graphic_ops.push(ir::GraphicOpNode { parent, op });
        self.op_intern.entry(hash).or_default().push(id);
        id
    }

    fn push_graphic_op(&mut self, s: &mut Snapshot, op: ir::GraphicOp) {
        const PRUNE_WINDOW: usize = 256;
        if matches!(op, ir::GraphicOp::ExtGState { .. }) {
            s.has_ctm_aware = true;
        }
        if let Some(key) = ir::graphic_op_replace_key(&op) {
            let mut cur = s.tail;
            let mut skipped = Vec::new();
            let mut found_before = None;
            let mut matched_exact_tail = false;
            for depth in 0..=PRUNE_WINDOW {
                let Some(id) = cur else {
                    break;
                };
                let node = self.graphic_ops.get(id);
                if ir::graphic_op_replace_key(&node.op).as_ref() == Some(&key) {
                    if depth == 0 && node.op == op {
                        matched_exact_tail = true;
                    } else {
                        found_before = Some(node.parent);
                    }
                    break;
                }
                skipped.push(node.op.clone());
                cur = node.parent;
            }
            if matched_exact_tail {
                return;
            }
            if let Some(mut rebuilt) = found_before {
                for kept in skipped.into_iter().rev() {
                    rebuilt = Some(self.intern_graphic_op(rebuilt, kept));
                }
                s.tail = Some(self.intern_graphic_op(rebuilt, op));
                return;
            }
        }
        s.tail = Some(self.intern_graphic_op(s.tail, op));
    }

    fn parse_graphic_op(&self, op: &str, args: &[Token], ctm: Matrix) -> Result<ir::GraphicOp> {
        let passthrough = || {
            let text = if op == "d" {
                let a = if let Token::Array(v) = &args[0] {
                    format!(
                        "[{}]",
                        v.iter()
                            .map(Token::python_str)
                            .collect::<Vec<_>>()
                            .join(" ")
                    )
                } else {
                    args[0].pdf()
                };
                format!("{a} {} d", args[1].python_str())
            } else {
                format!(
                    "{} {op}",
                    args.iter().map(Token::pdf).collect::<Vec<_>>().join(" ")
                )
            };
            ir::GraphicOp::Passthrough(text)
        };
        let nums = || args.iter().map(Token::number).collect::<Result<Vec<_>>>();
        Ok(match op {
            "w" => match args[0].number() {
                Ok(v) => ir::GraphicOp::LineWidth(v),
                Err(_) => passthrough(),
            },
            "i" => match args[0].number() {
                Ok(v) => ir::GraphicOp::Flatness(v),
                Err(_) => passthrough(),
            },
            "J" => match args[0] {
                Token::Int(v) => ir::GraphicOp::LineCap(v),
                _ => passthrough(),
            },
            "j" => match args[0] {
                Token::Int(v) => ir::GraphicOp::LineJoin(v),
                _ => passthrough(),
            },
            "M" => match args[0].number() {
                Ok(v) => ir::GraphicOp::MiterLimit(v),
                Err(_) => passthrough(),
            },
            "d" => match (&args[0], args[1].number()) {
                (Token::Array(arr), Ok(phase)) => {
                    let parsed: Result<Vec<f64>> = arr.iter().map(Token::number).collect();
                    match parsed {
                        Ok(array) => ir::GraphicOp::LineDash { array, phase },
                        Err(_) => passthrough(),
                    }
                }
                _ => passthrough(),
            },
            "ri" => match args[0].name() {
                Ok(n) => ir::GraphicOp::RenderingIntent(tokens::decode_name(n)),
                Err(_) => passthrough(),
            },
            "cs" => match args[0].name() {
                Ok(n) => ir::GraphicOp::FillColorSpace(tokens::decode_name(n)),
                Err(_) => passthrough(),
            },
            "CS" => match args[0].name() {
                Ok(n) => ir::GraphicOp::StrokeColorSpace(tokens::decode_name(n)),
                Err(_) => passthrough(),
            },
            "g" => match args.first().and_then(|t| t.number().ok()) {
                Some(v) if args.len() == 1 => ir::GraphicOp::FillGray(v),
                _ => passthrough(),
            },
            "G" => match args.first().and_then(|t| t.number().ok()) {
                Some(v) if args.len() == 1 => ir::GraphicOp::StrokeGray(v),
                _ => passthrough(),
            },
            "rg" => match nums() {
                Ok(v) if v.len() == 3 => ir::GraphicOp::FillRgb {
                    r: v[0],
                    g: v[1],
                    b: v[2],
                },
                _ => passthrough(),
            },
            "RG" => match nums() {
                Ok(v) if v.len() == 3 => ir::GraphicOp::StrokeRgb {
                    r: v[0],
                    g: v[1],
                    b: v[2],
                },
                _ => passthrough(),
            },
            "k" => match nums() {
                Ok(v) if v.len() == 4 => ir::GraphicOp::FillCmyk {
                    c: v[0],
                    m: v[1],
                    y: v[2],
                    k: v[3],
                },
                _ => passthrough(),
            },
            "K" => match nums() {
                Ok(v) if v.len() == 4 => ir::GraphicOp::StrokeCmyk {
                    c: v[0],
                    m: v[1],
                    y: v[2],
                    k: v[3],
                },
                _ => passthrough(),
            },
            "sc" | "SC" | "scn" | "SCN" => {
                let mut parsed = Vec::with_capacity(args.len());
                let mut ok = true;
                for t in args {
                    match t {
                        Token::Int(n) => parsed.push(ir::ColorArg::Number(*n as f64)),
                        Token::Real(v) => parsed.push(ir::ColorArg::Number(*v)),
                        Token::Name(n) => parsed.push(ir::ColorArg::Name(tokens::decode_name(n))),
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    passthrough()
                } else {
                    match op {
                        "sc" => ir::GraphicOp::FillSc(parsed),
                        "SC" => ir::GraphicOp::StrokeSc(parsed),
                        "scn" => ir::GraphicOp::FillScn(parsed),
                        _ => ir::GraphicOp::StrokeScn(parsed),
                    }
                }
            }
            "gs" => match args[0].name() {
                Ok(n) => ir::GraphicOp::ExtGState {
                    name: tokens::decode_name(n),
                    ctm: to_pdf_matrix(ctm),
                },
                Err(_) => passthrough(),
            },
            _ => passthrough(),
        })
    }

    fn scope(
        &mut self,
        data: &[u8],
        resources: &Object,
        mut fonts: ScopeFonts,
        mut state: State,
        xid: i64,
        xslot: Option<usize>,
        active: &mut HashSet<ObjectId>,
        expansion: &mut expansion::Expansion,
        depth: usize,
        source: Option<(usize, ObjectId)>,
    ) -> Result<()> {
        // Validate the complete stream before execution, preserving tokenizer
        // failure precedence, without keeping every operation beside the IR.
        if depth == 0 {
            let mut check_lexer = Lexer::new(data);
            while check_lexer.operation()?.is_some() {}
            expansion.enter_program(0, data.len(), None)?;
        } else {
            let key = source.map_or(0, |(key, _)| key);
            expansion.validate_entered_program(key, data)?;
        };
        let mut lexer = Lexer::new(data);
        let mut args_stack = Vec::new();
        let mut stack: Vec<(State, Snapshot, Option<std::rc::Rc<PendingClipNode>>)> = Vec::new();
        let mut snap = Snapshot::default();
        let mut clip: Option<std::rc::Rc<PendingClipNode>> = None;
        let mut path = Vec::<ir::PathOp>::new();
        let mut primitive = None;
        let mut pending = None;
        let mut buffered = Vec::new();
        let mut text_ops = Vec::new();
        let mut clip_text = false;
        let mut clip_ctm = ID;
        while let Some(oper) = lexer.operation()? {
            let op = oper.op.as_str();
            if state.in_text && op != "BT" {
                text_ops.push(serialize_op(op, &oper.args))
            }
            let Some(args) = operation_args(&mut args_stack, op, oper.args)? else {
                continue;
            };
            let nums = || args.iter().map(Token::number).collect::<Result<Vec<_>>>();
            match op {
                "q" => stack.push((state.clone(), snap, clip.clone())),
                "Q" => {
                    if let Some((st, ss, cc)) = stack.pop() {
                        state = st;
                        snap = ss;
                        clip = cc
                    } else {
                        snap = Snapshot::default();
                        clip = None;
                        state.clip_bbox = None;
                        state.has_clip = false;
                    }
                }
                "cm" => state.ctm = mul(nums()?.try_into().unwrap(), state.ctm),
                "BT" => {
                    state.in_text = true;
                    state.tm = ID;
                    state.line = [0.; 2];
                    text_ops = vec!["BT".into()];
                    clip_text = false
                }
                "ET" => {
                    state.in_text = false;
                    state.tm = ID;
                    state.line = [0.; 2];
                    if clip_text {
                        state.text_clip = Some(std::sync::Arc::new(ir::TextClip {
                            ops: text_ops.join(" "),
                            ctm: to_pdf_matrix(clip_ctm),
                        }))
                    }
                }
                "Tf" => {
                    state.font = Some(tokens::decode_name(args[0].name()?));
                    state.size = args[1].number()?
                }
                "Tc" => state.tc = args[0].number()?,
                "Tw" => state.tw = args[0].number()?,
                "Tz" => state.tz = args[0].number()?,
                "TL" => state.leading = -args[0].number()?,
                "Ts" => state.rise = args[0].number()?,
                "Tr" => state.mode = args[0].number()? as i64,
                "Tm" => {
                    state.tm = nums()?.try_into().unwrap();
                    state.line = [0.; 2]
                }
                "Td" | "TD" => {
                    let v = nums()?;
                    state.tm = translate(state.tm, [v[0], v[1]]);
                    state.line = [0.; 2];
                    if op == "TD" {
                        state.leading = v[1]
                    }
                }
                "T*" => {
                    state.tm = translate(state.tm, [0., state.leading]);
                    state.line = [0.; 2]
                }
                "Tj" | "TJ" | "'" | "\"" => {
                    if !state.in_text {
                        return Err(Error::new(
                            "ValueError",
                            format!("{op} used outside a text object."),
                        ));
                    }
                    if op == "'" || op == "\"" {
                        if op == "\"" {
                            state.tw = args[0].number()?;
                            state.tc = args[1].number()?
                        }
                        state.tm = translate(state.tm, [0., state.leading]);
                        state.line = [0.; 2]
                    }
                    let seq = if op == "TJ" {
                        if let Token::Array(a) = &args[0] {
                            a.clone()
                        } else {
                            return Err(Error::new(
                                "ValueError",
                                "TJ expects a single array operand.",
                            ));
                        }
                    } else {
                        vec![args.last().unwrap().clone()]
                    };
                    if state.mode == 7 {
                        clip_text = true;
                        clip_ctm = state.ctm
                    }
                    self.ensure_text_font(&state, &mut fonts)?;
                    self.text(
                        &state,
                        &seq,
                        &mut fonts,
                        xid,
                        &snap,
                        &mut buffered,
                    )?;
                    self.advance(&mut state, &seq, &mut fonts)?;
                }
                "w" | "i" | "J" | "j" | "M" | "ri" | "gs" | "cs" | "CS" | "g" | "G" | "rg"
                | "RG" | "k" | "K" | "sc" | "SC" | "scn" | "SCN" | "d" => {
                    match op {
                        "gs" => {
                            if let Some(name) = args.first().and_then(|t| t.name().ok()) {
                                ocr_signals::apply_gs_alpha(
                                    &self.pdf,
                                    resources,
                                    self.root_resources.as_ref(),
                                    name,
                                    &mut state.ca,
                                    &mut state.ca_stroke,
                                );
                            }
                        }
                        "cs" => {
                            if let Some(name) = args.first().and_then(|t| t.name().ok()) {
                                let cs = ocr_signals::resolve_colorspace(
                                    &self.pdf,
                                    resources,
                                    self.root_resources.as_ref(),
                                    name,
                                );
                                state.fill_color = ocr_signals::ColorVal::default_for(&cs);
                                state.fill_cs = cs;
                            }
                        }
                        "CS" => {
                            if let Some(name) = args.first().and_then(|t| t.name().ok()) {
                                let cs = ocr_signals::resolve_colorspace(
                                    &self.pdf,
                                    resources,
                                    self.root_resources.as_ref(),
                                    name,
                                );
                                state.stroke_color = ocr_signals::ColorVal::default_for(&cs);
                                state.stroke_cs = cs;
                            }
                        }
                        "g" => {
                            if args.len() == 1
                                && let Some(v) = args.first().and_then(|t| t.number().ok())
                            {
                                state.fill_cs = ocr_signals::ColorSpaceKind::Gray;
                                state.fill_color = ocr_signals::ColorVal::Gray(v);
                            }
                        }
                        "G" => {
                            if args.len() == 1
                                && let Some(v) = args.first().and_then(|t| t.number().ok())
                            {
                                state.stroke_cs = ocr_signals::ColorSpaceKind::Gray;
                                state.stroke_color = ocr_signals::ColorVal::Gray(v);
                            }
                        }
                        "rg" => {
                            if let Ok(v) = nums() && v.len() >= 3 {
                                state.fill_cs = ocr_signals::ColorSpaceKind::Rgb;
                                state.fill_color = ocr_signals::ColorVal::Rgb(v[0], v[1], v[2]);
                            }
                        }
                        "RG" => {
                            if let Ok(v) = nums() && v.len() >= 3 {
                                state.stroke_cs = ocr_signals::ColorSpaceKind::Rgb;
                                state.stroke_color = ocr_signals::ColorVal::Rgb(v[0], v[1], v[2]);
                            }
                        }
                        "k" => {
                            if let Ok(v) = nums() && v.len() >= 4 {
                                state.fill_cs = ocr_signals::ColorSpaceKind::Cmyk;
                                state.fill_color =
                                    ocr_signals::ColorVal::Cmyk(v[0], v[1], v[2], v[3]);
                            }
                        }
                        "K" => {
                            if let Ok(v) = nums() && v.len() >= 4 {
                                state.stroke_cs = ocr_signals::ColorSpaceKind::Cmyk;
                                state.stroke_color =
                                    ocr_signals::ColorVal::Cmyk(v[0], v[1], v[2], v[3]);
                            }
                        }
                        "sc" | "scn" => {
                            let vals: Vec<f64> =
                                args.iter().filter_map(|t| t.number().ok()).collect();
                            state.fill_color =
                                ocr_signals::ColorVal::from_sc_args(&state.fill_cs, &vals);
                        }
                        "SC" | "SCN" => {
                            let vals: Vec<f64> =
                                args.iter().filter_map(|t| t.number().ok()).collect();
                            state.stroke_color =
                                ocr_signals::ColorVal::from_sc_args(&state.stroke_cs, &vals);
                        }
                        _ => {}
                    }
                    let graphic_op = self.parse_graphic_op(op, &args, state.ctm)?;
                    self.push_graphic_op(&mut snap, graphic_op);
                }
                "m" | "l" | "c" | "v" | "y" | "re" => {
                    let Ok(v) = nums() else { continue };
                    if op == "re" {
                        primitive = if path.is_empty() {
                            Some(v.clone())
                        } else {
                            None
                        };
                        let (x, y, w, h) = (v[0], v[1], v[2], v[3]);
                        path.push(ir::PathOp::MoveTo(ir::Point2D { x, y }));
                        path.push(ir::PathOp::LineTo(ir::Point2D { x: x + w, y }));
                        path.push(ir::PathOp::LineTo(ir::Point2D { x: x + w, y: y + h }));
                        path.push(ir::PathOp::LineTo(ir::Point2D { x, y: y + h }));
                        path.push(ir::PathOp::ClosePath);
                    } else {
                        if op != "m" || !path.is_empty() {
                            primitive = None
                        }
                        match op {
                            "m" => path.push(ir::PathOp::MoveTo(ir::Point2D { x: v[0], y: v[1] })),
                            "l" => path.push(ir::PathOp::LineTo(ir::Point2D { x: v[0], y: v[1] })),
                            "c" => path.push(ir::PathOp::CurveTo {
                                c1: ir::Point2D { x: v[0], y: v[1] },
                                c2: ir::Point2D { x: v[2], y: v[3] },
                                to: ir::Point2D { x: v[4], y: v[5] },
                            }),
                            "v" => path.push(ir::PathOp::CurveToV {
                                c2: ir::Point2D { x: v[0], y: v[1] },
                                to: ir::Point2D { x: v[2], y: v[3] },
                            }),
                            "y" => path.push(ir::PathOp::CurveToY {
                                c1: ir::Point2D { x: v[0], y: v[1] },
                                to: ir::Point2D { x: v[2], y: v[3] },
                            }),
                            _ => unreachable!(),
                        }
                    }
                }
                "h" => {
                    primitive = None;
                    path.push(ir::PathOp::ClosePath);
                }
                "W" | "W*" => pending = Some(op == "W*"),
                "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "n" => {
                    if ["s", "b", "b*"].contains(&op) {
                        path.push(ir::PathOp::ClosePath);
                    }
                    if !path.is_empty() {
                        let taken_path = std::mem::take(&mut path);
                        if let Some(evenodd) = pending.take() {
                            state.has_clip = true;
                            let clip_new =
                                path_bounds(state.ctm, &taken_path).unwrap_or([0.0; 4]);
                            state.clip_bbox = Some(match state.clip_bbox {
                                Some(prev) => ocr_signals::intersect_boxes(prev, clip_new),
                                None => clip_new,
                            });
                            clip = Some(std::rc::Rc::new(PendingClipNode {
                                parent: clip,
                                path: taken_path.clone(),
                                ctm: to_pdf_matrix(state.ctm),
                                evenodd,
                                materialized: std::cell::Cell::new(None),
                            }));
                        }
                        if op != "n" && matches!(taken_path[0], ir::PathOp::MoveTo(_)) {
                            let order = self.order();
                            let is_fill = !["S", "s"].contains(&op);
                            if is_fill {
                                if let Some(raw_box) = path_bounds(state.ctm, &taken_path) {
                                    self.ocr_tracker.record_fill_path(
                                        raw_box,
                                        state.ca,
                                        &state.fill_color,
                                        state.clip_bbox,
                                        state.has_clip,
                                        state.graphic_clip,
                                        order,
                                    );
                                }
                            }
                            let clip_id = self.materialize_clip(clip.as_ref());
                            buffered.push(projection::Buffered::Curve {
                                path: taken_path,
                                primitive: primitive.clone(),
                                ctm: state.ctm,
                                xid,
                                order,
                                snap,
                                clip_id,
                                stroke: ["S", "s", "B", "B*", "b", "b*"].contains(&op),
                                fill: is_fill,
                                evenodd: op.ends_with('*'),
                            })
                        }
                    }
                    primitive = None
                }
                "sh" => {
                    let order = self.order();
                    self.ocr_tracker.record_shading(
                        state.ca,
                        state.clip_bbox,
                        state.has_clip,
                        state.graphic_clip,
                        order,
                    );
                    let name = args[0]
                        .name()
                        .map(tokens::decode_name)
                        .unwrap_or_else(|_| args[0].pdf());
                    let clip_id = self.materialize_clip(clip.as_ref());
                    buffered.push(projection::Buffered::Shading {
                        name,
                        ctm: state.ctm,
                        xid,
                        order,
                        snap,
                        clip_id,
                    })
                }
                "Do" => {
                    let raw_name = args[0].name()?;
                    let name = tokens::decode_name(raw_name);
                    let raw_bytes = tokens::decode_name_bytes(raw_name);
                    let xo = dict(&self.pdf, resources)
                        .ok()
                        .and_then(|r| r.get(b"XObject").ok())
                        .and_then(|o| dict(&self.pdf, o).ok())
                        .and_then(|d| d.get(&raw_bytes).ok())
                        .cloned();
                    if let Some(o) = xo {
                        let id = if let Object::Reference(i) = o {
                            Some(i)
                        } else {
                            None
                        };
                        let Ok(d) = dict(&self.pdf, &o) else {
                            continue;
                        };
                        let subtype = d
                            .get(b"Subtype")
                            .ok()
                            .and_then(|o| o.as_name().ok())
                            .map(|b| String::from_utf8_lossy(b).to_string())
                            .unwrap_or_default();
                        if subtype == "Image" {
                            let is_mask = d
                                .get(b"ImageMask")
                                .ok()
                                .and_then(|v| resolve(&self.pdf, v).ok())
                                .and_then(|v| v.as_bool().ok())
                                .unwrap_or(false);
                            let clip_id = self.materialize_clip(clip.as_ref());
                            self.charge_clip_output(clip_id, expansion, id)?;
                            if let Some(clip) = state.text_clip.as_deref() {
                                expansion.text_clip(
                                    std::ptr::from_ref(clip) as usize,
                                    clip.ops.len().saturating_add(1),
                                    id,
                                )?;
                            }
                            self.form(
                                state.ctm,
                                xid,
                                &name,
                                [0., 0., 1., 1.],
                                ID,
                                &snap,
                                clip_id,
                                state.text_clip.as_deref().cloned(),
                                None,
                            )?;
                            self.ocr_tracker.record_image(
                                state.ctm,
                                is_mask,
                                state.ca,
                                state.clip_bbox,
                                state.has_clip,
                                state.graphic_clip,
                                self.render,
                            )
                        } else if subtype == "Form" {
                            if let Some(id) = id {
                                if depth >= 64 || !active.insert(id) {
                                    continue;
                                }
                                let target = d as *const Dictionary as usize;
                                let bbox = d
                                    .get(b"BBox")
                                    .ok()
                                    .and_then(|o| array(&self.pdf, o))
                                    .unwrap_or([0.; 4]);
                                let matrix = d
                                    .get(b"Matrix")
                                    .ok()
                                    .and_then(|o| array(&self.pdf, o))
                                    .unwrap_or(ID);
                                let res = self
                                    .prepared_form_resources
                                    .get(&id)
                                    .cloned()
                                    .unwrap_or_else(|| {
                                        std::sync::Arc::new(
                                            d.get(b"Resources")
                                                .ok()
                                                // Prepared resource building falls back for a
                                                // false direct dictionary as well as a missing key.
                                                .filter(|o| object_truthy(o))
                                                .cloned()
                                                .unwrap_or_else(|| resources.clone()),
                                        )
                                    });
                                let data = match resolve(&self.pdf, &o)? {
                                    Object::Stream(stream) => expansion.decode(&self.pdf, target, stream).map_err(|e| e.at_object(id))?,
                                    _ => std::rc::Rc::new(Vec::new()),
                                };
                                expansion.enter_program(target, data.len(), Some(id))?;
                                let clip_id = self.materialize_clip(clip.as_ref());
                                self.charge_clip_output(clip_id, expansion, Some(id))?;
                                for (_, font_id) in &self.available_fonts {
                                    expansion.font_edge(font_id.0, Some(id))?;
                                }
                                self.xinc += 1;
                                let child_id = self.xinc;
                                self.form(
                                    state.ctm,
                                    xid,
                                    &name,
                                    bbox,
                                    matrix,
                                    &snap,
                                    clip_id,
                                    None,
                                    Some(ir::XobjId(child_id as u32)),
                                )?;
                                let combined = mul(matrix, state.ctm);
                                let b = bounds(
                                    [
                                        [bbox[0], bbox[1]],
                                        [bbox[2], bbox[1]],
                                        [bbox[0], bbox[3]],
                                        [bbox[2], bbox[3]],
                                    ]
                                    .into_iter()
                                    .map(|p| pt(combined, p)),
                                );
                                let slot = self.xobjects.len();
                                let parent_available = self.available_fonts.clone();
                                let obj = ir::ParserFormXobject::new(
                                    ir::XobjId(child_id as u32),
                                    ir::XrefId(id.0),
                                    None,
                                    self.inherited_font_edges(&fonts, xslot),
                                    Some(to_bbox(b)),
                                );
                                self.xobjects.push(obj);
                                self.scope_path.push(name.clone());
                                self.font_names.push(
                                    self.available_fonts
                                        .iter()
                                        .map(|(name, _)| name.clone())
                                        .collect(),
                                );
                                let child_fonts = self.fonts(&res)?;
                                self.install_fonts(&child_fonts, Some(slot), false)?;
                                let next_graphic_clip = if b.iter().all(|v| v.is_finite())
                                    && b[2] > b[0]
                                    && b[3] > b[1]
                                {
                                    Some(match state.graphic_clip {
                                        Some(prev) => ocr_signals::intersect_boxes(prev, b),
                                        None => b,
                                    })
                                } else {
                                    state.graphic_clip
                                };
                                self.scope(
                                    &data,
                                    &res,
                                    child_fonts,
                                    State {
                                        ctm: combined,
                                        ca: state.ca,
                                        ca_stroke: state.ca_stroke,
                                        fill_cs: state.fill_cs.clone(),
                                        fill_color: state.fill_color.clone(),
                                        stroke_cs: state.stroke_cs.clone(),
                                        stroke_color: state.stroke_color.clone(),
                                        clip_bbox: state.clip_bbox,
                                        has_clip: state.has_clip,
                                        graphic_clip: next_graphic_clip,
                                        ..Default::default()
                                    },
                                    child_id,
                                    Some(slot),
                                    active,
                                    expansion,
                                    depth + 1,
                                    Some((target, id)),
                                )?;
                                self.available_fonts = parent_available;
                                let [a, b, c, d, e, f] = combined;
                                let det = a * d - b * c;
                                let inv_ctm = if det == 0. {
                                    None
                                } else {
                                    let ia = d / det;
                                    let ib = -b / det;
                                    let ic = -c / det;
                                    let id = a / det;
                                    Some(to_pdf_matrix([
                                        ia,
                                        ib,
                                        ic,
                                        id,
                                        -(e * ia + f * ic),
                                        -(e * ib + f * id),
                                    ]))
                                };
                                self.xobjects[slot].set_inverse_ctm(inv_ctm);
                                self.scope_path.pop();
                                self.xinc += 1;
                                active.remove(&id);
                            }
                        }
                    }
                }
                "INLINE_IMAGE" => {
                    if let Token::Inline(params, data) = &args[0] {
                        let clip_id = self.materialize_clip(clip.as_ref());
                        self.charge_clip_output(clip_id, expansion, None)?;
                        self.inline_image(
                            state.ctm,
                            xid,
                            &snap,
                            clip_id,
                            params,
                            data,
                        )?;
                        let is_mask = params.iter().any(|(k, v)| {
                            let key = tokens::decode_name(k);
                            (key == "IM" || key == "ImageMask")
                                && matches!(v, Token::Word(w) if w == "true")
                        });
                        self.ocr_tracker.record_image(
                            state.ctm,
                            is_mask,
                            state.ca,
                            state.clip_bbox,
                            state.has_clip,
                            state.graphic_clip,
                            self.render,
                        );
                    }
                }
                "MP" | "DP" | "BMC" | "BDC" | "EMC" | "BX" | "EX" => {}
                _ => return Err(Error::new("UnsupportedOperatorError", op)),
            }
            if buffered.len() >= 2048 {
                self.flush(&mut buffered, expansion)?
            }
        }
        self.flush(&mut buffered, expansion)?;
        Ok(())
    }
}
pub fn python_float_str(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value == f64::INFINITY {
        return "inf".into();
    }
    if value == f64::NEG_INFINITY {
        return "-inf".into();
    }
    if value == 0. && value.is_sign_negative() {
        return "-0.0".into();
    }
    if value.abs() >= 1e16 || (value != 0. && value.abs() < 1e-4) {
        let text = format!("{value:e}");
        let (m, e) = text.split_once('e').unwrap();
        let e: i32 = e.parse().unwrap();
        return format!(
            "{m}e{}{e:02}",
            if e >= 0 { "+" } else { "-" },
            e = e.unsigned_abs()
        );
    }
    let text = value.to_string();
    if text.contains('.') || text.contains('e') {
        text
    } else {
        format!("{text}.0")
    }
}
fn serialize_op(op: &str, args: &[Token]) -> String {
    if args.is_empty() {
        op.into()
    } else {
        format!(
            "{} {op}",
            args.iter().map(Token::pdf).collect::<Vec<_>>().join(" ")
        )
    }
}



#[cfg(test)]
mod case3_s4_tests {
    use super::*;
    use lopdf::{Dictionary, Object, Stream, dictionary};

    fn minimal_case3_pdf() -> Pdf {
        let mut pdf = Pdf::with_version("1.4");
        let font_id = pdf.add_object(Object::Dictionary(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        }));
        let resources = dictionary! {
            "Font" => dictionary! {
                "F1" => font_id,
            },
        };
        let stream_bytes = b"q 0 0 0 rg BT /F1 12 Tf 1 0 0 1 50 50 Tm (A) Tj ET Q\n\
            q 1 1 1 rg 45 45 30 30 re f Q\n\
            q 0 0 0 rg BT /F1 12 Tf 1 0 0 1 50 50 Tm (B) Tj ET Q\n"
            .to_vec();
        let content_id = pdf.add_object(Stream::new(Dictionary::new(), stream_bytes));
        let pages_id = pdf.new_object_id();
        let page_id = pdf.add_object(Object::Dictionary(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), 200.into(), 200.into()],
            "Resources" => resources,
            "Contents" => content_id,
        }));
        pdf.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Count" => 1,
                "Kids" => vec![page_id.into()],
            }),
        );
        let catalog_id = pdf.add_object(Object::Dictionary(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        }));
        pdf.trailer.set("Root", catalog_id);
        pdf
    }

    #[test]
    fn s4_fill_path_records_case3_candidates_even_when_graphic_ir_disabled() {
        let parsed = parse_loaded(
            minimal_case3_pdf(),
            Config {
                enable_graphic_element_process: false,
                ..Default::default()
            },
            &mut NoObserver,
        )
        .unwrap();
        assert_eq!(parsed.document.pages()[0].case3_candidates().as_slice(), &[0]);
    }

    #[test]
    fn lazy_clip_pool_skips_unreferenced_temporary_clips() {
        let mut pdf = Pdf::with_version("1.4");
        let stream_bytes = b"q 0 0 10 10 re W n Q\n\
            q 0 0 20 20 re W n 5 5 10 10 re f Q\n"
            .to_vec();
        let content_id = pdf.add_object(Stream::new(Dictionary::new(), stream_bytes));
        let pages_id = pdf.new_object_id();
        let page_id = pdf.add_object(Object::Dictionary(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), 200.into(), 200.into()],
            "Resources" => dictionary! {},
            "Contents" => content_id,
        }));
        pdf.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Count" => 1,
                "Kids" => vec![page_id.into()],
            }),
        );
        let catalog_id = pdf.add_object(Object::Dictionary(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        }));
        pdf.trailer.set("Root", catalog_id);

        let parsed = parse_loaded(pdf, Config::default(), &mut NoObserver).unwrap();
        assert_eq!(parsed.document.clips().len(), 1);
    }

    #[test]
    fn non_font_pdf_names_decode_into_ir_and_match_lopdf_xobject_keys() {
        let mut pdf = Pdf::with_version("1.7");
        let font_id = pdf.add_object(Object::Dictionary(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        }));
        let form_font_id = pdf.add_object(Object::Dictionary(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        }));
        let gs_id = pdf.add_object(Object::Dictionary(dictionary! {
            "Type" => "ExtGState",
            "ca" => 0.5,
        }));
        let sh_id = pdf.add_object(Object::Dictionary(dictionary! {
            "ShadingType" => 2,
            "ColorSpace" => "DeviceRGB",
            "Coords" => vec![0.into(), 0.into(), 10.into(), 10.into()],
            "Function" => dictionary! {
                "FunctionType" => 2,
                "Domain" => vec![0.into(), 1.into()],
                "C0" => vec![0.into(), 0.into(), 0.into()],
                "C1" => vec![1.into(), 1.into(), 1.into()],
                "N" => 1,
            },
        }));
        let form_stream = pdf.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 50.into(), 50.into()],
                "Resources" => dictionary! {
                    "Font" => dictionary! {
                        "F Form" => form_font_id,
                    },
                },
            },
            b"BT /F#20Form 10 Tf 1 0 0 1 5 5 Tm (X) Tj ET".to_vec(),
        ));
        let img_stream = pdf.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Width" => 1,
                "Height" => 1,
                "ColorSpace" => "DeviceGray",
                "BitsPerComponent" => 8,
            },
            vec![0xff],
        ));
        let stream_bytes = b"\
            q /Relative#20Colorimetric ri /CS#201 cs /CS#2F2 CS /Pat#201 scn /GS#201 gs \
            /Sh#201 sh /Fm#201 Do /Im#2F1 Do \
            BI /W 1 /H 1 /BPC 8 /CS /Device#20Gray /Tag#20Name /Val#231 /Nested << /Sub#20Key /Inner#2FVal >> ID \x80 EI \
            BT /#2FF#201 10 Tf 7 Tr 1 0 0 1 10 20 Tm (C) Tj ET \
            BT /#2FF#201 10 Tf 0 Tr 1 0 0 1 10 40 Tm (A) Tj ET Q\n"
            .to_vec();
        let content_id = pdf.add_object(Stream::new(Dictionary::new(), stream_bytes));
        let pages_id = pdf.new_object_id();
        let page_id = pdf.add_object(Object::Dictionary(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), 200.into(), 200.into()],
            "Resources" => dictionary! {
                "Font" => dictionary! {
                    "/F 1" => font_id,
                },
                "ExtGState" => dictionary! {
                    "GS 1" => gs_id,
                },
                "Shading" => dictionary! {
                    "Sh 1" => sh_id,
                },
                "XObject" => dictionary! {
                    "Fm 1" => form_stream,
                    "Im/1" => img_stream,
                },
            },
            "Contents" => content_id,
        }));
        pdf.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Count" => 1,
                "Kids" => vec![page_id.into()],
            }),
        );
        let catalog_id = pdf.add_object(Object::Dictionary(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        }));
        pdf.trailer.set("Root", catalog_id);

        let parsed = parse_loaded(pdf, Config::default(), &mut NoObserver).unwrap();
        let doc = &parsed.document;
        let page = &doc.pages()[0];

        // Graphic ops decoded into logical names
        let ops: Vec<&ir::GraphicOp> = doc.graphic_ops().iter().map(|n| &n.op).collect();
        assert!(ops.contains(&&ir::GraphicOp::RenderingIntent("Relative Colorimetric".into())));
        assert!(ops.contains(&&ir::GraphicOp::FillColorSpace("CS 1".into())));
        assert!(ops.contains(&&ir::GraphicOp::StrokeColorSpace("CS/2".into())));
        assert!(ops.contains(&&ir::GraphicOp::FillScn(vec![ir::ColorArg::Name("Pat 1".into())])));
        assert!(ops.iter().any(|op| matches!(op, ir::GraphicOp::ExtGState { name, .. } if name == "GS 1")));

        // Shading decoded
        assert!(page.curves().iter().any(|c| matches!(c.kind(), ir::CurveKind::Shading { name } if name == "Sh 1")));

        // XObject Do decoded and matched lopdf Resource /XObject keys (including Form child scope font lookup)
        assert!(page.forms().iter().any(|f| matches!(
            f.payload(),
            ir::FormPayload::XobjRef { name, target_xobj_id: Some(_) } if name == "Fm 1"
        )));
        assert!(page.forms().iter().any(|f| matches!(
            f.payload(),
            ir::FormPayload::XobjRef { name, target_xobj_id: None } if name == "Im/1"
        )));
        assert_eq!(page.xobjects().len(), 1);
        assert!(page.ungrouped_characters().iter().any(|ch| {
            let sid = *ch.style();
            let fk = page.styles().get(sid).font_key.as_deref();
            fk == Some("F Form")
        }));
        assert!(page.ungrouped_characters().iter().any(|ch| {
            let sid = *ch.style();
            let fk = page.styles().get(sid).font_key.as_deref();
            fk == Some("/F 1")
        }));

        // InlineImage param keys, Name values, and Dict keys decoded
        let inline_params = page.forms().iter().find_map(|f| match f.payload() {
            ir::FormPayload::InlineImage { params, .. } => Some(params),
            _ => None,
        }).unwrap();
        assert!(inline_params.iter().any(|(k, v)| k == "CS" && v == &ir::InlineImageValue::Name("Device Gray".into())));
        assert!(inline_params.iter().any(|(k, v)| k == "Tag Name" && v == &ir::InlineImageValue::Name("Val#1".into())));
        assert!(inline_params.iter().any(|(k, v)| k == "Nested" && v == &ir::InlineImageValue::Dict(vec![("Sub Key".into(), ir::InlineImageValue::Name("Inner/Val".into()))])));
    }

    #[test]
    fn inline_image_escaped_im_mask_and_non_utf8_do_non_collision() {
        let mut pdf = Pdf::with_version("1.4");
        let replacement_xobj = pdf.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Width" => 1,
                "Height" => 1,
            },
            vec![0xff],
        ));
        // Full-page escaped /#49M true inline mask and escaped /#4C length; plus /#81 Do without b"\x81" key
        // (must NOT match literal "\u{FFFD}" key in /Resources/XObject).
        let stream_bytes = b"\
            q 200 0 0 200 0 0 cm BI /#49M true /W 1 /H 1 /BPC 1 /#4C 4 ID A\x00EI EI Q \
            q /#81 Do Q\n"
            .to_vec();
        let content_id = pdf.add_object(Stream::new(Dictionary::new(), stream_bytes));
        let pages_id = pdf.new_object_id();
        let page_id = pdf.add_object(Object::Dictionary(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), 200.into(), 200.into()],
            "Resources" => dictionary! {
                "XObject" => dictionary! {
                    "\u{FFFD}" => replacement_xobj,
                },
            },
            "Contents" => content_id,
        }));
        pdf.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Count" => 1,
                "Kids" => vec![page_id.into()],
            }),
        );
        let catalog_id = pdf.add_object(Object::Dictionary(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        }));
        pdf.trailer.set("Root", catalog_id);

        let parsed = parse_loaded(pdf, Config::default(), &mut NoObserver).unwrap();
        let page = &parsed.document.pages()[0];
        assert!(!page.ocr_signals().bg_ge50);
        assert!(page.ocr_signals().mask_only_ge50);
        assert!(page.forms().iter().any(|f| matches!(
            f.payload(),
            ir::FormPayload::InlineImage { params, data }
                if params.iter().any(|(k, _)| k == "IM") && data == b"A\x00EI"
        )));
        assert!(
            !page
                .forms()
                .iter()
                .any(|f| matches!(f.payload(), ir::FormPayload::XobjRef { .. })),
            "non-UTF-8 /#81 Do must not fall back to literal U+FFFD XObject key"
        );
    }
}
