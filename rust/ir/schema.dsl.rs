// BabelDOC Full-Chain Production IR DSL (Single-File Sectioned Schema — W1)
//
// Pure-data DSL ONLY: zero `if` or control-flow/execution-engine logic.
// Covers the full 32-class / 166-field il_version_1 inventory (132 production + 7 diagnostic + 27 deleted)
// and aligned S2 + Module 1-4 decisions (J1, C1, S3, W1, D1, R1, K1, F1, O2, N1).

// ============================================================================
// Section 1: Pipeline Stage DAG (J1) & Stage Sets (S3)
// ============================================================================

enum Stages {
    #[next(ScanDetection, LayoutParser, Writer)]
    Parser,
    #[next(LayoutParser)]
    ScanDetection,
    #[next(ParagraphFinder)]
    LayoutParser,
    #[next(StylesAndFormulas)]
    ParagraphFinder,
    #[next(Translation, AddDebugInformation, Typesetting)]
    StylesAndFormulas,
    #[next(AddDebugInformation, Typesetting)]
    Translation,
    #[next(Typesetting)]
    AddDebugInformation,
    #[next(Writer)]
    Typesetting,
    Writer,
}

stage_set!(AllStages = [
    Parser,
    ScanDetection,
    LayoutParser,
    ParagraphFinder,
    StylesAndFormulas,
    Translation,
    AddDebugInformation,
    Typesetting,
    Writer,
]);

stage_set!(FromScanDetection = [
    ScanDetection,
    LayoutParser,
    ParagraphFinder,
    StylesAndFormulas,
    Translation,
    AddDebugInformation,
    Typesetting,
    Writer,
]);

stage_set!(FromLayoutParser = [
    LayoutParser,
    ParagraphFinder,
    StylesAndFormulas,
    Translation,
    AddDebugInformation,
    Typesetting,
    Writer,
]);

stage_set!(FromParagraphFinder = [
    ParagraphFinder,
    StylesAndFormulas,
    Translation,
    AddDebugInformation,
    Typesetting,
    Writer,
]);

stage_set!(FromStylesAndFormulas = [
    StylesAndFormulas,
    Translation,
    AddDebugInformation,
    Typesetting,
    Writer,
]);

stage_set!(FromTranslation = [
    Translation,
    AddDebugInformation,
    Typesetting,
    Writer,
]);

stage_set!(FromTypesetting = [Typesetting, Writer]);

// ============================================================================
// Section 2: Typed Identifiers (D6 / L1)
// ============================================================================

/// 0-based page index in the input PDF (`Page.page_number`).
#[id]
struct PageNumber(pub u32);

/// Source PDF `ObjectId.0` for the page dictionary (`PipelineSession::page_objects` replacement, A5/H44).
#[id]
struct PageObjectId(pub u32);

/// Stream scope identifier (`0` for page main stream, `>= 1` for Form XObject).
#[id]
struct XobjId(pub u32);

/// Source PDF `ObjectId.0` for a Form XObject (`PdfXobject.xref_id`).
#[id]
struct XrefId(pub u32);

/// Index into `IrDocument.fonts` (`FontPool`).
#[id]
struct FontId(pub usize);

/// Index into `IrDocument.graphic_states` (`GraphicStatePool`).
#[id]
struct GraphicStateId(pub usize);

/// Index into per-page `IrPage.styles` (`StylePool`).
#[id]
struct StyleId(pub usize);

/// Index into `IrDocument.curve_ctms` (`CurveCtmPool`).
#[id]
struct CtmId(pub usize);

/// Index into `IrDocument.graphic_ops` (`GraphicOpPool`).
#[id]
struct GraphicOpId(pub usize);

/// Index into `IrDocument.clips` (`ClipPool`).
#[id]
struct ClipId(pub usize);

/// 1-based per-page layout box identifier (`PageLayout.id`).
#[id]
struct LayoutId(pub u32);

/// Stable per-page paragraph identity (`Paragraph.id`).
#[id]
struct ParagraphId(pub u32);

/// Index into per-page `IrPage.formulas` (`FormulaPool`, F1).
#[id]
struct FormulaId(pub usize);

/// 5-character Base58 identifier assigned to `DocumentText` paragraphs (`PdfParagraph.debug_id`, H9).
#[id]
struct DebugId(pub String);

// ============================================================================
// Section 3: Geometric, Pool Entry, and Shared Supporting Value Types
// ============================================================================

/// Explicit output stream routing scope (replaces `xobj_id: Option<i64>` + `-1` sentinel, H52).
enum RenderScope {
    PageMainStream,
    FormXobject { xobj_id: XobjId },
}

/// PDF text rendering mode (`Tr`, 0..=7) preserved losslessly from the source stream.
enum SourceRenderMode {
    Fill,
    Stroke,
    FillThenStroke,
    Invisible,
    FillClip,
    StrokeClip,
    FillThenStrokeClip,
    ClipOnly,
}

/// Structural visibility hints captured during parsing for OCR and hidden-text gating.
#[value(copy)]
struct SourceVisibilitySignals {
    pub ca_zero: bool,
    pub white_text: bool,
    pub clipped: bool,
    pub occluded_by_bg: bool,
}

/// Page-level raster/mask background coverage signals captured during parsing.
#[value(copy)]
struct PageOcrSignals {
    pub bg_ge50: bool,
    pub mask_only_ge50: bool,
}

/// Paragraph-level three-state OCR classification resolved after `ParagraphFinder`.
enum ParagraphOcrState {
    VisibleVector,
    BackgroundOcr,
    InvisibleMetadataSkip,
}

/// Replaces `Box` (eliminates `r#box` and shared mutable `Box` aliasing) and flattens `Cropbox`, `Mediabox`, `VisualBbox`.
#[value(copy)]
struct BoundingBox {
    pub x: f64,
    pub y: f64,
    pub x2: f64,
    pub y2: f64,
}

#[value(copy)]
struct Point2D {
    pub x: f64,
    pub y: f64,
}

#[value(copy)]
struct PdfMatrix {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

/// Strongly typed PDF path construction operator (`m`/`l`/`c`/`v`/`y`/`h`).
#[value(copy)]
enum PathOp {
    MoveTo(Point2D),
    LineTo(Point2D),
    CurveTo { c1: Point2D, c2: Point2D, to: Point2D },
    CurveToV { c2: Point2D, to: Point2D },
    CurveToY { c1: Point2D, to: Point2D },
    ClosePath,
}

/// Shared immutable clipping-path node stored in `IrDocument.clips` (`ClipPool`).
#[value]
struct ClipNode {
    pub parent: Option<ClipId>,
    pub path: Vec<PathOp>,
    pub ctm: PdfMatrix,
    pub evenodd: bool,
}

/// Explicit `7 Tr` (`ClipOnly`) text clipping state attached to a `FormInstance`.
#[value]
struct TextClip {
    pub ops: String,
    pub ctm: PdfMatrix,
}

/// Replaces `render_order: Option<i64>` + `sub_render_order: Option<i64>` + `LAST` sentinel (H22/H51).
enum RenderOrder {
    Original { order: i64, sub: i64 },
    OcrForeground { sub: i64 },
}

/// Preserves `None` when `xref == 0` (B2).
#[value(copy)]
struct FontStyleFlags {
    pub bold: Option<bool>,
    pub italic: Option<bool>,
    pub monospace: Option<bool>,
    pub serif: Option<bool>,
}

/// Replaces `PdfFont` (9 production + 1 diagnostic `xref_id`; 5 unread fields deleted).
#[value]
struct FontResource {
    pub id: FontId,
    pub source_key: String,
    pub name: String,
    pub encoding_length: i64,
    pub font_subtype: Option<String>,
    pub type3_em_height: Option<f64>,
    pub style_flags: FontStyleFlags,
    #[diagnostic]
    pub xref_id: Option<i64>,
}

/// Operand in `sc`/`SC`/`scn`/`SCN` generalized color operators.
#[value]
enum ColorArg {
    Number(f64),
    Name(String),
}

/// Strongly typed PDF graphics state operator with explicit `Passthrough` escape hatch.
#[value]
enum GraphicOp {
    LineWidth(f64),
    Flatness(f64),
    LineCap(i64),
    LineJoin(i64),
    MiterLimit(f64),
    LineDash { array: Vec<f64>, phase: f64 },
    RenderingIntent(String),
    FillColorSpace(String),
    StrokeColorSpace(String),
    FillGray(f64),
    StrokeGray(f64),
    FillRgb { r: f64, g: f64, b: f64 },
    StrokeRgb { r: f64, g: f64, b: f64 },
    FillCmyk { c: f64, m: f64, y: f64, k: f64 },
    StrokeCmyk { c: f64, m: f64, y: f64, k: f64 },
    FillSc(Vec<ColorArg>),
    StrokeSc(Vec<ColorArg>),
    FillScn(Vec<ColorArg>),
    StrokeScn(Vec<ColorArg>),
    ExtGState { name: String, ctm: PdfMatrix },
    TextRenderingMode(u8),
    Passthrough(String),
}

/// Shared immutable node in `IrDocument.graphic_ops` (`GraphicOpPool`).
#[value]
struct GraphicOpNode {
    pub parent: Option<GraphicOpId>,
    pub op: GraphicOp,
}

/// Replaces `GraphicInstruction`; preserves `Absent` vs `Empty` (`Chain { tail: None, .. }`) semantics.
#[value]
enum GraphicState {
    Absent,
    Chain {
        tail: Option<GraphicOpId>,
        target_ctm: Option<PdfMatrix>,
    },
}

/// Replaces `PdfStyle`; stored in per-page `StylePool` (entry-mutable ONLY in `StylesAndFormulas`).
#[value]
struct CharacterStyle {
    pub graphic_state: GraphicStateId,
    pub font_key: Option<String>,
    pub font_size: Option<f64>,
}

// ============================================================================
// Section 4: Document, Page, and Form XObject Containers
// ============================================================================

#[object(generated_at = Parser)]
struct IrDocument {
    #[contains]
    #[stage(write = [AllStages])]
    pages: Vec<IrPage>,

    /// Original full-document ordinal -> PDF ObjectId map (A5).
    #[stage(read = [FromScanDetection], write = [Parser])]
    page_objects: Vec<PageObjectId>,

    #[stage(
        read = [Typesetting, Writer],
        write = [Parser, ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation],
    )]
    graphic_states: GraphicStatePool,

    #[stage(
        read = [ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Typesetting],
        write = [Parser, Writer],
    )]
    fonts: FontPool,

    #[stage(read = [FromScanDetection], write = [Parser])]
    curve_ctms: CurveCtmPool,

    #[stage(
        read = [Typesetting, Writer],
        write = [Parser, ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation],
    )]
    graphic_ops: GraphicOpPool,

    #[stage(read = [FromScanDetection], write = [Parser])]
    clips: ClipPool,

    #[diagnostic]
    total_pages: Option<i64>,
}

#[object(generated_at = Parser)]
struct IrPage {
    #[stage(read = [FromScanDetection], write = [Parser])]
    page_number: PageNumber,

    #[stage(read = [FromScanDetection], write = [Parser])]
    page_object_id: PageObjectId,

    #[stage(read = [FromScanDetection], write = [Parser])]
    cropbox: BoundingBox,

    #[stage(read = [FromScanDetection], write = [Parser])]
    ocr_signals: PageOcrSignals,

    #[stage(read = [ScanDetection, LayoutParser, ParagraphFinder], write = [Parser, LayoutParser])]
    case3_candidates: Vec<u32>,

    #[diagnostic]
    mediabox: Option<BoundingBox>,

    #[contains]
    #[stage(
        read = [ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Typesetting],
        write = [Parser, Writer],
    )]
    xobjects: Vec<FormXobject>,

    #[stage(
        read = [ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Typesetting],
        write = [Parser, Writer],
    )]
    fonts: Vec<FontId>,

    #[stage(
        read = [Writer],
        write = [Parser, ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Typesetting],
    )]
    styles: StylePool,

    #[stage(
        read = [Translation, AddDebugInformation, Typesetting, Writer],
        write = [StylesAndFormulas],
    )]
    formulas: FormulaPool,

    #[contains]
    #[stage(read = [StylesAndFormulas, Translation, AddDebugInformation, Typesetting, Writer], write = [LayoutParser, ParagraphFinder])]
    layouts: Vec<LayoutRegion>,

    /// Split from `PdfRectangle` (K1): debug rectangles (born at `LayoutParser`).
    #[contains]
    #[stage(
        read = [StylesAndFormulas, Translation, Writer],
        write = [LayoutParser, ParagraphFinder, AddDebugInformation, Typesetting],
    )]
    debug_rectangles: Vec<DebugRectangle>,

    /// Split from `page.paragraphs` (D1): debug=True text labels (born at `LayoutParser`).
    #[contains]
    #[stage(
        read = [ParagraphFinder, StylesAndFormulas, Translation, Writer],
        write = [LayoutParser, AddDebugInformation, Typesetting],
    )]
    debug_labels: Vec<DebugLabel>,

    /// Document body paragraphs only (D1; born at `ParagraphFinder`).
    #[contains]
    #[stage(
        read = [AddDebugInformation, Writer],
        write = [ParagraphFinder, StylesAndFormulas, Translation, Typesetting],
    )]
    paragraphs: Vec<Paragraph>,

    #[contains]
    #[stage(
        read = [LayoutParser, StylesAndFormulas, Translation, AddDebugInformation, Typesetting, Writer],
        write = [Parser, ScanDetection, LayoutParser, ParagraphFinder],
    )]
    ungrouped_characters: Vec<Character>,

    #[contains]
    #[stage(
        read = [ScanDetection, LayoutParser, ParagraphFinder, Translation, AddDebugInformation, Writer],
        write = [Parser, StylesAndFormulas, Typesetting],
    )]
    curves: Vec<Curve>,

    #[contains]
    #[stage(
        read = [ScanDetection, LayoutParser, ParagraphFinder, Translation, AddDebugInformation, Writer],
        write = [Parser, StylesAndFormulas, Typesetting],
    )]
    forms: Vec<FormInstance>,
}

#[object(generated_at = Parser)]
struct FormXobject {
    #[stage(read = [FromScanDetection], write = [Parser])]
    xobj_id: XobjId,

    #[stage(read = [FromScanDetection], write = [Parser])]
    xref_id: XrefId,

    #[stage(read = [FromScanDetection], write = [Parser])]
    inverse_ctm: Option<PdfMatrix>,

    #[stage(
        read = [ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Typesetting],
        write = [Parser, Writer],
    )]
    fonts: Vec<FontId>,

    #[diagnostic]
    #[stage(
        read = [ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation],
        write = [Parser],
    )]
    bounding_box: Option<BoundingBox>,
}

// ============================================================================
// Section 5: Characters, Curves, Forms, and Overlays (M5-2, R1, K1, D1)
// ============================================================================

/// Separates valid decoded text from ToUnicode decode fallback (`"(cid:{cid})"` derived on demand, B4).
enum UnicodeDecodeStatus {
    Decoded { text: String },
    FallbackCid { cid: u32 },
}

#[object(generated_at = Parser)]
#[variants(
    Parser = [SourceGlyph],
    ScanDetection = [SourceGlyph],
    LayoutParser = [SourceGlyph],
    ParagraphFinder = [SourceGlyph, SyntheticSpace],
    StylesAndFormulas = [SourceGlyph, SyntheticSpace],
    Translation = [SourceGlyph, SyntheticSpace],
    AddDebugInformation = [SourceGlyph, SyntheticSpace],
    Typesetting = [SourceGlyph, SyntheticSpace, RenderedGlyph],
    Writer = [SourceGlyph, SyntheticSpace, RenderedGlyph],
)]
enum CharacterPayload {
    SourceGlyph {
        cid: i64,
        decode: UnicodeDecodeStatus,
        visual_bbox: BoundingBox,
        scope: RenderScope,
        render_mode: SourceRenderMode,
        visibility: SourceVisibilitySignals,
    },
    SyntheticSpace {
        visual_bbox: BoundingBox,
    },
    RenderedGlyph {
        gid: i64,
        char_unicode: String,
        scope: RenderScope,
    },
}

/// Replaces `PdfCharacter` (13 production fields preserved; 3 `visual_roundtrip_text_*` deleted).
/// Common fields (`advance`, `vertical`, `scale`, `is_debug_overlay`) live here instead of repeating across variants (M5-2 / B3).
#[object(generated_at = Parser)]
struct Character {
    #[stage(
        read = [LayoutParser, StylesAndFormulas, Translation, AddDebugInformation, Writer],
        write = [Parser, ScanDetection, ParagraphFinder, Typesetting],
    )]
    style: StyleId,

    #[stage(
        read = [ScanDetection, LayoutParser, StylesAndFormulas, Translation, AddDebugInformation, Writer],
        write = [Parser, ParagraphFinder, Typesetting],
    )]
    bounding_box: BoundingBox,

    #[stage(
        read = [LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Writer],
        write = [Parser, ScanDetection, Typesetting],
    )]
    render_order: RenderOrder,

    #[stage(read = [ScanDetection, LayoutParser, StylesAndFormulas, Translation, AddDebugInformation, Writer], write = [Parser, ParagraphFinder, Typesetting])]
    advance: f64,

    #[stage(read = [ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Writer], write = [Parser, Typesetting])]
    vertical: bool,

    /// Text rotation in degrees counter-clockwise (0 or 270 for text drawn
    /// top-to-bottom). Needed to replay rotated text with the right glyph
    /// orientation.
    #[stage(read = [ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Writer], write = [Parser, Typesetting])]
    rotation: f64,

    #[stage(read = [ScanDetection, LayoutParser, StylesAndFormulas, Translation, AddDebugInformation, Writer], write = [Parser, ParagraphFinder, Typesetting])]
    scale: Option<f64>,

    #[stage(read = [ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Writer], write = [Parser, Typesetting])]
    is_debug_overlay: bool,

    #[stage(read = [StylesAndFormulas], write = [ParagraphFinder])]
    formula_layout_id: Option<LayoutId>,

    #[contains]
    #[stage(
        read = [ScanDetection, LayoutParser, StylesAndFormulas, Translation, AddDebugInformation, Writer],
        write = [Parser, ParagraphFinder, Typesetting],
    )]
    payload: CharacterPayload,
}

enum CurveKind {
    Path {
        fill_background: bool,
        stroke_path: bool,
        evenodd: bool,
        primitive_rect: Option<[f64; 4]>,
        segments: Vec<PathOp>,
        render_in_normal_mode: bool,
    },
    Shading {
        name: String,
    },
}

/// Replaces `PdfCurve` (13 production fields preserved; `pdf_path` deleted).
#[object(generated_at = Parser)]
struct Curve {
    #[stage(
        read = [ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Writer],
        write = [Parser, Typesetting],
    )]
    bounding_box: BoundingBox,

    #[stage(read = [FromScanDetection], write = [Parser])]
    graphic_state: GraphicStateId,

    #[stage(read = [FromScanDetection], write = [Parser])]
    clip: Option<ClipId>,

    #[stage(read = [FromScanDetection], write = [Parser])]
    scope: RenderScope,

    #[stage(read = [FromScanDetection], write = [Parser])]
    render_order: RenderOrder,

    #[stage(read = [FromScanDetection], write = [Parser])]
    ctm: CtmId,

    #[stage(read = [Writer], write = [Typesetting])]
    relocation_transform: Option<[f64; 6]>,

    #[stage(read = [FromScanDetection], write = [Parser])]
    kind: CurveKind,
}

#[value]
enum InlineImageValue {
    Int(i64),
    Real(f64),
    Name(String),
    Bytes(Vec<u8>),
    Array(Vec<InlineImageValue>),
    Dict(Vec<(String, InlineImageValue)>),
    Keyword(String),
}

/// Flattens `PdfFormSubtype`, `PdfXobjForm` (`xref_id` deleted), and `PdfInlineForm` (B7).
enum FormPayload {
    XobjRef {
        name: String,
        target_xobj_id: Option<XobjId>,
    },
    InlineImage {
        params: Vec<(String, InlineImageValue)>,
        data: Vec<u8>,
    },
}

/// Replaces `PdfForm` (7 production fields preserved; `pdf_affine_transform`, `ctm`, `form_type` deleted).
#[object(generated_at = Parser)]
struct FormInstance {
    #[stage(
        read = [ScanDetection, LayoutParser, ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Writer],
        write = [Parser, Typesetting],
    )]
    bounding_box: BoundingBox,

    #[stage(read = [FromScanDetection], write = [Parser])]
    graphic_state: GraphicStateId,

    #[stage(read = [FromScanDetection], write = [Parser])]
    clip: Option<ClipId>,

    #[stage(read = [FromScanDetection], write = [Parser])]
    text_clip: Option<TextClip>,

    #[stage(read = [FromScanDetection], write = [Parser])]
    matrix: PdfMatrix,

    #[stage(read = [FromScanDetection], write = [Parser])]
    payload: FormPayload,

    #[stage(read = [FromScanDetection], write = [Parser])]
    scope: RenderScope,

    #[stage(read = [FromScanDetection], write = [Parser])]
    render_order: RenderOrder,

    #[stage(read = [Writer], write = [Typesetting])]
    relocation_transform: Option<[f64; 6]>,
}

#[value(copy)]
enum DebugRectangleGeometry {
    Fixed { bounding_box: BoundingBox },
    TrackParagraphY { paragraph_id: ParagraphId },
}

#[object(generated_at = LayoutParser)]
struct DebugRectangle {
    #[stage(
        read = [StylesAndFormulas, Translation, Writer],
        write = [LayoutParser, ParagraphFinder, AddDebugInformation, Typesetting],
    )]
    geometry: DebugRectangleGeometry,

    #[stage(
        read = [StylesAndFormulas, Translation, Typesetting, Writer],
        write = [LayoutParser, ParagraphFinder, AddDebugInformation],
    )]
    graphic_state: GraphicStateId,

    #[stage(
        read = [StylesAndFormulas, Translation, Typesetting, Writer],
        write = [LayoutParser, ParagraphFinder, AddDebugInformation],
    )]
    line_width: Option<f64>,

    #[stage(
        read = [StylesAndFormulas, Translation, Typesetting, Writer],
        write = [LayoutParser, ParagraphFinder, AddDebugInformation],
    )]
    scope: RenderScope,

    #[stage(
        read = [StylesAndFormulas, Translation, Typesetting, Writer],
        write = [LayoutParser, ParagraphFinder, AddDebugInformation],
    )]
    render_order: RenderOrder,
}

/// Separate debug=True text labels split out from `page.paragraphs` (D1).
#[object(generated_at = LayoutParser)]
struct DebugLabel {
    #[stage(
        read = [ParagraphFinder, StylesAndFormulas, Translation, Writer],
        write = [LayoutParser, AddDebugInformation, Typesetting],
    )]
    bounding_box: BoundingBox,

    #[stage(
        read = [ParagraphFinder, StylesAndFormulas, Translation, Typesetting, Writer],
        write = [LayoutParser, AddDebugInformation],
    )]
    style: StyleId,

    #[stage(
        read = [ParagraphFinder, StylesAndFormulas, Translation, Typesetting, Writer],
        write = [LayoutParser, AddDebugInformation],
    )]
    text: String,

    #[stage(write = [Typesetting])]
    optimal_scale: Option<f64>,

    #[contains]
    #[stage(read = [Writer], write = [Typesetting])]
    rendered_characters: Vec<Character>,
}

// ============================================================================
// Section 6: Layout Regions, Paragraph Sub-Components, Outcomes, and Paragraph
// ============================================================================

#[object(generated_at = LayoutParser)]
struct LayoutRegion {
    #[stage(read = [ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Typesetting, Writer], write = [LayoutParser])]
    id: LayoutId,

    #[stage(read = [ParagraphFinder, StylesAndFormulas, Translation, AddDebugInformation, Typesetting, Writer], write = [LayoutParser])]
    bounding_box: BoundingBox,

    #[stage(read = [StylesAndFormulas], write = [LayoutParser, ParagraphFinder])]
    class_name: String,

    #[diagnostic]
    conf: Option<f64>,
}

/// Replaces `PdfLine` (`render_order` deleted).
#[object(generated_at = ParagraphFinder)]
struct Line {
    #[stage(read = [StylesAndFormulas], write = [ParagraphFinder])]
    bounding_box: BoundingBox,

    #[contains]
    #[stage(read = [StylesAndFormulas], write = [ParagraphFinder])]
    characters: Vec<Character>,
}

enum FormulaProtectionReason {
    LayoutBox,
    FormulaFont,
    VerticalText,
    BboxMismatch,
    CornerMark,
}

#[object(generated_at = StylesAndFormulas)]
struct StyledSourceText {
    #[stage(read = [Translation, AddDebugInformation, Typesetting], write = [StylesAndFormulas])]
    bounding_box: BoundingBox,

    #[stage(read = [Translation, AddDebugInformation, Typesetting], write = [StylesAndFormulas])]
    style: StyleId,

    #[contains]
    #[stage(read = [Translation, AddDebugInformation, Typesetting], write = [StylesAndFormulas])]
    characters: Vec<Character>,
}

/// Translated Unicode text awaiting `Typesetting` glyph layout (`D1` removes debug overlays from `Paragraph`).
#[object(generated_at = Translation)]
struct StyledUnicodeText {
    #[stage(read = [AddDebugInformation, Typesetting], write = [Translation])]
    style: Option<StyleId>,

    #[stage(read = [AddDebugInformation, Typesetting], write = [Translation])]
    unicode: String,
}

/// Strictly 1-of-5 paragraph content union (`Formula` references per-page `FormulaPool` via `FormulaId`, F1).
#[object(generated_at = ParagraphFinder)]
#[variants(
    ParagraphFinder = [Line],
    StylesAndFormulas = [Formula, StyledSourceText],
    Translation = [TranslatedText, Formula, StyledSourceText],
    AddDebugInformation = [TranslatedText, Formula, StyledSourceText],
    Typesetting = [Formula, RenderedCharacter],
    Writer = [Formula, RenderedCharacter],
)]
enum ParagraphContent {
    Line { value: Line },
    Formula { id: FormulaId },
    StyledSourceText { value: StyledSourceText },
    TranslatedText { value: StyledUnicodeText },
    RenderedCharacter { value: Character },
}

enum ParagraphLayoutRole {
    Title,
    LlmBody,
    OtherText { label: String },
}

/// Body paragraph origin (`DocumentText | ContentFilterHint`, D1).
enum ParagraphOrigin {
    DocumentText {
        debug_id: DebugId,
        layout_id: LayoutId,
        layout_role: ParagraphLayoutRole,
        raw_layout_label: String,
    },
    ContentFilterHint {
        source_paragraph_id: ParagraphId,
    },
}

enum TranslationPath {
    Ordinary,
    LlmOnly,
}

/// Full 8-variant `IneligibleReason` preserved per `O2`.
enum IneligibleReason {
    EmptyComposition,
    SingleFormulaOrUnicode,
    PureNumeric,
    FormulaOrWhitespaceOnly,
    VerticalText,
    CidText,
    NoDocumentOrigin,
    BelowMinLength { chars: usize, min_length: usize },
}

enum SkipTranslationReason {
    SkipTranslationFlag,
    MissingFontStyle { error: String },
    NotEligible { reason: IneligibleReason },
}

enum TranslationFailureKind {
    ContentFilter { hint_paragraph_id: Option<ParagraphId> },
    TranslatorError { path: TranslationPath, error: String },
    EmptyResponse { path: TranslationPath },
}

enum PassthroughReason {
    Skipped { reason: SkipTranslationReason },
    InvisibleMetadata,
    ReturnedUnchanged,
    NoTranslatedText,
    Failed { failure: TranslationFailureKind },
}

#[object(generated_at = Translation)]
enum ParagraphTranslationOutcome {
    Translated {
        path: TranslationPath,
        formulas: FormulaReport,
    },
    Passthrough {
        reason: PassthroughReason,
        formulas: FormulaReport,
    },
}

/// Full 6-variant `ParagraphTypesettingOutcome` preserved per `O2`.
#[object(generated_at = Typesetting)]
enum ParagraphTypesettingOutcome {
    PassthroughPreserved,
    Fitted { scale: f64, expanded_box: bool },
    MissingBoxFallback { scale: f64 },
    ExhaustedNoFit { fallback_scale: f64 },
    PartialRenderFailed { scale: f64 },
    MissingStyleSkipped,
}

/// Replaces `PdfParagraph` (`scale` deleted; 12 production fields + explicit origin/outcomes).
#[object(generated_at = ParagraphFinder)]
struct Paragraph {
    #[stage(read = [FromStylesAndFormulas], write = [ParagraphFinder])]
    id: ParagraphId,

    #[stage(read = [FromStylesAndFormulas], write = [ParagraphFinder])]
    origin: ParagraphOrigin,

    #[stage(
        read = [StylesAndFormulas, Translation, AddDebugInformation, Writer],
        write = [ParagraphFinder, Typesetting],
    )]
    bounding_box: Option<BoundingBox>,

    #[stage(read = [Writer], write = [Typesetting])]
    source_bounding_box: Option<BoundingBox>,

    #[stage(
        read = [Translation, AddDebugInformation, Typesetting, Writer],
        write = [ParagraphFinder, StylesAndFormulas],
    )]
    style: Option<StyleId>,

    #[contains]
    #[stage(
        read = [AddDebugInformation, Writer],
        write = [ParagraphFinder, StylesAndFormulas, Translation, Typesetting],
    )]
    content: Vec<ParagraphContent>,

    #[contains]
    #[stage(read = [AddDebugInformation], write = [Translation])]
    source_content: Vec<ParagraphContent>,

    #[stage(read = [FromStylesAndFormulas], write = [ParagraphFinder])]
    scope: RenderScope,

    #[stage(
        read = [StylesAndFormulas, AddDebugInformation, Typesetting, Writer],
        write = [ParagraphFinder, Translation],
    )]
    unicode: Option<String>,

    #[stage(write = [Typesetting])]
    optimal_scale: Option<f64>,

    #[stage(
        read = [StylesAndFormulas, Translation, AddDebugInformation, Typesetting],
        write = [ParagraphFinder],
    )]
    vertical: bool,

    #[stage(
        read = [StylesAndFormulas, Translation, AddDebugInformation, Typesetting],
        write = [ParagraphFinder],
    )]
    first_line_indent: bool,

    #[stage(read = [FromStylesAndFormulas], write = [ParagraphFinder])]
    render_order: Option<i64>,

    #[stage(read = [FromStylesAndFormulas], write = [ParagraphFinder])]
    ocr_state: ParagraphOcrState,

    #[stage(read = [FromStylesAndFormulas], write = [ParagraphFinder])]
    bg_rgb: Option<[u8; 3]>,

    #[contains]
    #[stage(read = [AddDebugInformation, Typesetting, Writer], write = [Translation])]
    translation_outcome: ParagraphTranslationOutcome,

    #[contains]
    #[stage(read = [Writer], write = [Typesetting])]
    typesetting_outcome: ParagraphTypesettingOutcome,
}
