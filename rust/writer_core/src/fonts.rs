//! Serial font installation. Assets are borrowed; this module does not create,
//! own, or decide the lifetime of a FontMapper or its Python handle.
use crate::{Result, WriterError, page_object, page_object_with_map, pdf};
pub use babeldoc_font_core::FontFace;
use babeldoc_font_core::prefer_canonical_codepoint;
use babeldoc_ir::{
    FontId, FontResource, FontStyleFlags, PageNumber, StylePool, WriterCharacter,
    WriterCharacterPayload, WriterIrDocument, WriterParagraphContent,
};
use lopdf::{Dictionary, Document, Object, ObjectId, Stream, dictionary};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

pub struct FontMetadata {
    pub font_name: String,
    pub ascent: f64,
    pub descent: f64,
    pub encoding_length: i64,
}
pub struct FontAsset<'a> {
    /// Resource name / IR font_id, including the Python mapper's "base" alias.
    pub id: &'a str,
    pub face: &'a FontFace,
    pub metadata: &'a FontMetadata,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageFontRef {
    pub xref_id: i64,
    pub refname: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PdfObjectIdentity {
    Indirect(ObjectId),
    Direct(usize),
}

fn resolve_object<'a>(
    pdf: &'a Document,
    object: &'a Object,
) -> Option<(&'a Object, Option<ObjectId>)> {
    let mut current = object;
    let mut first_reference = None;
    let mut seen = HashSet::new();
    while let Object::Reference(id) = current {
        if !seen.insert(*id) {
            return None;
        }
        first_reference.get_or_insert(*id);
        current = pdf.get_object(*id).ok()?;
    }
    Some((current, first_reference))
}

fn object_dict(object: &Object) -> Option<&Dictionary> {
    match object {
        Object::Dictionary(dict) => Some(dict),
        Object::Stream(stream) => Some(&stream.dict),
        _ => None,
    }
}

fn object_identity(pdf: &Document, object: &Object) -> Option<PdfObjectIdentity> {
    let (resolved, reference) = resolve_object(pdf, object)?;
    if let Some(reference) = reference {
        return Some(PdfObjectIdentity::Indirect(reference));
    }
    let dict = object_dict(resolved)?;
    Some(PdfObjectIdentity::Direct(std::ptr::from_ref(dict) as usize))
}

fn resolved_dict<'a>(pdf: &'a Document, object: &'a Object) -> Option<&'a Dictionary> {
    object_dict(resolve_object(pdf, object)?.0)
}

fn inheritable_page_resources(pdf: &Document, page: ObjectId) -> Option<&Object> {
    let mut current = pdf.get_object(page).ok()?;
    let mut seen = HashSet::new();
    loop {
        let identity = object_identity(pdf, &current)?;
        if !seen.insert(identity) {
            return None;
        }
        let (resolved, _) = resolve_object(pdf, &current)?;
        let dict = object_dict(resolved)?;
        if let Ok(resources) = dict.get(b"Resources") {
            if !matches!(resources, Object::Null) {
                return Some(resources);
            }
        }
        current = dict.get(b"Parent").ok()?;
    }
}

struct ResourceScanFrame<'a> {
    identity: PdfObjectIdentity,
    xobjects: Vec<&'a Object>,
    next_xobject: usize,
}

fn enter_resource_frame<'a>(
    pdf: &'a Document,
    resources: &'a Object,
    active_resources: &mut HashSet<PdfObjectIdentity>,
    fonts: &mut Vec<PageFontRef>,
) -> Option<ResourceScanFrame<'a>> {
    let Some(identity) = object_identity(pdf, resources) else {
        return None;
    };
    if !active_resources.insert(identity) {
        return None;
    }

    let Some(resources_dict) = resolved_dict(pdf, resources) else {
        active_resources.remove(&identity);
        return None;
    };
    if let Ok(font_object) = resources_dict.get(b"Font") {
        if let Some(font_dict) = resolved_dict(pdf, font_object) {
            for (refname, font_object) in font_dict.iter() {
                let Some((resolved_font, xref)) = resolve_object(pdf, font_object) else {
                    continue;
                };
                if object_dict(resolved_font).is_some() {
                    fonts.push(PageFontRef {
                        xref_id: xref.map_or(0, |id| i64::from(id.0)),
                        refname: String::from_utf8_lossy(refname).into_owned(),
                    });
                }
            }
        }
    }

    let xobjects = resources_dict
        .get(b"XObject")
        .ok()
        .and_then(|object| resolved_dict(pdf, object))
        .map(|dict| dict.iter().map(|(_, object)| object).collect())
        .unwrap_or_default();
    Some(ResourceScanFrame {
        identity,
        xobjects,
        next_xobject: 0,
    })
}

fn scan_resources(
    pdf: &Document,
    resources: &Object,
    active_resources: &mut HashSet<PdfObjectIdentity>,
    tracer: &mut Vec<i64>,
    fonts: &mut Vec<PageFontRef>,
) {
    let Some(frame) = enter_resource_frame(pdf, resources, active_resources, fonts) else {
        return;
    };
    let mut stack = vec![frame];

    // PyMuPDF's JM_scan_resources recursively follows XObject Resources in
    // Python. Use an explicit heap-backed stack here so a valid deep form tree
    // cannot exhaust the native Rust call stack.
    while !stack.is_empty() {
        let xobject = {
            let frame = stack.last_mut().expect("nonempty resource stack");
            if frame.next_xobject == frame.xobjects.len() {
                None
            } else {
                let xobject = frame.xobjects[frame.next_xobject];
                frame.next_xobject += 1;
                Some(xobject)
            }
        };
        let Some(xobject) = xobject else {
            let frame = stack.pop().expect("nonempty resource stack");
            active_resources.remove(&frame.identity);
            continue;
        };

        let Some((resolved_xobject, reference)) = resolve_object(pdf, xobject) else {
            continue;
        };
        let stream_xref = if matches!(resolved_xobject, Object::Stream(_)) {
            reference.map_or(0, |id| i64::from(id.0))
        } else {
            0
        };
        let Some(xobject_dict) = object_dict(resolved_xobject) else {
            continue;
        };
        let Ok(subresources) = xobject_dict.get(b"Resources") else {
            continue;
        };
        if matches!(subresources, Object::Null) {
            continue;
        }
        if tracer.contains(&stream_xref) {
            // JM_scan_resources returns from this resource level on a
            // repeated XObject xref, including the sxref=0 non-stream case.
            let frame = stack.last_mut().expect("nonempty resource stack");
            frame.next_xobject = frame.xobjects.len();
            continue;
        }
        tracer.push(stream_xref);
        if let Some(child) = enter_resource_frame(pdf, subresources, active_resources, fonts) {
            stack.push(child);
        }
    }
}

/// Enumerate the font rows that `Page.get_fonts()` exposes for page 0, in the
/// order used by PyMuPDF's recursive `JM_scan_resources` walk.
///
/// Standalone convenience entry.
/// Production font registration uses [`page0_font_refs_with_page_objects`].
pub fn page0_font_refs(pdf: &Document) -> Result<Vec<PageFontRef>> {
    page0_font_refs_at(pdf, page_object(pdf, 0)?)
}
pub fn page0_font_refs_with_page_objects(
    pdf: &Document,
    page_objects: &pdf::PageObjectMap,
) -> Result<Vec<PageFontRef>> {
    page0_font_refs_at(pdf, page_object_with_map(pdf, page_objects, 0)?)
}
fn page0_font_refs_at(pdf: &Document, page: ObjectId) -> Result<Vec<PageFontRef>> {
    let mut fonts = Vec::new();
    if let Some(resources) = inheritable_page_resources(pdf, page) {
        scan_resources(
            pdf,
            resources,
            &mut HashSet::new(),
            &mut Vec::new(),
            &mut fonts,
        );
    }
    Ok(fonts)
}
#[derive(Debug)]
pub struct InstalledFont {
    pub font_id: String,
    pub xref_id: i64,
    pub embedded_widths: Option<Arc<[i64]>>,
}
#[derive(Debug)]
pub struct FontInstallResult {
    pub total: u64,
    pub installed: Vec<InstalledFont>,
}

/// Per-page exact CID width tables (`font_key -> /W` array indexed by GID)
/// verified against the actual resolved `/Resources/Font/<key>` object on each page.
pub type FontWidthMap = HashMap<String, Arc<[i64]>>;

/// Collects per-page exact CID width tables (`font_key -> widths`) for fonts newly
/// embedded via `embed_font_with_widths` in `installed` whose actual resolved
/// `/Resources/Font/<key>` object on each page matches `installed.xref_id`.
///
/// Pages with pre-existing colliding resource names (different xref, `A1`),
/// `H53`-reused fonts (`embedded_widths == None`), or unresolvable resource
/// dictionaries are omitted so rendering safely falls back to single-glyph `Tj`.
pub fn collect_exact_font_widths(
    pdf: &Document,
    doc: &WriterIrDocument,
    installed: &FontInstallResult,
) -> HashMap<PageNumber, Arc<FontWidthMap>> {
    let installed_by_key: HashMap<&str, (i64, &Arc<[i64]>)> = installed
        .installed
        .iter()
        .filter_map(|item| {
            let widths = item.embedded_widths.as_ref()?;
            Some((item.font_id.as_str(), (item.xref_id, widths)))
        })
        .collect();
    if installed_by_key.is_empty() {
        return HashMap::new();
    }
    let mut out = HashMap::with_capacity(doc.pages().len());
    for page in doc.pages() {
        let page_num = *page.page_number();
        let page_obj = if doc.page_objects().is_empty() {
            page_object(pdf, i64::from(page_num.0))
        } else {
            pdf::page_object_from_ir_ids(pdf, doc.page_objects(), page_num)
        };
        let Ok(page_obj) = page_obj else {
            continue;
        };
        let Some(resources) = inheritable_page_resources(pdf, page_obj) else {
            continue;
        };
        let Some(resources_dict) = resolved_dict(pdf, resources) else {
            continue;
        };
        let Ok(font_obj) = resources_dict.get(b"Font") else {
            continue;
        };
        if matches!(font_obj, Object::Null) {
            continue;
        }
        let Some(font_dict) = resolved_dict(pdf, font_obj) else {
            continue;
        };
        let mut page_map = FontWidthMap::new();
        for (refname, font_val) in font_dict.iter() {
            let Ok(key) = std::str::from_utf8(refname) else {
                continue;
            };
            let Some(&(expected_xref, widths)) = installed_by_key.get(key) else {
                continue;
            };
            let Some((resolved_font, Some(xref))) = resolve_object(pdf, font_val) else {
                continue;
            };
            if xref.1 == 0
                && i64::from(xref.0) == expected_xref
                && object_dict(resolved_font).is_some()
            {
                page_map.insert(key.to_owned(), Arc::clone(widths));
            }
        }
        if !page_map.is_empty() {
            out.insert(page_num, Arc::new(page_map));
        }
    }
    out
}

fn collect_font_ids(doc: &WriterIrDocument, only_debug_overlays: bool) -> HashSet<String> {
    let mut used = HashSet::new();
    let visit_style = |styles: &StylePool,
                       style_id: babeldoc_ir::StyleId,
                       is_debug: bool,
                       used: &mut HashSet<String>| {
        if only_debug_overlays && !is_debug {
            return;
        }
        if let Some(id) = styles.get(style_id).font_key.as_deref() {
            if !id.is_empty() {
                used.insert(id.to_owned());
            }
        }
    };
    for page in doc.pages() {
        let styles = page.styles();
        for ch in page.ungrouped_characters() {
            visit_style(styles, *ch.style(), *ch.is_debug_overlay(), &mut used);
        }
        for para in page.paragraphs() {
            for comp in para.content() {
                match comp {
                    WriterParagraphContent::RenderedCharacter { value } => {
                        visit_style(styles, *value.style(), *value.is_debug_overlay(), &mut used);
                    }
                    WriterParagraphContent::Formula { id } => {
                        if only_debug_overlays && let Some(formula) = page.formulas().try_get(*id) {
                            for ch in &formula.characters {
                                visit_style(styles, *ch.style(), *ch.is_debug_overlay(), &mut used);
                            }
                        }
                    }
                }
            }
        }
        for label in page.debug_labels() {
            for ch in label.rendered_characters() {
                visit_style(styles, *ch.style(), *ch.is_debug_overlay(), &mut used);
            }
        }
    }
    used
}

/// The formula-only blind spot is intentional 0.6.4 behavior.
pub fn used_font_ids(doc: &WriterIrDocument) -> HashSet<String> {
    babeldoc_ir::known_wrong!(
        id = "H54",
        stage = "Writer",
        summary = "used_font_ids scans ungrouped_characters, paragraphs (RenderedCharacter), and debug_labels (rendered_characters), intentionally skipping Formula.characters while drawing renders Formula.characters",
        stage2_note = "Decide whether formulas can introduce new target fonts in M4",
    );
    collect_font_ids(doc, false)
}

/// Collect only font IDs actually emitted by `build_debug_stream` (`is_debug_overlay` characters).
pub fn debug_used_font_ids(doc: &WriterIrDocument) -> HashSet<String> {
    collect_font_ids(doc, true)
}

fn tounicode(map: &std::collections::BTreeMap<u32, u32>) -> Vec<u8> {
    let mut text = String::from(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CIDSystemInfo <</Registry(Adobe)/Ordering(UCS)/Supplement 0>> def\n/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n",
    );
    // Use MuPDF's hexadecimal scalar representation, including its >FFFF
    // destinations. Do not introduce a UTF-16 normalization in the port.
    let entries: Vec<_> = map.iter().map(|(&g, &u)| (g, u)).collect();
    let mut ranges = vec![];
    let mut chars = vec![];
    let mut i = 0;
    while i < entries.len() {
        let (first, code) = entries[i];
        let mut j = i + 1;
        while j < entries.len()
            && entries[j].0 == entries[j - 1].0 + 1
            && entries[j].1 == entries[j - 1].1 + 1
            && entries[j].0 >> 8 == first >> 8
        {
            j += 1;
        }
        if j > i + 1 {
            ranges.push((first, entries[j - 1].0, code));
        } else {
            chars.push((first, code));
        }
        i = j;
    }
    // MuPDF's range vs char split is observable for its >FFFF hex values:
    // identical integer maps in different operators can extract differently.
    for chunk in ranges.chunks(100) {
        text.push_str(&format!("{} beginbfrange\n", chunk.len()));
        for (first, last, code) in chunk {
            text.push_str(&format!("<{first:04x}> <{last:04x}> <{code:04x}>\n"));
        }
        text.push_str("endbfrange\n");
    }
    for chunk in chars.chunks(100) {
        text.push_str(&format!("{} beginbfchar\n", chunk.len()));
        for (gid, code) in chunk {
            text.push_str(&format!("<{gid:04x}> <{code:04x}>\n"));
        }
        text.push_str("endbfchar\n");
    }
    text.push_str("endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
    text.into_bytes()
}

/// Collect per-font-path GID -> scalar mappings from actually emitted `RenderedGlyph`s.
fn collect_emitted_unicode_overrides(
    doc: &WriterIrDocument,
    assets: &[&FontAsset<'_>],
    include_debug_labels: bool,
) -> HashMap<std::path::PathBuf, BTreeMap<u32, u32>> {
    let mut path_by_font_id: HashMap<&str, &std::path::Path> = HashMap::with_capacity(assets.len());
    for asset in assets {
        path_by_font_id
            .entry(asset.id)
            .or_insert_with(|| asset.face.path());
    }
    let mut by_path: HashMap<std::path::PathBuf, BTreeMap<u32, u32>> = HashMap::new();
    let mut record = |styles: &StylePool, ch: &WriterCharacter| {
        let WriterCharacterPayload::RenderedGlyph {
            gid, char_unicode, ..
        } = ch.payload()
        else {
            return;
        };
        let Ok(gid) = u32::try_from(*gid) else {
            return;
        };
        if gid == 0 {
            return;
        }
        let mut chars = char_unicode.chars();
        let (Some(scalar), None) = (chars.next(), chars.next()) else {
            return;
        };
        if scalar == '\n' || scalar == '\r' || scalar == '\0' {
            return;
        }
        let Some(font_id) = styles
            .get(*ch.style())
            .font_key
            .as_deref()
            .filter(|id| !id.is_empty())
        else {
            return;
        };
        let Some(&path) = path_by_font_id.get(font_id) else {
            return;
        };
        let code = scalar as u32;
        let map = if let Some(existing) = by_path.get_mut(path) {
            existing
        } else {
            by_path.entry(path.to_path_buf()).or_default()
        };
        map.entry(gid)
            .and_modify(|current| *current = prefer_canonical_codepoint(*current, code))
            .or_insert(code);
    };
    for page in doc.pages() {
        let styles = page.styles();
        for ch in page.ungrouped_characters() {
            record(styles, ch);
        }
        for para in page.paragraphs() {
            for comp in para.content() {
                match comp {
                    WriterParagraphContent::RenderedCharacter { value } => {
                        record(styles, value);
                    }
                    WriterParagraphContent::Formula { .. } => {}
                }
            }
        }
        if include_debug_labels {
            for label in page.debug_labels() {
                for ch in label.rendered_characters() {
                    record(styles, ch);
                }
            }
        }
    }
    by_path
}

/// Construct the six Type0 / Identity-H objects. Resource installation is a
/// separate serial step so this constructor also serves the 34-font unit oracle.
pub fn embed_font(pdf: &mut Document, asset: &FontAsset<'_>) -> Result<ObjectId> {
    embed_font_with_overrides(pdf, asset, None).map(|(id, _)| id)
}

fn embed_font_with_overrides(
    pdf: &mut Document,
    asset: &FontAsset<'_>,
    emitted_overrides: Option<&BTreeMap<u32, u32>>,
) -> Result<(ObjectId, Arc<[i64]>)> {
    asset
        .face
        .pdf_font_flags()
        .map_err(|e| WriterError::Invalid(e.to_string()))?;
    let mut data = asset
        .face
        .pdf_embedding()
        .map_err(|e| WriterError::Invalid(e.to_string()))?;
    if let Some(overrides) = emitted_overrides {
        for (&gid, &code) in overrides {
            data.unicode.insert(gid, code);
        }
    }
    let widths_arc: Arc<[i64]> = data.widths.clone().into();
    let id = pdf.new_object_id();
    let unicode = pdf.add_object(Stream::new(Dictionary::new(), tounicode(&data.unicode)));
    let file = pdf.add_object(Stream::new(
        dictionary! {"Length1"=>data.data.len() as i64},
        data.data.to_vec(),
    ));
    let descriptor = pdf.add_object(dictionary! {
        "Type"=>"FontDescriptor", "FontName"=>Object::Name(asset.metadata.font_name.as_bytes().to_vec()),
        "FontBBox"=>Object::Array(data.bbox.iter().map(|v| Object::Real(*v)).collect()),
        "ItalicAngle"=>0, "Ascent"=>asset.metadata.ascent as i64,
        "Descent"=>asset.metadata.descent as i64, "StemV"=>80, "Flags"=>32,
        "FontFile2"=>file,
    });
    let widths = pdf.add_object(Object::Array(vec![
        0.into(),
        Object::Array(data.widths.into_iter().map(Object::Integer).collect()),
    ]));
    let descendant = pdf.add_object(dictionary! {
        "Type"=>"Font", "Subtype"=>"CIDFontType2",
        "CIDSystemInfo"=>dictionary!{"Registry"=>Object::string_literal("Adobe"),"Ordering"=>Object::string_literal("Identity"),"Supplement"=>0},
        "BaseFont"=>Object::Name(data.postscript_name.into_bytes()),"FontDescriptor"=>descriptor,"W"=>widths,
    });
    pdf.objects.insert(id,Object::Dictionary(dictionary! {
        "Type"=>"Font", "Subtype"=>"Type0","BaseFont"=>Object::Name(asset.metadata.font_name.as_bytes().to_vec()),
        "Encoding"=>"Identity-H","ToUnicode"=>unicode,"DescendantFonts"=>vec![Object::Reference(descendant)],
    }));
    Ok((id, widths_arc))
}

fn resource_owner(pdf: &Document, mut page: ObjectId, page0: ObjectId) -> Result<ObjectId> {
    let mut seen = HashSet::new();
    while seen.insert(page) {
        let object = pdf::dict(pdf.get_object(page)?)?;
        if object
            .get(b"Resources")
            .is_ok_and(|v| !matches!(v, Object::Null))
        {
            return Ok(page);
        }
        match object.get(b"Parent") {
            Ok(Object::Reference(parent)) => page = *parent,
            _ => return Ok(page0),
        }
    }
    Err(WriterError::Invalid("cyclic page tree".into()))
}
fn existing_page_font<'a>(id: &str, page_fonts: &'a [PageFontRef]) -> Option<&'a PageFontRef> {
    let refname = id.strip_prefix('/').unwrap_or(id);
    page_fonts.iter().find(|font| font.refname == refname)
}
fn insert_page0(
    pdf: &mut Document,
    asset: &FontAsset<'_>,
    emitted_overrides: Option<&BTreeMap<u32, u32>>,
    cached: &mut HashMap<std::path::PathBuf, (i64, Arc<[i64]>)>,
    page_fonts: &[PageFontRef],
    page0: ObjectId,
) -> Result<(i64, Option<Arc<[i64]>>)> {
    // PyMuPDF Page.insert_font strips one optional leading slash before
    // CheckFont compares the name against Page.get_fonts()[i][4]. Keep the
    // supplied order so duplicate refnames retain first-match behavior.
    babeldoc_ir::known_wrong!(
        id = "H53",
        stage = "Writer",
        summary = "Reuses existing page-0 font xref solely on refname string match without verifying font bytes, while writing new asset metadata into FontResource",
        stage2_note = "Disambiguate font refnames or verify font identity before reusing xref",
    );
    if let Some(font) = existing_page_font(asset.id, page_fonts) {
        if font.xref_id == 0 {
            return Err(WriterError::Invalid("xref is not a font".into()));
        }
        return Ok((font.xref_id, None));
    }

    let owner = resource_owner(pdf, page0, page0)?;
    let (target, prefix): (ObjectId, Vec<&[u8]>) = match pdf::path(pdf, owner, &[b"Resources"]) {
        Ok(Object::Reference(r)) => (*r, vec![]),
        _ => (owner, vec![b"Resources"]),
    };
    let mut keys = prefix.clone();
    keys.push(b"Font");
    let (target, mut keys) = match pdf::path(pdf, target, &keys) {
        Ok(Object::Reference(r)) => (*r, vec![]),
        _ => (target, keys),
    };
    keys.push(asset.id.as_bytes());
    let (xref_id, embedded_widths) = if let Some((id, widths)) = cached.get(asset.face.path()) {
        (*id, Arc::clone(widths))
    } else {
        let (id, widths) = embed_font_with_overrides(pdf, asset, emitted_overrides)?;
        let xref_id = i64::from(id.0);
        cached.insert(asset.face.path().to_owned(), (xref_id, Arc::clone(&widths)));
        (xref_id, widths)
    };
    pdf::set_direct(pdf, target, &keys, Object::Reference((xref_id as u32, 0)))?;
    Ok((xref_id, Some(embedded_widths)))
}

/// Caller supplies assets in Python's normal/script/fallback/base order,
/// deduplicated by resource ID. Progress is synchronous and does not fix any
/// callback bridge or handle lifetime policy.
///
/// Reads original Page 0 from `doc.page_objects()` (`A5`).
pub fn add_fonts(
    pdf: &mut Document,
    doc: &mut WriterIrDocument,
    assets: &[FontAsset<'_>],
    advance: impl FnMut(u64) -> Result<()>,
) -> Result<FontInstallResult> {
    let used = used_font_ids(doc);
    add_fonts_with_used_ids(pdf, doc, assets, &used, advance)
}

/// Install fonts using pre-collected used font IDs and `doc.page_objects()` (`A5`).
pub fn add_fonts_with_used_ids(
    pdf: &mut Document,
    doc: &mut WriterIrDocument,
    assets: &[FontAsset<'_>],
    used: &HashSet<String>,
    advance: impl FnMut(u64) -> Result<()>,
) -> Result<FontInstallResult> {
    add_fonts_with_used_ids_and_debug(pdf, doc, assets, used, false, advance)
}

/// Install fonts using pre-collected used font IDs, `doc.page_objects()` (`A5`),
/// and an explicit debug-label visibility flag matching rendering options.
pub fn add_fonts_with_used_ids_and_debug(
    pdf: &mut Document,
    doc: &mut WriterIrDocument,
    assets: &[FontAsset<'_>],
    used: &HashSet<String>,
    include_debug_labels: bool,
    advance: impl FnMut(u64) -> Result<()>,
) -> Result<FontInstallResult> {
    let page0 = if doc.page_objects().is_empty() {
        page_object(pdf, 0)?
    } else {
        pdf::page_object_from_ir_ids(pdf, doc.page_objects(), PageNumber(0))?
    };
    add_fonts_with_used_ids_at_page0(pdf, doc, assets, used, page0, include_debug_labels, advance)
}

/// Production font registration keyed by an explicit parser-selected full-document
/// page map. Page 0 remains full-document ordinal zero even when its page is
/// absent from the translated IR subset.
pub fn add_fonts_with_used_ids_from_page_objects(
    pdf: &mut Document,
    doc: &mut WriterIrDocument,
    assets: &[FontAsset<'_>],
    used: &HashSet<String>,
    page_objects: &pdf::PageObjectMap,
    advance: impl FnMut(u64) -> Result<()>,
) -> Result<FontInstallResult> {
    let page0 = page_object_with_map(pdf, page_objects, 0)?;
    add_fonts_with_used_ids_at_page0(pdf, doc, assets, used, page0, false, advance)
}

fn add_fonts_with_used_ids_at_page0(
    pdf: &mut Document,
    doc: &mut WriterIrDocument,
    assets: &[FontAsset<'_>],
    used: &HashSet<String>,
    page0: ObjectId,
    include_debug_labels: bool,
    mut advance: impl FnMut(u64) -> Result<()>,
) -> Result<FontInstallResult> {
    let assets: Vec<_> = assets.iter().filter(|a| used.contains(a.id)).collect();
    let page_count = doc.pages().len();
    let initial = pdf.max_id;
    let total = u64::from(initial) + 2 * assets.len() as u64 + page_count as u64;
    let mut result = FontInstallResult {
        total,
        installed: vec![],
    };
    if page_count == 0 {
        advance(total)?;
        return Ok(result);
    }
    let page_fonts = page0_font_refs_at(pdf, page0)?;
    let emitted_by_path = collect_emitted_unicode_overrides(doc, &assets, include_debug_labels);
    let mut cached = HashMap::new();
    for asset in &assets {
        let overrides = emitted_by_path.get(asset.face.path());
        let (xref_id, embedded_widths) =
            insert_page0(pdf, asset, overrides, &mut cached, &page_fonts, page0)?;
        result.installed.push(InstalledFont {
            font_id: asset.id.into(),
            xref_id,
            embedded_widths,
        });
        advance(1)?;
    }
    for number in 1..=initial {
        advance(1)?;
        let Ok(mut target) = pdf::xref(pdf, i64::from(number)) else {
            continue;
        };
        for prefix in [true, false] {
            let keys: Vec<&[u8]> = if prefix {
                vec![b"Resources", b"Font"]
            } else {
                vec![b"Font"]
            };
            // The Python try block includes every font in this one path.
            let update = || -> Result<()> {
                let found = pdf::path(pdf, target, &keys)?;
                let mut key_prefix = keys;
                if let Object::Reference(id) = found {
                    if id.1 != 0 {
                        return Err(WriterError::Invalid(
                            "font ref generation is not zero".into(),
                        ));
                    }
                    target = *id;
                    key_prefix.clear();
                }
                if pdf::dict(pdf::path(pdf, target, &key_prefix)?).is_err() {
                    return Ok(());
                }
                for installed in &result.installed {
                    let mut key = key_prefix.clone();
                    key.push(installed.font_id.as_bytes());
                    if pdf::path(pdf, target, &key).map_or(true, |v| matches!(v, Object::Null)) {
                        pdf::set_direct(
                            pdf,
                            target,
                            &key,
                            Object::Reference((installed.xref_id as u32, 0)),
                        )?;
                    }
                }
                Ok(())
            };
            let _ = update();
        }
    }
    babeldoc_ir::known_wrong!(
        id = "H49",
        stage = "Writer",
        summary = "Appends installed FontResource entries into doc.fonts and page/xobject FontId lists in place without rollback on whole-write retry",
        stage2_note = "Keep Writer font installation idempotent or separate from IR document mutation on retry",
    );
    let mut installed_ids = Vec::with_capacity(assets.len());
    for (asset, installed) in assets.iter().zip(&result.installed) {
        let metadata = asset.metadata;
        let flags = asset
            .face
            .pdf_font_flags()
            .map_err(|e| WriterError::Invalid(e.to_string()))?;
        let font_id = FontId(doc.fonts().len());
        let pushed = doc.fonts_mut().push(FontResource {
            id: font_id,
            source_key: asset.id.into(),
            name: asset.id.into(),
            encoding_length: metadata.encoding_length,
            font_subtype: None,
            type3_em_height: None,
            style_flags: FontStyleFlags {
                bold: Some(flags.bold),
                italic: Some(flags.italic),
                monospace: Some(flags.monospace),
                serif: Some(flags.serif),
            },
            xref_id: Some(installed.xref_id),
        });
        debug_assert_eq!(pushed, font_id);
        installed_ids.push(pushed);
        advance(1)?;
    }
    for page in doc.pages_mut() {
        page.fonts_mut().extend(installed_ids.iter().copied());
        for xobj in page.xobjects_mut() {
            xobj.fonts_mut().extend(installed_ids.iter().copied());
        }
        advance(1)?;
    }
    Ok(result)
}

