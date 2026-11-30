use crate::{
    AvailableFonts, FormOutput, PageOutput, Result, WriterError, rewrite_do_names,
    scan_passthrough_names_bytes_strict,
};
use babeldoc_ir::{PageNumber, PageObjectId, WriterIrDocument, WriterIrPage, XobjId};
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

fn hash_binds(binds: &[(String, ObjectId)]) -> u64 {
    let mut h = DefaultHasher::new();
    binds.hash(&mut h);
    h.finish()
}

/// Parser-selected source-page objects in full-document ordinal order.
///
/// This is runtime writer metadata, not IR. It deliberately has no serde
/// implementation so callers cannot accidentally add it to an IR artifact.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PageObjectMap {
    ids: Vec<ObjectId>,
}

impl PageObjectMap {
    pub fn new(ids: Vec<ObjectId>) -> Self {
        Self { ids }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// Page lookup for production writing. Missing sidecar data and missing source
/// objects are fatal so writer cannot silently select a different page tree.
pub fn page_object_with_map(
    doc: &Document,
    page_objects: &PageObjectMap,
    number: i64,
) -> Result<ObjectId> {
    if page_objects.is_empty() {
        return Err(WriterError::Invalid("page object map is empty".into()));
    }
    let index =
        usize::try_from(number).map_err(|_| WriterError::Invalid("invalid page index".into()))?;
    let id = page_objects.ids.get(index).copied().ok_or_else(|| {
        WriterError::Invalid(format!(
            "page {number} out of range for page object map (len {})",
            page_objects.len()
        ))
    })?;
    if !doc.objects.contains_key(&id) {
        return Err(WriterError::Invalid(format!(
            "page {number} object {id:?} missing from writer PDF"
        )));
    }
    Ok(id)
}

/// Page lookup from `IrDocument::page_objects` (`A5`). Missing maps and missing
/// source objects are fatal so writer cannot silently select a different page tree.
pub fn page_object_from_ir_ids(
    doc: &Document,
    page_objects: &[PageObjectId],
    number: PageNumber,
) -> Result<ObjectId> {
    if page_objects.is_empty() {
        return Err(WriterError::Invalid("page object map is empty".into()));
    }
    let index = number.0 as usize;
    let target = page_objects.get(index).copied().ok_or_else(|| {
        WriterError::Invalid(format!(
            "page {} out of range for page object map (len {})",
            number.0,
            page_objects.len()
        ))
    })?;
    doc.objects
        .range((target.0, 0)..=(target.0, u16::MAX))
        .next()
        .map(|(id, _)| *id)
        .ok_or_else(|| {
            WriterError::Invalid(format!(
                "page {} object ({}, 0) missing from writer PDF",
                number.0, target.0
            ))
        })
}

/// Source-page discovery retained only for the frozen `writer_probe`.
///
/// Production bridge entries must carry parser page objects and use
/// [`page_object_with_map`] or another `*_with_page_objects` writer entry.
#[doc(hidden)]
pub fn legacy_page_objects(doc: &Document) -> PageObjectMap {
    PageObjectMap::new(doc.get_pages().into_values().collect())
}

#[derive(Debug, Default)]
pub struct ApplyCounts {
    pub gs_added: usize,
    pub sh_added: usize,
    pub form_failures: Vec<(i64, String)>,
}
/// Standalone convenience helper.
///
/// Production writers use [`page_object_with_map`].
pub fn page_object(doc: &Document, number: i64) -> Result<ObjectId> {
    let n =
        u32::try_from(number + 1).map_err(|_| WriterError::Invalid("invalid page index".into()))?;
    doc.get_pages()
        .get(&n)
        .copied()
        .ok_or_else(|| WriterError::Invalid(format!("page {number} missing")))
}
pub(crate) fn xref(doc: &Document, number: i64) -> Result<ObjectId> {
    let n = u32::try_from(number).map_err(|_| WriterError::Invalid("invalid xref".into()))?;
    doc.objects
        .keys()
        .find(|(id, _)| *id == n)
        .copied()
        .ok_or_else(|| WriterError::Invalid(format!("xref {number} missing")))
}
pub(crate) fn dict(o: &Object) -> Result<&Dictionary> {
    match o {
        Object::Stream(s) => Ok(&s.dict),
        _ => Ok(o.as_dict()?),
    }
}
fn dict_mut(o: &mut Object) -> Result<&mut Dictionary> {
    match o {
        Object::Stream(s) => Ok(&mut s.dict),
        _ => Ok(o.as_dict_mut()?),
    }
}
fn deref<'a>(doc: &'a Document, o: &'a Object) -> Result<&'a Object> {
    match o {
        Object::Reference(id) => Ok(doc.get_object(*id)?),
        _ => Ok(o),
    }
}
pub(crate) fn path<'a>(doc: &'a Document, id: ObjectId, keys: &[&[u8]]) -> Result<&'a Object> {
    let mut o = doc.get_object(id)?;
    for key in keys {
        o = dict(deref(doc, o)?)?.get(key)?;
    }
    Ok(o)
}
/// Resources are read from the object's own dictionary without page-tree inheritance.
pub fn available_font_names(doc: &Document, id: ObjectId) -> BTreeSet<String> {
    babeldoc_ir::known_wrong!(
        id = "H49",
        stage = "Writer",
        summary = "Reads object-local /Resources/Font without page-tree Parent inheritance during retry font check",
        stage2_note = "Resolve inherited page /Resources/Font or avoid silent character drop in M4",
    );
    let read = || -> Result<BTreeSet<String>> {
        let fonts = deref(doc, path(doc, id, &[b"Resources", b"Font"])?)?;
        Ok(dict(fonts)?
            .iter()
            .map(|(k, _)| String::from_utf8_lossy(k).into_owned())
            .collect())
    };
    read().unwrap_or_default()
}
/// Standalone convenience entry.
///
/// Production bridge writing uses [`available_fonts_with_ir`] or [`available_fonts_for_writer_page`].
pub fn available_fonts(doc: &Document, output: &PageOutput) -> Result<AvailableFonts> {
    let page = available_font_names(doc, page_object(doc, i64::from(output.page_number.0))?);
    Ok(available_fonts_at(doc, output, page))
}
pub fn available_fonts_with_page_objects(
    doc: &Document,
    output: &PageOutput,
    page_objects: &PageObjectMap,
) -> Result<AvailableFonts> {
    let page = available_font_names(
        doc,
        page_object_with_map(doc, page_objects, i64::from(output.page_number.0))?,
    );
    Ok(available_fonts_at(doc, output, page))
}
pub fn available_fonts_with_ir(
    doc: &Document,
    output: &PageOutput,
    page_objects: &[PageObjectId],
) -> Result<AvailableFonts> {
    let page = available_font_names(
        doc,
        page_object_from_ir_ids(doc, page_objects, output.page_number)?,
    );
    Ok(available_fonts_at(doc, output, page))
}
pub fn available_fonts_for_writer_page(
    doc: &Document,
    ir_doc: &WriterIrDocument,
    ir_page: &WriterIrPage,
) -> Result<AvailableFonts> {
    let page = available_font_names(
        doc,
        page_object_from_ir_ids(doc, ir_doc.page_objects(), *ir_page.page_number())?,
    );
    let forms = ir_page
        .xobjects()
        .iter()
        .map(|x| FormOutput {
            xobj_id: *x.xobj_id(),
            xref_id: *x.xref_id(),
            ..Default::default()
        })
        .collect();
    let empty = PageOutput {
        page_number: *ir_page.page_number(),
        forms,
        ..Default::default()
    };
    Ok(available_fonts_at(doc, &empty, page))
}
fn available_fonts_at(
    doc: &Document,
    output: &PageOutput,
    page: BTreeSet<String>,
) -> AvailableFonts {
    let mut forms = std::collections::HashMap::new();
    for f in &output.forms {
        let mut names = page.clone();
        if let Ok(id) = xref(doc, i64::from(f.xref_id.0)) {
            names.extend(available_font_names(doc, id));
        }
        forms.insert(f.xobj_id, names);
    }
    AvailableFonts { page, forms }
}
pub fn replace_stream(doc: &mut Document, id: ObjectId, bytes: Vec<u8>) -> Result<()> {
    let object = doc.get_object_mut(id)?;
    let stream = match object {
        Object::Stream(s) => {
            s.set_plain_content(bytes);
            s
        }
        Object::Dictionary(d) => {
            let mut s = Stream::new(d.clone(), bytes);
            s.dict.remove(b"Filter");
            s.dict.remove(b"DecodeParms");
            *object = Object::from(s);
            object.as_stream_mut()?
        }
        _ => {
            return Err(WriterError::Invalid(
                "update_stream requires dictionary".into(),
            ));
        }
    };
    stream.compress()?;
    Ok(())
}
/// Resource reads cross references, writes deliberately reject intermediate references.
pub(crate) fn set_direct(
    doc: &mut Document,
    id: ObjectId,
    keys: &[&[u8]],
    value: Object,
) -> Result<()> {
    fn write(o: &mut Object, keys: &[&[u8]], value: Object) -> Result<()> {
        let d = dict_mut(o)?;
        if keys.len() == 1 {
            d.set(keys[0], value);
            return Ok(());
        }
        if d.get(keys[0]).is_err() || matches!(d.get(keys[0]), Ok(Object::Null)) {
            d.set(keys[0], Dictionary::new());
        }
        let child = d.get_mut(keys[0])?;
        if matches!(child, Object::Reference(_)) {
            return Err(WriterError::Invalid("path has indirects".into()));
        }
        // MuPDF replaces non-dictionary intermediates (including names) while
        // creating a nested key. Keep the special rejection for references.
        if !matches!(child, Object::Dictionary(_) | Object::Stream(_)) {
            *child = Object::Dictionary(Dictionary::new());
        }
        write(child, &keys[1..], value)
    }
    write(doc.get_object_mut(id)?, keys, value)
}

fn find_inherited_resources<'a>(doc: &'a Document, id: ObjectId) -> Option<&'a Object> {
    let mut cur = id;
    let mut visited = HashSet::new();
    for _ in 0..64 {
        if !visited.insert(cur) {
            break;
        }
        let Ok(obj) = doc.get_object(cur) else {
            break;
        };
        let Ok(d) = dict(obj) else {
            break;
        };
        if let Ok(res) = d.get(b"Resources") {
            if !matches!(res, Object::Null) {
                return Some(res);
            }
        }
        let Ok(Object::Reference(parent_id)) = d.get(b"Parent") else {
            break;
        };
        cur = *parent_id;
    }
    None
}

fn resolve_resource_entry<'a>(
    doc: &'a Document,
    id: ObjectId,
    kind: &[u8],
    name: &[u8],
) -> Option<&'a Object> {
    let res = find_inherited_resources(doc, id)?;
    let res_dict = dict(deref(doc, res).ok()?).ok()?;
    let kind_obj = res_dict.get(kind).ok().filter(|v| !matches!(v, Object::Null))?;
    let kind_dict = dict(deref(doc, kind_obj).ok()?).ok()?;
    kind_dict.get(name).ok().filter(|v| !matches!(v, Object::Null))
}

fn materialize_inherited_resources(doc: &mut Document, id: ObjectId) -> Result<()> {
    let has_local_res = dict(doc.get_object(id)?)?
        .get(b"Resources")
        .is_ok_and(|v| !matches!(v, Object::Null));
    if has_local_res {
        return Ok(());
    }
    let Some(anc_res) = find_inherited_resources(doc, id).cloned() else {
        return Ok(());
    };
    let resolved = match anc_res {
        Object::Reference(r) => doc.get_object(r)?.clone(),
        other => other,
    };
    if let Object::Dictionary(res_dict) = resolved {
        dict_mut(doc.get_object_mut(id)?)?.set(b"Resources", Object::Dictionary(res_dict));
    }
    Ok(())
}

fn set_resource(
    doc: &mut Document,
    id: ObjectId,
    kind: &[u8],
    name: &[u8],
    value: Object,
) -> Result<()> {
    materialize_inherited_resources(doc, id)?;
    match set_direct(doc, id, &[b"Resources", kind, name], value.clone()) {
        Ok(()) => return Ok(()),
        Err(e) if !e.to_string().contains("has indirects") => return Err(e),
        Err(_) => (),
    }
    match path(doc, id, &[b"Resources"])? {
        Object::Reference(resources) => {
            let resources = *resources;
            if resources.1 != 0 {
                return Err(WriterError::Invalid("path has indirects".into()));
            }
            match path(doc, resources, &[kind]) {
                Ok(Object::Reference(k)) if k.1 == 0 => set_direct(doc, *k, &[name], value),
                Ok(Object::Reference(_)) => Err(WriterError::Invalid("path has indirects".into())),
                _ => set_direct(doc, resources, &[kind, name], value),
            }
        }
        Object::Dictionary(_) => match path(doc, id, &[b"Resources", kind]) {
            Ok(Object::Reference(k)) if k.1 == 0 => set_direct(doc, *k, &[name], value),
            _ => Err(WriterError::Invalid("path has indirects".into())),
        },
        _ => Err(WriterError::Invalid("path has indirects".into())),
    }
}

fn ensure_resource_names(
    doc: &mut Document,
    id: ObjectId,
    names: &BTreeSet<String>,
    candidates: &[ObjectId],
    kind: &[u8],
    count: &mut usize,
) -> Result<()> {
    for raw_name in names {
        let name = raw_name.as_bytes();
        if resolve_resource_entry(doc, id, kind, name).is_some() {
            continue;
        }
        let found = candidates.iter().find_map(|c| {
            resolve_resource_entry(doc, *c, kind, name).cloned()
        });
        if let Some(value) = found {
            set_resource(doc, id, kind, name, value)?;
            *count += 1;
        }
    }
    Ok(())
}

fn dict_has_resource(clean_dict: &Dictionary, kind: &[u8], name: &[u8]) -> bool {
    clean_dict
        .get(b"Resources")
        .ok()
        .and_then(|o| o.as_dict().ok())
        .and_then(|r| r.get(kind).ok())
        .and_then(|o| o.as_dict().ok())
        .and_then(|k| k.get(name).ok())
        .is_some_and(|v| !matches!(v, Object::Null))
}

fn resolve_supplemented_resources(
    doc: &Document,
    clean_dict: &Dictionary,
    names: &BTreeSet<String>,
    candidates: &[ObjectId],
    kind: &[u8],
) -> Vec<(String, Object)> {
    let mut out = Vec::new();
    for raw_name in names {
        if dict_has_resource(clean_dict, kind, raw_name.as_bytes()) {
            continue;
        }
        if let Some(value) = candidates
            .iter()
            .find_map(|&c| resolve_resource_entry(doc, c, kind, raw_name.as_bytes()).cloned())
        {
            out.push((raw_name.clone(), value));
        }
    }
    out
}

#[derive(Debug, Clone)]
struct FormVariant {
    id: ObjectId,
    xobj_binds: Vec<(String, ObjectId)>,
    supp_extgstates: Vec<(String, Object)>,
    supp_shadings: Vec<(String, Object)>,
    canonical_alias: Option<String>,
}

/// Tracks Form XObject stream writes across pages to fix `R6`:
/// the first variant reuses the source XObject in place, subsequent identical
/// variants reuse without cloning, and divergent variants clone from the clean
/// pre-write Form snapshot and rebind the caller's `/XObject` + `Do`.
#[derive(Debug, Default)]
pub struct FormWriteTracker {
    clean_dicts: HashMap<ObjectId, Dictionary>,
    variants: Vec<FormVariant>,
    variant_index: HashMap<(ObjectId, u64, usize, u64), Vec<usize>>,
    seen_orig_ids: HashSet<ObjectId>,
    next_alias_seq: usize,
}

fn is_alias_compatible(
    doc: &Document,
    caller: ObjectId,
    pending_binds: Option<&[(String, ObjectId)]>,
    alias: &str,
    target_id: ObjectId,
) -> bool {
    if let Some(binds) = pending_binds {
        if binds
            .iter()
            .any(|(name, oid)| name == alias && *oid != target_id)
        {
            return false;
        }
    }
    match resolve_resource_entry(doc, caller, b"XObject", alias.as_bytes()) {
        None => true,
        Some(Object::Reference(oid)) => *oid == target_id,
        Some(_) => false,
    }
}

impl FormWriteTracker {
    fn next_alias(
        &mut self,
        doc: &Document,
        caller: ObjectId,
        pending_binds: Option<&[(String, ObjectId)]>,
        base: &str,
        target_id: ObjectId,
    ) -> String {
        loop {
            self.next_alias_seq += 1;
            let cand = format!("{base}__r6_c{}", self.next_alias_seq);
            if is_alias_compatible(doc, caller, pending_binds, &cand, target_id) {
                return cand;
            }
        }
    }
}

fn snapshot_clean_form_dict(doc: &Document, orig_id: ObjectId) -> Result<Dictionary> {
    let mut clean_dict = dict(doc.get_object(orig_id)?)?.clone();
    clean_dict.remove(b"Filter");
    clean_dict.remove(b"DecodeParms");
    clean_dict.remove(b"Length");
    let res_obj = clean_dict
        .get(b"Resources")
        .ok()
        .filter(|v| !matches!(v, Object::Null))
        .cloned();
    if let Some(res_obj) = res_obj {
        let resolved = match res_obj {
            Object::Reference(res_id) => doc.get_object(res_id)?.clone(),
            other => other,
        };
        if let Object::Dictionary(mut res_dict) = resolved {
            for key in [b"XObject".as_slice(), b"ExtGState".as_slice(), b"Shading".as_slice()] {
                if let Ok(Object::Reference(sub_id)) = res_dict.get(key) {
                    if let Some(sub_dict) = doc.get_object(*sub_id).ok().and_then(|o| dict(o).ok()) {
                        res_dict.set(key, Object::Dictionary(sub_dict.clone()));
                    }
                }
            }
            clean_dict.set("Resources", Object::Dictionary(res_dict));
        }
    }
    Ok(clean_dict)
}

fn isolate_form_resources_if_indirect(
    doc: &mut Document,
    target_id: ObjectId,
    clean_dict: &Dictionary,
) -> Result<()> {
    let has_indirect = {
        let d = dict(doc.get_object(target_id)?)?;
        match d.get(b"Resources") {
            Ok(Object::Reference(_)) => true,
            Ok(Object::Dictionary(res_d)) => [b"XObject".as_slice(), b"ExtGState".as_slice(), b"Shading".as_slice()]
                .iter()
                .any(|k| matches!(res_d.get(k), Ok(Object::Reference(_)))),
            _ => false,
        }
    };
    if has_indirect {
        if let Ok(clean_res) = clean_dict.get(b"Resources") {
            dict_mut(doc.get_object_mut(target_id)?)?.set("Resources", clean_res.clone());
        }
    }
    Ok(())
}

fn clone_form_object(doc: &mut Document, clean_dict: &Dictionary) -> Result<ObjectId> {
    let new_dict = clean_dict.clone();
    Ok(doc.add_object(Stream::new(new_dict, Vec::new())))
}

/// Apply one page. The caller must invoke this in IR page order; no parallel mutation.
///
/// Standalone convenience entry.
/// Production bridge writing uses [`apply_page_output_with_ir`] or [`apply_page_output_with_ir_tracked`].
pub fn apply_page_output(doc: &mut Document, output: &PageOutput) -> Result<ApplyCounts> {
    let mut tracker = FormWriteTracker::default();
    apply_page_output_tracked(doc, output, &mut tracker)
}
pub fn apply_page_output_tracked(
    doc: &mut Document,
    output: &PageOutput,
    tracker: &mut FormWriteTracker,
) -> Result<ApplyCounts> {
    let page = page_object(doc, i64::from(output.page_number.0))?;
    apply_page_output_at(doc, output, page, tracker, false)
}
pub fn apply_page_output_with_page_objects(
    doc: &mut Document,
    output: &PageOutput,
    page_objects: &PageObjectMap,
) -> Result<ApplyCounts> {
    let mut tracker = FormWriteTracker::default();
    apply_page_output_with_page_objects_tracked(doc, output, page_objects, &mut tracker)
}
pub fn apply_page_output_with_page_objects_tracked(
    doc: &mut Document,
    output: &PageOutput,
    page_objects: &PageObjectMap,
    tracker: &mut FormWriteTracker,
) -> Result<ApplyCounts> {
    let page = page_object_with_map(doc, page_objects, i64::from(output.page_number.0))?;
    apply_page_output_at(doc, output, page, tracker, false)
}
pub fn apply_page_output_with_ir(
    doc: &mut Document,
    output: &PageOutput,
    page_objects: &[PageObjectId],
) -> Result<ApplyCounts> {
    let mut tracker = FormWriteTracker::default();
    apply_page_output_with_ir_tracked(doc, output, page_objects, &mut tracker)
}
pub fn apply_page_output_with_ir_tracked(
    doc: &mut Document,
    output: &PageOutput,
    page_objects: &[PageObjectId],
    tracker: &mut FormWriteTracker,
) -> Result<ApplyCounts> {
    let page = page_object_from_ir_ids(doc, page_objects, output.page_number)?;
    apply_page_output_at(doc, output, page, tracker, true)
}
fn apply_page_output_at(
    doc: &mut Document,
    output: &PageOutput,
    page: ObjectId,
    tracker: &mut FormWriteTracker,
    prune_dead_resources: bool,
) -> Result<ApplyCounts> {
    let mut candidates = vec![page];
    // Invalid Form IDs remain skippable in the candidate search, as Python's getter errors are swallowed.
    candidates.extend(
        output
            .forms
            .iter()
            .filter_map(|f| xref(doc, i64::from(f.xref_id.0)).ok()),
    );
    let mut counts = ApplyCounts::default();
    babeldoc_ir::known_wrong!(
        id = "H52",
        stage = "Writer",
        summary = "Logs and swallows Form XObject stream update errors (form_failures) while proceeding to overwrite page Contents",
        stage2_note = "Surface or structure form stream failures explicitly in M4",
    );

    let mut work_forms: Vec<FormOutput> = output.forms.clone();
    let mut page_stream = output.stream.clone();
    let mut page_do_sites = output.do_sites.clone();

    let form_idx_by_id: HashMap<XobjId, usize> = work_forms
        .iter()
        .enumerate()
        .map(|(i, f)| (f.xobj_id, i))
        .collect();
    let depths: Vec<usize> = work_forms
        .iter()
        .map(|f| {
            let mut d = 0usize;
            let mut cur = f.parent_xobj_id;
            while let Some(pid) = cur {
                if d >= work_forms.len() {
                    break;
                }
                d += 1;
                cur = form_idx_by_id
                    .get(&pid)
                    .and_then(|&idx| work_forms[idx].parent_xobj_id);
            }
            d
        })
        .collect();
    let max_depth = depths.iter().copied().max().unwrap_or(0);

    let mut pending_do_renames: HashMap<Option<XobjId>, Vec<(XobjId, String)>> = HashMap::new();
    let mut pending_xobj_binds: HashMap<Option<XobjId>, Vec<(String, ObjectId)>> = HashMap::new();

    for depth in (0..=max_depth).rev() {
        for idx in 0..work_forms.len() {
            if depths[idx] != depth {
                continue;
            }
            let xobj_id = work_forms[idx].xobj_id;
            if let Some(renames) = pending_do_renames.remove(&Some(xobj_id)) {
                let f = &mut work_forms[idx];
                rewrite_do_names(&mut f.stream, &mut f.do_sites, &renames);
            }
            let form = &work_forms[idx];
            let mut sorted_binds = pending_xobj_binds
                .remove(&Some(xobj_id))
                .unwrap_or_default();
            sorted_binds.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            sorted_binds.dedup();

            let mut update = || -> Result<()> {
                let orig_id = xref(doc, i64::from(form.xref_id.0))?;
                if !tracker.clean_dicts.contains_key(&orig_id) {
                    let clean_dict = snapshot_clean_form_dict(doc, orig_id)?;
                    tracker.clean_dicts.insert(orig_id, clean_dict);
                }
                let clean_dict = tracker
                    .clean_dicts
                    .get(&orig_id)
                    .expect("inserted above")
                    .clone();
                let supp_extgstates = resolve_supplemented_resources(
                    doc,
                    &clean_dict,
                    &form.used_extgstates,
                    &candidates,
                    b"ExtGState",
                );
                let supp_shadings = resolve_supplemented_resources(
                    doc,
                    &clean_dict,
                    &form.used_shadings,
                    &candidates,
                    b"Shading",
                );

                let stream_hash = hash_bytes(&form.stream);
                let stream_len = form.stream.len();
                let binds_hash = hash_binds(&sorted_binds);
                let mut existing_match: Option<(usize, ObjectId)> = None;
                if let Some(bucket) = tracker.variant_index.get(&(
                    orig_id,
                    stream_hash,
                    stream_len,
                    binds_hash,
                )) {
                    for &v_idx in bucket {
                        let v = &tracker.variants[v_idx];
                        if v.xobj_binds == sorted_binds
                            && v.supp_extgstates == supp_extgstates
                            && v.supp_shadings == supp_shadings
                        {
                            let plain = doc
                                .get_object(v.id)?
                                .as_stream()?
                                .get_plain_content()?;
                            if plain == form.stream {
                                existing_match = Some((v_idx, v.id));
                                break;
                            }
                        }
                    }
                }

                let (target_id, matched_v_idx, needs_write) =
                    if let Some((v_idx, matched_id)) = existing_match {
                        (matched_id, Some(v_idx), false)
                    } else if !tracker.seen_orig_ids.contains(&orig_id) {
                        (orig_id, None, true)
                    } else {
                        let cloned_id = clone_form_object(doc, &clean_dict)?;
                        (cloned_id, None, true)
                    };

                if needs_write {
                    if target_id == orig_id
                        && (!supp_extgstates.is_empty()
                            || !supp_shadings.is_empty()
                            || !sorted_binds.is_empty())
                    {
                        isolate_form_resources_if_indirect(doc, orig_id, &clean_dict)?;
                    }
                    for (name, value) in &supp_extgstates {
                        set_resource(doc, target_id, b"ExtGState", name.as_bytes(), value.clone())?;
                        counts.gs_added += 1;
                    }
                    for (name, value) in &supp_shadings {
                        set_resource(doc, target_id, b"Shading", name.as_bytes(), value.clone())?;
                        counts.sh_added += 1;
                    }
                    for (bind_name, child_id) in &sorted_binds {
                        set_resource(
                            doc,
                            target_id,
                            b"XObject",
                            bind_name.as_bytes(),
                            Object::Reference(*child_id),
                        )?;
                    }
                    replace_stream(doc, target_id, form.stream.clone())?;
                }

                let mut chosen_canonical: Option<String> = None;
                if target_id != orig_id {
                    let caller_obj = match form.parent_xobj_id {
                        None => page,
                        Some(pxid) => form_idx_by_id
                            .get(&pxid)
                            .and_then(|&pidx| xref(doc, i64::from(work_forms[pidx].xref_id.0)).ok())
                            .unwrap_or(page),
                    };
                    let pending_for_caller = pending_xobj_binds
                        .get(&form.parent_xobj_id)
                        .map(Vec::as_slice);
                    let existing_canon = matched_v_idx
                        .and_then(|v_idx| tracker.variants[v_idx].canonical_alias.as_deref());
                    let alias = if let Some(canon) = existing_canon.filter(|c| {
                        is_alias_compatible(doc, caller_obj, pending_for_caller, c, target_id)
                    }) {
                        canon.to_owned()
                    } else if form.call_name != form.source_name
                        && !form.call_name.is_empty()
                        && is_alias_compatible(
                            doc,
                            caller_obj,
                            pending_for_caller,
                            &form.call_name,
                            target_id,
                        )
                    {
                        form.call_name.clone()
                    } else if !form.source_name.is_empty() {
                        tracker.next_alias(
                            doc,
                            caller_obj,
                            pending_for_caller,
                            &form.source_name,
                            target_id,
                        )
                    } else {
                        String::new()
                    };
                    if !alias.is_empty() {
                        chosen_canonical = Some(alias.clone());
                        if alias != form.call_name {
                            pending_do_renames
                                .entry(form.parent_xobj_id)
                                .or_default()
                                .push((form.xobj_id, alias.clone()));
                        }
                        pending_xobj_binds
                            .entry(form.parent_xobj_id)
                            .or_default()
                            .push((alias, target_id));
                    }
                } else if form.call_name != form.source_name && !form.call_name.is_empty() {
                    let caller_obj = match form.parent_xobj_id {
                        None => page,
                        Some(pxid) => form_idx_by_id
                            .get(&pxid)
                            .and_then(|&pidx| xref(doc, i64::from(work_forms[pidx].xref_id.0)).ok())
                            .unwrap_or(page),
                    };
                    let pending_for_caller = pending_xobj_binds
                        .get(&form.parent_xobj_id)
                        .map(Vec::as_slice);
                    let alias = if is_alias_compatible(
                        doc,
                        caller_obj,
                        pending_for_caller,
                        &form.call_name,
                        target_id,
                    ) {
                        form.call_name.clone()
                    } else if !form.source_name.is_empty() {
                        let picked = tracker.next_alias(
                            doc,
                            caller_obj,
                            pending_for_caller,
                            &form.source_name,
                            target_id,
                        );
                        pending_do_renames
                            .entry(form.parent_xobj_id)
                            .or_default()
                            .push((form.xobj_id, picked.clone()));
                        picked
                    } else {
                        String::new()
                    };
                    if !alias.is_empty() {
                        pending_xobj_binds
                            .entry(form.parent_xobj_id)
                            .or_default()
                            .push((alias, target_id));
                    }
                }

                if needs_write {
                    tracker.seen_orig_ids.insert(orig_id);
                    let v_idx = tracker.variants.len();
                    tracker.variants.push(FormVariant {
                        id: target_id,
                        xobj_binds: sorted_binds.clone(),
                        supp_extgstates,
                        supp_shadings,
                        canonical_alias: chosen_canonical,
                    });
                    tracker
                        .variant_index
                        .entry((orig_id, stream_hash, stream_len, binds_hash))
                        .or_default()
                        .push(v_idx);
                } else if let (Some(v_idx), Some(canon)) = (matched_v_idx, chosen_canonical) {
                    if tracker.variants[v_idx].canonical_alias.is_none() {
                        tracker.variants[v_idx].canonical_alias = Some(canon);
                    }
                }
                Ok(())
            };
            if let Err(e) = update() {
                log::warn!("update xref {} stream fail, continue", form.xref_id.0);
                counts
                    .form_failures
                    .push((i64::from(form.xref_id.0), e.to_string()));
                if form.call_name != form.source_name && !form.source_name.is_empty() {
                    pending_do_renames
                        .entry(form.parent_xobj_id)
                        .or_default()
                        .push((form.xobj_id, form.source_name.clone()));
                }
            }
        }
    }

    if let Some(renames) = pending_do_renames.remove(&None) {
        rewrite_do_names(&mut page_stream, &mut page_do_sites, &renames);
    }
    if let Some(binds) = pending_xobj_binds.remove(&None) {
        for (bind_name, target_id) in binds {
            set_resource(
                doc,
                page,
                b"XObject",
                bind_name.as_bytes(),
                Object::Reference(target_id),
            )?;
        }
    }

    // Allocate before supplementing page resources, preserving failed-attempt side effects.
    let id = doc.add_object(Dictionary::new());
    ensure_resource_names(
        doc,
        page,
        &output.used_extgstates,
        &candidates,
        b"ExtGState",
        &mut counts.gs_added,
    )?;
    ensure_resource_names(
        doc,
        page,
        &output.used_shadings,
        &candidates,
        b"Shading",
        &mut counts.sh_added,
    )?;
    let (keep_xobjects, keep_fonts) = if prune_dead_resources {
        collect_live_page_resources(doc, page, &page_stream)
            .map_or((None, None), |(x, f)| (Some(x), Some(f)))
    } else {
        (None, None)
    };
    replace_stream(doc, id, page_stream)?;
    doc.get_object_mut(page)?
        .as_dict_mut()?
        .set("Contents", Object::Reference(id));
    if let (Some(keep_xobjects), Some(keep_fonts)) = (keep_xobjects, keep_fonts) {
        prune_dead_page_resources(doc, page, &keep_xobjects, &keep_fonts)?;
    }
    Ok(counts)
}

fn resolve_optional_dict<'a>(doc: &'a Document, obj: &'a Object) -> Option<Option<&'a Dictionary>> {
    if matches!(obj, Object::Null) {
        return Some(None);
    }
    let resolved = deref(doc, obj).ok()?;
    if matches!(resolved, Object::Null) {
        return Some(None);
    }
    Some(Some(dict(resolved).ok()?))
}

fn res_subdict<'a>(
    doc: &'a Document,
    res_dict: &'a Dictionary,
    kind: &[u8],
) -> Option<Option<&'a Dictionary>> {
    let Ok(kind_obj) = res_dict.get(kind) else {
        return Some(None);
    };
    resolve_optional_dict(doc, kind_obj)
}

fn is_type3_font(font_dict: &Dictionary) -> bool {
    font_dict
        .get(b"Subtype")
        .ok()
        .and_then(|v| v.as_name().ok())
        == Some(b"Type3")
}

fn type3_font_is_self_contained(
    doc: &Document,
    font_dict: &Dictionary,
    visited: &mut HashSet<ObjectId>,
) -> bool {
    let Ok(res_obj) = font_dict.get(b"Resources") else {
        return false;
    };
    let Some(Some(res_dict)) = resolve_optional_dict(doc, res_obj) else {
        return false;
    };
    resources_dict_is_self_contained(doc, res_dict, visited)
}

fn extgstate_smask_form(doc: &Document, gs_obj: &Object) -> Option<Option<ObjectId>> {
    let gs_resolved = deref(doc, gs_obj).ok()?;
    if matches!(gs_resolved, Object::Null) {
        return Some(None);
    }
    let gs_dict = dict(gs_resolved).ok()?;
    let Ok(smask_raw) = gs_dict.get(b"SMask") else {
        return Some(None);
    };
    if matches!(smask_raw, Object::Null) {
        return Some(None);
    }
    let smask_resolved = deref(doc, smask_raw).ok()?;
    match smask_resolved {
        Object::Null => Some(None),
        Object::Name(name) if name == b"None" => Some(None),
        _ => {
            let smask_dict = dict(smask_resolved).ok()?;
            let Ok(g_raw) = smask_dict.get(b"G") else {
                return Some(None);
            };
            match g_raw {
                Object::Null => Some(None),
                Object::Reference(g_id) => Some(Some(*g_id)),
                _ => None,
            }
        }
    }
}

fn has_unsafe_tiling_pattern(
    doc: &Document,
    pat_dict_opt: Option<&Dictionary>,
    visited: &mut HashSet<ObjectId>,
) -> bool {
    let Some(pat_dict) = pat_dict_opt else {
        return false;
    };
    for (_, pat_val) in pat_dict.iter() {
        if matches!(pat_val, Object::Null) {
            continue;
        }
        let Ok(pat_obj) = deref(doc, pat_val) else {
            return true;
        };
        if matches!(pat_obj, Object::Null) {
            continue;
        }
        let Ok(pdict) = dict(pat_obj) else {
            return true;
        };
        if pdict.get(b"PatternType").ok().and_then(|v| v.as_i64().ok()) == Some(1) {
            if let Object::Stream(s) = pat_obj {
                if s.get_plain_content().is_err() {
                    return true;
                }
            } else {
                return true;
            }
            let Ok(res_obj) = pdict.get(b"Resources") else {
                return true;
            };
            let Some(Some(res_dict)) = resolve_optional_dict(doc, res_obj) else {
                return true;
            };
            if !resources_dict_is_self_contained(doc, res_dict, visited) {
                return true;
            }
        }
    }
    false
}

fn form_obj_is_self_contained(
    doc: &Document,
    form_ref: &Object,
    visited: &mut HashSet<ObjectId>,
) -> bool {
    if matches!(form_ref, Object::Null) {
        return true;
    }
    let stream = match form_ref {
        Object::Reference(id) => {
            if !visited.insert(*id) {
                return true;
            }
            let Ok(obj) = doc.get_object(*id) else {
                return false;
            };
            match obj {
                Object::Null => return true,
                Object::Stream(s) => s,
                _ => return false,
            }
        }
        Object::Stream(s) => s,
        _ => return false,
    };
    if stream
        .dict
        .get(b"Subtype")
        .ok()
        .and_then(|v| v.as_name().ok())
        == Some(b"Image")
    {
        return true;
    }
    if stream.get_plain_content().is_err() {
        return false;
    }
    let Ok(res_obj) = stream.dict.get(b"Resources") else {
        return false;
    };
    let Some(Some(res_dict)) = resolve_optional_dict(doc, res_obj) else {
        return false;
    };
    resources_dict_is_self_contained(doc, res_dict, visited)
}

fn resources_dict_is_self_contained(
    doc: &Document,
    res_dict: &Dictionary,
    visited: &mut HashSet<ObjectId>,
) -> bool {
    let Some(pat_dict) = res_subdict(doc, res_dict, b"Pattern") else {
        return false;
    };
    if has_unsafe_tiling_pattern(doc, pat_dict, visited) {
        return false;
    }
    let Some(font_dict) = res_subdict(doc, res_dict, b"Font") else {
        return false;
    };
    if let Some(fdict) = font_dict {
        for (_, fval) in fdict.iter() {
            if matches!(fval, Object::Null) {
                continue;
            }
            let Ok(fobj) = deref(doc, fval) else {
                return false;
            };
            if matches!(fobj, Object::Null) {
                continue;
            }
            let Ok(fd) = dict(fobj) else {
                return false;
            };
            if is_type3_font(fd) && !type3_font_is_self_contained(doc, fd, visited) {
                return false;
            }
        }
    }
    let Some(gs_dict) = res_subdict(doc, res_dict, b"ExtGState") else {
        return false;
    };
    if let Some(gsd) = gs_dict {
        for (_, gsval) in gsd.iter() {
            let Some(smask_g) = extgstate_smask_form(doc, gsval) else {
                return false;
            };
            if let Some(g_id) = smask_g
                && !form_obj_is_self_contained(doc, &Object::Reference(g_id), visited)
            {
                return false;
            }
        }
    }
    let Some(xobj_dict) = res_subdict(doc, res_dict, b"XObject") else {
        return false;
    };
    if let Some(xdict) = xobj_dict {
        for (_, xval) in xdict.iter() {
            if !form_obj_is_self_contained(doc, xval, visited) {
                return false;
            }
        }
    }
    true
}

fn page_has_unisolated_annot_or_mk(doc: &Document, page: ObjectId) -> bool {
    let Ok(page_obj) = doc.get_object(page) else {
        return true;
    };
    let Ok(page_dict) = dict(page_obj) else {
        return true;
    };
    let Ok(annots_raw) = page_dict.get(b"Annots") else {
        return false;
    };
    if matches!(annots_raw, Object::Null) {
        return false;
    }
    let Ok(annots_obj) = deref(doc, annots_raw) else {
        return true;
    };
    if matches!(annots_obj, Object::Null) {
        return false;
    }
    let Ok(annots) = annots_obj.as_array() else {
        return true;
    };
    let mut visited = HashSet::new();
    for annot_item in annots {
        let Ok(annot_obj) = deref(doc, annot_item) else {
            return true;
        };
        if matches!(annot_obj, Object::Null) {
            continue;
        }
        let Ok(annot_dict) = dict(annot_obj) else {
            return true;
        };
        if let Ok(ap_raw) = annot_dict.get(b"AP")
            && !matches!(ap_raw, Object::Null)
        {
            let Ok(ap_obj) = deref(doc, ap_raw) else {
                return true;
            };
            if !matches!(ap_obj, Object::Null) {
                let Ok(ap_dict) = dict(ap_obj) else {
                    return true;
                };
                for (_, ap_entry) in ap_dict.iter() {
                    if matches!(ap_entry, Object::Null) {
                        continue;
                    }
                    let Ok(ap_val) = deref(doc, ap_entry) else {
                        return true;
                    };
                    match ap_val {
                        Object::Null => {}
                        Object::Stream(_) => {
                            if !form_obj_is_self_contained(doc, ap_entry, &mut visited) {
                                return true;
                            }
                        }
                        Object::Dictionary(state_dict) => {
                            for (_, sub_val) in state_dict.iter() {
                                if !form_obj_is_self_contained(doc, sub_val, &mut visited) {
                                    return true;
                                }
                            }
                        }
                        _ => return true,
                    }
                }
            }
        }
        if let Ok(mk_raw) = annot_dict.get(b"MK")
            && !matches!(mk_raw, Object::Null)
        {
            let Ok(mk_obj) = deref(doc, mk_raw) else {
                return true;
            };
            if !matches!(mk_obj, Object::Null) {
                let Ok(mk_dict) = dict(mk_obj) else {
                    return true;
                };
                for icon_key in [b"I".as_slice(), b"RI".as_slice(), b"IX".as_slice()] {
                    if let Ok(icon_val) = mk_dict.get(icon_key)
                        && !form_obj_is_self_contained(doc, icon_val, &mut visited)
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn page_effective_subdict<'a>(
    doc: &'a Document,
    page: ObjectId,
    kind: &[u8],
) -> Option<Option<&'a Dictionary>> {
    let Some(res_obj) = find_inherited_resources(doc, page) else {
        return Some(None);
    };
    let Some(res_dict) = resolve_optional_dict(doc, res_obj)? else {
        return Some(None);
    };
    res_subdict(doc, res_dict, kind)
}

fn lookup_subdict_in_ancestors<'a>(
    doc: &'a Document,
    ancestors: &[ObjectId],
    kind: &[u8],
    name: &[u8],
) -> Option<&'a Object> {
    for &anc_id in ancestors.iter().rev() {
        let Ok(obj) = doc.get_object(anc_id) else {
            continue;
        };
        let Ok(d) = dict(obj) else {
            continue;
        };
        let Ok(res_obj) = d.get(b"Resources") else {
            continue;
        };
        let Some(Some(res_dict)) = resolve_optional_dict(doc, res_obj) else {
            continue;
        };
        let Some(Some(sub)) = res_subdict(doc, res_dict, kind) else {
            continue;
        };
        if let Ok(entry) = sub.get(name)
            && !matches!(entry, Object::Null)
        {
            return Some(entry);
        }
    }
    None
}

fn enqueue_xobj_entry(
    entry: &Object,
    ancestors: Vec<ObjectId>,
    queue: &mut VecDeque<(ObjectId, Vec<ObjectId>)>,
) -> Option<()> {
    match entry {
        Object::Null => Some(()),
        Object::Reference(cid) => {
            queue.push_back((*cid, ancestors));
            Some(())
        }
        _ => None,
    }
}

fn collect_live_page_resources(
    doc: &Document,
    page: ObjectId,
    page_stream: &[u8],
) -> Option<(HashSet<Vec<u8>>, HashSet<Vec<u8>>)> {
    if page_has_unisolated_annot_or_mk(doc, page) {
        return None;
    }

    let page_xobj_dict = page_effective_subdict(doc, page, b"XObject")?;
    let page_font_dict = page_effective_subdict(doc, page, b"Font")?;
    if page_xobj_dict.is_none() && page_font_dict.is_none() {
        return None;
    }
    let page_gs_dict = page_effective_subdict(doc, page, b"ExtGState")?;
    let page_pat_dict = page_effective_subdict(doc, page, b"Pattern")?;
    let mut self_contained_visited = HashSet::new();
    if has_unsafe_tiling_pattern(doc, page_pat_dict, &mut self_contained_visited) {
        return None;
    }

    let mut scanned_do = BTreeSet::new();
    if !scan_passthrough_names_bytes_strict(page_stream, b"Do", &mut scanned_do) {
        return None;
    }
    let mut scanned_tf = BTreeSet::new();
    if !scan_passthrough_names_bytes_strict(page_stream, b"Tf", &mut scanned_tf) {
        return None;
    }
    let mut page_gs = BTreeSet::new();
    if !scan_passthrough_names_bytes_strict(page_stream, b"gs", &mut page_gs) {
        return None;
    }

    let mut keep_xobjects: HashSet<Vec<u8>> = scanned_do.into_iter().collect();
    let mut keep_fonts: HashSet<Vec<u8>> = scanned_tf.into_iter().collect();
    let mut queue: VecDeque<(ObjectId, Vec<ObjectId>)> = VecDeque::new();

    if let Some(xdict) = page_xobj_dict {
        for xname in &keep_xobjects {
            if let Ok(entry) = xdict.get(xname) {
                enqueue_xobj_entry(entry, Vec::new(), &mut queue)?;
            }
        }
    }
    if let Some(gsdict) = page_gs_dict {
        for gname in &page_gs {
            if let Ok(entry) = gsdict.get(gname)
                && !matches!(entry, Object::Null)
            {
                let g_id = extgstate_smask_form(doc, entry)?;
                if let Some(g_id) = g_id {
                    queue.push_back((g_id, Vec::new()));
                }
            }
        }
    }

    let mut visited_forms: HashSet<(ObjectId, Vec<ObjectId>)> = HashSet::new();
    while let Some((obj_id, ancestors)) = queue.pop_front() {
        if !visited_forms.insert((obj_id, ancestors.clone())) {
            continue;
        }
        let Ok(obj) = doc.get_object(obj_id) else {
            return None;
        };
        let stream = match obj {
            Object::Stream(s) => s,
            Object::Null => continue,
            _ => return None,
        };
        if stream
            .dict
            .get(b"Subtype")
            .ok()
            .and_then(|v| v.as_name().ok())
            == Some(b"Image")
        {
            continue;
        }
        let Ok(plain) = stream.get_plain_content() else {
            return None;
        };

        let own_res_dict = match stream.dict.get(b"Resources") {
            Ok(res_obj) => resolve_optional_dict(doc, res_obj)?,
            Err(_) => None,
        };
        let own_xobj_dict = match own_res_dict {
            Some(d) => res_subdict(doc, d, b"XObject")?,
            None => None,
        };
        let own_font_dict = match own_res_dict {
            Some(d) => res_subdict(doc, d, b"Font")?,
            None => None,
        };
        let own_gs_dict = match own_res_dict {
            Some(d) => res_subdict(doc, d, b"ExtGState")?,
            None => None,
        };
        let own_pat_dict = match own_res_dict {
            Some(d) => res_subdict(doc, d, b"Pattern")?,
            None => None,
        };
        if has_unsafe_tiling_pattern(doc, own_pat_dict, &mut self_contained_visited) {
            return None;
        }
        if let Some(fdict) = own_font_dict {
            for (_, fval) in fdict.iter() {
                if matches!(fval, Object::Null) {
                    continue;
                }
                let Ok(fobj) = deref(doc, fval) else {
                    return None;
                };
                if matches!(fobj, Object::Null) {
                    continue;
                }
                let Ok(fd) = dict(fobj) else {
                    return None;
                };
                if is_type3_font(fd)
                    && !type3_font_is_self_contained(doc, fd, &mut self_contained_visited)
                {
                    return None;
                }
            }
        }

        let mut child_ancestors = ancestors.clone();
        if own_res_dict.is_some() && !child_ancestors.contains(&obj_id) {
            child_ancestors.push(obj_id);
        }

        let mut form_do = BTreeSet::new();
        if !scan_passthrough_names_bytes_strict(&plain, b"Do", &mut form_do) {
            return None;
        }
        for name in form_do {
            if let Some(xdict) = own_xobj_dict
                && let Ok(entry) = xdict.get(&name)
                && !matches!(entry, Object::Null)
            {
                enqueue_xobj_entry(entry, child_ancestors.clone(), &mut queue)?;
            } else {
                keep_xobjects.insert(name.clone());
                if let Some(entry) =
                    lookup_subdict_in_ancestors(doc, &ancestors, b"XObject", &name)
                {
                    enqueue_xobj_entry(entry, child_ancestors.clone(), &mut queue)?;
                }
                if let Some(xdict) = page_xobj_dict
                    && let Ok(entry) = xdict.get(&name)
                {
                    enqueue_xobj_entry(entry, child_ancestors.clone(), &mut queue)?;
                }
            }
        }

        let mut form_tf = BTreeSet::new();
        if !scan_passthrough_names_bytes_strict(&plain, b"Tf", &mut form_tf) {
            return None;
        }
        for name in form_tf {
            let defined_in_own = own_font_dict
                .and_then(|fdict| fdict.get(&name).ok())
                .is_some_and(|v| !matches!(v, Object::Null));
            if !defined_in_own {
                if let Some(entry) =
                    lookup_subdict_in_ancestors(doc, &ancestors, b"Font", &name)
                {
                    let Ok(fobj) = deref(doc, entry) else {
                        return None;
                    };
                    let Ok(fd) = dict(fobj) else {
                        return None;
                    };
                    if is_type3_font(fd)
                        && !type3_font_is_self_contained(doc, fd, &mut self_contained_visited)
                    {
                        return None;
                    }
                }
                keep_fonts.insert(name);
            }
        }

        let mut form_gs = BTreeSet::new();
        if !scan_passthrough_names_bytes_strict(&plain, b"gs", &mut form_gs) {
            return None;
        }
        for gname in form_gs {
            if let Some(gsdict) = own_gs_dict
                && let Ok(entry) = gsdict.get(&gname)
                && !matches!(entry, Object::Null)
            {
                let g_id = extgstate_smask_form(doc, entry)?;
                if let Some(g_id) = g_id {
                    queue.push_back((g_id, child_ancestors.clone()));
                }
            } else {
                if let Some(entry) =
                    lookup_subdict_in_ancestors(doc, &ancestors, b"ExtGState", &gname)
                {
                    let g_id = extgstate_smask_form(doc, entry)?;
                    if let Some(g_id) = g_id {
                        queue.push_back((g_id, child_ancestors.clone()));
                    }
                }
                if let Some(gsdict) = page_gs_dict
                    && let Ok(entry) = gsdict.get(&gname)
                    && !matches!(entry, Object::Null)
                {
                    let g_id = extgstate_smask_form(doc, entry)?;
                    if let Some(g_id) = g_id {
                        queue.push_back((g_id, child_ancestors.clone()));
                    }
                }
            }
        }
    }

    if let Some(fdict) = page_font_dict {
        for fname in &keep_fonts {
            if let Ok(font_val) = fdict.get(fname)
                && !matches!(font_val, Object::Null)
            {
                let Ok(font_obj) = deref(doc, font_val) else {
                    return None;
                };
                let Ok(font_dict) = dict(font_obj) else {
                    return None;
                };
                if is_type3_font(font_dict)
                    && !type3_font_is_self_contained(
                        doc,
                        font_dict,
                        &mut self_contained_visited,
                    )
                {
                    return None;
                }
            }
        }
    }

    Some((keep_xobjects, keep_fonts))
}

fn has_dead_keys(dict_opt: Option<&Dictionary>, keep: &HashSet<Vec<u8>>) -> bool {
    dict_opt.is_some_and(|d| d.iter().any(|(k, _)| !keep.contains(k.as_slice())))
}

fn prune_subdict_in_page_resources(
    doc: &mut Document,
    page: ObjectId,
    kind: &[u8],
    keep: &HashSet<Vec<u8>>,
) -> Result<()> {
    let kind_val = dict(doc.get_object(page)?)?
        .get(b"Resources")?
        .as_dict()?
        .get(kind)
        .ok()
        .cloned();
    let Some(kind_val) = kind_val else {
        return Ok(());
    };
    let mut subdict = match kind_val {
        Object::Reference(kind_id) => dict(doc.get_object(kind_id)?)?.clone(),
        Object::Dictionary(d) => d,
        _ => return Ok(()),
    };
    let dead: Vec<Vec<u8>> = subdict
        .iter()
        .filter(|(k, _)| !keep.contains(k.as_slice()))
        .map(|(k, _)| k.clone())
        .collect();
    for k in dead {
        subdict.remove(&k);
    }
    dict_mut(doc.get_object_mut(page)?)?
        .get_mut(b"Resources")?
        .as_dict_mut()?
        .set(kind, Object::Dictionary(subdict));
    Ok(())
}

fn prune_dead_page_resources(
    doc: &mut Document,
    page: ObjectId,
    keep_xobjects: &HashSet<Vec<u8>>,
    keep_fonts: &HashSet<Vec<u8>>,
) -> Result<()> {
    let prune_xobj = has_dead_keys(
        page_effective_subdict(doc, page, b"XObject").flatten(),
        keep_xobjects,
    );
    let prune_font = has_dead_keys(
        page_effective_subdict(doc, page, b"Font").flatten(),
        keep_fonts,
    );
    if !prune_xobj && !prune_font {
        return Ok(());
    }
    materialize_inherited_resources(doc, page)?;
    if let Ok(Object::Reference(res_id)) = dict(doc.get_object(page)?)?.get(b"Resources") {
        let res_id = *res_id;
        let cloned = dict(doc.get_object(res_id)?)?.clone();
        dict_mut(doc.get_object_mut(page)?)?.set(b"Resources", Object::Dictionary(cloned));
    }
    if prune_xobj {
        prune_subdict_in_page_resources(doc, page, b"XObject", keep_xobjects)?;
    }
    if prune_font {
        prune_subdict_in_page_resources(doc, page, b"Font", keep_fonts)?;
    }
    Ok(())
}
/// Standalone convenience entry.
///
/// Production bridge writing uses [`first_content_stream_with_ir`] or [`first_content_stream_with_page_objects`].
pub fn first_content_stream(doc: &Document, page_number: i64) -> Result<(ObjectId, Vec<u8>)> {
    first_content_stream_at(doc, page_object(doc, page_number)?)
}
pub fn first_content_stream_with_page_objects(
    doc: &Document,
    page_number: i64,
    page_objects: &PageObjectMap,
) -> Result<(ObjectId, Vec<u8>)> {
    first_content_stream_at(doc, page_object_with_map(doc, page_objects, page_number)?)
}
pub fn first_content_stream_with_ir(
    doc: &Document,
    page_number: PageNumber,
    page_objects: &[PageObjectId],
) -> Result<(ObjectId, Vec<u8>)> {
    first_content_stream_at(doc, page_object_from_ir_ids(doc, page_objects, page_number)?)
}
fn first_content_stream_at(doc: &Document, page: ObjectId) -> Result<(ObjectId, Vec<u8>)> {
    let contents = path(doc, page, &[b"Contents"])?;
    let first = match contents {
        Object::Array(a) => a
            .first()
            .ok_or_else(|| WriterError::Invalid("empty Contents".into()))?,
        _ => contents,
    };
    let id = first.as_reference()?;
    Ok((id, doc.get_object(id)?.as_stream()?.get_plain_content()?))
}

