use super::*;
use ir::GraphicState;
use std::sync::Arc;

pub(super) const MAX_FONT_ALIAS_BYTES: usize = 4096;

impl ScopeFonts {
    fn find_entry(&mut self, name: &str) -> (Option<usize>, bool) {
        if let Some(resolved) = self.resolved.get(name) {
            return (*resolved, false);
        }
        if let Some(index) = self.exact.get(name).copied() {
            self.resolved.insert(name.to_owned(), Some(index));
            return (Some(index), false);
        }
        let mut skipped_overlong = name.len() > MAX_FONT_ALIAS_BYTES;
        let resolved = if skipped_overlong {
            None
        } else {
            self.entries.iter().position(|font| {
                if font.name.len() > MAX_FONT_ALIAS_BYTES {
                    skipped_overlong = true;
                    return false;
                }
                let mut alias = font.name.trim_start_matches('/').to_owned();
                loop {
                    let next = tokens::decode_name(&alias);
                    if next == alias {
                        return false;
                    }
                    if next == name {
                        return true;
                    }
                    alias = next;
                }
            })
        };
        self.resolved.insert(name.to_owned(), resolved);
        (resolved, skipped_overlong)
    }
}
pub(super) enum Buffered {
    // Projection filters these chars, but they still count toward a native batch.
    FilteredChar,
    Char {
        bbox: [f64; 4],
        size: f64,
        advance: f64,
        cid: u32,
        decode: Option<String>,
        font: String,
        font_descent: f64,
        font_xref: i64,
        vertical: bool,
        rotation: f64,
        xid: i64,
        order: i64,
        snap: Snapshot,
        render_mode: ir::SourceRenderMode,
        visibility: ir::SourceVisibilitySignals,
    },
    Curve {
        path: Vec<ir::PathOp>,
        primitive: Option<Vec<f64>>,
        ctm: Matrix,
        xid: i64,
        order: i64,
        snap: Snapshot,
        clip_id: Option<ir::ClipId>,
        stroke: bool,
        fill: bool,
        evenodd: bool,
    },
    Shading {
        name: String,
        ctm: Matrix,
        xid: i64,
        order: i64,
        snap: Snapshot,
        clip_id: Option<ir::ClipId>,
    },
}
// The reference stores font xrefs and Form ids in the same dictionary. A Form
// can therefore overwrite a glyph entry in a cached font map, including making
// cycles. Integer arena links retain that aliasing without leaking Rc cycles.
#[derive(Clone, Copy)]
enum BboxValue {
    Box([f64; 4]),
    Map(usize),
}
#[derive(Default)]
pub(super) struct BboxMap {
    // Initial glyph entries are immutable in the backend. Only dictionary
    // overwrites and appended keys need storage in this aliased map.
    base: Option<Arc<fonts::FontBackend>>,
    values: HashMap<Option<i64>, BboxValue>,
    order: Vec<Option<i64>>,
}
impl BboxMap {
    fn base_len(&self) -> usize {
        self.base.as_ref().map_or(0, |b| b.projection_bboxes.len())
    }
    fn base_index(&self, key: Option<i64>) -> Option<usize> {
        usize::try_from(key?).ok().filter(|&i| i < self.base_len())
    }
    fn get(&self, key: Option<i64>) -> Option<BboxValue> {
        self.values.get(&key).copied().or_else(|| {
            let i = self.base_index(key)?;
            Some(BboxValue::Box(self.base.as_ref()?.projection_bboxes[i]))
        })
    }
    fn len(&self) -> usize {
        self.base_len() + self.order.len()
    }
    fn key(&self, index: usize) -> Option<i64> {
        let base_len = self.base_len();
        if index < base_len {
            Some(index as i64)
        } else {
            self.order[index - base_len]
        }
    }
    #[cfg(feature = "memory-profile")]
    pub(super) fn memory_profile(&self) -> serde_json::Value {
        serde_json::json!({"entries":self.len(), "base_entries":self.base_len(), "overrides":self.values.len(), "capacity":self.values.capacity(), "order_capacity":self.order.capacity()})
    }
    fn insert(&mut self, key: Option<i64>, value: BboxValue) {
        let in_base = self.base_index(key).is_some();
        if self.values.insert(key, value).is_none() && !in_base {
            self.order.push(key);
        }
    }
}

impl Parser {
    fn curve_ctm(&mut self, matrix: Matrix) -> ir::CtmId {
        *self
            .curve_ctms
            .entry(matrix.map(f64::to_bits))
            .or_insert_with(|| self.curve_ctm_pool.push(matrix))
    }

    pub(super) fn prepare_form_resources(&mut self, resources: &Arc<Object>) {
        let graph_key = self
            .inherited_objects
            .object_ids
            .get(&(Arc::as_ptr(resources) as usize))
            .copied();
        if let Some(graph_key) = graph_key {
            if let Some(prepared) = self.prepared_resource_graphs.get(&graph_key) {
                self.prepared_form_resources = Arc::clone(prepared);
                return;
            }
        }
        // PreparedXObject is cached by xref in a depth-first walk of the entire
        // page resource graph. A missing Resources therefore retains the first
        // fallback, even when the same Form is later used under another parent.
        let root_resources = Arc::clone(resources);
        let mut prepared = HashMap::new();
        let mut resource_objects = HashMap::new();
        let mut stack = vec![(None, Arc::clone(&root_resources))];
        let mut expanded_resources = HashSet::new();
        while let Some((form, resources)) = stack.pop() {
            if let Some(id) = form {
                if prepared.contains_key(&id) {
                    continue;
                }
                prepared.insert(id, Arc::clone(&resources));
            }
            let Ok(d) = dict(&self.pdf, &resources) else {
                continue;
            };
            // Like resource_map_cache in the reference, expand each resolved
            // resource dictionary once. Register every Form's first fallback
            // above even when its resource graph was already expanded.
            // The root Arc and prepared map keep direct dictionaries alive.
            if !expanded_resources.insert(d as *const Dictionary as usize) {
                continue;
            }
            let children = d.get(b"XObject").ok().and_then(|o| dict(&self.pdf, o).ok());
            let Some(children) = children else { continue };
            // Push one resource graph at a time in PDF dictionary order.
            let mut pending = Vec::new();
            for (_, object) in children.iter() {
                let Object::Reference(id) = object else {
                    continue;
                };
                if prepared.contains_key(id) {
                    continue;
                }
                let Ok(child) = dict(&self.pdf, object) else {
                    continue;
                };
                if child.get(b"Subtype").ok().and_then(|o| o.as_name().ok()) != Some(b"Form") {
                    continue;
                }
                let next = child
                    .get(b"Resources")
                    .ok()
                    .filter(|o| object_truthy(o))
                    .map(|direct| {
                        let key = direct as *const Object as usize;
                        resource_objects
                            .entry(key)
                            .or_insert_with(|| Arc::new(direct.clone()))
                            .clone()
                    })
                    .unwrap_or_else(|| Arc::clone(&resources));
                pending.push((*id, next));
            }
            // Defer insertion until a child is visited, not when queued: earlier
            // siblings' descendants must win over later siblings.
            for (id, next) in pending.into_iter().rev() {
                stack.push((Some(id), next));
            }
        }
        let prepared = Arc::new(prepared);
        self.prepared_form_resources = Arc::clone(&prepared);
        if let Some(graph_key) = graph_key {
            self.prepared_resource_graphs
                .insert(graph_key, Arc::clone(&prepared));
        }
    }
    pub(super) fn fonts(&mut self, resources: &Object) -> Result<ScopeFonts> {
        if let Some(fonts) = self.scope_font_cache.get(&self.scope_path) {
            return Ok(fonts.clone());
        }
        if self.scope_path.is_empty() {
            let fonts = self.resolve_scope_fonts(resources)?;
            self.scope_font_cache.insert(Vec::new(), fonts.clone());
            return Ok(fonts);
        }
        // PageResourceBundle.get_direct_font_map re-resolves the ancestors on
        // a cache miss, overwriting intermediate direct maps along that path.
        // A repeated cached path retains its direct backend identities.
        let path = self.scope_path.clone();
        let mut current_resources = self.root_resources.clone();
        let mut current = self.resolve_scope_fonts(&current_resources)?;
        self.scope_font_cache
            .entry(Vec::new())
            .or_insert_with(|| current.clone());
        let mut prefix = Vec::new();
        for name in path {
            let object = dict(&self.pdf, &current_resources)
                .ok()
                .and_then(|d| d.get(b"XObject").ok())
                .and_then(|o| dict(&self.pdf, o).ok())
                .and_then(|d| d.get(name.as_bytes()).ok());
            let cached = object
                .and_then(|o| o.as_reference().ok())
                .and_then(|id| self.prepared_form_resources.get(&id));
            let next = cached
                .cloned()
                .or_else(|| {
                    object
                        .and_then(|o| dict(&self.pdf, o).ok())
                        .and_then(|d| d.get(b"Resources").ok())
                        .filter(|o| object_truthy(o))
                        .map(|resources| Arc::new(resources.clone()))
                })
                .unwrap_or_else(|| current_resources.clone());
            current = self.resolve_scope_fonts(&next)?;
            prefix.push(name);
            self.scope_font_cache
                .insert(prefix.clone(), current.clone());
            current_resources = next;
        }
        Ok(current)
    }
    fn resolve_scope_fonts(&mut self, resources: &Object) -> Result<ScopeFonts> {
        let mut entries = Vec::new();
        let specs = dict(&self.pdf, resources)
            .ok()
            .and_then(|d| d.get(b"Font").ok())
            .and_then(|o| dict(&self.pdf, o).ok());
        if let Some(specs) = specs {
            for (name, obj) in specs.iter() {
                // Prepared resource construction ignores non-dictionary fonts.
                if !matches!(resolve(&self.pdf, obj), Ok(Object::Dictionary(_))) {
                    continue;
                }
                let id = if let Object::Reference(id) = obj {
                    Some(*id)
                } else {
                    None
                };
                let was_cached = id.is_some_and(|i| self.font_cache.contains_key(&i));
                let backend = if let Some(c) = id.and_then(|i| self.font_cache.get(&i)) {
                    Arc::clone(c)
                } else {
                    let f = fonts::FontBackend::from_object_with_cache(
                        &self.pdf,
                        obj,
                        &mut self.font_resources,
                    )
                    .map_err(|e| {
                        if let fonts::FontError::Resource(mut resource) = e {
                            if let Some(id) = id {
                                resource.object_ref.get_or_insert(id);
                            }
                            return Error::from(resource);
                        }
                        Error::new(
                            e.kind(),
                            format!(
                                "font {:?} xref {:?}: {e}",
                                String::from_utf8_lossy(name),
                                id
                            ),
                        )
                    })?;
                    let f = Arc::new(f);
                    if let Some(id) = id {
                        self.font_cache.insert(id, Arc::clone(&f));
                    }
                    f
                };
                let font_name = String::from_utf8_lossy(name).to_string();
                let xref = id.map(|x| x.0 as i64).unwrap_or(0);
                let identity = if id.is_some() {
                    xref
                } else {
                    self.next_direct_font -= 1;
                    self.next_direct_font
                };
                let legacy_descent = *self
                    .legacy_cache
                    .entry((identity, font_name.clone()))
                    .or_insert(if was_cached {
                        0.
                    } else {
                        backend.legacy_descent
                    });
                entries.push(FontEntry {
                    name: font_name,
                    xref,
                    identity,
                    backend,
                    legacy_descent,
                });
            }
        }
        let mut exact = HashMap::new();
        for (index, font) in entries.iter().enumerate() {
            exact.entry(font.name.clone()).or_insert(index);
        }
        Ok(ScopeFonts {
            entries,
            exact,
            resolved: HashMap::new(),
        })
    }
    fn record_bbox_map(&mut self, f: &FontEntry, descent: f64, form: Option<i64>) {
        let key = (f.identity, f.name.clone(), descent.to_bits());
        let map = if let Some(&map) = self.bbox_map_cache.get(&key) {
            map
        } else {
            let values = BboxMap {
                base: (f.xref != 0).then(|| Arc::clone(&f.backend)),
                ..BboxMap::default()
            };
            let map = self.bbox_maps.len();
            self.bbox_maps.push(values);
            self.bbox_map_cache.insert(key, map);
            map
        };
        if let Some(xid) = form {
            let scope = if let Some(&scope) = self.page_bbox_maps.get(&Some(xid)) {
                scope
            } else {
                let scope = self.bbox_maps.len();
                self.bbox_maps.push(BboxMap::default());
                self.page_bbox_maps.insert(Some(xid), scope);
                scope
            };
            self.bbox_maps[scope].insert((f.xref != 0).then_some(f.xref), BboxValue::Map(map));
        } else {
            self.page_bbox_maps
                .insert((f.xref != 0).then_some(f.xref), map);
        }
    }
    fn character_bbox(&self, xid: i64, xref: i64, cid: u32) -> Result<Option<[f64; 4]>> {
        let xref = (xref != 0).then_some(xref);
        let map = if let Some(&scope) = self.page_bbox_maps.get(&Some(xid)) {
            match self.bbox_maps[scope].get(xref) {
                Some(BboxValue::Map(map)) => map,
                _ => return Ok(None),
            }
        } else {
            let Some(&map) = self.page_bbox_maps.get(&xref) else {
                return Ok(None);
            };
            map
        };
        match self.bbox_maps[map].get(Some(i64::from(cid))) {
            Some(BboxValue::Box(bbox)) => Ok(Some(bbox)),
            Some(BboxValue::Map(map)) => {
                // Python unpacks dictionary keys when this accidental value has
                // length four; otherwise its len(...) == 4 test rejects it.
                let keys = &self.bbox_maps[map];
                if keys.len() != 4 {
                    return Ok(None);
                }
                let mut bbox = [0.; 4];
                for (i, coord) in bbox.iter_mut().enumerate() {
                    *coord = keys.key(i).ok_or_else(|| {
                        Error::new("TypeError", "unsupported operand type for None font xref")
                    })? as f64;
                }
                Ok(Some(bbox))
            }
            None => Ok(None),
        }
    }
    pub(super) fn install_fonts(
        &mut self,
        fs: &ScopeFonts,
        slot: Option<usize>,
        _legacy: bool,
    ) -> Result<()> {
        for f in &fs.entries {
            let b = &f.backend;
            let descent = if self.emitted_fonts.insert((f.identity, f.name.clone())) {
                f.legacy_descent
            } else {
                0.
            };
            let xid = slot.map(|i| self.xobjects[i].xobj_id().0 as i64).unwrap_or(0);
            self.projected_descents.insert(
                (xid, f.name.clone()),
                b.type3_metrics
                    .as_ref()
                    .filter(|_| f.xref != 0)
                    .map(|m| m.descent)
                    .unwrap_or(descent),
            );
            self.record_bbox_map(f, descent, slot.map(|_| xid));
            let font_id = ir::FontId(self.doc_fonts.len());
            let font = ir::FontResource {
                id: font_id,
                source_key: tokens::canonical_name(&f.name),
                name: b.font_name.clone(),
                encoding_length: b.encoding_length as i64,
                font_subtype: (f.xref != 0).then(|| b.font_subtype.clone()),
                type3_em_height: b
                    .type3_metrics
                    .as_ref()
                    .filter(|_| f.xref != 0)
                    .map(|m| m.em_height),
                style_flags: ir::FontStyleFlags {
                    bold: b.style.filter(|_| f.xref != 0).map(|s| s.bold),
                    italic: b.style.filter(|_| f.xref != 0).map(|s| s.italic),
                    monospace: b.style.filter(|_| f.xref != 0).map(|s| s.mono),
                    serif: b.style.filter(|_| f.xref != 0).map(|s| s.serif),
                },
                xref_id: (f.xref != 0).then_some(f.xref),
            };
            let id = self.doc_fonts.push(font);
            debug_assert_eq!(id, font_id);
            if let Some((_, value)) = self
                .available_fonts
                .iter_mut()
                .find(|(name, _)| name == &f.name)
            {
                *value = id;
            } else {
                self.available_fonts.push((f.name.clone(), id));
            }
            let fonts = if let Some(slot) = slot {
                self.xobjects[slot].fonts_mut()
            } else {
                &mut self.page_fonts
            }; // Resource keys are unique; inherited fonts are replaced by same id.
               // Keep source order; Python removes the prior font before appending.
               // The inherited font names are tracked by the enclosing scope.
            let names = &mut self.font_names[slot.map(|x| x + 1).unwrap_or(0)];
            if let Some(i) = names.iter().position(|n| n == &f.name) {
                names.remove(i);
                fonts.remove(i);
            }
            names.push(f.name.clone());
            fonts.push(id);
        }
        Ok(())
    }
    pub(super) fn inherited_font_edges(
        &self,
        _fonts: &ScopeFonts,
        _slot: Option<usize>,
    ) -> Vec<ir::FontId> {
        self.available_fonts.iter().map(|(_, id)| *id).collect()
    }
    pub(super) fn ensure_text_font(&mut self, st: &State, fonts: &mut ScopeFonts) -> Result<()> {
        let Some(name) = st.font.as_ref() else {
            return Ok(());
        };
        if self.find_font(st, fonts).is_some() {
            return Ok(());
        }
        // PageResourceBundle.get_font creates this backend only when an absent
        // font is actually used, without registering a resource font in the IL.
        let mut spec = lopdf::Dictionary::new();
        spec.set("Subtype", Object::Name(b"Type1".to_vec()));
        spec.set("BaseFont", Object::Name(name.as_bytes().to_vec()));
        let backend = Arc::new(fonts::FontBackend::from_object_with_cache(
            &self.pdf,
            &Object::Dictionary(spec),
            &mut self.font_resources,
        )?);
        self.next_direct_font -= 1;
        self.fallback_fonts.insert(
            name.clone(),
            FontEntry {
                name: "UNKNOW".into(),
                xref: 0,
                identity: self.next_direct_font,
                legacy_descent: backend.legacy_descent,
                backend,
            },
        );
        Ok(())
    }
    fn find_font<'a>(
        &'a mut self,
        st: &State,
        fonts: &'a mut ScopeFonts,
    ) -> Option<&'a FontEntry> {
        let name = st.font.as_ref()?;
        let (resolved, skipped_overlong) = fonts.find_entry(name);
        if skipped_overlong {
            self.diagnostics.long_font_alias_skips += 1;
        }
        resolved
            .and_then(|index| fonts.entries.get(index))
            .or_else(|| self.fallback_fonts.get(name))
    }
    pub(super) fn advance(
        &mut self,
        st: &mut State,
        seq: &[Token],
        fonts: &mut ScopeFonts,
    ) -> Result<()> {
        if let Some(f) = self.find_font(st, fonts).cloned() {
            let b = &f.backend;
            let scale = st.tz * 0.01;
            let cs = st.tc * scale;
            let ws = if b.multibyte { 0. } else { st.tw * scale };
            let dx = 0.001 * st.size * scale;
            let mut need = false;
            for t in seq {
                match t {
                    Token::Int(_) | Token::Real(_) => {
                        if b.vertical {
                            st.line[1] -= t.number()? * dx
                        } else {
                            st.line[0] -= t.number()? * dx
                        }
                        need = true
                    }
                    Token::Str(bytes, _) => {
                        for cid in b.decode(bytes) {
                            let i = if b.vertical { 1 } else { 0 };
                            if need {
                                st.line[i] += cs
                            }
                            st.line[i] += b
                                .width_with_policy(cid, self.pdf.parser_policy.as_ref())?
                                * st.size
                                * scale;
                            if cid == 32 && ws != 0. {
                                st.line[i] += ws
                            }
                            need = true
                        }
                    }
                    _ => {
                        return Err(Error::new(
                            "ValueError",
                            "Expected string or numeric text segment",
                        ));
                    }
                }
            }
        }
        Ok(())
    }
    pub(super) fn text(
        &mut self,
        st: &State,
        seq: &[Token],
        fonts: &mut ScopeFonts,
        xid: i64,
        snap: &Snapshot,
        buffer: &mut Vec<Buffered>,
    ) -> Result<()> {
        let Some(f) = self.find_font(st, fonts).cloned() else {
            return Ok(());
        };
        let b = &f.backend;
        let matrix = mul(st.tm, st.ctm);
        let scale = st.tz * 0.01;
        let cs = st.tc * scale;
        let ws = if b.multibyte { 0. } else { st.tw * scale };
        let dx = 0.001 * st.size * scale;
        let mut pos = st.line;
        let mut need = false;
        let render_mode = ir::SourceRenderMode::from_pdf_mode(st.mode);
        let fill_white = st.fill_color.is_white_like();
        let stroke_white = st.stroke_color.is_white_like();
        let (eff_alpha, white_text) = match st.mode {
            0 | 4 => (st.ca, fill_white),
            1 | 5 => (st.ca_stroke, stroke_white),
            2 | 6 => (st.ca.max(st.ca_stroke), fill_white && stroke_white),
            _ => (st.ca, fill_white),
        };
        let ca_zero = eff_alpha <= 0.0;
        for t in seq {
            match t {
                Token::Int(_) | Token::Real(_) => {
                    let i = if b.vertical { 1 } else { 0 };
                    pos[i] -= t.number()? * dx;
                    need = true
                }
                Token::Str(bytes, _) => {
                    for cid in b.decode(bytes) {
                        let i = if b.vertical { 1 } else { 0 };
                        if need {
                            pos[i] += cs
                        }
                        let m = translate(matrix, pos);
                        let adv = b.width_with_policy(cid, self.pdf.parser_policy.as_ref())?
                            * st.size
                            * scale;
                        ir::known_wrong!(
                            id = "H13",
                            stage = "Parser",
                            summary = "Drops render mode 7 characters completely and filters out visual_roundtrip mode 3 or non-0/90-deg rotated characters while consuming render_order",
                            stage2_note = "Model SourceRenderMode explicitly in CharacterPayload instead of dropping glyphs at parse time",
                        );
                        if st.mode != 7 {
                            let decode = b.decode_unicode_with_policy(
                                cid,
                                self.pdf.parser_policy.as_ref(),
                            )?;
                            let (ll, ur) = if b.vertical {
                                let (vx, vy) = b.displacement(cid)?;
                                let vx = vx.map(|x| x * st.size * 0.001).unwrap_or(st.size * 0.5);
                                let vy = (1000. - vy) * st.size * 0.001;
                                ([-vx, vy + st.rise + adv], [-vx + st.size, vy + st.rise])
                            } else {
                                let descent = 0.0 * 0.001 * st.size;
                                ([0., descent + st.rise], [adv, descent + st.rise + st.size])
                            };
                            let a = pt(m, ll);
                            let z = pt(m, ur);
                            let bbox = [
                                a[0].min(z[0]),
                                a[1].min(z[1]),
                                a[0].max(z[0]),
                                a[1].max(z[1]),
                            ];
                            let size = if b.vertical || m[0] == 0. {
                                bbox[2] - bbox[0]
                            } else {
                                bbox[3] - bbox[1]
                            };
                            let size = size
                                * b.type3_metrics
                                    .as_ref()
                                    .filter(|_| f.xref != 0)
                                    .map(|m| m.em_height)
                                    .unwrap_or(1.);
                            let rotation = m[1].atan2(m[0]).to_degrees();
                            let order = self.order(); // Even filtered chars consume render order.
                            if (!self
                                .config
                                .visual_roundtrip_mode
                                || st.mode != 3)
                                && ((-0.1..=0.1).contains(&rotation)
                                    || (89.9..=90.1).contains(&rotation)
                                    || (-90.1..=-89.9).contains(&rotation))
                            {
                                let clipped = if st.has_clip {
                                    match st.clip_bbox {
                                        Some(cb) => {
                                            (cb[2] - cb[0]) <= 0.1
                                                || (cb[3] - cb[1]) <= 0.1
                                                || !ocr_signals::boxes_intersect(cb, bbox)
                                        }
                                        None => true,
                                    }
                                } else {
                                    false
                                };
                                buffer.push(Buffered::Char {
                                    bbox,
                                    size,
                                    advance: adv,
                                    cid,
                                    decode,
                                    font: if f.name == "UNKNOW" {
                                        f.name.clone()
                                    } else {
                                        tokens::canonical_name(
                                            st.font.as_deref().unwrap_or(&f.name),
                                        )
                                    },
                                    font_descent: self
                                        .projected_descents
                                        .get(&(xid, f.name.clone()))
                                        .copied()
                                        .unwrap_or(0.),
                                    font_xref: f.xref,
                                    vertical: m[0] == 0. && m[3] == 0.,
                                    rotation,
                                    xid,
                                    order,
                                    snap: *snap,
                                    render_mode,
                                    visibility: ir::SourceVisibilitySignals {
                                        ca_zero,
                                        white_text,
                                        clipped,
                                        occluded_by_bg: false,
                                    },
                                })
                            } else {
                                buffer.push(Buffered::FilteredChar);
                            }
                        }
                        pos[i] += adv;
                        if cid == 32 && ws != 0. {
                            pos[i] += ws
                        }
                        need = true
                    }
                }
                _ => {
                    return Err(Error::new(
                        "ValueError",
                        "Expected string or numeric text segment",
                    ));
                }
            }
        }
        Ok(())
    }
    fn graphic(
        &mut self,
        snap: &Snapshot,
        target: Option<Matrix>,
    ) -> ir::GraphicStateId {
        let state = GraphicState::Chain {
            tail: snap.tail,
            target_ctm: if snap.has_ctm_aware {
                target.map(to_pdf_matrix)
            } else {
                None
            },
        };
        if let Some(id) = self.pool.find(&self.graphic_states, &state) {
            return id;
        }
        let hash = pool::GraphicPool::hash(&state);
        let id = self.graphic_states.push(state);
        self.pool.insert(hash, id);
        id
    }
    // Commit each completed subtree immediately. Keeping Inline<Box<Node>>
    // until document finalization pads every path to the largest schema payload
    // and makes the temporary tree coexist with the final table/typed Arcs.
    pub(super) fn flush(
        &mut self,
        buffer: &mut Vec<Buffered>,
        expansion: &mut expansion::Expansion,
    ) -> Result<()> {
        for item in buffer.drain(..) {
            match item {
                Buffered::FilteredChar => continue,
                Buffered::Char {
                    bbox,
                    size,
                    advance,
                    cid,
                    decode,
                    font,
                    font_descent,
                    font_xref,
                    vertical,
                    rotation,
                    xid,
                    order,
                    snap,
                    render_mode,
                    visibility,
                } => {
                    let valid_text_entry = decode
                        .clone()
                        .unwrap_or_else(|| format!("(cid:{cid})"));
                    self.valid_text.last_mut().unwrap().push(valid_text_entry);
                    let gs = self.graphic(&snap, None);
                    let descent = font_descent * size / 1000.;
                    let mut vb = if vertical {
                        [bbox[0] - descent, bbox[1], bbox[2] - descent, bbox[3]]
                    } else {
                        [bbox[0], bbox[1] + descent, bbox[2], bbox[3] + descent]
                    };
                    if let Some(b) = self.character_bbox(xid, font_xref, cid)? {
                        let factor = 1. / 1000. * size;
                        let ll = [bbox[0] + b[0] * factor, bbox[1] + b[1] * factor];
                        let ur = [bbox[0] + b[2] * factor, bbox[1] + b[3] * factor];
                        if (ur[0] - ll[0]) * (ur[1] - ll[1]) > 1. {
                            vb = [ll[0], ll[1], ur[0], ur[1]]
                        }
                    }
                    if size == 0. {
                        continue;
                    }
                    let style = self.styles.push(ir::CharacterStyle {
                        graphic_state: gs,
                        font_key: Some(font),
                        font_size: Some(size),
                    });
                    let decode_status = match decode {
                        Some(text) => ir::UnicodeDecodeStatus::Decoded {
                            text: if is_space(&text) { " ".into() } else { text },
                        },
                        None => ir::UnicodeDecodeStatus::FallbackCid { cid },
                    };
                    let render_order = ir::RenderOrder::Original { order, sub: 0 };
                    let ch = ir::ParserCharacter::new(
                        style,
                        to_bbox(bbox),
                        render_order,
                        advance,
                        vertical,
                        rotation,
                        None,
                        false,
                        ir::ParserCharacterPayload::SourceGlyph {
                            cid: cid as i64,
                            decode: decode_status,
                            visual_bbox: to_bbox(vb),
                            scope: to_render_scope(xid),
                            render_mode,
                            visibility,
                        },
                    );
                    self.ungrouped_characters.push(ch);
                }
                Buffered::Curve {
                    path,
                    primitive,
                    ctm,
                    xid,
                    order,
                    snap,
                    clip_id,
                    stroke,
                    fill,
                    evenodd,
                } => {
                    if !self.config.enable_graphic_element_process {
                        continue;
                    }
                    self.charge_clip_output(clip_id, expansion, None)?;
                    let first_pt = match path[0] {
                        ir::PathOp::MoveTo(p)
                        | ir::PathOp::LineTo(p)
                        | ir::PathOp::CurveTo { c1: p, .. }
                        | ir::PathOp::CurveToV { c2: p, .. }
                        | ir::PathOp::CurveToY { c1: p, .. } => [p.x, p.y],
                        ir::PathOp::ClosePath => [0.0, 0.0],
                    };
                    let mut pts = Vec::with_capacity(path.len());
                    for op in &path {
                        let p = match *op {
                            ir::PathOp::MoveTo(p)
                            | ir::PathOp::LineTo(p)
                            | ir::PathOp::CurveTo { to: p, .. }
                            | ir::PathOp::CurveToV { to: p, .. }
                            | ir::PathOp::CurveToY { to: p, .. } => [p.x, p.y],
                            ir::PathOp::ClosePath => first_pt,
                        };
                        pts.push(pt(ctm, p));
                    }
                    if path.len() > 3
                        && matches!(path[path.len() - 2], ir::PathOp::LineTo(_))
                        && matches!(path[path.len() - 1], ir::PathOp::ClosePath)
                        && pts[pts.len() - 2] == pts[0]
                    {
                        pts.pop();
                    }
                    let bbox = bounds(pts.into_iter());
                    let gs = self.graphic(&snap, Some(ctm));
                    let curve_ctm = self.curve_ctm(ctm);
                    let primitive_rect = primitive.map(|args| [args[0], args[1], args[2], args[3]]);
                    self.curves.push(ir::ParserCurve::new(
                        to_bbox(bbox),
                        gs,
                        clip_id,
                        to_render_scope(xid),
                        ir::RenderOrder::Original { order, sub: 0 },
                        curve_ctm,
                        ir::CurveKind::Path {
                            fill_background: fill,
                            stroke_path: stroke,
                            evenodd,
                            primitive_rect,
                            segments: path,
                            render_in_normal_mode: true,
                        },
                    ));
                }
                Buffered::Shading {
                    name,
                    ctm,
                    xid,
                    order,
                    snap,
                    clip_id,
                } => {
                    if !self.config.enable_graphic_element_process {
                        continue;
                    }
                    self.charge_clip_output(clip_id, expansion, None)?;
                    let gs = self.graphic(&snap, Some(ctm));
                    let curve_ctm = self.curve_ctm(ctm);
                    self.curves.push(ir::ParserCurve::new(
                        to_bbox([0.; 4]),
                        gs,
                        clip_id,
                        to_render_scope(xid),
                        ir::RenderOrder::Original { order, sub: 0 },
                        curve_ctm,
                        ir::CurveKind::Shading { name },
                    ));
                }
            }
        }
        Ok(())
    }
    pub(super) fn form(
        &mut self,
        ctm: Matrix,
        xid: i64,
        name: &str,
        bbox: [f64; 4],
        matrix: Matrix,
        snap: &Snapshot,
        clip_id: Option<ir::ClipId>,
        text_clip: Option<ir::TextClip>,
        target_xobj_id: Option<ir::XobjId>,
    ) -> Result<()> {
        let combined = mul(matrix, ctm);
        let b = bounds(
            [
                [bbox[0], bbox[1]],
                [bbox[0] + bbox[2], bbox[1]],
                [bbox[0], bbox[1] + bbox[3]],
                [bbox[0] + bbox[2], bbox[1] + bbox[3]],
            ]
            .into_iter()
            .map(|p| pt(combined, p)),
        );
        let gs = self.graphic(snap, Some(ctm));
        let order = self.order();
        self.forms.push(ir::ParserFormInstance::new(
            to_bbox(b),
            gs,
            clip_id,
            text_clip,
            to_pdf_matrix(ctm),
            ir::FormPayload::XobjRef {
                name: name.into(),
                target_xobj_id,
            },
            to_render_scope(xid),
            ir::RenderOrder::Original { order, sub: 0 },
        ));
        Ok(())
    }
    pub(super) fn inline_image(
        &mut self,
        ctm: Matrix,
        xid: i64,
        snap: &Snapshot,
        clip_id: Option<ir::ClipId>,
        params: &[(String, Token)],
        data: &[u8],
    ) -> Result<()> {
        let structured_params = params
            .iter()
            .map(|(k, v)| (tokens::decode_name(k), token_to_inline_value(v)))
            .collect();
        let b = bounds(
            [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]
                .into_iter()
                .map(|p| pt(ctm, p)),
        );
        let gs = self.graphic(snap, Some(ctm));
        let order = self.order();
        self.forms.push(ir::ParserFormInstance::new(
            to_bbox(b),
            gs,
            clip_id,
            None,
            to_pdf_matrix(ctm),
            ir::FormPayload::InlineImage {
                params: structured_params,
                data: data.to_vec(),
            },
            to_render_scope(xid),
            ir::RenderOrder::Original { order, sub: 0 },
        ));
        Ok(())
    }
}

fn token_to_inline_value(token: &Token) -> ir::InlineImageValue {
    match token {
        Token::Int(n) => ir::InlineImageValue::Int(*n),
        Token::Real(n) => ir::InlineImageValue::Real(*n),
        Token::Name(n) => ir::InlineImageValue::Name(tokens::decode_name(n)),
        Token::Str(bytes, _) => ir::InlineImageValue::Bytes(bytes.clone()),
        Token::Array(items) => {
            ir::InlineImageValue::Array(items.iter().map(token_to_inline_value).collect())
        }
        Token::Dict(entries) => ir::InlineImageValue::Dict(
            entries
                .iter()
                .map(|(k, v)| (tokens::decode_name(k), token_to_inline_value(v)))
                .collect(),
        ),
        Token::Word(w) => ir::InlineImageValue::Keyword(w.clone()),
        Token::Inline(..) => ir::InlineImageValue::Keyword(token.pdf()),
    }
}

// Compensated sum of two squares, followed by a square-root correction.
// Python math.hypot uses compensated arithmetic rather than the platform hypot.
#[cfg(test)]
fn python_hypot(a: f64, b: f64) -> f64 {
    let max = a.abs().max(b.abs());
    if a.is_infinite() || b.is_infinite() {
        return f64::INFINITY;
    }
    if !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    if max == 0. {
        return 0.;
    }
    let exponent = ((max.to_bits() >> 52) & 2047) as i32 - 1023;
    let scale = 2f64.powi(-exponent.clamp(-1022, 1022));
    let x = a * scale;
    let y = b * scale;
    let xx = x * x;
    let yy = y * y;
    let sum = xx + yy;
    let z = sum - xx;
    let error = (xx - (sum - z)) + (yy - z) + x.mul_add(x, -xx) + y.mul_add(y, -yy);
    let h = sum.sqrt();
    let correction = h.mul_add(-h, sum) + error;
    (h + correction / (2. * h)) / scale
}
fn is_space(s: &str) -> bool {
    crate::valid_text::is_space(s)
}
