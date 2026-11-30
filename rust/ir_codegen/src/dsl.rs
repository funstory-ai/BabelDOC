use std::collections::{BTreeMap, BTreeSet};

use syn::{
    Attribute, Error, Fields, FieldsNamed, FieldsUnnamed, Ident, Item, ItemEnum, Result, Token,
    Type, Visibility,
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    spanned::Spanned,
};

pub(crate) struct Slice {
    pub stages: Vec<StageDecl>,
    pub ids: Vec<IdDecl>,
    pub values: Vec<ValueDecl>,
    pub supporting_enums: Vec<ItemEnum>,
    pub objects: Vec<Object>,
}

pub(crate) struct StageDecl {
    pub name: Ident,
    pub next: Vec<Ident>,
}

pub(crate) struct IdDecl {
    pub name: Ident,
    pub inner: Type,
}

pub(crate) struct ValueDecl {
    pub name: Ident,
    pub copy: bool,
    pub data: ValueData,
}

pub(crate) enum ValueData {
    Struct(Vec<ValueField>),
    Enum(Vec<syn::Variant>),
}

pub(crate) struct ValueField {
    pub name: Ident,
    pub ty: Type,
}

pub(crate) struct Object {
    pub name: Ident,
    pub generated_at: Ident,
    pub data: ObjectData,
}

pub(crate) enum ObjectData {
    Struct(Vec<Field>),
    Enum {
        variants: Vec<syn::Variant>,
        subsets: Option<Vec<Assignment<VariantList>>>,
    },
}

pub(crate) struct Field {
    pub name: Ident,
    pub ty: Type,
    pub diagnostic: bool,
    pub contains: bool,
    pub reads: Vec<Ident>,
    pub writes: Vec<Ident>,
    pub has_stage_attr: bool,
}

pub(crate) struct Assignment<T> {
    pub stage: Ident,
    pub value: T,
}

impl<T: Parse> Parse for Assignment<T> {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let stage = input.parse()?;
        input.parse::<Token![=]>()?;
        let value = input.parse()?;
        Ok(Self { stage, value })
    }
}

pub(crate) struct VariantList(pub Vec<Ident>);

impl Parse for VariantList {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let contents;
        syn::bracketed!(contents in input);
        Ok(Self(
            Punctuated::<Ident, Token![,]>::parse_terminated(&contents)?
                .into_iter()
                .collect(),
        ))
    }
}

struct StageSetMacro {
    name: Ident,
    items: Vec<Ident>,
}

impl Parse for StageSetMacro {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let name: Ident = input.parse()?;
        input.parse::<Token![=]>()?;
        let contents;
        syn::bracketed!(contents in input);
        let items: Vec<Ident> = Punctuated::<Ident, Token![,]>::parse_terminated(&contents)?
            .into_iter()
            .collect();
        Ok(Self { name, items })
    }
}

enum StagePermArg {
    Read(Vec<Ident>),
    Write(Vec<Ident>),
}

impl Parse for StagePermArg {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let key: Ident = input.parse()?;
        input.parse::<Token![=]>()?;
        let list: VariantList = input.parse()?;
        match key.to_string().as_str() {
            "read" => Ok(Self::Read(list.0)),
            "write" => Ok(Self::Write(list.0)),
            _ => Err(Error::new(
                key.span(),
                "expected `read` or `write` in #[stage(...)]",
            )),
        }
    }
}

impl Slice {
    pub fn parse(source: &str) -> Result<Self> {
        let file = syn::parse_file(source)?;
        if let Some(attribute) = file.attrs.iter().find(|attr| !is_doc(attr)) {
            return Err(Error::new_spanned(attribute, "unexpected file attribute"));
        }
        let mut items = file.items.into_iter();
        let stages = match items.next() {
            Some(Item::Enum(item)) if item.ident == "Stages" => parse_stages_enum(item)?,
            item => {
                return Err(Error::new(
                    item.as_ref()
                        .map_or_else(proc_macro2::Span::call_site, Spanned::span),
                    "first declaration must be the ordered Stages enum",
                ));
            }
        };

        let stage_names: BTreeSet<String> = stages.iter().map(|s| s.name.to_string()).collect();
        let mut stage_sets: BTreeMap<String, Vec<Ident>> = BTreeMap::new();
        let mut ids = Vec::new();
        let mut values = Vec::new();
        let mut supporting_enums = Vec::new();
        let mut objects = Vec::new();

        for item in items {
            match item {
                Item::Macro(mac) => {
                    if !mac.attrs.iter().all(is_doc) {
                        return Err(Error::new_spanned(mac, "unexpected attribute on macro"));
                    }
                    if !mac.mac.path.is_ident("stage_set") {
                        return Err(Error::new_spanned(
                            mac,
                            "only `stage_set!(Name = [...]);` macro is allowed in DSL",
                        ));
                    }
                    let decl: StageSetMacro = syn::parse2(mac.mac.tokens)?;
                    let set_name = decl.name.to_string();
                    if stage_names.contains(&set_name) {
                        return Err(Error::new(
                            decl.name.span(),
                            format!("stage_set `{set_name}` conflicts with a Stages variant"),
                        ));
                    }
                    if stage_sets.contains_key(&set_name) {
                        return Err(Error::new(
                            decl.name.span(),
                            format!("duplicate stage_set `{set_name}`"),
                        ));
                    }
                    if decl.items.is_empty() {
                        return Err(Error::new(
                            decl.name.span(),
                            format!("stage_set `{set_name}` cannot be empty"),
                        ));
                    }
                    let expanded = expand_stage_list(&decl.items, &stage_names, &stage_sets)?;
                    stage_sets.insert(set_name, expanded);
                }
                Item::Struct(item) => {
                    if !item.generics.params.is_empty() || item.generics.where_clause.is_some() {
                        return Err(Error::new_spanned(
                            item.generics,
                            "generics are not supported in DSL structs",
                        ));
                    }
                    if has_attr(&item.attrs, "id") {
                        check_attributes(&item.attrs, &["id"])?;
                        if !marker(&item.attrs, "id")? {
                            return Err(Error::new_spanned(item, "#[id] takes no arguments"));
                        }
                        let Fields::Unnamed(FieldsUnnamed { unnamed, .. }) = item.fields else {
                            return Err(Error::new_spanned(
                                item.fields,
                                "#[id] must be a single-field tuple struct",
                            ));
                        };
                        if unnamed.len() != 1 {
                            return Err(Error::new_spanned(
                                unnamed,
                                "#[id] must have exactly one field",
                            ));
                        }
                        let inner = unnamed.into_iter().next().expect("checked len == 1");
                        check_attributes(&inner.attrs, &[])?;
                        ids.push(IdDecl {
                            name: item.ident,
                            inner: inner.ty,
                        });
                    } else if has_attr(&item.attrs, "value") {
                        check_attributes(&item.attrs, &["value"])?;
                        let copy = parse_value_copy(&item.attrs)?;
                        let Fields::Named(fields) = item.fields else {
                            return Err(Error::new_spanned(
                                item.fields,
                                "#[value] struct must have named fields",
                            ));
                        };
                        let fields = fields
                            .named
                            .into_iter()
                            .map(parse_value_field)
                            .collect::<Result<_>>()?;
                        values.push(ValueDecl {
                            name: item.ident,
                            copy,
                            data: ValueData::Struct(fields),
                        });
                    } else {
                        let name = item.ident;
                        let generated_at = parse_object_header(&item.attrs, &name, false)?;
                        let Fields::Named(fields) = item.fields else {
                            return Err(Error::new_spanned(
                                item.fields,
                                "expected named object fields",
                            ));
                        };
                        let fields = fields
                            .named
                            .into_iter()
                            .map(|f| Field::parse(f, &stage_names, &stage_sets))
                            .collect::<Result<_>>()?;
                        objects.push(Object {
                            name,
                            generated_at,
                            data: ObjectData::Struct(fields),
                        });
                    }
                }
                Item::Enum(item) => {
                    validate_enum_syntax(&item)?;
                    let non_doc_count = item.attrs.iter().filter(|a| !is_doc(a)).count();
                    if non_doc_count == 0 {
                        supporting_enums.push(item);
                        continue;
                    }
                    if has_attr(&item.attrs, "value") {
                        check_attributes(&item.attrs, &["value"])?;
                        let copy = parse_value_copy(&item.attrs)?;
                        values.push(ValueDecl {
                            name: item.ident,
                            copy,
                            data: ValueData::Enum(item.variants.into_iter().collect()),
                        });
                        continue;
                    }
                    let name = item.ident;
                    let generated_at = parse_object_header(&item.attrs, &name, true)?;
                    let subsets = attribute(&item.attrs, "variants")?
                        .map(|attr| parse_variants_attr(attr, &stage_names, &stage_sets))
                        .transpose()?;
                    let data = ObjectData::Enum {
                        variants: item.variants.into_iter().collect(),
                        subsets,
                    };
                    objects.push(Object {
                        name,
                        generated_at,
                        data,
                    });
                }
                _ => return Err(Error::new_spanned(item, "expected a data struct or enum")),
            }
        }

        Ok(Self {
            stages,
            ids,
            values,
            supporting_enums,
            objects,
        })
    }

    pub fn stage_index(&self, stage: &Ident) -> Result<usize> {
        self.stages
            .iter()
            .position(|s| s.name == *stage)
            .ok_or_else(|| Error::new(stage.span(), format!("unknown stage `{stage}`")))
    }

    pub fn object(&self, name: &Ident) -> Option<&Object> {
        self.objects.iter().find(|object| object.name == *name)
    }
}

impl Object {
    pub fn has_stage_type(&self) -> bool {
        match &self.data {
            ObjectData::Struct(_) => true,
            ObjectData::Enum {
                subsets: Some(subsets),
                ..
            } => {
                let Some(first) = subsets.first() else {
                    return false;
                };
                subsets.iter().skip(1).any(|entry| {
                    entry.value.0.len() != first.value.0.len()
                        || !entry
                            .value
                            .0
                            .iter()
                            .all(|variant| first.value.0.contains(variant))
                })
            }
            ObjectData::Enum { subsets: None, .. } => false,
        }
    }
}

impl Field {
    fn parse(
        field: syn::Field,
        stage_names: &BTreeSet<String>,
        stage_sets: &BTreeMap<String, Vec<Ident>>,
    ) -> Result<Self> {
        check_attributes(&field.attrs, &["stage", "diagnostic", "contains"])?;
        let diagnostic = marker(&field.attrs, "diagnostic")?;
        let contains = marker(&field.attrs, "contains")?;
        let stage_attr = attribute(&field.attrs, "stage")?;
        if diagnostic && stage_attr.is_none() && contains {
            return Err(Error::new_spanned(
                field,
                "diagnostic-only fields cannot contain objects",
            ));
        }

        let (reads, writes, has_stage_attr) = if let Some(attr) = stage_attr {
            let args =
                attr.parse_args_with(Punctuated::<StagePermArg, Token![,]>::parse_terminated)?;
            let mut raw_reads: Option<Vec<Ident>> = None;
            let mut raw_writes: Option<Vec<Ident>> = None;
            for arg in args {
                match arg {
                    StagePermArg::Read(items) => {
                        if raw_reads.is_some() {
                            return Err(Error::new_spanned(attr, "duplicate `read` list"));
                        }
                        raw_reads = Some(items);
                    }
                    StagePermArg::Write(items) => {
                        if raw_writes.is_some() {
                            return Err(Error::new_spanned(attr, "duplicate `write` list"));
                        }
                        raw_writes = Some(items);
                    }
                }
            }
            if raw_reads.is_none() && raw_writes.is_none() {
                return Err(Error::new_spanned(
                    attr,
                    "#[stage(...)] must specify `read` and/or `write`",
                ));
            }
            let writes = match raw_writes {
                Some(items) => expand_stage_list(&items, stage_names, stage_sets)?,
                None => Vec::new(),
            };
            let mut reads = match raw_reads {
                Some(items) => expand_stage_list(&items, stage_names, stage_sets)?,
                None => Vec::new(),
            };
            // `write` implies `read`.
            for w in &writes {
                if !reads.iter().any(|r| r == w) {
                    reads.push(w.clone());
                }
            }
            if reads.is_empty() {
                return Err(Error::new_spanned(
                    attr,
                    "#[stage(...)] must grant access to at least one stage",
                ));
            }
            (reads, writes, true)
        } else {
            (Vec::new(), Vec::new(), false)
        };

        Ok(Self {
            name: field.ident.expect("named field"),
            ty: field.ty,
            diagnostic,
            contains,
            reads,
            writes,
            has_stage_attr,
        })
    }

    pub fn is_diagnostic_only(&self) -> bool {
        self.diagnostic && !self.has_stage_attr
    }

    pub fn reads(&self, stage: &Ident) -> bool {
        self.reads.iter().any(|s| s == stage)
    }

    pub fn writes(&self, stage: &Ident) -> bool {
        self.writes.iter().any(|s| s == stage)
    }
}

fn parse_stages_enum(item: ItemEnum) -> Result<Vec<StageDecl>> {
    if !item.generics.params.is_empty() || item.generics.where_clause.is_some() {
        return Err(Error::new_spanned(
            &item.generics,
            "Stages enum cannot have generics",
        ));
    }
    check_attributes(&item.attrs, &[])?;
    if item.variants.is_empty() {
        return Err(Error::new_spanned(item, "Stages enum cannot be empty"));
    }
    item.variants
        .into_iter()
        .map(|variant| {
            if !matches!(variant.fields, Fields::Unit) || variant.discriminant.is_some() {
                return Err(Error::new_spanned(variant, "expected a unit stage name"));
            }
            check_attributes(&variant.attrs, &["next"])?;
            let next = attribute(&variant.attrs, "next")?
                .map(|attr| {
                    let list =
                        attr.parse_args_with(Punctuated::<Ident, Token![,]>::parse_terminated)?;
                    let next: Vec<Ident> = list.into_iter().collect();
                    if next.is_empty() {
                        return Err(Error::new_spanned(attr, "#[next(...)] cannot be empty"));
                    }
                    Ok(next)
                })
                .transpose()?
                .unwrap_or_default();
            Ok(StageDecl {
                name: variant.ident,
                next,
            })
        })
        .collect()
}

fn expand_stage_list(
    items: &[Ident],
    stage_names: &BTreeSet<String>,
    stage_sets: &BTreeMap<String, Vec<Ident>>,
) -> Result<Vec<Ident>> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for item in items {
        let key = item.to_string();
        if let Some(expanded) = stage_sets.get(&key) {
            for s in expanded {
                if !seen.insert(s.to_string()) {
                    return Err(Error::new(
                        item.span(),
                        format!("duplicate stage `{s}` after expanding `{key}`"),
                    ));
                }
                out.push(Ident::new(&s.to_string(), item.span()));
            }
        } else if stage_names.contains(&key) {
            if !seen.insert(key.clone()) {
                return Err(Error::new(
                    item.span(),
                    format!("duplicate stage `{key}`"),
                ));
            }
            out.push(item.clone());
        } else {
            return Err(Error::new(
                item.span(),
                format!("unknown stage `{key}`"),
            ));
        }
    }
    Ok(out)
}

fn parse_variants_attr(
    attr: &Attribute,
    stage_names: &BTreeSet<String>,
    stage_sets: &BTreeMap<String, Vec<Ident>>,
) -> Result<Vec<Assignment<VariantList>>> {
    let raw: Vec<Assignment<VariantList>> = attr
        .parse_args_with(Punctuated::<Assignment<VariantList>, Token![,]>::parse_terminated)?
        .into_iter()
        .collect();
    let mut expanded = Vec::new();
    for entry in raw {
        let key = entry.stage.to_string();
        if let Some(stages) = stage_sets.get(&key) {
            for s in stages {
                expanded.push(Assignment {
                    stage: Ident::new(&s.to_string(), entry.stage.span()),
                    value: VariantList(entry.value.0.clone()),
                });
            }
        } else if stage_names.contains(&key) {
            expanded.push(entry);
        } else {
            return Err(Error::new(
                entry.stage.span(),
                format!("unknown stage `{key}`"),
            ));
        }
    }
    Ok(expanded)
}

fn parse_value_copy(attrs: &[Attribute]) -> Result<bool> {
    let attr = attribute(attrs, "value")?.expect("checked has_attr");
    match &attr.meta {
        syn::Meta::Path(_) => Ok(false),
        syn::Meta::List(_) => {
            let ident: Ident = attr.parse_args()?;
            if ident == "copy" {
                Ok(true)
            } else {
                Err(Error::new(ident.span(), "expected `copy` in #[value(...)]"))
            }
        }
        syn::Meta::NameValue(_) => Err(Error::new_spanned(attr, "expected #[value] or #[value(copy)]")),
    }
}

fn parse_value_field(field: syn::Field) -> Result<ValueField> {
    check_attributes(&field.attrs, &["diagnostic"])?;
    if !matches!(field.vis, Visibility::Public(_)) {
        return Err(Error::new_spanned(
            &field,
            "#[value] struct fields must be `pub`",
        ));
    }
    Ok(ValueField {
        name: field.ident.expect("named field"),
        ty: field.ty,
    })
}

fn validate_enum_syntax(item: &ItemEnum) -> Result<()> {
    if !item.generics.params.is_empty() || item.generics.where_clause.is_some() {
        return Err(Error::new_spanned(
            &item.generics,
            "expected a plain data enum",
        ));
    }
    for variant in &item.variants {
        check_attributes(&variant.attrs, &[])?;
        if variant.discriminant.is_some() {
            return Err(Error::new_spanned(variant, "expected a plain data variant"));
        }
        match &variant.fields {
            Fields::Unit => {}
            Fields::Named(FieldsNamed { named, .. })
                if named.iter().all(|field| field.attrs.iter().all(is_doc)) => {}
            Fields::Unnamed(fields)
                if fields.unnamed.iter().all(|field| field.attrs.iter().all(is_doc)) => {}
            fields => {
                return Err(Error::new_spanned(
                    fields,
                    "expected unannotated variant fields",
                ));
            }
        }
    }
    Ok(())
}

fn parse_object_header(attrs: &[Attribute], name: &Ident, allow_variants: bool) -> Result<Ident> {
    let allowed: &[_] = if allow_variants {
        &["object", "variants"]
    } else {
        &["object"]
    };
    check_attributes(attrs, allowed)?;
    let object = attribute(attrs, "object")?
        .ok_or_else(|| Error::new(name.span(), "missing #[object(generated_at = Stage)]"))?;
    object.parse_args_with(|input: ParseStream<'_>| {
        let key: Ident = input.parse()?;
        if key != "generated_at" {
            return Err(Error::new(key.span(), "expected generated_at"));
        }
        input.parse::<Token![=]>()?;
        input.parse()
    })
}

fn is_doc(attr: &Attribute) -> bool {
    attr.path().is_ident("doc")
}

fn has_attr(attrs: &[Attribute], name: &str) -> bool {
    attrs.iter().any(|attr| attr.path().is_ident(name))
}

fn check_attributes(attrs: &[Attribute], allowed: &[&str]) -> Result<()> {
    for attr in attrs {
        if is_doc(attr) {
            continue;
        }
        if !allowed.iter().any(|name| attr.path().is_ident(name)) {
            return Err(Error::new_spanned(attr, "unknown DSL attribute"));
        }
    }
    Ok(())
}

fn attribute<'a>(attrs: &'a [Attribute], name: &str) -> Result<Option<&'a Attribute>> {
    let mut matches = attrs.iter().filter(|attr| attr.path().is_ident(name));
    let attr = matches.next();
    if let Some(duplicate) = matches.next() {
        return Err(Error::new_spanned(duplicate, "duplicate DSL attribute"));
    }
    Ok(attr)
}

fn marker(attrs: &[Attribute], name: &str) -> Result<bool> {
    let Some(attr) = attribute(attrs, name)? else {
        return Ok(false);
    };
    if !matches!(attr.meta, syn::Meta::Path(_)) {
        return Err(Error::new_spanned(attr, "expected a bare marker"));
    }
    Ok(true)
}
