use std::collections::BTreeSet;

use syn::{Error, Ident, Result, Type, TypePath, visit::Visit};

use crate::dsl::{Assignment, Field, Object, ObjectData, Slice, ValueData, VariantList};

pub(crate) struct DagInfo {
    /// For each stage index `i`, the set of stage indices reachable from `i` (including `i`).
    pub reachable: Vec<BTreeSet<usize>>,
}

pub(crate) fn validate(slice: &Slice) -> Result<DagInfo> {
    unique(slice.stages.iter().map(|s| &s.name), "stage")?;
    let dag = validate_dag(slice)?;

    unique(
        slice
            .ids
            .iter()
            .map(|id| &id.name)
            .chain(slice.values.iter().map(|v| &v.name))
            .chain(slice.objects.iter().map(|object| &object.name))
            .chain(slice.supporting_enums.iter().map(|item| &item.ident)),
        "data declaration",
    )?;

    for id in &slice.ids {
        if !referenced_objects(slice, &id.inner)?.is_empty() {
            return Err(Error::new_spanned(
                &id.inner,
                "#[id] inner type cannot refer to staged objects",
            ));
        }
    }

    for val in &slice.values {
        match &val.data {
            ValueData::Struct(fields) => {
                unique(fields.iter().map(|f| &f.name), "field")?;
                for field in fields {
                    if !referenced_objects(slice, &field.ty)?.is_empty() {
                        return Err(Error::new_spanned(
                            &field.ty,
                            "#[value] structs cannot refer to staged objects",
                        ));
                    }
                }
            }
            ValueData::Enum(variants) => {
                unique(variants.iter().map(|v| &v.ident), "variant")?;
                for field in variants.iter().flat_map(|v| &v.fields) {
                    if !referenced_objects(slice, &field.ty)?.is_empty() {
                        return Err(Error::new_spanned(
                            &field.ty,
                            "#[value] enums cannot refer to staged objects",
                        ));
                    }
                }
            }
        }
    }

    for item in &slice.supporting_enums {
        unique(
            item.variants.iter().map(|variant| &variant.ident),
            "variant",
        )?;
        for field in item.variants.iter().flat_map(|variant| &variant.fields) {
            if !referenced_objects(slice, &field.ty)?.is_empty() {
                return Err(Error::new_spanned(
                    &field.ty,
                    "supporting enums cannot refer to staged objects",
                ));
            }
        }
    }

    for object in &slice.objects {
        let born = slice.stage_index(&object.generated_at)?;
        let alive = &dag.reachable[born];
        match &object.data {
            ObjectData::Struct(fields) => {
                unique(fields.iter().map(|field| &field.name), "field")?;
                for field in fields {
                    validate_field(slice, &dag, object, born, alive, field)?;
                }
            }
            ObjectData::Enum { variants, subsets } => {
                unique(variants.iter().map(|variant| &variant.ident), "variant")?;
                if let Some(subsets) = subsets {
                    validate_subsets(slice, object, alive, variants, subsets)?;
                }
                for variant in variants {
                    for field in &variant.fields {
                        let targets = referenced_objects(slice, &field.ty)?;
                        for &stage_idx in alive {
                            let stage = &slice.stages[stage_idx].name;
                            if includes_variant(subsets.as_deref(), stage, &variant.ident) {
                                check_references(slice, &dag, stage, &targets)?;
                                if !object.has_stage_type()
                                    && targets.iter().any(|target| target.has_stage_type())
                                {
                                    return Err(Error::new_spanned(
                                        &field.ty,
                                        "shared enum variants cannot contain stage-specific types",
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(dag)
}

fn validate_dag(slice: &Slice) -> Result<DagInfo> {
    let n = slice.stages.len();
    let mut edges = vec![Vec::new(); n];
    for (idx, stage) in slice.stages.iter().enumerate() {
        unique(stage.next.iter(), "next target")?;
        for target in &stage.next {
            let target_idx = slice.stage_index(target)?;
            if target_idx == idx {
                return Err(Error::new(
                    target.span(),
                    format!("stage `{}` cannot point to itself", stage.name),
                ));
            }
            edges[idx].push(target_idx);
        }
    }

    // Detect cycles via 3-color DFS (0 = unvisited, 1 = visiting, 2 = done).
    let mut color = vec![0u8; n];
    for start in 0..n {
        if color[start] == 0 {
            dfs_cycle(slice, &edges, start, &mut color)?;
        }
    }

    // Compute reachable sets (reflexive transitive closure).
    let mut reachable = vec![BTreeSet::new(); n];
    for i in (0..n).rev() {
        reachable[i].insert(i);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for u in 0..n {
            for &v in &edges[u] {
                let extra: Vec<usize> = reachable[v]
                    .iter()
                    .copied()
                    .filter(|x| !reachable[u].contains(x))
                    .collect();
                if !extra.is_empty() {
                    reachable[u].extend(extra);
                    changed = true;
                }
            }
        }
    }

    Ok(DagInfo { reachable })
}

fn dfs_cycle(
    slice: &Slice,
    edges: &[Vec<usize>],
    node: usize,
    color: &mut [u8],
) -> Result<()> {
    color[node] = 1;
    for &next in &edges[node] {
        match color[next] {
            1 => {
                return Err(Error::new(
                    slice.stages[next].name.span(),
                    format!(
                        "cycle detected in Stages DAG involving `{}`",
                        slice.stages[next].name
                    ),
                ));
            }
            0 => dfs_cycle(slice, edges, next, color)?,
            _ => {}
        }
    }
    color[node] = 2;
    Ok(())
}

fn validate_field(
    slice: &Slice,
    dag: &DagInfo,
    object: &Object,
    born: usize,
    alive: &BTreeSet<usize>,
    field: &Field,
) -> Result<()> {
    if field.is_diagnostic_only() {
        return Ok(());
    }
    let targets = referenced_objects(slice, &field.ty)?;
    for stage in &field.reads {
        let stage_idx = slice.stage_index(stage)?;
        if !alive.contains(&stage_idx) {
            return Err(Error::new(
                stage.span(),
                format!(
                    "{}.{} has permissions at {stage}, which is not reachable from {} ({})",
                    object.name, field.name, object.name, object.generated_at
                ),
            ));
        }
        check_references(slice, dag, stage, &targets)?;
    }

    if field.contains {
        let [target] = targets.as_slice() else {
            return Err(Error::new_spanned(
                &field.ty,
                "#[contains] requires one staged object type",
            ));
        };
        let target_born = slice.stage_index(&target.generated_at)?;
        let read_indices: BTreeSet<usize> = field
            .reads
            .iter()
            .map(|s| slice.stage_index(s))
            .collect::<Result<_>>()?;
        let write_indices: BTreeSet<usize> = field
            .writes
            .iter()
            .map(|s| slice.stage_index(s))
            .collect::<Result<_>>()?;
        // Minimal elements in the DAG among `read_indices` and `write_indices`.
        let minimal_reads: Vec<usize> = read_indices
            .iter()
            .copied()
            .filter(|&r| {
                !read_indices
                    .iter()
                    .any(|&other| other != r && dag.reachable[other].contains(&r))
            })
            .collect();
        let minimal_writes: Vec<usize> = write_indices
            .iter()
            .copied()
            .filter(|&w| {
                !write_indices
                    .iter()
                    .any(|&other| other != w && dag.reachable[other].contains(&w))
            })
            .collect();
        if target_born != born && dag.reachable[born].contains(&target_born) {
            if minimal_writes != [target_born] {
                let first_write = minimal_writes
                    .first()
                    .map_or_else(|| "never".to_owned(), |&i| slice.stages[i].name.to_string());
                return Err(Error::new(
                    field.name.span(),
                    format!(
                        "{}.{} first writes at {first_write}, but {} is generated at {}",
                        object.name, field.name, target.name, target.generated_at
                    ),
                ));
            }
        } else if minimal_reads.is_empty()
            || !minimal_reads.iter().all(|r| write_indices.contains(r))
            || minimal_writes != minimal_reads
        {
            let first_write = minimal_writes
                .first()
                .map_or_else(|| "never".to_owned(), |&i| slice.stages[i].name.to_string());
            return Err(Error::new(
                field.name.span(),
                format!(
                    "{}.{} first writes at {first_write}, which must match its earliest readable stage",
                    object.name, field.name
                ),
            ));
        }
    }

    Ok(())
}

fn validate_subsets(
    slice: &Slice,
    object: &Object,
    alive: &BTreeSet<usize>,
    variants: &[syn::Variant],
    subsets: &[Assignment<VariantList>],
) -> Result<()> {
    unique(
        subsets.iter().map(|entry| &entry.stage),
        "variant subset stage",
    )?;
    for entry in subsets {
        let stage_idx = slice.stage_index(&entry.stage)?;
        if !alive.contains(&stage_idx) {
            return Err(Error::new(
                entry.stage.span(),
                format!(
                    "{} has variants at {}, which is not reachable from {}",
                    object.name, entry.stage, object.generated_at
                ),
            ));
        }
        unique(entry.value.0.iter(), "subset variant")?;
        for variant in &entry.value.0 {
            if !variants.iter().any(|item| item.ident == *variant) {
                return Err(Error::new(
                    variant.span(),
                    format!("unknown {} variant `{variant}`", object.name),
                ));
            }
        }
    }
    for &stage_idx in alive {
        let stage = &slice.stages[stage_idx].name;
        if !subsets.iter().any(|entry| entry.stage == *stage) {
            return Err(Error::new(
                object.name.span(),
                format!("{} has no variant subset for {stage}", object.name),
            ));
        }
    }
    Ok(())
}

pub(crate) fn includes_variant(
    subsets: Option<&[Assignment<VariantList>]>,
    stage: &Ident,
    variant: &Ident,
) -> bool {
    subsets.is_none_or(|entries| {
        entries
            .iter()
            .any(|entry| entry.stage == *stage && entry.value.0.contains(variant))
    })
}

fn unique<'a>(names: impl IntoIterator<Item = &'a Ident>, label: &str) -> Result<()> {
    let mut seen = BTreeSet::new();
    for name in names {
        if !seen.insert(name.to_string()) {
            return Err(Error::new(
                name.span(),
                format!("duplicate {label} `{name}`"),
            ));
        }
    }
    Ok(())
}

fn check_references(
    slice: &Slice,
    dag: &DagInfo,
    stage: &Ident,
    targets: &[&Object],
) -> Result<()> {
    let stage_idx = slice.stage_index(stage)?;
    for target in targets {
        let target_born = slice.stage_index(&target.generated_at)?;
        if !dag.reachable[target_born].contains(&stage_idx) {
            return Err(Error::new(
                stage.span(),
                format!(
                    "{stage} references {} before/outside its lifetime starting at {}",
                    target.name, target.generated_at
                ),
            ));
        }
    }
    Ok(())
}

fn referenced_objects<'a>(slice: &'a Slice, ty: &Type) -> Result<Vec<&'a Object>> {
    struct References<'a> {
        slice: &'a Slice,
        targets: Vec<&'a Object>,
        error: Option<Error>,
    }

    impl<'ast> Visit<'ast> for References<'_> {
        fn visit_type(&mut self, ty: &'ast Type) {
            match ty {
                Type::Path(path) => self.visit_type_path(path),
                Type::Array(arr) => self.visit_type(&arr.elem),
                Type::Tuple(tuple) => {
                    for elem in &tuple.elems {
                        self.visit_type(elem);
                    }
                }
                _ => self.error = Some(Error::new_spanned(ty, "expected a named data type")),
            }
        }

        fn visit_type_path(&mut self, ty: &'ast TypePath) {
            let Some(segment) = ty.path.segments.first().filter(|_| {
                ty.path.segments.len() == 1 && ty.qself.is_none() && ty.path.leading_colon.is_none()
            }) else {
                self.error = Some(Error::new_spanned(ty, "expected an unqualified data type"));
                return;
            };
            if let Some(object) = self.slice.object(&segment.ident) {
                if !segment.arguments.is_empty() {
                    self.error = Some(Error::new_spanned(
                        ty,
                        "staged object references take no type arguments",
                    ));
                }
                self.targets.push(object);
            }
            match &segment.arguments {
                syn::PathArguments::None => {}
                syn::PathArguments::AngleBracketed(args) => {
                    for arg in &args.args {
                        if let syn::GenericArgument::Type(arg) = arg {
                            self.visit_type(arg);
                        } else {
                            self.error =
                                Some(Error::new_spanned(arg, "expected a data type argument"));
                        }
                    }
                }
                args => self.error = Some(Error::new_spanned(args, "expected a named data type")),
            }
        }
    }

    let mut references = References {
        slice,
        targets: Vec::new(),
        error: None,
    };
    references.visit_type(ty);
    match references.error {
        Some(error) => Err(error),
        None => Ok(references.targets),
    }
}
