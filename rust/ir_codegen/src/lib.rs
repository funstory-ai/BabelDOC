mod dsl;
mod emit;
mod validate;

/// Parse and validate a pure-data IR DSL file, then render deterministic Rust code.
pub fn generate(source: &str) -> syn::Result<String> {
    let slice = dsl::Slice::parse(source)?;
    let dag = validate::validate(&slice)?;
    emit::render(&slice, &dag)
}
