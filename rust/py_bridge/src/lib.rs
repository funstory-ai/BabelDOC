use pyo3::prelude::*;

pub mod callbacks;
pub mod font_mapper;
mod formula_patterns;
pub mod layout_parser;
pub mod logging;
pub mod occluded_text_filter;
pub mod ocr_classification;
pub mod parser;
pub mod pipeline_runner;
pub mod priority_gate;
pub mod production_stages;
pub mod run_context;
pub mod scan_detection;
pub mod shared_context;
pub mod stage_error;
pub mod term_extractor;
pub mod translation;
pub mod translation_service;
pub mod writer;

#[pymodule]
fn _rust_il(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add(
        "ParserResourceLimitError",
        module
            .py()
            .import("babeldoc.format.pdf.parser_resource")?
            .getattr("ParserResourceLimitError")?,
    )?;
    callbacks::register(module)?;
    logging::register(module)?;
    shared_context::register(module)?;
    font_mapper::register(module)?;
    run_context::register(module)?;
    module.add_class::<pipeline_runner::PipelineSession>()?;
    module.add_function(wrap_pyfunction!(pipeline_runner::transfer_document, module)?)?;
    module.add_function(wrap_pyfunction!(stage_capture_enabled, module)?)?;
    module.add_function(wrap_pyfunction!(parser::parse_prepared_pdf, module)?)?;
    module.add_function(wrap_pyfunction!(
        parser::parse_prepared_pdf_product,
        module
    )?)?;
    translation::register(module)?;
    Ok(())
}

#[pyfunction]
fn stage_capture_enabled() -> bool {
    cfg!(feature = "stage-capture")
}
