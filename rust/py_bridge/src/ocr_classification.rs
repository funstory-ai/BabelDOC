//! PyO3 adapter for middle-gate paragraph three-state OCR classification.

use crate::callbacks::{self, CancelFlag};
use crate::scan_detection::{Backend, FileLayer, extract_ocr_mode};
use babeldoc_ir::ParagraphFinderIrDocument;
use babeldoc_pipeline_stages::stages::ocr_classification as stage;
use babeldoc_pipeline_stages::{SilentProgress, StageContext};
use babeldoc_writer_core as writer;
use pyo3::prelude::*;

pub fn process(
    py: Python<'_>,
    document: ParagraphFinderIrDocument,
    config_obj: &Bound<'_, PyAny>,
    dispatcher: Option<Py<PyAny>>,
    flag: CancelFlag,
) -> PyResult<ParagraphFinderIrDocument> {
    let ocr_mode = extract_ocr_mode(config_obj)?;
    let adaptive_ocr_mask: bool = config_obj
        .getattr("adaptive_ocr_mask")
        .and_then(|v| v.extract())
        .unwrap_or(true);
    let page_count = document.pages().len();
    if page_count == 0 {
        return Ok(document);
    }

    if !ocr_mode.needs_render_backend(adaptive_ocr_mask) {
        flag.checkpoint()?;
        return Ok(stage::apply_non_auto_mode(ocr_mode, document));
    }

    let dispatcher = dispatcher.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("missing scan callback executor")
    })?;
    let input_path: String = config_obj
        .call_method1("get_working_file_path", ("input.pdf",))?
        .str()?
        .to_str()?
        .to_owned();
    let debug: bool = config_obj.getattr("debug")?.extract()?;
    let skip_form_render: bool = config_obj.getattr("skip_form_render")?.extract()?;
    let skip_curve_render: bool = config_obj.getattr("skip_curve_render")?.extract()?;
    let recorder = callbacks::Recorder::for_dispatcher(py, dispatcher.bind(py));

    callbacks::run(py, 1, move |runtime, _progress| {
        let file = FileLayer {
            runtime,
            service: crate::callbacks::PythonService {
                dispatcher,
                recorder,
            },
        };
        let mut backend = Backend {
            file: &file,
            stage_name: "Parse Paragraphs",
            input_path,
            options: writer::BuildOptions {
                debug,
                ocr_workaround: false,
                skip_form_render,
                skip_curve_render,
                ..Default::default()
            },
            workers: 1,
        };
        let reporter = SilentProgress::new();
        let context = StageContext::new(&flag, &reporter);
        stage::process(ocr_mode, adaptive_ocr_mask, document, &mut backend, &context)
            .map_err(|error| Python::attach(|py| error.into_python(py)))
    })
}
