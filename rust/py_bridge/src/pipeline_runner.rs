//! Typed `babeldoc-ir` lifecycle host (`PipelineSession`), direct debug/capture serialization,
//! and hand-written Python `il_version_1.Document -> StylesAndFormulasIrDocument` test adapter.
use crate::callbacks::{CallbackService, CancelFlag, PythonService, Recorder, Request};
use babeldoc_ir::{
    BoundingBox, CharacterStyle, ClipPool, CurveCtmPool, DebugId, FontId, FontPool, FontResource,
    FontStyleFlags, Formula, FormulaPool, GraphicOp, GraphicOpId, GraphicOpNode, GraphicOpPool,
    GraphicState, GraphicStateId, GraphicStatePool, LayoutId, LayoutParserIrDocument,
    LayoutParserIrPage, PageNumber, PageObjectId, ParagraphId, ParagraphLayoutRole,
    ParagraphOrigin, ParserIrDocument, PdfMatrix, RenderOrder, RenderScope,
    ScanDetectionIrDocument, StyleId, StylePool, StylesAndFormulasCharacter,
    StylesAndFormulasCharacterPayload, StylesAndFormulasIrDocument, StylesAndFormulasIrPage,
    StylesAndFormulasParagraph, StylesAndFormulasParagraphContent, StylesAndFormulasStyledSourceText,
    TranslationIrDocument, TypesettingIrDocument, TypesettingParagraphContent, UnicodeDecodeStatus,
    WriterCharacterPayload, WriterIrDocument, WriterIrPage, WriterParagraphContent, XobjId, XrefId,
    push_absent_graphic_state, push_empty_graphic_state,
};
use pyo3::{
    exceptions::{PyOSError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyList, PyString, PyTuple},
};
use sha2::{Digest, Sha256};
#[cfg(feature = "stage-capture")]
use std::io::Write;
use std::{
    collections::{HashMap, HashSet},
    hash::{BuildHasherDefault, Hasher},
    path::Path,
};

#[derive(serde::Serialize)]
#[serde(untagged)]
pub(crate) enum PipelineSessionState {
    Parser(ParserIrDocument),
    LayoutParser(LayoutParserIrDocument),
    StylesAndFormulas(StylesAndFormulasIrDocument),
    Translation(TranslationIrDocument),
    Writer(WriterIrDocument),
}

#[cfg(test)]
impl PipelineSessionState {
    fn page_objects(&self) -> &[PageObjectId] {
        match self {
            Self::Parser(doc) => doc.page_objects(),
            Self::LayoutParser(doc) => doc.page_objects(),
            Self::StylesAndFormulas(doc) => doc.page_objects(),
            Self::Translation(doc) => doc.page_objects(),
            Self::Writer(doc) => doc.page_objects(),
        }
    }
}

struct DigestWriter<'a>(&'a mut Sha256);
impl std::io::Write for DigestWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct ByteCounter(usize);
impl std::io::Write for ByteCounter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) fn write_ir_debug_json<T: serde::Serialize>(value: &T, path: &str) -> PyResult<()> {
    let target = Path::new(path);
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|error| PyOSError::new_err(error.to_string()))?;
    }
    let bytes =
        serde_json::to_vec_pretty(value).map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    std::fs::write(target, bytes).map_err(|error| PyOSError::new_err(error.to_string()))
}

#[cfg(feature = "stage-capture")]
pub(crate) fn capture_ir<T: serde::Serialize>(
    value: &T,
    paths: &serde_json::Value,
    name: &str,
) -> PyResult<()> {
    let Some(path) = debug_path(paths, name) else {
        return Ok(());
    };
    let mut bytes = serde_json::to_vec_pretty(value)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    bytes.push(b'\n');
    let path = Path::new(&path);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|error| {
            PyOSError::new_err(format!("failed to create stage capture directory: {error}"))
        })?;
    }
    let file = std::fs::File::create(path)
        .map_err(|error| PyOSError::new_err(format!("failed to create stage capture: {error}")))?;
    let mut encoder = zstd::stream::Encoder::new(file, 1).map_err(|error| {
        PyOSError::new_err(format!("failed to start zstd stage capture: {error}"))
    })?;
    encoder.write_all(&bytes).map_err(|error| {
        PyOSError::new_err(format!("failed to compress stage capture: {error}"))
    })?;
    encoder.finish().map_err(|error| {
        PyOSError::new_err(format!("failed to finish zstd stage capture: {error}"))
    })?;
    Ok(())
}

/// Rust owns the typed IR snapshot across stages; read-only artifacts support inspection.
#[pyclass(module = "babeldoc._rust_il")]
pub struct PipelineSession {
    pub(crate) state: Option<PipelineSessionState>,
    pub(crate) page_count: usize,
    pub(crate) diagnostics: babeldoc_parser_core::ParserDiagnostics,
}

impl PipelineSession {
    pub(crate) fn from_parser(
        document: ParserIrDocument,
        page_count: usize,
        diagnostics: babeldoc_parser_core::ParserDiagnostics,
    ) -> Self {
        Self {
            state: Some(PipelineSessionState::Parser(document)),
            page_count,
            diagnostics,
        }
    }

    #[cfg(test)]
    pub(crate) fn page_object_len(&self) -> usize {
        self.state
            .as_ref()
            .map_or(0, |state| state.page_objects().len())
    }

    fn state_ref(&self) -> PyResult<&PipelineSessionState> {
        self.state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("PipelineSession has already been consumed"))
    }

    fn take_state(&mut self) -> PyResult<PipelineSessionState> {
        self.state
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("PipelineSession has already been consumed"))
    }
}

#[pymethods]
impl PipelineSession {
    #[getter]
    fn page_count(&self) -> usize {
        self.page_count
    }

    #[getter]
    fn parser_invalid_objstm_members(&self) -> usize {
        self.diagnostics.invalid_objstm_members
    }

    #[getter]
    fn parser_invalid_objstm_offset_members(&self) -> usize {
        self.diagnostics.invalid_objstm_offset_members
    }

    #[getter]
    fn parser_invalid_objstm_segment_unbounded_parse_succeeded(&self) -> usize {
        self.diagnostics
            .invalid_objstm_segment_b20_would_accept
    }

    #[getter]
    fn parser_invalid_objstm_segment_both_fail(&self) -> usize {
        self.diagnostics.invalid_objstm_segment_both_fail
    }

    #[getter]
    fn parser_invalid_encrypted_objects(&self) -> usize {
        self.diagnostics.invalid_encrypted_objects
    }

    #[getter]
    fn parser_invalid_encrypted_offset_objects(&self) -> usize {
        self.diagnostics.invalid_encrypted_offset_objects
    }

    #[getter]
    fn parser_invalid_encrypted_segment_unbounded_parse_succeeded(&self) -> usize {
        self.diagnostics
            .invalid_encrypted_segment_b20_would_accept
    }

    #[getter]
    fn parser_invalid_encrypted_segment_both_fail(&self) -> usize {
        self.diagnostics
            .invalid_encrypted_segment_both_fail
    }

    #[getter]
    fn parser_long_font_alias_skips(&self) -> usize {
        self.diagnostics.long_font_alias_skips
    }

    #[getter]
    fn payload_utf8_bytes(&self) -> PyResult<usize> {
        let mut counter = ByteCounter(0);
        serde_json::to_writer(&mut counter, self.state_ref()?)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        Ok(counter.0)
    }

    fn artifact(&self) -> PyResult<String> {
        serde_json::to_string(self.state_ref()?)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }

    fn parser_artifact_hash(&self) -> PyResult<String> {
        let mut hasher = Sha256::new();
        serde_json::to_writer(DigestWriter(&mut hasher), self.state_ref()?)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(digest.len() * 2);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{byte:02x}");
        }
        Ok(hex)
    }

    fn parser_artifact_json(&self) -> PyResult<String> {
        self.artifact()
    }

    fn write_debug_json(&self, path: &str) -> PyResult<()> {
        write_ir_debug_json(self.state_ref()?, path)
    }

    #[pyo3(signature=(config, shared_context, dispatcher, flag, monitor))]
    fn detect_scanned_file(
        &mut self,
        py: Python<'_>,
        config: &Bound<'_, PyAny>,
        shared_context: &Bound<'_, PyAny>,
        dispatcher: Py<PyAny>,
        flag: CancelFlag,
        monitor: Py<PyAny>,
    ) -> PyResult<bool> {
        let doc = match self.take_state()? {
            PipelineSessionState::Parser(doc) => parser_into_scan_detection(doc),
            other => {
                self.state = Some(other);
                return Err(PyRuntimeError::new_err(
                    "detect_scanned_file expects Parser IR",
                ));
            }
        };
        let (next, is_scanned) = crate::scan_detection::process(
            py,
            doc,
            config,
            shared_context,
            dispatcher,
            flag,
            monitor,
        )?;
        self.state = Some(PipelineSessionState::LayoutParser(next));
        Ok(is_scanned)
    }

    #[pyo3(signature=(config, shared_context, dispatcher, translator_service, flag, monitor))]
    fn extract_terms(
        &mut self,
        py: Python<'_>,
        config: &Bound<'_, PyAny>,
        shared_context: &Bound<'_, PyAny>,
        dispatcher: Py<PyAny>,
        translator_service: Py<PyAny>,
        flag: CancelFlag,
        monitor: Py<PyAny>,
    ) -> PyResult<()> {
        let PipelineSessionState::StylesAndFormulas(ref doc) = *self.state_ref()? else {
            return Err(PyRuntimeError::new_err(
                "extract_terms expects StylesAndFormulas IR",
            ));
        };
        crate::term_extractor::process(
            py,
            doc,
            config,
            shared_context,
            dispatcher,
            translator_service,
            flag,
            monitor,
        )
    }

    #[pyo3(signature=(config, shared_context, font_mapper, dispatcher, translator_service, flag, monitor))]
    fn translate_paragraphs(
        &mut self,
        py: Python<'_>,
        config: &Bound<'_, PyAny>,
        shared_context: &Bound<'_, PyAny>,
        font_mapper: PyRef<'_, crate::font_mapper::FontMapperHandle>,
        dispatcher: Py<PyAny>,
        translator_service: Py<PyAny>,
        flag: CancelFlag,
        monitor: Py<PyAny>,
    ) -> PyResult<()> {
        let doc = match self.take_state()? {
            PipelineSessionState::StylesAndFormulas(doc) => doc,
            other => {
                self.state = Some(other);
                return Err(PyRuntimeError::new_err(
                    "translate_paragraphs expects StylesAndFormulas IR",
                ));
            }
        };
        let next = crate::translation::ordinary::process(
            py,
            doc,
            config,
            shared_context,
            &font_mapper,
            dispatcher,
            translator_service,
            flag,
            monitor,
        )?;
        self.state = Some(PipelineSessionState::Translation(next));
        Ok(())
    }

    #[pyo3(signature=(config, shared_context, font_mapper, dispatcher_a, dispatcher_b, translator_service, flag, monitor))]
    fn translate_paragraphs_llm_only(
        &mut self,
        py: Python<'_>,
        config: &Bound<'_, PyAny>,
        shared_context: &Bound<'_, PyAny>,
        font_mapper: PyRef<'_, crate::font_mapper::FontMapperHandle>,
        dispatcher_a: Py<PyAny>,
        dispatcher_b: Py<PyAny>,
        translator_service: Py<PyAny>,
        flag: CancelFlag,
        monitor: Py<PyAny>,
    ) -> PyResult<(usize, usize, usize)> {
        let doc = match self.take_state()? {
            PipelineSessionState::StylesAndFormulas(doc) => doc,
            other => {
                self.state = Some(other);
                return Err(PyRuntimeError::new_err(
                    "translate_paragraphs_llm_only expects StylesAndFormulas IR",
                ));
            }
        };
        let (next, counts) = crate::translation::llm_only::process(
            py,
            doc,
            config,
            shared_context,
            &font_mapper,
            dispatcher_a,
            dispatcher_b,
            translator_service,
            flag,
            monitor,
        )?;
        self.state = Some(PipelineSessionState::Translation(next));
        Ok(counts)
    }

    #[pyo3(signature=(run_context, config, executors, stage_config_json, paths_json, writer_config_json, writer_assets_json, flag, monitor, capture_stages, capture_paths_json))]
    fn run_part(
        &mut self,
        py: Python<'_>,
        run_context: PyRef<'_, crate::run_context::DocumentRunContext>,
        config: &Bound<'_, PyAny>,
        executors: &Bound<'_, PyDict>,
        stage_config_json: &str,
        paths_json: &str,
        writer_config_json: &str,
        writer_assets_json: &str,
        flag: CancelFlag,
        monitor: Py<PyAny>,
        capture_stages: bool,
        capture_paths_json: &str,
    ) -> PyResult<(Option<String>, Option<String>, Option<String>)> {
        #[cfg(not(feature = "stage-capture"))]
        if capture_stages {
            return Err(PyRuntimeError::new_err(
                "stage capture was requested, but this Rust extension was built without the `stage-capture` Cargo feature",
            ));
        }
        #[cfg(not(feature = "stage-capture"))]
        let _ = capture_paths_json;
        if !config.getattr("table_model")?.is_none() {
            return Err(PyValueError::new_err(
                "table_model is not supported by the Rust production entry",
            ));
        }
        let mut stages: serde_json::Value = serde_json::from_str(stage_config_json)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let paths: serde_json::Value = serde_json::from_str(paths_json)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        #[cfg(feature = "stage-capture")]
        let capture_paths: serde_json::Value = if capture_stages {
            serde_json::from_str(capture_paths_json)
                .map_err(|error| PyValueError::new_err(error.to_string()))?
        } else {
            serde_json::Value::Null
        };
        #[cfg(not(feature = "stage-capture"))]
        let _ = capture_stages;

        let doc = match self.take_state()? {
            PipelineSessionState::Parser(doc) => doc,
            other => {
                self.state = Some(other);
                return Err(PyRuntimeError::new_err("run_part expects Parser IR"));
            }
        };

        let mut writer_cfg: crate::writer::WriteConfig =
            serde_json::from_str(writer_config_json)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
        writer_cfg.keep_pages = writer_keep_pages(&doc, config)?;
        let writer_assets: Vec<crate::writer::AssetSpec> = serde_json::from_str(writer_assets_json)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let shared_context = run_context.shared_context.clone_ref(py);
        let font_mapper = run_context.font_mapper.clone_ref(py);
        let dispatcher_a = run_context.dispatcher_a.clone_ref(py);
        let dispatcher_b = run_context.dispatcher_b.clone_ref(py);
        drop(run_context);
        let mapper = font_mapper
            .bind(py)
            .extract::<PyRef<'_, crate::font_mapper::FontMapperHandle>>()?;
        let mapper = crate::font_mapper::FontMapperHandle::from_shared(std::sync::Arc::clone(
            &mapper.mapper,
        ));
        let executor = |name: &str| -> PyResult<Py<PyAny>> {
            executors
                .get_item(name)?
                .ok_or_else(|| PyValueError::new_err(format!("missing {name} callback executor")))
                .map(Bound::unbind)
        };
        let debug = config.getattr("debug")?.extract::<bool>()?;
        if config
            .getattr("only_parse_generate_pdf")?
            .extract::<bool>()?
        {
            let mut writer_doc = parser_into_writer(doc);
            let result = write_part(
                py,
                &mut writer_doc,
                writer_cfg,
                writer_assets,
                &mapper,
                executor("writer")?,
                flag,
                monitor,
            );
            self.state = Some(PipelineSessionState::Writer(writer_doc));
            return result;
        }

        let ocr_mode = crate::scan_detection::extract_ocr_mode(config)?;
        let skip_scanned_detection = config
            .getattr("skip_scanned_detection")?
            .extract::<bool>()?;
        let should_run_scan = !skip_scanned_detection
            && ocr_mode == babeldoc_pipeline_stages::stages::ocr_classification::OcrMode::Auto;
        let ocr_workaround =
            ocr_mode == babeldoc_pipeline_stages::stages::ocr_classification::OcrMode::On;
        let remove_non_formula_lines = config
            .getattr("remove_non_formula_lines")?
            .extract::<bool>()?;
        stages["styles"]["config_fields"]["remove_non_formula_lines"] =
            remove_non_formula_lines.into();
        writer_cfg.ocr_workaround = ocr_workaround;

        let layout_doc = if should_run_scan {
            let scan_doc = parser_into_scan_detection(doc);
            let (layout_doc, _) = crate::scan_detection::process(
                py,
                scan_doc,
                config,
                shared_context.bind(py),
                executor("scan")?,
                flag.clone(),
                monitor.clone_ref(py),
            )?;
            if debug {
                dump_at(&layout_doc, &paths, "scan")?;
            }
            layout_doc
        } else {
            parser_into_layout_parser(doc)
        };
        #[cfg(feature = "stage-capture")]
        if capture_stages {
            capture_ir(&layout_doc, &capture_paths, "scan")?;
        }

        let layout_executor = executor("layout")?;
        let layout_service = executors
            .get_item("layout")?
            .ok_or_else(|| PyValueError::new_err("missing layout callback executor"))?;
        let characters = layout_service
            .getattr("service")?
            .getattr("characters")?
            .extract::<bool>()?;
        drop(layout_service);
        let (layout_doc, _) = crate::layout_parser::process(
            py,
            layout_doc,
            layout_executor,
            flag.clone(),
            monitor.clone_ref(py),
            debug,
            characters,
            debug_path(&paths, "layout"),
        )?;
        #[cfg(feature = "stage-capture")]
        if capture_stages {
            capture_ir(&layout_doc, &capture_paths, "layout")?;
        }

        let scan_executor_for_case3 = executors.get_item("scan")?.map(Bound::unbind);
        let layout_doc = crate::occluded_text_filter::process(
            py,
            layout_doc,
            config,
            scan_executor_for_case3,
            flag.clone(),
        )?;

        let is_ocr_on = ocr_workaround;
        let paragraph_config = &stages["paragraph"];
        let paragraph_mapper = crate::font_mapper::FontMapperHandle::from_shared(
            std::sync::Arc::clone(&mapper.mapper),
        );
        let paragraph_monitor = monitor.clone_ref(py);
        let paragraph_flag = flag.clone();
        let paragraph_doc = py.detach(move || {
            crate::production_stages::paragraph_finder(
                layout_doc,
                paragraph_config,
                is_ocr_on,
                &paragraph_mapper,
                paragraph_monitor,
                &paragraph_flag,
            )
        })?;
        let scan_executor = executors.get_item("scan")?.map(Bound::unbind);
        let paragraph_doc = crate::ocr_classification::process(
            py,
            paragraph_doc,
            config,
            scan_executor,
            flag.clone(),
        )?;
        if debug {
            dump_at(&paragraph_doc, &paths, "paragraph")?;
        }
        #[cfg(feature = "stage-capture")]
        if capture_stages {
            capture_ir(&paragraph_doc, &capture_paths, "paragraph")?;
        }

        let styles_config = stages["styles"].clone();
        let styles_mapper = crate::font_mapper::FontMapperHandle::from_shared(
            std::sync::Arc::clone(&mapper.mapper),
        );
        let styles_monitor = monitor.clone_ref(py);
        let styles_flag = flag.clone();
        let sf_doc = py.detach(move || {
            crate::production_stages::styles_and_formulas(
                paragraph_doc,
                &styles_config,
                &styles_mapper,
                styles_monitor,
                &styles_flag,
            )
        })?;
        if debug {
            dump_at(&sf_doc, &paths, "styles")?;
        }
        #[cfg(feature = "stage-capture")]
        if capture_stages {
            capture_ir(&sf_doc, &capture_paths, "styles")?;
        }

        // The 0.6.4 probe happens after styles and before term extraction. Keep
        // it as a Python callback so caller supplied translator objects retain
        // their own behavior and the original exception/logging policy.
        let supports_llm_translate =
            probe_llm_support(py, executor("probe_translate")?, "translation")?;
        let supports_llm_terms = probe_llm_support(py, executor("probe_terms")?, "term")?;
        if supports_llm_terms && config.getattr("auto_extract_glossary")?.extract::<bool>()? {
            let term_executor = executor("term")?;
            let term_service = executors
                .get_item("term")?
                .ok_or_else(|| PyValueError::new_err("missing term callback executor"))?
                .getattr("service")?
                .unbind();
            crate::term_extractor::process(
                py,
                &sf_doc,
                config,
                shared_context.bind(py),
                term_executor,
                term_service,
                flag.clone(),
                monitor.clone_ref(py),
            )?;
        }

        let skip_translation = config.getattr("skip_translation")?.extract::<bool>()?;
        let typesetting_config = stages["typesetting"].clone();
        let typesetting_mapper = crate::font_mapper::FontMapperHandle::from_shared(
            std::sync::Arc::clone(&mapper.mapper),
        );
        let typesetting_monitor = monitor.clone_ref(py);
        let typesetting_flag = flag.clone();

        let ts_doc = if !skip_translation {
            let translation_mapper = font_mapper
                .bind(py)
                .extract::<PyRef<'_, crate::font_mapper::FontMapperHandle>>()?;
            let translation_service = executors
                .get_item("translation")?
                .ok_or_else(|| PyValueError::new_err("missing translation callback executor"))?
                .getattr("service")?
                .unbind();
            let tr_doc = if supports_llm_translate {
                crate::translation::llm_only::process(
                    py,
                    sf_doc,
                    config,
                    shared_context.bind(py),
                    &translation_mapper,
                    dispatcher_a.clone_ref(py),
                    dispatcher_b.clone_ref(py),
                    translation_service.clone_ref(py),
                    flag.clone(),
                    monitor.clone_ref(py),
                )?
                .0
            } else {
                crate::translation::ordinary::process(
                    py,
                    sf_doc,
                    config,
                    shared_context.bind(py),
                    &translation_mapper,
                    dispatcher_a.clone_ref(py),
                    translation_service,
                    flag.clone(),
                    monitor.clone_ref(py),
                )?
            };
            #[cfg(feature = "stage-capture")]
            if capture_stages {
                capture_ir(&tr_doc, &capture_paths, "translation")?;
            }
            if debug {
                dump_at(&tr_doc, &paths, "translation")?;
                let adi_doc = crate::production_stages::add_debug_information(tr_doc, true)?;
                dump_at(&adi_doc, &paths, "debug_information")?;
                py.detach(move || {
                    crate::production_stages::typesetting(
                        adi_doc,
                        &typesetting_config,
                        &typesetting_mapper,
                        typesetting_monitor,
                        &typesetting_flag,
                    )
                })?
            } else {
                py.detach(move || {
                    crate::production_stages::typesetting_from_translation(
                        tr_doc,
                        &typesetting_config,
                        &typesetting_mapper,
                        typesetting_monitor,
                        &typesetting_flag,
                    )
                })?
            }
        } else if debug || capture_stages {
            let tr_doc = babeldoc_pipeline_stages::translation::ordinary::skip_translation_to_translation(sf_doc);
            #[cfg(feature = "stage-capture")]
            if capture_stages {
                capture_ir(&tr_doc, &capture_paths, "translation")?;
            }
            if debug {
                dump_at(&tr_doc, &paths, "translation")?;
                let adi_doc = crate::production_stages::add_debug_information(tr_doc, true)?;
                dump_at(&adi_doc, &paths, "debug_information")?;
                py.detach(move || {
                    crate::production_stages::typesetting(
                        adi_doc,
                        &typesetting_config,
                        &typesetting_mapper,
                        typesetting_monitor,
                        &typesetting_flag,
                    )
                })?
            } else {
                py.detach(move || {
                    crate::production_stages::typesetting_from_translation(
                        tr_doc,
                        &typesetting_config,
                        &typesetting_mapper,
                        typesetting_monitor,
                        &typesetting_flag,
                    )
                })?
            }
        } else {
            py.detach(move || {
                crate::production_stages::typesetting_from_styles_and_formulas(
                    sf_doc,
                    &typesetting_config,
                    &typesetting_mapper,
                    typesetting_monitor,
                    &typesetting_flag,
                )
            })?
        };

        writer_cfg.ocr_workaround = ocr_workaround;
        if debug {
            dump_at(&ts_doc, &paths, "typesetting")?;
        }
        #[cfg(feature = "stage-capture")]
        if capture_stages {
            capture_ir(&ts_doc, &capture_paths, "typesetting")?;
        }
        let mut writer_doc = typesetting_into_writer(ts_doc);
        let result = write_part(
            py,
            &mut writer_doc,
            writer_cfg,
            writer_assets,
            &mapper,
            executor("writer")?,
            flag,
            monitor,
        );
        self.state = Some(PipelineSessionState::Writer(writer_doc));
        result
    }
}

fn parser_into_scan_detection(mut doc: ParserIrDocument) -> ScanDetectionIrDocument {
    let pages = std::mem::take(doc.pages_mut())
        .into_iter()
        .map(|mut page| {
            let xobjects = std::mem::take(page.xobjects_mut())
                .into_iter()
                .map(|x| x.into_scan_detection())
                .collect();
            let chars = std::mem::take(page.ungrouped_characters_mut())
                .into_iter()
                .map(|c| {
                    let payload = c.payload().clone().into_scan_detection();
                    c.into_scan_detection(payload)
                })
                .collect();
            let curves = std::mem::take(page.curves_mut())
                .into_iter()
                .map(|c| c.into_scan_detection())
                .collect();
            let forms = std::mem::take(page.forms_mut())
                .into_iter()
                .map(|f| f.into_scan_detection())
                .collect();
            page.into_scan_detection(xobjects, chars, curves, forms)
        })
        .collect();
    doc.into_scan_detection(pages)
}

fn parser_into_layout_parser(mut doc: ParserIrDocument) -> LayoutParserIrDocument {
    let pages: Vec<LayoutParserIrPage> = std::mem::take(doc.pages_mut())
        .into_iter()
        .map(|mut page| {
            let xobjects = std::mem::take(page.xobjects_mut())
                .into_iter()
                .map(|x| x.into_layout_parser())
                .collect();
            let chars = std::mem::take(page.ungrouped_characters_mut())
                .into_iter()
                .map(|c| {
                    let payload = c.payload().clone().into_layout_parser();
                    c.into_layout_parser(payload)
                })
                .collect();
            let curves = std::mem::take(page.curves_mut())
                .into_iter()
                .map(|c| c.into_layout_parser())
                .collect();
            let forms = std::mem::take(page.forms_mut())
                .into_iter()
                .map(|f| f.into_layout_parser())
                .collect();
            page.into_layout_parser(
                xobjects,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                chars,
                curves,
                forms,
            )
        })
        .collect();
    doc.into_layout_parser(pages)
}

fn parser_into_writer(mut doc: ParserIrDocument) -> WriterIrDocument {
    let pages: Vec<WriterIrPage> = std::mem::take(doc.pages_mut())
        .into_iter()
        .map(|mut page| {
            let xobjects = std::mem::take(page.xobjects_mut())
                .into_iter()
                .map(|x| x.into_writer())
                .collect();
            let chars = std::mem::take(page.ungrouped_characters_mut())
                .into_iter()
                .map(|c| {
                    let payload = c.payload().clone().into_writer();
                    c.into_writer(payload)
                })
                .collect();
            let curves = std::mem::take(page.curves_mut())
                .into_iter()
                .map(|c| c.into_writer(None))
                .collect();
            let forms = std::mem::take(page.forms_mut())
                .into_iter()
                .map(|f| f.into_writer(None))
                .collect();
            page.into_writer(
                xobjects,
                FormulaPool::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                chars,
                curves,
                forms,
            )
        })
        .collect();
    doc.into_writer(pages)
}

fn typesetting_into_writer(mut doc: TypesettingIrDocument) -> WriterIrDocument {
    let pages: Vec<WriterIrPage> = std::mem::take(doc.pages_mut())
        .into_iter()
        .map(|mut page| {
            let xobjects = page
                .xobjects()
                .iter()
                .cloned()
                .map(|x| x.into_writer())
                .collect();
            let layouts = page
                .layouts()
                .iter()
                .cloned()
                .map(|l| l.into_writer())
                .collect();
            let rects = std::mem::take(page.debug_rectangles_mut())
                .into_iter()
                .map(|r| r.into_writer())
                .collect();
            let labels = std::mem::take(page.debug_labels_mut())
                .into_iter()
                .map(|mut label| {
                    let rendered = std::mem::take(label.rendered_characters_mut())
                        .into_iter()
                        .map(|c| {
                            let payload: WriterCharacterPayload = c.payload().clone().into_writer();
                            c.into_writer(payload)
                        })
                        .collect();
                    label.into_writer(rendered)
                })
                .collect();
            let paragraphs = std::mem::take(page.paragraphs_mut())
                .into_iter()
                .map(|mut para| {
                    let content = std::mem::take(para.content_mut())
                        .into_iter()
                        .map(|item| match item {
                            TypesettingParagraphContent::Formula { id } => {
                                WriterParagraphContent::Formula { id }
                            }
                            TypesettingParagraphContent::RenderedCharacter { value } => {
                                let payload = value.payload().clone().into_writer();
                                WriterParagraphContent::RenderedCharacter {
                                    value: value.into_writer(payload),
                                }
                            }
                        })
                        .collect();
                    para.into_writer(content)
                })
                .collect();
            let chars = page
                .ungrouped_characters()
                .iter()
                .cloned()
                .map(|c| {
                    let payload = c.payload().clone().into_writer();
                    c.into_writer(payload)
                })
                .collect();
            let curves = std::mem::take(page.curves_mut())
                .into_iter()
                .map(|c| c.into_writer())
                .collect();
            let forms = std::mem::take(page.forms_mut())
                .into_iter()
                .map(|f| f.into_writer())
                .collect();
            page.into_writer(
                xobjects,
                layouts,
                rects,
                labels,
                paragraphs,
                chars,
                curves,
                forms,
            )
        })
        .collect();
    doc.into_writer(pages)
}

fn probe_llm_support(
    py: Python<'_>,
    dispatcher: Py<PyAny>,
    service_name: &'static str,
) -> PyResult<bool> {
    let args = PyTuple::empty(py).unbind();
    let recorder = Recorder::for_dispatcher(py, dispatcher.bind(py));
    let service = PythonService {
        dispatcher,
        recorder,
    };
    crate::callbacks::run(py, 1, move |runtime, _| {
        let value = runtime
            .block_on(service.request(Request {
                stage: "TranslatorProbe".into(),
                job: service_name.into(),
                service: service_name.into(),
                method: "probe".into(),
                args,
                kwargs: None,
            }))
            .map_err(|error| error.into_python())?;
        Python::attach(|py| value.bind(py).extract::<bool>())
    })
}

fn debug_path(paths: &serde_json::Value, name: &str) -> Option<String> {
    paths
        .get(name)
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
}

fn dump_at<T: serde::Serialize>(
    value: &T,
    paths: &serde_json::Value,
    name: &str,
) -> PyResult<()> {
    let Some(path) = debug_path(paths, name) else {
        return Ok(());
    };
    write_ir_debug_json(value, &path)
}

fn writer_keep_pages(document: &ParserIrDocument, config: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let mut keep = Vec::new();
    for page in document.pages() {
        let number = page.page_number().0;
        if config
            .call_method1("should_translate_page", (number + 1,))?
            .is_truthy()?
        {
            keep.push(i64::from(number));
        }
    }
    Ok(keep)
}

fn write_part(
    py: Python<'_>,
    document: &mut WriterIrDocument,
    config: crate::writer::WriteConfig,
    assets: Vec<crate::writer::AssetSpec>,
    mapper: &crate::font_mapper::FontMapperHandle,
    dispatcher: Py<PyAny>,
    flag: CancelFlag,
    monitor: Py<PyAny>,
) -> PyResult<(Option<String>, Option<String>, Option<String>)> {
    let result = crate::writer::process(
        py,
        document,
        config,
        mapper,
        assets,
        dispatcher,
        flag,
        monitor,
    )?;
    Ok((
        result
            .get("mono")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
        result
            .get("dual")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
        result
            .get("glossary")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
    ))
}

#[derive(Default)]
struct FastPointerHasher(u64);
impl Hasher for FastPointerHasher {
    fn finish(&self) -> u64 {
        let mut value = self.0;
        value ^= value >> 30;
        value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value ^= value >> 27;
        value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut value = self.0;
        for byte in bytes {
            value = (value ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3);
        }
        self.0 = value;
    }

    fn write_usize(&mut self, value: usize) {
        self.0 = value as u64;
    }
}
type PointerHashState = BuildHasherDefault<FastPointerHasher>;

fn parse_inverse_ctm_base_operations(raw: &str) -> Option<PdfMatrix> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.len() != 7 || tokens[6] != "cm" {
        return None;
    }
    let a = tokens[0].parse::<f64>().ok()?;
    let b = tokens[1].parse::<f64>().ok()?;
    let c = tokens[2].parse::<f64>().ok()?;
    let d = tokens[3].parse::<f64>().ok()?;
    let e = tokens[4].parse::<f64>().ok()?;
    let f = tokens[5].parse::<f64>().ok()?;
    [a, b, c, d, e, f]
        .into_iter()
        .all(f64::is_finite)
        .then_some(PdfMatrix { a, b, c, d, e, f })
}

struct TransferBuilder {
    graphic_states: GraphicStatePool,
    graphic_state_ids: HashMap<usize, GraphicStateId, PointerHashState>,
    fonts: FontPool,
    graphic_ops: GraphicOpPool,
    graphic_op_ids: [HashMap<usize, (Option<GraphicOpId>, bool), PointerHashState>; 2],
    cancel_flag: Option<CancelFlag>,
}

impl TransferBuilder {
    fn new(cancel_flag: Option<CancelFlag>) -> Self {
        Self {
            graphic_states: GraphicStatePool::new(),
            graphic_state_ids: HashMap::default(),
            fonts: FontPool::new(),
            graphic_ops: GraphicOpPool::new(),
            graphic_op_ids: [HashMap::default(), HashMap::default()],
            cancel_flag,
        }
    }

    fn checkpoint(&self, py: Python<'_>) -> PyResult<()> {
        if let Some(flag) = self.cancel_flag.as_ref() {
            py.detach(|| flag.checkpoint())?;
        }
        Ok(())
    }

    fn read_box(value: &Bound<'_, PyAny>) -> PyResult<BoundingBox> {
        Ok(BoundingBox {
            x: value.getattr("x")?.extract::<Option<f64>>()?.unwrap_or(0.0),
            y: value.getattr("y")?.extract::<Option<f64>>()?.unwrap_or(0.0),
            x2: value.getattr("x2")?.extract::<Option<f64>>()?.unwrap_or(0.0),
            y2: value.getattr("y2")?.extract::<Option<f64>>()?.unwrap_or(0.0),
        })
    }

    fn graphic_op_chain(
        &mut self,
        tail: &Bound<'_, PyAny>,
        include_clipping: bool,
    ) -> PyResult<(Option<GraphicOpId>, bool)> {
        if tail.is_none() {
            return Ok((None, false));
        }
        let cache_idx = usize::from(include_clipping);
        let mut chain = Vec::new();
        let mut current = tail.clone();
        while !current.is_none()
            && !self.graphic_op_ids[cache_idx].contains_key(&(current.as_ptr() as usize))
        {
            chain.push(current.clone());
            current = current.getattr("parent")?;
        }
        let (mut rebuilt, mut has_ctm_aware) = if current.is_none() {
            (None, false)
        } else {
            self.graphic_op_ids[cache_idx][&(current.as_ptr() as usize)]
        };
        for item in chain.into_iter().rev() {
            let instruction = item.getattr("instruction")?;
            let pair = instruction.cast::<PyTuple>()?;
            let op_name: String = pair.get_item(0)?.extract()?;
            if !include_clipping && matches!(op_name.as_str(), "W n" | "W* n") {
                self.graphic_op_ids[cache_idx]
                    .insert(item.as_ptr() as usize, (rebuilt, has_ctm_aware));
                continue;
            }
            let arg = pair.get_item(1)?;
            let op = if arg.is_instance_of::<PyString>() {
                let text: String = arg.extract()?;
                let raw = if text.is_empty() {
                    op_name
                } else {
                    format!("{text} {op_name}")
                };
                GraphicOp::Passthrough(raw)
            } else {
                let ctm = arg.getattr("ctm")?;
                let ctm_seq = ctm.try_iter()?.collect::<PyResult<Vec<_>>>()?;
                if ctm_seq.len() != 6 {
                    return Err(PyValueError::new_err("ctm must have 6 floats"));
                }
                let val: String = arg.getattr("value")?.extract()?;
                let matrix = PdfMatrix {
                    a: ctm_seq[0].extract()?,
                    b: ctm_seq[1].extract()?,
                    c: ctm_seq[2].extract()?,
                    d: ctm_seq[3].extract()?,
                    e: ctm_seq[4].extract()?,
                    f: ctm_seq[5].extract()?,
                };
                if op_name == "gs" {
                    has_ctm_aware = true;
                    GraphicOp::ExtGState {
                        name: val.trim_start_matches('/').to_owned(),
                        ctm: matrix,
                    }
                } else {
                    let raw = if val.is_empty() {
                        op_name
                    } else {
                        format!("{val} {op_name}")
                    };
                    GraphicOp::Passthrough(raw)
                }
            };
            let id = self.graphic_ops.push(GraphicOpNode {
                parent: rebuilt,
                op,
            });
            rebuilt = Some(id);
            self.graphic_op_ids[cache_idx].insert(item.as_ptr() as usize, (rebuilt, has_ctm_aware));
        }
        Ok((rebuilt, has_ctm_aware))
    }

    fn read_graphic_state(&mut self, value: &Bound<'_, PyAny>) -> PyResult<GraphicStateId> {
        if value.is_none() {
            let ptr = value.as_ptr() as usize;
            if let Some(&id) = self.graphic_state_ids.get(&ptr) {
                return Ok(id);
            }
            let id = push_absent_graphic_state(&mut self.graphic_states);
            self.graphic_state_ids.insert(ptr, id);
            return Ok(id);
        }
        let ptr = value.as_ptr() as usize;
        if let Some(&id) = self.graphic_state_ids.get(&ptr) {
            return Ok(id);
        }
        let raw = value.getattr("passthrough_per_char_instruction")?;
        let state = if raw.is_none() {
            GraphicState::Absent
        } else if raw.is_instance_of::<PyString>() {
            let s: String = raw.extract()?;
            if s.is_empty() {
                GraphicState::Chain {
                    tail: None,
                    target_ctm: None,
                }
            } else {
                let tail = Some(self.graphic_ops.push(GraphicOpNode {
                    parent: None,
                    op: GraphicOp::Passthrough(s),
                }));
                GraphicState::Chain {
                    tail,
                    target_ctm: None,
                }
            }
        } else if raw.get_type().name()?.to_str()? == "LazyPassthroughInstruction" {
            let snapshot = raw.getattr("snapshot")?;
            let include_clipping: bool = raw.getattr("include_clipping")?.extract()?;
            let suffix_parts: Vec<String> = raw.getattr("suffix_parts")?.extract()?;
            let (mut tail, _) =
                self.graphic_op_chain(&snapshot.getattr("tail")?, include_clipping)?;
            for part in suffix_parts {
                if !part.is_empty() {
                    tail = Some(self.graphic_ops.push(GraphicOpNode {
                        parent: tail,
                        op: GraphicOp::Passthrough(part),
                    }));
                }
            }
            GraphicState::Chain {
                tail,
                target_ctm: None,
            }
        } else {
            return Err(PyTypeError::new_err("unexpected instruction value"));
        };
        let id = self.graphic_states.push(state);
        self.graphic_state_ids.insert(ptr, id);
        Ok(id)
    }

    fn read_font(&mut self, value: &Bound<'_, PyAny>) -> PyResult<FontId> {
        let source_key = value
            .getattr("font_id")?
            .extract::<Option<String>>()?
            .unwrap_or_default();
        let name = value
            .getattr("name")?
            .extract::<Option<String>>()?
            .unwrap_or_default();
        let encoding_length = value
            .getattr("encoding_length")?
            .extract::<Option<i64>>()?
            .unwrap_or(0);
        let font_subtype = value.getattr("font_subtype")?.extract::<Option<String>>()?;
        let type3_em_height = value.getattr("type3_em_height")?.extract::<Option<f64>>()?;
        let style_flags = FontStyleFlags {
            bold: value.getattr("bold")?.extract::<Option<bool>>()?,
            italic: value.getattr("italic")?.extract::<Option<bool>>()?,
            monospace: value.getattr("monospace")?.extract::<Option<bool>>()?,
            serif: value.getattr("serif")?.extract::<Option<bool>>()?,
        };
        let xref_id = value.getattr("xref_id")?.extract::<Option<i64>>()?;
        let id = FontId(self.fonts.len());
        let pushed = self.fonts.push(FontResource {
            id,
            source_key,
            name,
            encoding_length,
            font_subtype,
            type3_em_height,
            style_flags,
            xref_id,
        });
        Ok(pushed)
    }

    fn read_style(
        &mut self,
        value: &Bound<'_, PyAny>,
        styles: &mut StylePool,
        seen: &mut HashMap<usize, StyleId, PointerHashState>,
    ) -> PyResult<StyleId> {
        if value.is_none() {
            let ptr = value.as_ptr() as usize;
            if let Some(&id) = seen.get(&ptr) {
                return Ok(id);
            }
            let gs = self.read_graphic_state(value)?;
            let id = styles.push(CharacterStyle {
                graphic_state: gs,
                font_key: None,
                font_size: None,
            });
            seen.insert(ptr, id);
            return Ok(id);
        }
        let ptr = value.as_ptr() as usize;
        if let Some(&id) = seen.get(&ptr) {
            return Ok(id);
        }
        let gs = self.read_graphic_state(&value.getattr("graphic_state")?)?;
        let font_key = value.getattr("font_id")?.extract::<Option<String>>()?;
        let font_size = value.getattr("font_size")?.extract::<Option<f64>>()?;
        let id = styles.push(CharacterStyle {
            graphic_state: gs,
            font_key,
            font_size,
        });
        seen.insert(ptr, id);
        Ok(id)
    }

    fn read_character(
        &mut self,
        value: &Bound<'_, PyAny>,
        styles: &mut StylePool,
        seen_styles: &mut HashMap<usize, StyleId, PointerHashState>,
    ) -> PyResult<StylesAndFormulasCharacter> {
        let style = self.read_style(&value.getattr("pdf_style")?, styles, seen_styles)?;
        let bounding_box = Self::read_box(&value.getattr("box")?)?;
        let visual_bbox_attr = value.getattr("visual_bbox")?;
        let visual_bbox = if visual_bbox_attr.is_none() {
            bounding_box
        } else {
            Self::read_box(&visual_bbox_attr.getattr("box")?)?
        };
        let order = value.getattr("render_order")?.extract::<Option<i64>>()?.unwrap_or(0);
        let sub = value
            .getattr("sub_render_order")?
            .extract::<Option<i64>>()?
            .unwrap_or(0);
        let advance = value.getattr("advance")?.extract::<Option<f64>>()?.unwrap_or(0.0);
        let vertical = value.getattr("vertical")?.extract::<Option<bool>>()?.unwrap_or(false);
        let scale = value.getattr("scale")?.extract::<Option<f64>>()?;
        let is_debug_overlay = value
            .getattr("debug_info")?
            .extract::<Option<bool>>()?
            .unwrap_or(false);
        let formula_layout_id = value
            .getattr("formula_layout_id")?
            .extract::<Option<i64>>()?
            .map(|id| LayoutId(id as u32));
        let char_unicode = value
            .getattr("char_unicode")?
            .extract::<Option<String>>()?
            .unwrap_or_default();
        let (cid, decode) = if let Some(inner) = char_unicode
            .strip_prefix("(cid:")
            .and_then(|rest| rest.strip_suffix(')'))
        {
            if let Ok(cid_num) = inner.parse::<u32>() {
                (i64::from(cid_num), UnicodeDecodeStatus::FallbackCid { cid: cid_num })
            } else {
                (0, UnicodeDecodeStatus::Decoded { text: char_unicode })
            }
        } else {
            (0, UnicodeDecodeStatus::Decoded { text: char_unicode })
        };
        let scope = match value.getattr("xobj_id")?.extract::<Option<i64>>()? {
            Some(id) => RenderScope::FormXobject {
                xobj_id: XobjId(id as u32),
            },
            None => RenderScope::PageMainStream,
        };
        Ok(StylesAndFormulasCharacter::new(
            style,
            bounding_box,
            RenderOrder::Original { order, sub },
            advance,
            vertical,
            scale,
            is_debug_overlay,
            formula_layout_id,
            StylesAndFormulasCharacterPayload::SourceGlyph {
                cid,
                decode,
                visual_bbox,
                scope,
                render_mode: babeldoc_ir::SourceRenderMode::Fill,
                visibility: babeldoc_ir::SourceVisibilitySignals::default(),
            },
        ))
    }

    fn read_page(
        &mut self,
        page: &Bound<'_, PyAny>,
        next_paragraph_id: &mut u32,
    ) -> PyResult<StylesAndFormulasIrPage> {
        let mut seen_xobj_cross_page = HashSet::new();
        let mut styles = StylePool::new();
        let mut seen_styles = HashMap::default();
        let mut formulas = FormulaPool::new();

        let page_number = page
            .getattr("page_number")?
            .extract::<Option<i64>>()?
            .unwrap_or(0);
        let page_num = PageNumber(page_number.max(0) as u32);
        let page_obj = PageObjectId(page_number.max(0) as u32);
        let cropbox_attr = page.getattr("cropbox")?;
        let cropbox = if cropbox_attr.is_none() {
            BoundingBox {
                x: 0.0,
                y: 0.0,
                x2: 0.0,
                y2: 0.0,
            }
        } else {
            Self::read_box(&cropbox_attr.getattr("box")?)?
        };

        let mut xobjects = Vec::new();
        for xobj in page.getattr("pdf_xobject")?.try_iter()? {
            let xobj = xobj?;
            let xobj_id = XobjId(xobj.getattr("xobj_id")?.extract::<Option<i64>>()?.unwrap_or(0) as u32);
            let xref_id = XrefId(xobj.getattr("xref_id")?.extract::<Option<i64>>()?.unwrap_or(0) as u32);
            let base_ops = xobj.getattr("base_operations")?;
            let base_operations = if base_ops.is_none() {
                String::new()
            } else {
                base_ops
                    .getattr("value")?
                    .extract::<Option<String>>()?
                    .unwrap_or_default()
            };
            let inverse_ctm = parse_inverse_ctm_base_operations(&base_operations);
            let mut xobj_fonts = Vec::new();
            for font in xobj.getattr("pdf_font")?.try_iter()? {
                let font = font?;
                seen_xobj_cross_page.insert(font.as_ptr() as usize);
                xobj_fonts.push(self.read_font(&font)?);
            }
            let bounding_box = {
                let b = xobj.getattr("box")?;
                if b.is_none() {
                    None
                } else {
                    Some(Self::read_box(&b)?)
                }
            };
            xobjects.push(babeldoc_ir::StylesAndFormulasFormXobject::new(
                xobj_id,
                xref_id,
                inverse_ctm,
                xobj_fonts,
                bounding_box,
            ));
        }

        let mut page_fonts = Vec::new();
        for font in page.getattr("pdf_font")?.try_iter()? {
            let font = font?;
            let _ = seen_xobj_cross_page.contains(&(font.as_ptr() as usize));
            page_fonts.push(self.read_font(&font)?);
        }

        let mut paragraphs = Vec::new();
        for para in page.getattr("pdf_paragraph")?.try_iter()? {
            let para = para?;
            let id = ParagraphId(*next_paragraph_id);
            *next_paragraph_id += 1;
            let debug_id = DebugId(
                para.getattr("debug_id")?
                    .extract::<Option<String>>()?
                    .unwrap_or_default(),
            );
            let layout_id = LayoutId(
                para.getattr("layout_id")?
                    .extract::<Option<i64>>()?
                    .unwrap_or(0) as u32,
            );
            let raw_layout_label = para
                .getattr("layout_label")?
                .extract::<Option<String>>()?
                .unwrap_or_default();
            let layout_role = match raw_layout_label.as_str() {
                "title" => ParagraphLayoutRole::Title,
                "text" | "plain text" | "paragraph_hybrid" => ParagraphLayoutRole::LlmBody,
                _ => ParagraphLayoutRole::OtherText {
                    label: raw_layout_label.clone(),
                },
            };
            let origin = ParagraphOrigin::DocumentText {
                debug_id,
                layout_id,
                layout_role,
                raw_layout_label,
            };
            let bounding_box = {
                let b = para.getattr("box")?;
                if b.is_none() {
                    None
                } else {
                    Some(Self::read_box(&b)?)
                }
            };
            let style_attr = para.getattr("pdf_style")?;
            let para_style = if style_attr.is_none() {
                None
            } else {
                Some(self.read_style(&style_attr, &mut styles, &mut seen_styles)?)
            };
            let scope = match para.getattr("xobj_id")?.extract::<Option<i64>>()? {
                Some(id) => RenderScope::FormXobject {
                    xobj_id: XobjId(id as u32),
                },
                None => RenderScope::PageMainStream,
            };
            let unicode = para.getattr("unicode")?.extract::<Option<String>>()?;
            let vertical = para
                .getattr("vertical")?
                .extract::<Option<bool>>()?
                .unwrap_or(false);
            let first_line_indent = para
                .getattr("first_line_indent")?
                .extract::<Option<bool>>()?
                .unwrap_or(false);
            let render_order = para.getattr("render_order")?.extract::<Option<i64>>()?;

            let mut content = Vec::new();
            for comp in para.getattr("pdf_paragraph_composition")?.try_iter()? {
                let comp = comp?;
                let line = comp.getattr("pdf_line")?;
                if !line.is_none() {
                    let bbox = Self::read_box(&line.getattr("box")?)?;
                    let mut chars = Vec::new();
                    for ch in line.getattr("pdf_character")?.try_iter()? {
                        chars.push(self.read_character(&ch?, &mut styles, &mut seen_styles)?);
                    }
                    let line_style = chars
                        .first()
                        .map(|c| *c.style())
                        .or(para_style)
                        .unwrap_or_else(|| {
                            let gs = push_empty_graphic_state(&mut self.graphic_states);
                            styles.push(CharacterStyle {
                                graphic_state: gs,
                                font_key: None,
                                font_size: None,
                            })
                        });
                    content.push(StylesAndFormulasParagraphContent::StyledSourceText {
                        value: StylesAndFormulasStyledSourceText::new(bbox, line_style, chars),
                    });
                    continue;
                }
                let formula = comp.getattr("pdf_formula")?;
                if !formula.is_none() {
                    let bbox = Self::read_box(&formula.getattr("box")?)?;
                    let mut chars = Vec::new();
                    for ch in formula.getattr("pdf_character")?.try_iter()? {
                        chars.push(self.read_character(&ch?, &mut styles, &mut seen_styles)?);
                    }
                    let x_offset = formula
                        .getattr("x_offset")?
                        .extract::<Option<f64>>()?
                        .unwrap_or(0.0);
                    let y_offset = formula
                        .getattr("y_offset")?
                        .extract::<Option<f64>>()?
                        .unwrap_or(0.0);
                    let x_advance = formula
                        .getattr("x_advance")?
                        .extract::<Option<f64>>()?
                        .unwrap_or(0.0);
                    let id = formulas.push(Formula {
                        bounding_box: bbox,
                        characters: chars,
                        curves: Vec::new(),
                        forms: Vec::new(),
                        x_offset,
                        y_offset,
                        x_advance,
                        protection_reasons: Vec::new(),
                    });
                    content.push(StylesAndFormulasParagraphContent::Formula { id });
                    continue;
                }
                let rich = comp.getattr("pdf_same_style_characters")?;
                if !rich.is_none() {
                    let bbox = Self::read_box(&rich.getattr("box")?)?;
                    let rich_style = self.read_style(
                        &rich.getattr("pdf_style")?,
                        &mut styles,
                        &mut seen_styles,
                    )?;
                    let mut chars = Vec::new();
                    for ch in rich.getattr("pdf_character")?.try_iter()? {
                        chars.push(self.read_character(&ch?, &mut styles, &mut seen_styles)?);
                    }
                    content.push(StylesAndFormulasParagraphContent::StyledSourceText {
                        value: StylesAndFormulasStyledSourceText::new(bbox, rich_style, chars),
                    });
                    continue;
                }
                let single_char = comp.getattr("pdf_character")?;
                if !single_char.is_none() {
                    let ch = self.read_character(&single_char, &mut styles, &mut seen_styles)?;
                    let bbox = *ch.bounding_box();
                    let style = *ch.style();
                    content.push(StylesAndFormulasParagraphContent::StyledSourceText {
                        value: StylesAndFormulasStyledSourceText::new(bbox, style, vec![ch]),
                    });
                }
            }
            paragraphs.push(StylesAndFormulasParagraph::new(
                id,
                origin,
                bounding_box,
                para_style,
                content,
                scope,
                unicode,
                vertical,
                first_line_indent,
                render_order,
                babeldoc_ir::ParagraphOcrState::VisibleVector,
                None,
            ));
        }

        let mut ungrouped_characters = Vec::new();
        for ch in page.getattr("pdf_character")?.try_iter()? {
            ungrouped_characters.push(self.read_character(&ch?, &mut styles, &mut seen_styles)?);
        }

        Ok(StylesAndFormulasIrPage::new(
            page_num,
            page_obj,
            cropbox,
            babeldoc_ir::PageOcrSignals::default(),
            xobjects,
            page_fonts,
            styles,
            formulas,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            paragraphs,
            ungrouped_characters,
            Vec::new(),
            Vec::new(),
        ))
    }
}

#[pyfunction]
#[pyo3(signature=(source_document, progress_sink=None, flag=None))]
pub(crate) fn transfer_document(
    source_document: &Bound<'_, PyAny>,
    progress_sink: Option<&Bound<'_, PyAny>>,
    flag: Option<CancelFlag>,
) -> PyResult<PipelineSession> {
    let py = source_document.py();
    let pages = source_document
        .getattr("page")?
        .cast_into::<PyList>()
        .map_err(|_| PyTypeError::new_err("transfer requires Document.page to be a mutable list"))?;
    let total = pages.len();
    let mut builder = TransferBuilder::new(flag);
    builder.checkpoint(py)?;

    let mut progress_stage = if let Some(sink) = progress_sink {
        Some(
            sink.call_method1("stage_start", ("Rust transfer", total))
                .map_err(|err| {
                    PyRuntimeError::new_err(format!(
                        "transfer failed at page index 0, field path <progress.start>: {err}"
                    ))
                })?,
        )
    } else {
        None
    };
    if let Some(stage) = progress_stage.as_ref() {
        stage.call_method0("__enter__").map_err(|err| {
            PyRuntimeError::new_err(format!(
                "transfer failed at page index 0, field path <progress.start>: {err}"
            ))
        })?;
    }

    let mut rust_pages = Vec::with_capacity(total);
    let mut page_objects = Vec::with_capacity(total);
    let mut next_paragraph_id = 0_u32;
    for index in 0..total {
        builder.checkpoint(py)?;
        let py_page = pages.get_item(index)?;
        let rust_page = builder
            .read_page(&py_page, &mut next_paragraph_id)
            .map_err(|err| {
                PyRuntimeError::new_err(format!(
                    "transfer failed at page index {index}, field path <reader>: {err}"
                ))
            })?;
        page_objects.push(*rust_page.page_object_id());
        pages.set_item(index, py.None())?;
        drop(py_page);
        rust_pages.push(rust_page);
        if let Some(stage) = progress_stage.as_ref() {
            if let Err(err) = stage.call_method1("advance", (1,)) {
                return Err(PyRuntimeError::new_err(format!(
                    "transfer failed at page index {index}, field path <progress.advance>: {err}"
                )));
            }
        }
    }
    let document = StylesAndFormulasIrDocument::new(
        rust_pages,
        page_objects,
        builder.graphic_states,
        builder.fonts,
        CurveCtmPool::new(),
        builder.graphic_ops,
        ClipPool::new(),
    );
    pages.call_method0("clear")?;
    if let Some(stage) = progress_stage.take() {
        if let Err(err) = stage.call_method1("__exit__", (py.None(), py.None(), py.None())) {
            return Err(PyRuntimeError::new_err(format!(
                "transfer failed at page index {}, field path <progress.finish>: {err}",
                total.saturating_sub(1)
            )));
        }
    }
    Ok(PipelineSession {
        state: Some(PipelineSessionState::StylesAndFormulas(document)),
        page_count: total,
        diagnostics: babeldoc_parser_core::ParserDiagnostics::default(),
    })
}
