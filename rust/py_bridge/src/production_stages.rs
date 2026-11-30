use crate::callbacks::{CancelFlag, ProgressError, ProgressRun, PythonProgress};
use crate::font_mapper::FontMapperHandle;
use babeldoc_ir::{
    AddDebugInformationIrDocument, LayoutParserIrDocument, ParagraphFinderIrDocument,
    StylesAndFormulasIrDocument, TranslationIrDocument, TypesettingIrDocument,
};
use babeldoc_pipeline_stages::font_mapper::SourceFontStyle;
use babeldoc_pipeline_stages::stages::paragraph_finder_inputs::{
    ParagraphFinderConfig, ParagraphFinderInputs, RandomDebugIdSource,
};
use babeldoc_pipeline_stages::stages::styles_and_formulas_config::StylesAndFormulasConfig;
use babeldoc_pipeline_stages::stages::typesetting::Typesetting;
use babeldoc_pipeline_stages::{StageContext, StageError};
use pyo3::prelude::*;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Duration;

struct ProgressAdapter(PythonProgress);
impl babeldoc_pipeline_stages::ProgressReporter for ProgressAdapter {
    type Error = StageError;
    fn report(&self, amount: u64, total: Option<u64>) -> Result<(), Self::Error> {
        self.0.report(amount, total).map_err(progress_error)
    }
    fn checkpoint(&self) -> Result<(), Self::Error> {
        self.0.checkpoint().map_err(progress_error)
    }
}

fn progress_error(error: ProgressError) -> StageError {
    match error {
        ProgressError::Cancelled => StageError::Cancelled,
        other => StageError::Failed(other.into_python().to_string()),
    }
}

fn finish_stage(progress: &PythonProgress, result: Result<(), StageError>) -> PyResult<()> {
    let error = result.err();
    let error = error.map(|error| {
        let python_error = Python::attach(|py| crate::stage_error::to_python(py, &error));
        ProgressError::from(python_error)
    });
    progress.end(error).map_err(ProgressError::into_python)
}

fn finish_pattern_stage<T>(
    progress: &PythonProgress,
    result: Result<T, StageError>,
    matcher: Option<&crate::formula_patterns::PythonFormulaMatcher>,
) -> PyResult<T> {
    if let Some(error) = matcher.and_then(|m| m.take_error()) {
        return match progress.end(Some(ProgressError::from(error))) {
            Ok(()) => unreachable!("progress.end(Some(...)) always propagates error"),
            Err(err) => Err(err.into_python()),
        };
    }
    match result {
        Ok(value) => {
            progress.end(None).map_err(ProgressError::into_python)?;
            Ok(value)
        }
        Err(error) => {
            finish_stage(progress, Err(error))?;
            unreachable!("finish_stage(Err) always returns Err")
        }
    }
}

fn field<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    value.get(name)
}
fn bool_field(value: &Value, name: &str, default: bool) -> bool {
    field(value, name)
        .and_then(Value::as_bool)
        .unwrap_or(default)
}
fn string_set(value: &Value, name: &str) -> PyResult<Option<BTreeSet<String>>> {
    let Some(values) = field(value, name).and_then(Value::as_array) else {
        return Ok(None);
    };
    values
        .iter()
        .map(|value| {
            value.as_str().map(str::to_owned).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("{name} must contain strings"))
            })
        })
        .collect::<PyResult<BTreeSet<_>>>()
        .map(Some)
}

fn start(
    progress: &ProgressRun,
    monitor: &Py<PyAny>,
    name: &str,
    total: u64,
) -> PyResult<(PythonProgress, ProgressAdapter)> {
    let progress = progress
        .start(
            Python::attach(|py| monitor.clone_ref(py)),
            name,
            total,
            Duration::from_millis(100),
        )
        .map_err(ProgressError::into_python)?;
    Ok((progress.clone(), ProgressAdapter(progress)))
}

pub fn paragraph_finder(
    document: LayoutParserIrDocument,
    config: &Value,
    is_ocr_on: bool,
    mapper: &FontMapperHandle,
    monitor: Py<PyAny>,
    cancellation: &CancelFlag,
) -> PyResult<ParagraphFinderIrDocument> {
    let total = document.pages().len() as u64;
    let mut run = ProgressRun::new()?;
    let (progress, mut reporter) = start(&run, &monitor, "Parse Paragraphs", total)?;
    let formula_font_pattern_hits = string_set(config, "formula_font_pattern_hits")?;
    let matcher = crate::formula_patterns::PythonFormulaMatcher::from_config(config);
    let cfg = ParagraphFinderConfig {
        formula_matcher: Some(matcher.clone()),
        debug: bool_field(config, "debug", false),
        merge_alternating_line_numbers: field(config, "merge_alternating_line_numbers")
            .and_then(Value::as_bool),
        split_short_lines: bool_field(config, "split_short_lines", false),
        short_line_split_factor: field(config, "short_line_split_factor")
            .and_then(Value::as_f64)
            .unwrap_or(0.8),
        formula_font_pattern_hits,
        is_ocr_on,
    };
    let mut ids = RandomDebugIdSource;
    let mut inputs = ParagraphFinderInputs {
        config: &cfg,
        font_mapper: &mapper.mapper,
        debug_ids: &mut ids,
    };
    let mut context = StageContext::new(cancellation, &mut reporter);
    let result = babeldoc_pipeline_stages::stages::paragraph_finder::process_with(
        &mut inputs,
        document,
        &mut context,
    );
    let next = finish_pattern_stage(&progress, result, Some(matcher.as_ref()))?;
    run.close()?;
    Ok(next)
}

pub fn styles_and_formulas(
    document: ParagraphFinderIrDocument,
    config: &Value,
    mapper: &FontMapperHandle,
    monitor: Py<PyAny>,
    cancellation: &CancelFlag,
) -> PyResult<StylesAndFormulasIrDocument> {
    let total = document.pages().len() as u64;
    let mut run = ProgressRun::new()?;
    let (progress, mut reporter) = start(&run, &monitor, "Parse Formulas and Styles", total)?;
    let config_fields = field(config, "config_fields").unwrap_or(config);
    let font_pattern_hits = string_set(config, "font_pattern_hits")?;
    let character_pattern_hits = field(config, "character_pattern_hits")
        .and_then(Value::as_object)
        .map(|values| {
            values
                .iter()
                .map(|(key, value)| {
                    value
                        .as_bool()
                        .map(|value| (key.clone(), value))
                        .ok_or_else(|| {
                            pyo3::exceptions::PyValueError::new_err(
                                "character_pattern_hits values must be bool",
                            )
                        })
                })
                .collect::<PyResult<BTreeMap<_, _>>>()
        })
        .transpose()?;
    let matcher = crate::formula_patterns::PythonFormulaMatcher::from_config(config_fields);
    let cfg = StylesAndFormulasConfig {
        formula_matcher: Some(matcher.clone()),
        font_mapper: mapper.mapper.clone(),
        character_pattern_hits,
        font_pattern_hits,
        skip_formula_offset_calculation: bool_field(
            config_fields,
            "skip_formula_offset_calculation",
            false,
        ),
        remove_non_formula_lines: bool_field(config_fields, "remove_non_formula_lines", false),
        figure_table_protection_threshold: field(
            config_fields,
            "figure_table_protection_threshold",
        )
        .and_then(Value::as_f64),
        non_formula_line_iou_threshold: field(config_fields, "non_formula_line_iou_threshold")
            .and_then(Value::as_f64),
    };
    let mut context = StageContext::new(cancellation, &mut reporter);
    let result =
        babeldoc_pipeline_stages::stages::styles_and_formulas::process(&cfg, document, &mut context);
    let next = finish_pattern_stage(&progress, result, Some(matcher.as_ref()))?;
    run.close()?;
    Ok(next)
}

pub fn add_debug_information(
    document: TranslationIrDocument,
    debug: bool,
) -> PyResult<AddDebugInformationIrDocument> {
    babeldoc_pipeline_stages::stages::add_debug_information::process(debug, document)
        .map_err(|error| Python::attach(|py| crate::stage_error::to_python(py, &error)))
}

fn build_typesetting_stage(
    config: &Value,
    mapper: &FontMapperHandle,
) -> PyResult<Typesetting> {
    let fields = field(config, "config_fields").unwrap_or(config);
    let mut styles = HashMap::new();
    if let Some(values) = field(config, "font_source_styles").and_then(Value::as_object) {
        for (id, value) in values {
            let read = |key: &str| {
                value.get(key).and_then(Value::as_bool).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "missing font source style {id}.{key}"
                    ))
                })
            };
            styles.insert(
                id.clone(),
                SourceFontStyle {
                    bold: read("bold")?,
                    italic: read("italic")?,
                    monospaced: read("monospaced")?,
                    serif: read("serif")?,
                },
            );
        }
    }
    let lang = field(fields, "lang_out")
        .and_then(Value::as_str)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing lang_out"))?;
    let has_progress = bool_field(config, "progress_monitor_present", true);
    Ok(Typesetting::new(
        lang,
        mapper.mapper.clone(),
        has_progress,
        styles,
    ))
}

fn run_typesetting_stage(
    total: u64,
    monitor: Py<PyAny>,
    execute: impl FnOnce(&mut ProgressAdapter) -> Result<TypesettingIrDocument, StageError>,
) -> PyResult<TypesettingIrDocument> {
    let mut run = ProgressRun::new()?;
    let (progress, mut reporter) = start(&run, &monitor, "Typesetting", total)?;
    let result = execute(&mut reporter);
    let next = finish_pattern_stage(&progress, result, None)?;
    run.close()?;
    Ok(next)
}

pub fn typesetting(
    document: AddDebugInformationIrDocument,
    config: &Value,
    mapper: &FontMapperHandle,
    monitor: Py<PyAny>,
    cancellation: &CancelFlag,
) -> PyResult<TypesettingIrDocument> {
    let total = document.pages().len() as u64;
    let stage = build_typesetting_stage(config, mapper)?;
    run_typesetting_stage(total, monitor, |reporter| {
        let mut context = StageContext::new(cancellation, reporter);
        stage.process(document, &mut context)
    })
}

pub fn typesetting_from_translation(
    document: TranslationIrDocument,
    config: &Value,
    mapper: &FontMapperHandle,
    monitor: Py<PyAny>,
    cancellation: &CancelFlag,
) -> PyResult<TypesettingIrDocument> {
    let total = document.pages().len() as u64;
    let stage = build_typesetting_stage(config, mapper)?;
    run_typesetting_stage(total, monitor, |reporter| {
        let mut context = StageContext::new(cancellation, reporter);
        stage.process_from_translation(document, &mut context)
    })
}

pub fn typesetting_from_styles_and_formulas(
    document: StylesAndFormulasIrDocument,
    config: &Value,
    mapper: &FontMapperHandle,
    monitor: Py<PyAny>,
    cancellation: &CancelFlag,
) -> PyResult<TypesettingIrDocument> {
    let total = document.pages().len() as u64;
    let stage = build_typesetting_stage(config, mapper)?;
    run_typesetting_stage(total, monitor, |reporter| {
        let mut context = StageContext::new(cancellation, reporter);
        stage.process_from_styles_and_formulas(document, &mut context)
    })
}

