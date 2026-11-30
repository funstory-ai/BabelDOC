//! E2 adapter for the DetectScannedFile front-gate stage.
use crate::callbacks::{
    self, CallbackService, CancelFlag, ProgressError, PythonProgress, PythonService, Request,
};
use babeldoc_ir::{
    LayoutParserIrDocument, ParagraphFinderIrDocument, ScanDetectionIrDocument,
};
use babeldoc_pipeline_stages::stages::ocr_classification::OcrMode;
use babeldoc_pipeline_stages::stages::page_render_backend::{
    BgSampleRequest, PageBgSample, PageDiffMetrics, PageRenderBackend, PageRoiMetric,
    ParagraphPageMeasureRequest,
};
use babeldoc_pipeline_stages::stages::scan_detection as stage;
use babeldoc_pipeline_stages::{StageContext, StageError};
use babeldoc_writer_core as writer;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::time::Duration;
use tokio::runtime::Runtime;

pub(crate) enum Failure {
    Stage(StageError),
    Progress(ProgressError),
    Python(PyErr),
}
impl From<StageError> for Failure {
    fn from(e: StageError) -> Self {
        Self::Stage(e)
    }
}
impl From<ProgressError> for Failure {
    fn from(e: ProgressError) -> Self {
        Self::Progress(e)
    }
}
impl From<PyErr> for Failure {
    fn from(e: PyErr) -> Self {
        Self::Python(e)
    }
}
impl Failure {
    pub(crate) fn into_python(self, py: Python<'_>) -> PyErr {
        match self {
            Self::Stage(error) => crate::stage_error::to_python(py, &error),
            Self::Progress(error) => error.into_python(),
            Self::Python(error) => error,
        }
    }
}
pub(crate) struct ProgressAdapter(pub(crate) PythonProgress);
impl babeldoc_pipeline_stages::ProgressReporter for ProgressAdapter {
    type Error = Failure;
    fn report(&self, amount: u64, _: Option<u64>) -> Result<(), Failure> {
        self.0.report(amount, None).map_err(Failure::Progress)
    }
    fn checkpoint(&self) -> Result<(), Failure> {
        self.0.checkpoint().map_err(Failure::Progress)
    }
}

struct Config {
    ocr_mode: OcrMode,
    skip_scanned_detection: bool,
}
impl stage::ScanConfig for Config {
    fn ocr_mode(&self) -> OcrMode {
        self.ocr_mode
    }
    fn skip_scanned_detection(&self) -> bool {
        self.skip_scanned_detection
    }
}

pub(crate) struct FileLayer<'a> {
    pub(crate) runtime: &'a Runtime,
    pub(crate) service: PythonService,
}
impl FileLayer<'_> {
    pub(crate) fn call<A>(&self, stage_name: &str, method: &str, args: A) -> PyResult<Py<PyAny>>
    where
        A: for<'py> IntoPyObject<'py, Target = PyTuple>,
    {
        let args = Python::attach(|py| callbacks::into_py_tuple(py, args))?;
        self.runtime
            .block_on(self.service.request(Request {
                stage: stage_name.into(),
                job: method.into(),
                service: "scan".into(),
                method: method.into(),
                args,
                kwargs: None,
            }))
            .map_err(|e| e.into_python())
    }
}

pub(crate) fn forms_arg(py: Python<'_>, forms: &[writer::FormOutput]) -> PyResult<Py<PyList>> {
    let forms = forms
        .iter()
        .map(|form| {
            let value = PyDict::new(py);
            value.set_item("xobj_id", i64::from(form.xobj_id.0))?;
            value.set_item("xref_id", i64::from(form.xref_id.0))?;
            value.set_item("stream", form.stream.as_slice())?;
            value.set_item(
                "parent_xobj_id",
                form.parent_xobj_id.map(|id| i64::from(id.0)),
            )?;
            value.set_item("source_name", form.source_name.as_str())?;
            value.set_item("call_name", form.call_name.as_str())?;
            Ok::<_, PyErr>(value.into_any())
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, forms).map(Bound::unbind)
}

pub(crate) struct Backend<'a> {
    pub(crate) file: &'a FileLayer<'a>,
    pub(crate) stage_name: &'static str,
    pub(crate) input_path: String,
    pub(crate) options: writer::BuildOptions,
    pub(crate) workers: usize,
}

impl Backend<'_> {
    fn invoke_measure_pages(
        &self,
        outputs: Vec<(writer::PageOutput, Vec<[f64; 4]>, bool)>,
    ) -> Result<Vec<PageDiffMetrics>, Failure> {
        let tasks = Python::attach(|py| -> PyResult<Py<PyList>> {
            let mut items = Vec::with_capacity(outputs.len());
            for (output, rois, sample_bg) in &outputs {
                let forms = forms_arg(py, &output.forms)?;
                let roi_list = PyList::new(
                    py,
                    rois.iter().map(|r| (r[0], r[1], r[2], r[3])),
                )?;
                let tuple = if *sample_bg {
                    PyTuple::new(
                        py,
                        &[
                            i64::from(output.page_number.0)
                                .into_pyobject(py)?
                                .into_any(),
                            pyo3::types::PyBytes::new(py, &output.stream).into_any(),
                            forms.into_bound(py).into_any(),
                            roi_list.into_any(),
                            (*sample_bg).into_pyobject(py)?.to_owned().into_any(),
                        ],
                    )?
                } else {
                    PyTuple::new(
                        py,
                        &[
                            i64::from(output.page_number.0)
                                .into_pyobject(py)?
                                .into_any(),
                            pyo3::types::PyBytes::new(py, &output.stream).into_any(),
                            forms.into_bound(py).into_any(),
                            roi_list.into_any(),
                        ],
                    )?
                };
                items.push(tuple.into_any());
            }
            PyList::new(py, items).map(Bound::unbind)
        })?;

        let result = self.file.call(
            self.stage_name,
            "measure_pages",
            (self.input_path.clone(), tasks, self.workers),
        )?;

        Python::attach(|py| -> PyResult<Vec<PageDiffMetrics>> {
            let list = result.bind(py).cast::<PyList>()?;
            let mut metrics = Vec::with_capacity(list.len());
            for item in list.iter() {
                let dict = item.cast::<PyDict>()?;
                let page_number = dict
                    .get_item("page_number")?
                    .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("page_number"))?
                    .extract::<u32>()?;
                let non_text_diff_ratio = dict
                    .get_item("non_text_diff_ratio")?
                    .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("non_text_diff_ratio"))?
                    .extract::<f64>()?;
                let text_union_diff_ratio = dict
                    .get_item("text_union_diff_ratio")?
                    .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("text_union_diff_ratio"))?
                    .extract::<f64>()?;
                let rois_obj = dict
                    .get_item("rois")?
                    .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("rois"))?;
                let rois_raw = rois_obj.extract::<Vec<(f64, f64)>>()?;
                let rois = rois_raw
                    .into_iter()
                    .map(|(diff_ratio, after_bg_std)| PageRoiMetric {
                        diff_ratio,
                        after_bg_std,
                    })
                    .collect();
                let roi_bg_rgbs = match dict.get_item("roi_bg_rgbs")? {
                    Some(val) => val.extract::<Vec<Option<[u8; 3]>>>()?,
                    None => Vec::new(),
                };
                metrics.push(PageDiffMetrics {
                    page_number,
                    non_text_diff_ratio,
                    text_union_diff_ratio,
                    rois,
                    roi_bg_rgbs,
                });
            }
            Ok(metrics)
        })
        .map_err(Failure::Python)
    }
}

impl PageRenderBackend for Backend<'_> {
    type Error = Failure;

    fn measure_paragraph_pages(
        &mut self,
        pages: &[ParagraphPageMeasureRequest<'_>],
        document: &ParagraphFinderIrDocument,
    ) -> Result<Vec<PageDiffMetrics>, Failure> {
        let mut outputs = Vec::with_capacity(pages.len());
        let opts = writer::BuildOptions {
            skip_char: true,
            ..self.options.clone()
        };
        for req in pages {
            let output = writer::build_paragraph_finder_page_output(document, req.page, &opts)
                .map_err(|e| Failure::Python(pyo3::exceptions::PyValueError::new_err(e.to_string())))?;
            outputs.push((output, req.para_rois.clone(), req.sample_bg));
        }
        self.invoke_measure_pages(outputs)
    }

    fn sample_bg_pages(
        &mut self,
        pages: &[BgSampleRequest],
    ) -> Result<Vec<PageBgSample>, Failure> {
        let tasks = Python::attach(|py| -> PyResult<Py<PyList>> {
            let mut items = Vec::with_capacity(pages.len());
            for req in pages {
                let roi_list = PyList::new(
                    py,
                    req.rois.iter().map(|r| (r[0], r[1], r[2], r[3])),
                )?;
                let tuple = PyTuple::new(
                    py,
                    &[
                        i64::from(req.page_number).into_pyobject(py)?.into_any(),
                        roi_list.into_any(),
                    ],
                )?;
                items.push(tuple.into_any());
            }
            PyList::new(py, items).map(Bound::unbind)
        })?;

        let result = self.file.call(
            self.stage_name,
            "sample_bg_colors",
            (self.input_path.clone(), tasks, self.workers),
        )?;

        Python::attach(|py| -> PyResult<Vec<PageBgSample>> {
            let list = result.bind(py).cast::<PyList>()?;
            let mut out = Vec::with_capacity(list.len());
            for item in list.iter() {
                let dict = item.cast::<PyDict>()?;
                let page_number = dict
                    .get_item("page_number")?
                    .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("page_number"))?
                    .extract::<u32>()?;
                let rois = dict
                    .get_item("rois")?
                    .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("rois"))?
                    .extract::<Vec<Option<[u8; 3]>>>()?;
                out.push(PageBgSample { page_number, rois });
            }
            Ok(out)
        })
        .map_err(Failure::Python)
    }
}


pub(crate) fn extract_ocr_mode(config_obj: &Bound<'_, PyAny>) -> PyResult<OcrMode> {
    if let Ok(attr) = config_obj.getattr("resolved_ocr_mode")
        && !attr.is_none()
    {
        let resolved: String = attr.extract()?;
        if let Some(mode) = OcrMode::parse_resolved_str(&resolved) {
            return Ok(mode);
        }
    }
    if let Ok(attr) = config_obj.getattr("ocr_mode")
        && !attr.is_none()
    {
        let mode: String = attr.extract()?;
        if let Some(parsed) = OcrMode::parse_resolved_str(&mode) {
            return Ok(parsed);
        }
    }
    let ocr_workaround: bool = config_obj
        .getattr("ocr_workaround")
        .and_then(|v| v.extract())
        .unwrap_or(false);
    let auto_enable: bool = config_obj
        .getattr("auto_enable_ocr_workaround")
        .and_then(|v| v.extract())
        .unwrap_or(false);
    let skip_scanned_detection: bool = config_obj
        .getattr("skip_scanned_detection")
        .and_then(|v| v.extract())
        .unwrap_or(false);
    Ok(if ocr_workaround {
        OcrMode::On
    } else if auto_enable {
        OcrMode::Auto
    } else if skip_scanned_detection {
        OcrMode::Off
    } else {
        OcrMode::Auto
    })
}

pub(crate) fn selected_pages(
    document: &ScanDetectionIrDocument,
    config_obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<i64>> {
    let mut selected = Vec::new();
    for page in document.pages() {
        let number = page.page_number().0;
        if config_obj
            .call_method1("should_translate_page", (number + 1,))?
            .extract::<bool>()?
        {
            selected.push(i64::from(number));
        }
    }
    selected.sort_unstable();
    selected.dedup();
    Ok(selected)
}

pub fn process(
    py: Python<'_>,
    document: ScanDetectionIrDocument,
    config_obj: &Bound<'_, PyAny>,
    _shared_context: &Bound<'_, PyAny>,
    _dispatcher: Py<PyAny>,
    flag: CancelFlag,
    monitor: Py<PyAny>,
) -> PyResult<(LayoutParserIrDocument, bool)> {
    let selected = selected_pages(&document, config_obj)?;
    if selected.is_empty() {
        return Ok((stage::into_layout_parser(document), false));
    }
    let config = Config {
        ocr_mode: extract_ocr_mode(config_obj)?,
        skip_scanned_detection: config_obj.getattr("skip_scanned_detection")?.extract()?,
    };
    callbacks::run(py, 1, move |_runtime, progress| {
        let monitor_ref = Python::attach(|py| monitor.clone_ref(py));
        let page_count = selected.len();
        let stage_progress = progress
            .start(
                monitor_ref,
                "DetectScannedFile",
                page_count as u64,
                Duration::from_millis(100),
            )
            .map_err(ProgressError::into_python)?;
        let reporter = ProgressAdapter(stage_progress.clone());
        let context = StageContext::new(&flag, &reporter);
        let outcome = stage::process(
            document,
            |page| selected.binary_search(&(page - 1)).is_ok(),
            &config,
            &context,
        );
        match outcome {
            Ok((next_document, decision)) => {
                stage_progress
                    .end(None)
                    .map_err(ProgressError::into_python)?;
                Ok((next_document, decision.hit))
            }
            Err(error) => {
                let (pyerr, progress_error) = Python::attach(|py| {
                    let pyerr = error.into_python(py);
                    let progress_error = ProgressError::from(pyerr.clone_ref(py));
                    (pyerr, progress_error)
                });
                let _ = stage_progress.end(Some(progress_error));
                Err(pyerr)
            }
        }
    })
}
