//! Stateless streaming page render backend for front-gate and middle-gate pixel measurement.

use babeldoc_ir::{
    LayoutParserIrDocument, LayoutParserIrPage, ParagraphFinderIrDocument, ParagraphFinderIrPage,
};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PageRoiMetric {
    pub diff_ratio: f64,
    pub after_bg_std: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PageDiffMetrics {
    pub page_number: u32,
    pub non_text_diff_ratio: f64,
    pub text_union_diff_ratio: f64,
    pub rois: Vec<PageRoiMetric>,
    pub roi_bg_rgbs: Vec<Option<[u8; 3]>>,
}

#[derive(Clone, Debug)]
pub struct ParagraphPageMeasureRequest<'a> {
    pub page: &'a ParagraphFinderIrPage,
    pub para_rois: Vec<[f64; 4]>,
    pub sample_bg: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BgSampleRequest {
    pub page_number: u32,
    pub rois: Vec<[f64; 4]>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageBgSample {
    pub page_number: u32,
    pub rois: Vec<Option<[u8; 3]>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Case3PageOutcome {
    pub page_number: u32,
    pub alignment_ok: bool,
    pub confirmed_indices: Vec<u32>,
}

pub trait PageRenderBackend {
    type Error;

    fn measure_paragraph_pages(
        &mut self,
        pages: &[ParagraphPageMeasureRequest<'_>],
        document: &ParagraphFinderIrDocument,
    ) -> Result<Vec<PageDiffMetrics>, Self::Error>;

    fn sample_bg_pages(
        &mut self,
        pages: &[BgSampleRequest],
    ) -> Result<Vec<PageBgSample>, Self::Error> {
        Ok(pages
            .iter()
            .map(|req| PageBgSample {
                page_number: req.page_number,
                rois: vec![None; req.rois.len()],
            })
            .collect())
    }
}

pub trait Case3VerifyBackend {
    type Error;

    fn verify_case3_pages(
        &mut self,
        pages: &[&LayoutParserIrPage],
        document: &LayoutParserIrDocument,
    ) -> Result<Vec<Case3PageOutcome>, Self::Error>;
}
