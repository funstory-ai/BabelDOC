pub mod generated;
pub mod graphic_ops;
pub mod known_wrong;
pub mod pools;

pub use generated::*;
pub use graphic_ops::*;
pub use pools::*;

impl SourceRenderMode {
    pub fn from_pdf_mode(mode: i64) -> Self {
        match mode {
            0 => Self::Fill,
            1 => Self::Stroke,
            2 => Self::FillThenStroke,
            3 => Self::Invisible,
            4 => Self::FillClip,
            5 => Self::StrokeClip,
            6 => Self::FillThenStrokeClip,
            7 => Self::ClipOnly,
            _ => Self::Fill,
        }
    }

    pub const fn pdf_mode(self) -> u8 {
        match self {
            Self::Fill => 0,
            Self::Stroke => 1,
            Self::FillThenStroke => 2,
            Self::Invisible => 3,
            Self::FillClip => 4,
            Self::StrokeClip => 5,
            Self::FillThenStrokeClip => 6,
            Self::ClipOnly => 7,
        }
    }
}

impl Default for SourceRenderMode {
    fn default() -> Self {
        Self::Fill
    }
}

impl Default for SourceVisibilitySignals {
    fn default() -> Self {
        Self {
            ca_zero: false,
            white_text: false,
            clipped: false,
            occluded_by_bg: false,
        }
    }
}

impl SourceVisibilitySignals {
    pub const fn has_explicit_hidden(self) -> bool {
        self.ca_zero || self.white_text || self.clipped
    }

    pub const fn has_any_hidden(self) -> bool {
        self.ca_zero || self.white_text || self.clipped || self.occluded_by_bg
    }
}

impl Default for PageOcrSignals {
    fn default() -> Self {
        Self {
            bg_ge50: false,
            mask_only_ge50: false,
        }
    }
}

impl Default for ParagraphOcrState {
    fn default() -> Self {
        Self::VisibleVector
    }
}
