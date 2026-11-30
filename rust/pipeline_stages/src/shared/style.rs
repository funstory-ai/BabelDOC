use babeldoc_ir::{GraphicOp, GraphicOpPool, GraphicStateId, GraphicStatePool, push_graphic_ops};

#[derive(Clone, Copy, Debug)]
pub enum PaletteColor {
    Gray(f64),
    Rgb(f64, f64, f64),
}

impl PaletteColor {
    pub const fn gray(value: f64) -> Self {
        Self::Gray(value)
    }

    pub const fn rgb(r: f64, g: f64, b: f64) -> Self {
        Self::Rgb(r, g, b)
    }

    pub fn graphic_ops(&self) -> [GraphicOp; 2] {
        match *self {
            Self::Gray(v) => [GraphicOp::FillGray(v), GraphicOp::StrokeGray(v)],
            Self::Rgb(r, g, b) => [
                GraphicOp::FillRgb { r, g, b },
                GraphicOp::StrokeRgb { r, g, b },
            ],
        }
    }

    pub fn push_graphic_state(
        &self,
        ops: &mut GraphicOpPool,
        states: &mut GraphicStatePool,
    ) -> GraphicStateId {
        push_graphic_ops(ops, states, self.graphic_ops())
    }
}

// Values matching style_helper.py:30, 43, 47, 61, 71, 76, 86 and layout_parser fallback green.
pub static WHITE: PaletteColor = PaletteColor::gray(1.0);
pub static ORANGE: PaletteColor = PaletteColor::rgb(1.0, 149.0 / 255.0, 0.0);
pub static YELLOW: PaletteColor = PaletteColor::rgb(1.0, 204.0 / 255.0, 0.0);
pub static TEAL: PaletteColor = PaletteColor::rgb(48.0 / 255.0, 176.0 / 255.0, 199.0 / 255.0);
pub static BLUE: PaletteColor = PaletteColor::rgb(0.0, 122.0 / 255.0, 1.0);
pub static INDIGO: PaletteColor = PaletteColor::rgb(88.0 / 255.0, 86.0 / 255.0, 214.0 / 255.0);
pub static PINK: PaletteColor = PaletteColor::rgb(1.0, 45.0 / 255.0, 85.0 / 255.0);
pub static GREEN: PaletteColor = PaletteColor::rgb(52.0 / 255.0, 199.0 / 255.0, 89.0 / 255.0);

