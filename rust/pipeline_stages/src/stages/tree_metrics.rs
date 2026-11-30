//! Geometry helpers for stage implementations over `babeldoc-ir`.
use crate::StageError;
use babeldoc_ir::BoundingBox;

pub fn need<T>(v: Option<T>, s: &str) -> Result<T, StageError> {
    v.ok_or_else(|| StageError::failed(s))
}

pub fn union_boxes(boxes: &[BoundingBox]) -> Result<BoundingBox, StageError> {
    if boxes.is_empty() {
        return Err(StageError::failed("min() iterable argument is empty"));
    }
    let mut result = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for b in boxes {
        result.0 = result.0.min(b.x);
        result.1 = result.1.min(b.y);
        result.2 = result.2.max(b.x2);
        result.3 = result.3.max(b.y2);
    }
    Ok(BoundingBox {
        x: result.0,
        y: result.1,
        x2: result.2,
        y2: result.3,
    })
}
