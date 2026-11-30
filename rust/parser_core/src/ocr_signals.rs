use crate::{
    Matrix, Object, Pdf, bounds, dict, numeric, pt, resolve, tokens,
};
use babeldoc_ir as ir;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub(crate) enum ColorSpaceKind {
    Gray,
    Rgb,
    Cmyk,
    Separation { is_none: bool },
    Other,
}

#[derive(Clone, Debug)]
pub(crate) enum ColorVal {
    Gray(f64),
    Rgb(f64, f64, f64),
    Cmyk(f64, f64, f64, f64),
    SeparationNone,
    SeparationTint(f64),
    Other,
}

impl ColorVal {
    pub(crate) fn default_for(cs: &ColorSpaceKind) -> Self {
        match cs {
            ColorSpaceKind::Gray => Self::Gray(0.0),
            ColorSpaceKind::Rgb => Self::Rgb(0.0, 0.0, 0.0),
            ColorSpaceKind::Cmyk => Self::Cmyk(0.0, 0.0, 0.0, 1.0),
            ColorSpaceKind::Separation { is_none: true } => Self::SeparationNone,
            ColorSpaceKind::Separation { is_none: false } => Self::SeparationTint(1.0),
            ColorSpaceKind::Other => Self::Other,
        }
    }

    pub(crate) fn from_sc_args(cs: &ColorSpaceKind, vals: &[f64]) -> Self {
        match (cs, vals) {
            (ColorSpaceKind::Separation { is_none: true }, _) => Self::SeparationNone,
            (ColorSpaceKind::Separation { is_none: false }, [t, ..]) => Self::SeparationTint(*t),
            (_, [g]) => Self::Gray(*g),
            (_, [r, g, b]) => Self::Rgb(*r, *g, *b),
            (_, [c, m, y, k]) => Self::Cmyk(*c, *m, *y, *k),
            _ => Self::Other,
        }
    }

    pub(crate) fn is_white_like(&self) -> bool {
        // Pure-white and near-white thresholds (>= 0.95 gray/RGB, <= 0.05 CMYK/tint) plus /None.
        match *self {
            Self::Gray(g) => g >= 0.95,
            Self::Rgb(r, g, b) => r >= 0.95 && g >= 0.95 && b >= 0.95,
            Self::Cmyk(c, m, y, k) => c <= 0.05 && m <= 0.05 && y <= 0.05 && k <= 0.05,
            Self::SeparationNone => true,
            Self::SeparationTint(t) => t <= 0.05,
            Self::Other => false,
        }
    }
}

pub(crate) fn normalize_box(b: [f64; 4]) -> [f64; 4] {
    [b[0].min(b[2]), b[1].min(b[3]), b[0].max(b[2]), b[1].max(b[3])]
}

pub(crate) fn intersect_boxes(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]
}

pub(crate) fn box_area(b: [f64; 4]) -> f64 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

pub(crate) fn boxes_intersect(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1]
}

pub(crate) struct RasterImageRecord {
    pub(crate) order: i64,
    pub(crate) bbox: [f64; 4],
    pub(crate) coverage: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct OpaqueGraphicRecord {
    pub(crate) order: i64,
    pub(crate) bbox: [f64; 4],
}

pub(crate) struct PageOcrTracker {
    crop: [f64; 4],
    crop_area: f64,
    raster_grid: [u64; 64],
    mask_grid: [u64; 64],
    max_single_image_cov: f64,
    raster_images: Vec<RasterImageRecord>,
    opaque_graphics: Vec<OpaqueGraphicRecord>,
}

impl Default for PageOcrTracker {
    fn default() -> Self {
        Self::new([0.0; 4])
    }
}

impl PageOcrTracker {
    pub(crate) fn new(raw_crop: [f64; 4]) -> Self {
        let crop = normalize_box(raw_crop);
        Self {
            crop,
            crop_area: box_area(crop),
            raster_grid: [0u64; 64],
            mask_grid: [0u64; 64],
            max_single_image_cov: 0.0,
            raster_images: Vec::new(),
            opaque_graphics: Vec::new(),
        }
    }

    pub(crate) fn crop(&self) -> [f64; 4] {
        self.crop
    }

    pub(crate) fn opaque_graphics(&self) -> &[OpaqueGraphicRecord] {
        &self.opaque_graphics
    }

    fn clip_graphic_box(
        &self,
        raw: [f64; 4],
        clip_bbox: Option<[f64; 4]>,
        has_clip: bool,
        form_clip: Option<[f64; 4]>,
    ) -> Option<[f64; 4]> {
        if !raw.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut clipped = intersect_boxes(normalize_box(raw), self.crop);
        if has_clip {
            clipped = match clip_bbox {
                Some(cb) if cb.iter().all(|v| v.is_finite()) => {
                    intersect_boxes(clipped, normalize_box(cb))
                }
                _ => return None,
            };
        }
        if let Some(fc) = form_clip {
            if !fc.iter().all(|v| v.is_finite()) {
                return None;
            }
            clipped = intersect_boxes(clipped, normalize_box(fc));
        }
        if clipped[2] > clipped[0] && clipped[3] > clipped[1] {
            Some(clipped)
        } else {
            None
        }
    }

    pub(crate) fn record_fill_path(
        &mut self,
        raw_box: [f64; 4],
        ca: f64,
        fill_color: &ColorVal,
        clip_bbox: Option<[f64; 4]>,
        has_clip: bool,
        form_clip: Option<[f64; 4]>,
        order: i64,
    ) {
        if ca <= 0.05 || matches!(fill_color, ColorVal::SeparationNone) {
            return;
        }
        if let Some(bbox) = self.clip_graphic_box(raw_box, clip_bbox, has_clip, form_clip) {
            self.opaque_graphics.push(OpaqueGraphicRecord { order, bbox });
        }
    }

    pub(crate) fn record_shading(
        &mut self,
        ca: f64,
        clip_bbox: Option<[f64; 4]>,
        has_clip: bool,
        form_clip: Option<[f64; 4]>,
        order: i64,
    ) {
        if ca <= 0.05 {
            return;
        }
        if let Some(bbox) = self.clip_graphic_box(self.crop, clip_bbox, has_clip, form_clip) {
            self.opaque_graphics.push(OpaqueGraphicRecord { order, bbox });
        }
    }

    fn mark_grid(grid: &mut [u64; 64], crop: [f64; 4], b: [f64; 4]) {
        let cw = crop[2] - crop[0];
        let ch = crop[3] - crop[1];
        if cw <= 0.0 || ch <= 0.0 {
            return;
        }
        let x0 = (((b[0] - crop[0]) / cw) * 64.0).floor().clamp(0.0, 63.0) as usize;
        let x1 = (((b[2] - crop[0]) / cw) * 64.0).ceil().clamp(0.0, 64.0) as usize;
        let y0 = (((b[1] - crop[1]) / ch) * 64.0).floor().clamp(0.0, 63.0) as usize;
        let y1 = (((b[3] - crop[1]) / ch) * 64.0).ceil().clamp(0.0, 64.0) as usize;
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let mask: u64 = if x1 - x0 >= 64 {
            u64::MAX
        } else {
            ((1u64 << (x1 - x0)) - 1) << x0
        };
        for row in grid[y0..y1].iter_mut() {
            *row |= mask;
        }
    }

    fn grid_coverage(grid: &[u64; 64]) -> f64 {
        let ones: u32 = grid.iter().map(|r| r.count_ones()).sum();
        (ones as f64) / 4096.0
    }

    pub(crate) fn record_image(
        &mut self,
        ctm: Matrix,
        is_mask: bool,
        ca: f64,
        clip_bbox: Option<[f64; 4]>,
        has_clip: bool,
        form_clip: Option<[f64; 4]>,
        order: i64,
    ) {
        let raw_box = bounds(
            [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]
                .into_iter()
                .map(|p| pt(ctm, p)),
        );
        let clipped = intersect_boxes(raw_box, self.crop);
        let cov = if self.crop_area > 0.0 {
            box_area(clipped) / self.crop_area
        } else {
            0.0
        };
        if cov > 0.0 {
            if is_mask {
                Self::mark_grid(&mut self.mask_grid, self.crop, clipped);
            } else {
                Self::mark_grid(&mut self.raster_grid, self.crop, clipped);
                if cov > self.max_single_image_cov {
                    self.max_single_image_cov = cov;
                }
                if cov >= 0.01 {
                    self.raster_images.push(RasterImageRecord {
                        order,
                        bbox: clipped,
                        coverage: cov,
                    });
                }
            }
        }
        if !is_mask && ca > 0.05 {
            if let Some(bbox) = self.clip_graphic_box(raw_box, clip_bbox, has_clip, form_clip) {
                self.opaque_graphics.push(OpaqueGraphicRecord { order, bbox });
            }
        }
    }

    pub(crate) fn page_signals(&self) -> ir::PageOcrSignals {
        let raster_cov = Self::grid_coverage(&self.raster_grid);
        let mask_cov = Self::grid_coverage(&self.mask_grid);
        let bg_ge50 = raster_cov >= 0.50 || self.max_single_image_cov >= 0.50;
        let mask_only_ge50 = !bg_ge50 && mask_cov >= 0.50;
        ir::PageOcrSignals {
            bg_ge50,
            mask_only_ge50,
        }
    }

    pub(crate) fn bg_images_for_occlusion(&self) -> Vec<&RasterImageRecord> {
        let signals = self.page_signals();
        if !signals.bg_ge50 {
            return Vec::new();
        }
        let has_single_ge50 = self.raster_images.iter().any(|im| im.coverage >= 0.50);
        if has_single_ge50 {
            self.raster_images
                .iter()
                .filter(|im| im.coverage >= 0.50)
                .collect()
        } else {
            self.raster_images
                .iter()
                .filter(|im| im.coverage >= 0.01)
                .collect()
        }
    }
}

pub(crate) fn lookup_resource_entry<'a>(
    pdf: &'a Pdf,
    resources: &'a Object,
    root_resources: &'a Object,
    dict_key: &[u8],
    entry_name: &str,
) -> Option<&'a Object> {
    let candidates = [resources, root_resources];
    let decoded = tokens::decode_name_bytes(entry_name);
    for res in candidates {
        let Ok(d) = dict(pdf, res) else {
            continue;
        };
        let Some(sub) = d.get(dict_key).ok().and_then(|o| dict(pdf, o).ok()) else {
            continue;
        };
        if let Ok(v) = sub.get(&decoded) {
            return Some(v);
        }
    }
    None
}

pub(crate) fn resolve_colorspace(
    pdf: &Pdf,
    resources: &Object,
    root_resources: &Object,
    name: &str,
) -> ColorSpaceKind {
    let decoded_name = tokens::decode_name(name);
    match decoded_name.as_str() {
        "DeviceGray" | "CalGray" => return ColorSpaceKind::Gray,
        "DeviceRGB" | "CalRGB" => return ColorSpaceKind::Rgb,
        "DeviceCMYK" => return ColorSpaceKind::Cmyk,
        "Pattern" => return ColorSpaceKind::Other,
        _ => {}
    }
    let Some(obj) = lookup_resource_entry(pdf, resources, root_resources, b"ColorSpace", name) else {
        return ColorSpaceKind::Other;
    };
    let Ok(resolved) = resolve(pdf, obj) else {
        return ColorSpaceKind::Other;
    };
    match resolved {
        Object::Name(n) => match n.as_slice() {
            b"DeviceGray" | b"CalGray" => ColorSpaceKind::Gray,
            b"DeviceRGB" | b"CalRGB" => ColorSpaceKind::Rgb,
            b"DeviceCMYK" => ColorSpaceKind::Cmyk,
            _ => ColorSpaceKind::Other,
        },
        Object::Array(arr) if !arr.is_empty() => {
            let kind = resolve(pdf, &arr[0])
                .ok()
                .and_then(|o| o.as_name().ok())
                .unwrap_or(b"");
            match kind {
                b"CalGray" => ColorSpaceKind::Gray,
                b"CalRGB" => ColorSpaceKind::Rgb,
                b"ICCBased" if arr.len() >= 2 => {
                    let n = dict(pdf, &arr[1])
                        .ok()
                        .and_then(|d| d.get(b"N").ok())
                        .and_then(|o| resolve(pdf, o).ok())
                        .and_then(numeric)
                        .unwrap_or(0.0) as i64;
                    match n {
                        1 => ColorSpaceKind::Gray,
                        3 => ColorSpaceKind::Rgb,
                        4 => ColorSpaceKind::Cmyk,
                        _ => ColorSpaceKind::Other,
                    }
                }
                b"Separation" if arr.len() >= 2 => {
                    let sep_name = resolve(pdf, &arr[1])
                        .ok()
                        .and_then(|o| o.as_name().ok())
                        .unwrap_or(b"");
                    ColorSpaceKind::Separation {
                        is_none: sep_name == b"None",
                    }
                }
                _ => ColorSpaceKind::Other,
            }
        }
        _ => ColorSpaceKind::Other,
    }
}

pub(crate) fn apply_gs_alpha(
    pdf: &Pdf,
    resources: &Object,
    root_resources: &Object,
    gs_name: &str,
    ca: &mut f64,
    ca_stroke: &mut f64,
) {
    let Some(obj) = lookup_resource_entry(pdf, resources, root_resources, b"ExtGState", gs_name)
    else {
        return;
    };
    let Ok(d) = dict(pdf, obj) else {
        return;
    };
    if let Ok(ca_obj) = d.get(b"ca")
        && let Ok(v) = resolve(pdf, ca_obj)
        && let Some(n) = numeric(v)
    {
        *ca = n;
    }
    if let Ok(ca_stroke_obj) = d.get(b"CA")
        && let Ok(v) = resolve(pdf, ca_stroke_obj)
        && let Some(n) = numeric(v)
    {
        *ca_stroke = n;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CharTextKey<'a> {
    Text(&'a str),
    Cid(u32),
}

struct Case3CharEntry<'a> {
    orig_idx: usize,
    order: i64,
    bbox: [f64; 4],
    crop_inter: [f64; 4],
    area: f64,
    key: CharTextKey<'a>,
    high_visible: bool,
}

pub(crate) fn conservative_8x8_mask(char_box: [f64; 4], graphic_box: [f64; 4]) -> u64 {
    let inter = intersect_boxes(char_box, graphic_box);
    if inter[2] <= inter[0] || inter[3] <= inter[1] {
        return 0;
    }
    let cw = char_box[2] - char_box[0];
    let ch = char_box[3] - char_box[1];
    if cw <= 0.0 || ch <= 0.0 || !cw.is_finite() || !ch.is_finite() {
        return 0;
    }
    let x0 = (((inter[0] - char_box[0]) / cw) * 8.0)
        .floor()
        .clamp(0.0, 7.0) as u32;
    let x1 = (((inter[2] - char_box[0]) / cw) * 8.0)
        .ceil()
        .clamp(0.0, 8.0) as u32;
    let y0 = (((inter[1] - char_box[1]) / ch) * 8.0)
        .floor()
        .clamp(0.0, 7.0) as u32;
    let y1 = (((inter[3] - char_box[1]) / ch) * 8.0)
        .ceil()
        .clamp(0.0, 8.0) as u32;
    if x1 <= x0 || y1 <= y0 {
        return 0;
    }
    let row_bits: u64 = if x1 - x0 >= 8 {
        0xFF
    } else {
        ((1u64 << (x1 - x0)) - 1) << x0
    };
    let mut mask = 0u64;
    for y in y0..y1 {
        mask |= row_bits << (y * 8);
    }
    mask
}

pub(crate) fn find_case3_candidates(
    crop: [f64; 4],
    chars: &[ir::ParserCharacter],
    graphics: &[OpaqueGraphicRecord],
) -> Vec<u32> {
    if graphics.is_empty() || chars.len() < 2 {
        return Vec::new();
    }
    let crop = normalize_box(crop);
    let mut valid: Vec<Case3CharEntry<'_>> = Vec::new();
    for (orig_idx, ch) in chars.iter().enumerate() {
        let ir::RenderOrder::Original { order, .. } = *ch.render_order() else {
            continue;
        };
        let b = *ch.bounding_box();
        let bbox = [b.x, b.y, b.x2, b.y2];
        if !bbox.iter().all(|v| v.is_finite()) || bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
            continue;
        }
        let crop_inter = intersect_boxes(crop, bbox);
        if crop_inter[2] <= crop_inter[0] || crop_inter[3] <= crop_inter[1] {
            continue;
        }
        let ir::ParserCharacterPayload::SourceGlyph {
            decode,
            render_mode,
            visibility,
            ..
        } = ch.payload();
        if visibility.clipped {
            continue;
        }
        let key = match decode {
            ir::UnicodeDecodeStatus::Decoded { text } => {
                if text.trim().is_empty() || crate::valid_text::is_space(text) {
                    continue;
                }
                CharTextKey::Text(text.as_str())
            }
            ir::UnicodeDecodeStatus::FallbackCid { cid } => CharTextKey::Cid(*cid),
        };
        let high_visible = !matches!(
            *render_mode,
            ir::SourceRenderMode::Invisible | ir::SourceRenderMode::ClipOnly
        ) && !visibility.ca_zero;
        valid.push(Case3CharEntry {
            orig_idx,
            order,
            bbox,
            crop_inter,
            area: (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]),
            key,
            high_visible,
        });
    }
    if valid.len() < 2 {
        return Vec::new();
    }

    let page_w = (crop[2] - crop[0]).abs().max(100.0);
    let page_h = (crop[3] - crop[1]).abs().max(100.0);
    let cell_size = (page_w.max(page_h) / 64.0).max(4.0);

    let mut char_grid: HashMap<(i32, i32), Vec<usize>> =
        HashMap::with_capacity(valid.len().min(8192));
    let mut large_chars: Vec<usize> = Vec::new();
    for (vi, c) in valid.iter().enumerate() {
        let gx0 = (c.crop_inter[0] / cell_size).floor() as i32;
        let gx1 = (c.crop_inter[2] / cell_size).floor() as i32;
        let gy0 = (c.crop_inter[1] / cell_size).floor() as i32;
        let gy1 = (c.crop_inter[3] / cell_size).floor() as i32;
        if (gx1 - gx0) > 16 || (gy1 - gy0) > 16 {
            large_chars.push(vi);
            continue;
        }
        for gy in gy0..=gy1 {
            for gx in gx0..=gx1 {
                char_grid.entry((gx, gy)).or_default().push(vi);
            }
        }
    }

    let mut is_cand = vec![false; valid.len()];
    let mut is_seed_graphic = vec![false; graphics.len()];
    let mut seen_c_stamp = vec![0u32; valid.len()];

    for (pos, low) in valid.iter().enumerate() {
        let stamp = (pos as u32) + 1;
        let gx0 = (low.crop_inter[0] / cell_size).floor() as i32;
        let gx1 = (low.crop_inter[2] / cell_size).floor() as i32;
        let gy0 = (low.crop_inter[1] / cell_size).floor() as i32;
        let gy1 = (low.crop_inter[3] / cell_size).floor() as i32;

        let mut cand_highs: Vec<usize> = Vec::new();
        for gy in gy0..=gy1 {
            for gx in gx0..=gx1 {
                if let Some(bucket) = char_grid.get(&(gx, gy)) {
                    for &vj in bucket {
                        if vj == pos || seen_c_stamp[vj] == stamp {
                            continue;
                        }
                        seen_c_stamp[vj] = stamp;
                        cand_highs.push(vj);
                    }
                }
            }
        }
        for &vj in &large_chars {
            if vj != pos && seen_c_stamp[vj] != stamp {
                seen_c_stamp[vj] = stamp;
                cand_highs.push(vj);
            }
        }

        let mut pair_graphics: Vec<usize> = Vec::new();
        for vj in cand_highs {
            let high = &valid[vj];
            if !high.high_visible || high.order <= low.order || high.key == low.key {
                continue;
            }
            let inter_area = box_area(intersect_boxes(low.bbox, high.bbox));
            let min_area = low.area.min(high.area);
            if min_area <= 0.0 || inter_area / min_area < 0.30 {
                continue;
            }
            let g_start = graphics.partition_point(|g| g.order <= low.order);
            let g_end = g_start + graphics[g_start..].partition_point(|g| g.order < high.order);
            if g_start >= g_end {
                continue;
            }
            pair_graphics.clear();
            let mut union_mask = 0u64;
            for (offset, g) in graphics[g_start..g_end].iter().enumerate() {
                let mask = conservative_8x8_mask(low.bbox, g.bbox);
                if mask != 0 {
                    union_mask |= mask;
                    pair_graphics.push(g_start + offset);
                }
            }
            if union_mask.count_ones() >= 54 {
                is_cand[pos] = true;
                for &gi in &pair_graphics {
                    is_seed_graphic[gi] = true;
                }
                break;
            }
        }
    }

    let seeded_graphics: Vec<&OpaqueGraphicRecord> = graphics
        .iter()
        .enumerate()
        .filter(|(gi, _)| is_seed_graphic[*gi])
        .map(|(_, g)| g)
        .collect();
    if !seeded_graphics.is_empty() {
        for (pos, c) in valid.iter().enumerate() {
            if is_cand[pos] {
                continue;
            }
            let g_start = seeded_graphics.partition_point(|g| g.order <= c.order);
            if g_start >= seeded_graphics.len() {
                continue;
            }
            let mut union_mask = 0u64;
            for g in &seeded_graphics[g_start..] {
                union_mask |= conservative_8x8_mask(c.bbox, g.bbox);
                if union_mask.count_ones() >= 54 {
                    is_cand[pos] = true;
                    break;
                }
            }
        }
    }

    valid
        .iter()
        .enumerate()
        .filter(|(pos, _)| is_cand[*pos])
        .map(|(_, c)| c.orig_idx as u32)
        .collect()
}

