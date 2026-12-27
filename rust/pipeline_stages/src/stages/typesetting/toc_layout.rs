//! Single-row layout for translated titles with a protected source suffix.
use super::{
    AddDebugInformationParagraph, AddDebugInformationParagraphContent as Part, LocalCharSource,
    StageError, StylePool, TypesettingCharacter, TypesettingUnit, materialize_local_char,
};
use std::ops::Range;

pub(super) struct Entry {
    title: Range<usize>,
    expected_chars: usize,
    x: f64,
    y: f64,
    last_dot: usize,
    pitch: f64,
    limit: f64,
}

// Reserve space on both sides of at least one dot. Never wrap into another row.
fn fit(width: f64, available: f64) -> Option<f64> {
    if !width.is_finite() || width <= 0. || !available.is_finite() {
        return None;
    }
    let scale = (available / width).min(1.);
    (scale >= 0.7).then_some(scale)
}

fn leader_count(remaining: f64, pitch: f64) -> Option<f64> {
    let count = ((remaining + 1e-6) / pitch).floor();
    (0. ..1024.).contains(&count).then_some(count)
}

impl Entry {
    pub(super) fn from_paragraph(
        p: &AddDebugInformationParagraph,
        units: &[TypesettingUnit],
    ) -> Option<Self> {
        let (prefix, text, suffix) = match p.content().as_slice() {
            [Part::TranslatedText { value }, tail @ ..] => (0, value, tail),
            [
                Part::StyledSourceText { value: head },
                Part::TranslatedText { value },
                tail @ ..,
            ] => (head.characters().len(), value, tail),
            _ => return None,
        };
        if suffix.is_empty() || *p.vertical() || p.unicode().as_ref() != Some(text.unicode()) {
            return None;
        }
        let Part::StyledSourceText { value: original } = p.source_content().first()? else {
            return None;
        };
        let separate = prefix > 0 && prefix == original.characters().len();
        let start = if separate {
            let Part::StyledSourceText { value } = p.source_content().get(1)? else {
                return None;
            };
            // A protected suffix starts inside the title run. Whole source
            // runs after ordinary rich-text placeholders must not qualify.
            let Part::StyledSourceText { value: tail } = suffix.first()? else {
                return None;
            };
            let split = value.characters().len().checked_sub(tail.characters().len())?;
            if split == 0 || value.characters().get(split..)? != tail.characters() {
                return None;
            }
            value.characters().first()?.bounding_box()
        } else {
            original.characters().get(prefix)?.bounding_box()
        };
        let mut end = units.len();
        for part in suffix {
            let Part::StyledSourceText { value } = part else {
                return None;
            };
            end = end.checked_sub(value.characters().len())?;
        }
        let title = prefix..end;
        if !units
            .get(title.clone())?
            .iter()
            .all(|u| u.unicode.is_some())
        {
            return None;
        }
        let mut dots = Vec::new();
        let mut label = String::new();
        let mut label_left = None;
        for (i, u) in units.iter().enumerate().skip(end) {
            let c = u.character.as_ref()?;
            match c.char_unicode.as_deref()? {
                "." | "·" if label.is_empty() => dots.push((i, c.r#box.x)),
                s if s.trim().is_empty() => (),
                s => {
                    label_left.get_or_insert(c.r#box.x);
                    label.push_str(s);
                }
            }
        }
        if dots.len() < 10 || (!label.is_empty() && !super::super::toc::page_label(&label)) {
            return None;
        }
        let &(last_dot, right) = dots.last()?;
        let dot = units[last_dot].character.as_ref()?;
        let pitch = (right - dots[0].1) / (dots.len() - 1) as f64;
        let em = dot.pdf_style.font_size?;
        if !(0.1 * em..=3. * em).contains(&pitch)
            || !pitch.is_finite()
            || pitch <= 0.
            || dots.windows(2).any(|w| w[1].1 <= w[0].1)
        {
            return None;
        }
        // Detached page labels stay in their own paragraph. In that case
        // never extend past the final source dot.
        let limit = label_left.map_or(right, |x| x - dot.advance - 0.4 * em);
        Some(Self {
            title,
            expected_chars: text.unicode().chars().count(),
            x: start.x,
            y: start.y,
            last_dot,
            pitch,
            limit,
        })
    }

    pub(super) fn render(
        &self,
        units: &mut [TypesettingUnit],
        styles: &mut StylePool,
    ) -> Result<(f64, Vec<TypesettingCharacter>, bool), StageError> {
        let no_fit = (1., Vec::new(), false);
        if self.title.len() != self.expected_chars {
            return Ok(no_fit);
        }
        let title = &mut units[self.title.clone()];
        let gap = title.first().and_then(|u| u.font_size).unwrap_or_default() * 0.4;
        let mut width = 0.;
        for u in title.iter_mut() {
            width += u.width()?;
        }
        let Some(scale) = fit(width, self.limit - self.x - gap) else {
            return Ok(no_fit);
        };
        let mut result = Vec::new();
        for u in &units[..self.title.start] {
            if let Some(c) = &u.character {
                result.push(materialize_local_char(c, styles));
            }
        }
        let mut x = self.x;
        for u in &mut units[self.title.clone()] {
            let mut placed = u.relocate(x, self.y, scale, false)?;
            x += placed.width()?;
            result.extend(placed.render(styles)?.0);
        }
        let Some(count) = leader_count(self.limit - x - gap, self.pitch) else {
            return Ok(no_fit);
        };
        let Some(dot) = units[self.last_dot].character.as_ref() else {
            return Ok(no_fit);
        };
        for i in (0..=count as usize).rev() {
            let mut c = dot.clone();
            let dx = self.limit - self.pitch * i as f64 - c.r#box.x;
            c.r#box.x += dx;
            c.r#box.x2 += dx;
            if let LocalCharSource::Source { visual_bbox, .. } = &mut c.source {
                visual_bbox.x += dx;
                visual_bbox.x2 += dx;
            }
            result.push(materialize_local_char(&c, styles));
        }
        for u in &units[self.last_dot + 1..] {
            if let Some(c) = &u.character
                && c.char_unicode
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty())
            {
                result.push(materialize_local_char(c, styles));
            }
        }
        Ok((scale, result, true))
    }
}

#[cfg(test)]
mod tests {
    use super::{fit, leader_count};

    #[test]
    fn fit_inside_title_slot_or_restore_source() {
        assert_eq!(fit(60., 80.), Some(1.));
        assert_eq!(fit(100., 80.), Some(0.8));
        for w in [0., 200., f64::NAN, f64::INFINITY] {
            assert_eq!(fit(w, 80.), None);
        }
        assert_eq!(fit(60., -1.), None);
    }

    #[test]
    fn leader_count_tolerates_pre_floor_rounding_residue() {
        assert_eq!(leader_count(-7.105_427_357_601_002e-15, 4.), Some(0.));
        assert_eq!(leader_count(-2e-6, 4.), None);
        assert_eq!(leader_count(8., 4.), Some(2.));
        assert_eq!(leader_count(4096., 4.), None);
    }
}
