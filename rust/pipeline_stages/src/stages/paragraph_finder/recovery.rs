//! Recover row gaps hidden by the font boxes of dot leaders. The original
//! character stream is never edited; candidates only change line boundaries.
use super::*;

static LEADER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:\.[\t\p{Zs}]*){10,}|(?:·[\t\p{Zs}]*){10,}").unwrap());

pub(super) fn has_leader(text: &str) -> bool {
    LEADER.is_match(text)
}

pub(super) fn entry(text: &str) -> bool {
    let Some(m) = LEADER.find(text) else {
        return false;
    };
    let tail = text[m.end()..].trim();
    (tail.is_empty() || super::super::toc::page_label(tail))
        && text[..m.start()].chars().any(char::is_alphabetic)
        && !text[..m.start()].contains(['=', '[', ']'])
}

// Intersect glyph extents without binning. Return the middle of each open gap.
fn gaps(mut bands: Vec<(f64, f64)>) -> Vec<f64> {
    bands.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut bottom = f64::INFINITY;
    let mut splits = Vec::new();
    for (y, top) in bands {
        if bottom.is_finite() && bottom - top > 0.25 {
            splits.push((bottom + top) / 2.);
        }
        bottom = bottom.min(y);
    }
    splits
}

fn matches_rows(cs: &[ParagraphFinderCharacter], bounds: &[(f64, f64)], splits: &[f64]) -> bool {
    let mut rows = vec![String::new(); splits.len() + 1];
    let mut ends = vec![0.; rows.len()];
    for (ch, (lo, hi)) in cs.iter().zip(bounds) {
        let i = splits.partition_point(|s| *s >= (lo + hi) * 0.5);
        let Some(t) = ch.char_unicode_cow() else {
            return false;
        };
        rows[i].push_str(&t);
        if !t.trim().is_empty() {
            ends[i] = ch.bounding_box().x2;
        }
    }
    let mut right = None::<f64>;
    let mut count = 0;
    for (s, end) in rows.iter().zip(ends) {
        if entry(s) && s.trim_end().ends_with(|c: char| c.is_ascii_digit()) {
            if right.is_some_and(|x| (x - end).abs() > 4.) {
                return false;
            }
            right = Some(end);
            count += 1;
        }
    }
    // Allow occasional wrapped titles or short leaders. Their grouping is
    // handled separately; they cannot supply evidence for the split.
    count >= 3 && count * 3 >= rows.len() * 2
}

pub(super) fn adjust(
    cs: &[ParagraphFinderCharacter],
    bounds: &mut [(f64, f64)],
    splits: &mut Vec<f64>,
) {
    if cs.len() < 20
        || cs
            .iter()
            .any(|c| c.formula_layout_id().is_some() || *c.vertical())
    {
        return;
    }
    let text = text_chars(cs);
    let n = LEADER.find_iter(&text).count();
    if n < 2 {
        return;
    }
    let bands = cs
        .iter()
        .zip(bounds.iter())
        .filter_map(|(ch, &band)| {
            let s = ch.char_unicode_cow()?;
            s.chars()
                .any(|c| !python_space(c) && !matches!(c, '.' | '·'))
                .then_some(band)
        })
        .collect();
    let candidate = gaps(bands);
    if candidate.len() >= n - 1
        && candidate.len() > splits.len()
        && matches_rows(cs, bounds, &candidate)
    {
        *splits = candidate;
        return;
    }
    // Some PDFs have overlapping visual extents even without leaders.
    // Verify nominal text baselines against the actual entries before
    // reassigning anything. This also rejoins detached same-baseline digits.
    let nominal: Vec<_> = cs
        .iter()
        .map(|ch| {
            let y = ch.bounding_box().y;
            (y - 1.5, y + 1.5)
        })
        .collect();
    let retry = gaps(nominal.clone());
    if retry.len() >= n - 1 && retry.len() != splits.len() && matches_rows(cs, &nominal, &retry) {
        bounds.copy_from_slice(&nominal);
        *splits = retry;
    }
}

pub(super) fn protect_ambiguous(paras: &mut [WorkingParagraph]) {
    for p in paras {
        if p.vertical
            || p.lines.is_empty()
            || !matches!(
                p.raw_layout_label.as_str(),
                "plain text" | "text" | "paragraph_hybrid" | "fallback_line" | "title"
            )
        {
            continue;
        }
        let text = working_text(p);
        // A multi-line title and its final line stay together. Preserve just
        // that group, or the entire block when no safe split was possible.
        let has_prefix =
            text.starts_with("Figure ") || text.starts_with("Table ") || text.starts_with("Fig. ");
        if (LEADER.find_iter(&text).nth(1).is_some()
            && (has_prefix || text.trim_end().ends_with(|c: char| c.is_ascii_digit())))
            || (p.lines.len() > 1 && entry(&text))
        {
            p.raw_layout_label = "toc_unresolved".into();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn middle_of_non_overlapping_bands() {
        assert_eq!(gaps(vec![(1., 8.), (10., 17.), (9., 14.)]), vec![8.5]);
        assert!(gaps(vec![(1., 10.), (9.95, 17.)]).is_empty());
    }
    #[test]
    fn reject_ordinary_prose_and_equations() {
        assert!(entry("Figure 1. Test . . . . . . . . . . 15"));
        assert!(!entry("x = y . . . . . . . . . . 15"));
        assert!(!entry("This is ........... prose"));
        assert!(!entry("3.14 ..... 9"));
    }
}
