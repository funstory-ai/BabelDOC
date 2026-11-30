use std::{
    collections::{BTreeSet, HashMap},
    fmt,
    marker::PhantomData,
    num::NonZeroUsize,
};

use serde::Serialize;

use crate::generated::{
    BoundingBox, CharacterStyle, ClipId, ClipNode, CtmId, FontId, FontResource, FormulaId,
    FormulaProtectionReason, GraphicOpId, GraphicOpNode, GraphicState, GraphicStateId, StyleId,
    StylesAndFormulasCharacter, StylesAndFormulasCurve, StylesAndFormulasFormInstance,
    StylesAndFormulasIrPage,
};

/// Internal index mapping for typed pool identifiers.
pub trait PoolIndex: Copy {
    fn from_index(index: usize) -> Self;
    fn index(self) -> usize;
}

macro_rules! impl_pool_index {
    ($($ty:ty),* $(,)?) => {
        $(
            impl PoolIndex for $ty {
                fn from_index(index: usize) -> Self {
                    Self(index)
                }

                fn index(self) -> usize {
                    self.0
                }
            }
        )*
    };
}

impl_pool_index!(
    GraphicStateId,
    FontId,
    CtmId,
    GraphicOpId,
    ClipId,
    StyleId,
    FormulaId
);

/// Generic append-only pool with typed ID indexing (`C1`, `F1`).
///
/// Entries are immutable once pushed; there is intentionally no `get_mut`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(transparent)]
pub struct AppendOnlyPool<T, Id> {
    entries: Vec<T>,
    #[serde(skip)]
    _id: PhantomData<fn() -> Id>,
}

impl<T, Id> Default for AppendOnlyPool<T, Id> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, Id> AppendOnlyPool<T, Id> {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            _id: PhantomData,
        }
    }

    pub fn from_vec(entries: Vec<T>) -> Self {
        Self {
            entries,
            _id: PhantomData,
        }
    }

    pub fn push(&mut self, value: T) -> Id
    where
        Id: PoolIndex,
    {
        let id = Id::from_index(self.entries.len());
        self.entries.push(value);
        id
    }

    pub fn get(&self, id: Id) -> &T
    where
        Id: PoolIndex,
    {
        &self.entries[id.index()]
    }

    pub fn try_get(&self, id: Id) -> Option<&T>
    where
        Id: PoolIndex,
    {
        self.entries.get(id.index())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.entries.iter()
    }
}

pub type GraphicStatePool = AppendOnlyPool<GraphicState, GraphicStateId>;
pub type FontPool = AppendOnlyPool<FontResource, FontId>;
pub type CurveCtmPool = AppendOnlyPool<[f64; 6], CtmId>;
pub type GraphicOpPool = AppendOnlyPool<GraphicOpNode, GraphicOpId>;
pub type ClipPool = AppendOnlyPool<ClipNode, ClipId>;
pub type FormulaPool = AppendOnlyPool<Formula, FormulaId>;

type StyleKey = (GraphicStateId, Option<String>, Option<u64>);

fn style_key(style: &CharacterStyle) -> StyleKey {
    (
        style.graphic_state,
        style.font_key.clone(),
        style.font_size.map(crate::graphic_ops::norm_f64_bits),
    )
}

/// Page-local style pool with value deduplication (`C1`, `M2`, `I16`).
///
/// Supports `get` and deduplicated `push` wherever `styles` is writable (`Parser..=Typesetting`).
/// In-place entry mutation (`get_mut`) is NOT exposed on `StylePool` itself and is ONLY
/// reachable via `StylesAndFormulasIrPage::{style_entry_mut, styles_entry_mut}`.
#[derive(Debug, Clone, Default, Serialize)]
#[serde(transparent)]
pub struct StylePool {
    entries: Vec<CharacterStyle>,
    #[serde(skip)]
    index: HashMap<StyleKey, StyleId>,
    #[serde(skip)]
    index_dirty: bool,
}

impl PartialEq for StylePool {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

impl StylePool {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: HashMap::new(),
            index_dirty: false,
        }
    }

    pub fn from_vec(entries: Vec<CharacterStyle>) -> Self {
        let index_dirty = !entries.is_empty();
        Self {
            entries,
            index: HashMap::new(),
            index_dirty,
        }
    }

    fn ensure_index(&mut self) {
        if !self.index_dirty {
            return;
        }
        self.index.clear();
        self.index.reserve(self.entries.len());
        for (idx, entry) in self.entries.iter().enumerate() {
            self.index.entry(style_key(entry)).or_insert(StyleId(idx));
        }
        self.index_dirty = false;
    }

    pub fn push(&mut self, value: CharacterStyle) -> StyleId {
        self.ensure_index();
        let key = style_key(&value);
        if let Some(&id) = self.index.get(&key) {
            return id;
        }
        let id = StyleId(self.entries.len());
        self.entries.push(value);
        self.index.insert(key, id);
        id
    }

    pub fn get(&self, id: StyleId) -> &CharacterStyle {
        &self.entries[id.0]
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, CharacterStyle> {
        self.entries.iter()
    }

    pub(crate) fn entry_mut_internal(&mut self, id: StyleId) -> &mut CharacterStyle {
        self.index_dirty = true;
        &mut self.entries[id.0]
    }
}

/// Exclusive handle allowing `StylesAndFormulas` to mutate existing `StylePool` entries in place.
pub struct StylesAndFormulasStylePoolMut<'a>(&'a mut StylePool);

impl StylesAndFormulasStylePoolMut<'_> {
    pub fn push(&mut self, value: CharacterStyle) -> StyleId {
        self.0.push(value)
    }

    pub fn get(&self, id: StyleId) -> &CharacterStyle {
        self.0.get(id)
    }

    pub fn get_mut(&mut self, id: StyleId) -> &mut CharacterStyle {
        self.0.entry_mut_internal(id)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, CharacterStyle> {
        self.0.iter()
    }
}

impl StylesAndFormulasIrPage {
    /// Mutates an existing `CharacterStyle` entry in place (compile-time restricted to `StylesAndFormulas`).
    pub fn style_entry_mut(&mut self, id: StyleId) -> &mut CharacterStyle {
        self.styles_mut().entry_mut_internal(id)
    }

    /// Borrows the page's `StylePool` with in-place entry mutation capability (`StylesAndFormulas` only).
    pub fn styles_entry_mut(&mut self) -> StylesAndFormulasStylePoolMut<'_> {
        StylesAndFormulasStylePoolMut(self.styles_mut())
    }
}

/// Plain immutable formula entry stored in per-page `FormulaPool` (`F1`).
///
/// `StylesAndFormulas`-only `line_id` stays stage-local and is not stored in the pool.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Formula {
    pub bounding_box: BoundingBox,
    pub characters: Vec<StylesAndFormulasCharacter>,
    pub curves: Vec<StylesAndFormulasCurve>,
    pub forms: Vec<StylesAndFormulasFormInstance>,
    pub x_offset: f64,
    pub y_offset: f64,
    pub x_advance: f64,
    pub protection_reasons: Vec<FormulaProtectionReason>,
}

/// Explicit per-formula disposition required after `Translation` (`D4`, `F1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum FormulaDisposition {
    Retained { occurrences: NonZeroUsize },
    Lost { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormulaReportError {
    DuplicateSourceFormula(FormulaId),
    DuplicateEntry(FormulaId),
    MissingFormula(FormulaId),
    UnexpectedFormula(FormulaId),
}

impl fmt::Display for FormulaReportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateSourceFormula(id) => {
                write!(f, "duplicate source FormulaId({})", id.0)
            }
            Self::DuplicateEntry(id) => {
                write!(f, "duplicate FormulaReport entry for FormulaId({})", id.0)
            }
            Self::MissingFormula(id) => {
                write!(f, "missing FormulaReport entry for FormulaId({})", id.0)
            }
            Self::UnexpectedFormula(id) => {
                write!(f, "unexpected FormulaReport entry for FormulaId({})", id.0)
            }
        }
    }
}

impl std::error::Error for FormulaReportError {}

/// Validated 1-to-1 handling record covering every source `FormulaId` entering `Translation` (`D4`/`D8`/`F1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FormulaReport(Vec<(FormulaId, FormulaDisposition)>);

impl FormulaReport {
    pub fn empty() -> Self {
        Self(Vec::new())
    }

    pub fn try_new(
        expected_source_ids: impl IntoIterator<Item = FormulaId>,
        entries: Vec<(FormulaId, FormulaDisposition)>,
    ) -> Result<Self, FormulaReportError> {
        let mut expected = BTreeSet::new();
        for id in expected_source_ids {
            if !expected.insert(id) {
                return Err(FormulaReportError::DuplicateSourceFormula(id));
            }
        }
        let mut seen = BTreeSet::new();
        for (id, _) in &entries {
            if !expected.contains(id) {
                return Err(FormulaReportError::UnexpectedFormula(*id));
            }
            if !seen.insert(*id) {
                return Err(FormulaReportError::DuplicateEntry(*id));
            }
        }
        for id in expected {
            if !seen.contains(&id) {
                return Err(FormulaReportError::MissingFormula(id));
            }
        }
        Ok(Self(entries))
    }

    pub fn for_source(
        source: impl IntoIterator<Item = FormulaId>,
        mut disposition: impl FnMut(FormulaId) -> FormulaDisposition,
    ) -> Result<Self, FormulaReportError> {
        let mut expected = BTreeSet::new();
        let mut entries = Vec::new();
        for id in source {
            if !expected.insert(id) {
                return Err(FormulaReportError::DuplicateSourceFormula(id));
            }
            let result = disposition(id);
            entries.push((id, result));
        }
        Ok(Self(entries))
    }

    pub fn entries(&self) -> &[(FormulaId, FormulaDisposition)] {
        &self.0
    }
}
