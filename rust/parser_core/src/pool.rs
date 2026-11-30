//! Parser-local lookup reuses IR GraphicState values as the full equality witness.
use super::*;
use ir::{GraphicState, GraphicStateId, GraphicStatePool};
use std::hash::{Hash, Hasher};

#[derive(Default)]
pub(super) struct GraphicPool {
    first: HashMap<u64, GraphicStateId>,
    collisions: HashMap<u64, Vec<GraphicStateId>>,
}

pub(super) fn matrix_bits(m: ir::PdfMatrix) -> [u64; 6] {
    ir::matrix_bits(m)
}

impl GraphicPool {
    pub fn hash(state: &GraphicState) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        match state {
            GraphicState::Absent => {
                0u8.hash(&mut h);
            }
            GraphicState::Chain { tail, target_ctm } => {
                1u8.hash(&mut h);
                tail.hash(&mut h);
                target_ctm.map(matrix_bits).hash(&mut h);
            }
        }
        h.finish()
    }

    pub fn equal(a: &GraphicState, b: &GraphicState) -> bool {
        match (a, b) {
            (GraphicState::Absent, GraphicState::Absent) => true,
            (
                GraphicState::Chain {
                    tail: t1,
                    target_ctm: c1,
                },
                GraphicState::Chain {
                    tail: t2,
                    target_ctm: c2,
                },
            ) => t1 == t2 && c1.map(matrix_bits) == c2.map(matrix_bits),
            _ => false,
        }
    }

    pub fn find(&self, pool: &GraphicStatePool, state: &GraphicState) -> Option<GraphicStateId> {
        self.find_hash(pool, state, Self::hash(state))
    }

    fn find_hash(
        &self,
        pool: &GraphicStatePool,
        state: &GraphicState,
        hash: u64,
    ) -> Option<GraphicStateId> {
        self.first
            .get(&hash)
            .into_iter()
            .chain(self.collisions.get(&hash).into_iter().flatten())
            .copied()
            .find(|&id| Self::equal(pool.get(id), state))
    }

    pub fn insert(&mut self, hash: u64, id: GraphicStateId) {
        match self.first.entry(hash) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(id);
            }
            std::collections::hash_map::Entry::Occupied(_) => {
                self.collisions.entry(hash).or_default().push(id);
            }
        }
    }
}

