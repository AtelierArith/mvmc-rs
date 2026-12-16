use super::{ExpertModeData, C};
use std::cmp::Ordering;

/// Compare two zero-based (to, from) orbital hops in C bounded Krylov
/// destination order. Equal indices denote the unchanged configuration.
/// The same ordering applies to every source where both hops are allowed.
fn compare_stabilized_hops(a: (usize, usize), b: (usize, usize)) -> Ordering {
    // configuration_compare starts at word zero. The source cancels from
    // each comparison, so inspect only the affected words. A signed i128
    // represents both adding and removing the high bit of a u64 exactly.
    let mut words = [a.0 / 64, a.1 / 64, b.0 / 64, b.1 / 64];
    words.sort_unstable();
    for word in words {
        let bit = |i: usize| if i / 64 == word { 1i128 << (i % 64) } else { 0 };
        let order = (bit(a.0) - bit(a.1)).cmp(&(bit(b.0) - bit(b.1)));
        if order != Ordering::Equal {
            return order;
        }
    }
    Ordering::Equal
}

/// A directed bounded Krylov hop, or a slot for the diagonal.
pub struct StabilizedHop {
    /// Zero-based (to, from) orbital labels. The diagonal uses (0, 0).
    pub orbitals: (usize, usize),
    /// Signed conjugated transfer before fermionic crossings. Zero for the diagonal.
    pub weight: C,
}

impl StabilizedHop {
    /// Preserve the compacted model order for exact rational refinement.
    pub(super) fn transfers(data: &ExpertModeData) -> impl Iterator<Item = Self> + '_ {
        let n = data.modpara.nsite as usize;
        data.transfer_terms.iter().filter_map(move |t| {
            let to = t.site1 as usize + n * t.spin1.as_code() as usize;
            let from = t.site2 as usize + n * t.spin2.as_code() as usize;
            (to != from).then_some(Self {
                orbitals: (to, from),
                weight: -t.value.conj(),
            })
        })
    }

    /// Build the source-independent CPU and CUDA hop order after model compaction.
    pub fn ordered(data: &ExpertModeData) -> Vec<Self> {
        let mut hops: Vec<_> = Self::transfers(data).collect();
        // The configuration-dependent diagonal occupies a single slot.
        hops.push(Self {
            orbitals: (0, 0),
            weight: C::ZERO,
        });
        hops.sort_by(|a, b| compare_stabilized_hops(a.orbitals, b.orbitals));
        // Production tables are compacted. A direct visitor may still have
        // duplicates. Preserve their input order in the sum.
        hops.dedup_by(|next, prev| {
            if next.orbitals != prev.orbitals {
                return false;
            }
            prev.weight += next.weight;
            true
        });
        hops.retain(|h| h.weight != C::ZERO || h.orbitals == (0, 0));
        hops
    }

    /// H[x,y] = conj(H[y,x]). Count fermionic crossings while removing
    /// an occupied orbital and inserting its replacement in the sorted list.
    pub(super) fn apply(&self, x: &[usize], num: &[i64]) -> Option<(Vec<usize>, C)> {
        let (to, from) = self.orbitals;
        if num[from] == 0 || num[to] != 0 || self.weight == C::ZERO {
            return None;
        }
        let mut y = x.to_vec();
        let a = y.partition_point(|&k| k < from);
        y.remove(a);
        let b = y.partition_point(|&k| k < to);
        y.insert(b, to);
        let weight = if (a + b).is_multiple_of(2) {
            self.weight
        } else {
            -self.weight
        };
        Some((y, weight))
    }
}
