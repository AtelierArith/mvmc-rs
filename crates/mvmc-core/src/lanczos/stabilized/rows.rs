//! C 1.5.0 bounded_krylov_engine.c sorts destinations before summation.
use super::{visit_canonical_terms, ExpertModeData, C};
use std::cmp::Ordering;

/// Compare up to two (from, to) moves per string. An empty string is
/// diagonal. The source cancels in every word where both strings apply.
/// Signed i128 can represent the removal or insertion of a u64 high bit.
pub(crate) fn compare_destinations(a: &[(usize, usize)], b: &[(usize, usize)]) -> Ordering {
    let mut words = [0; 8];
    let mut count = 0;
    for &(from, to) in a.iter().chain(b) {
        words[count] = from / 64;
        words[count + 1] = to / 64;
        count += 2;
    }
    words[..count].sort_unstable();
    for &word in &words[..count] {
        let bit = |i: usize| if i / 64 == word { 1i128 << (i % 64) } else { 0 };
        let delta = |ops: &[(usize, usize)]| {
            ops.iter()
                .map(|&(from, to)| bit(to) - bit(from))
                .sum::<i128>()
        };
        let order = delta(a).cmp(&delta(b));
        if order != Ordering::Equal {
            return order;
        }
    }
    Ordering::Equal
}

struct Term {
    moves: [(usize, usize); 2],
    count: usize,
    weight: C,
}

impl Term {
    fn ops(&self) -> &[(usize, usize)] {
        &self.moves[..self.count]
    }
}

/// Classic fixed-sector operator strings in source-independent C row order.
/// Independent Ls operators retain their separate input order and counts.
pub struct ClassicRows(Vec<Term>);

impl ClassicRows {
    /// Use after installing the compacted, validated classic Hamiltonian.
    pub fn new(data: &ExpertModeData) -> Self {
        let mut terms = vec![Term {
            moves: [(0, 0); 2],
            count: 0,
            weight: C::ZERO,
        }];
        visit_canonical_terms(data, false, |ops, weight| {
            let mut moves = [(0, 0); 2];
            moves[..ops.len()].copy_from_slice(ops);
            terms.push(Term {
                moves,
                count: ops.len(),
                weight,
            });
        });
        terms.sort_unstable_by(|a, b| compare_destinations(a.ops(), b.ops()));
        Self(terms)
    }

    /// Each pair moves a bra electron from the first to the second orbital.
    /// The empty string marks the configuration-dependent diagonal.
    pub fn terms(&self) -> impl Iterator<Item = (&[(usize, usize)], C)> {
        self.0.iter().map(|term| (term.ops(), term.weight))
    }

    /// Visit the nonzero row of a sorted occupation list with its supplied
    /// compensated diagonal. Return the number of visited destinations.
    pub fn visit_row(
        &self,
        x: &[usize],
        diagonal: f64,
        mut apply: impl FnMut(&[usize], C),
    ) -> usize {
        let mut count = 0;
        for (ops, weight) in self.terms() {
            if ops.is_empty() {
                if diagonal == 0. {
                    continue;
                }
                apply(x, diagonal.into());
            } else if let Some((y, w)) = apply_bra(x, ops, weight) {
                apply(&y, w);
            } else {
                continue;
            }
            count += 1;
        }
        count
    }
}

// Apply the adjoint string to the bra, counting each crossing.
pub(super) fn apply_bra(
    x: &[usize],
    ops: &[(usize, usize)],
    mut weight: C,
) -> Option<(Vec<usize>, C)> {
    if weight == C::ZERO {
        return None;
    }
    let mut y = x.to_vec();
    for &(a, b) in ops {
        let i = y.binary_search(&a).ok()?;
        y.remove(i);
        let j = y.binary_search(&b).err()?;
        y.insert(j, b);
        if (i + j) % 2 != 0 {
            weight = -weight;
        }
    }
    Some((y, weight))
}
