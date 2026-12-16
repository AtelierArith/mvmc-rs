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
    fn new(ops: &[(usize, usize)], weight: C) -> Self {
        let mut moves = [(0, 0); 2];
        moves[..ops.len()].copy_from_slice(ops);
        Self {
            moves,
            count: ops.len(),
            weight,
        }
    }

    fn ops(&self) -> &[(usize, usize)] {
        &self.moves[..self.count]
    }
}

/// Classic fixed-sector operator strings in source-independent C row order.
/// The independent operator uses [IndependentRows].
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
            terms.push(Term::new(ops, weight));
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

/// The bounded H′ of the independent estimator. The physical H stream
/// remains unmerged and retains every applied term in input order.
pub struct IndependentRows {
    terms: Vec<Term>,
    groups: Vec<std::ops::Range<usize>>,
}

impl IndependentRows {
    /// For a validated independent model, precompute destination order and the canonical tie-break of C
    /// bounded_krylov_engine.c:228–266, 709–719. Sorting stably preserves
    /// the last tie-break (source index). The coefficient bits here are
    /// unsigned keys from the input Hamiltonian, before conjugation.
    pub fn new(data: &ExpertModeData) -> Self {
        let mut terms = Vec::new();
        super::canonical::visit_raw_terms(data, true, |ops, weight| {
            if weight != C::ZERO {
                terms.push(Term::new(ops, weight));
            }
        });
        terms.sort_by_key(|t| {
            (
                t.count,
                t.moves,
                t.weight.re.to_bits(),
                t.weight.im.to_bits(),
            )
        });
        for t in &mut terms {
            // C applies operators right to left and conjugates the coefficient.
            t.moves[..t.count].reverse();
            for pair in &mut t.moves[..t.count] {
                *pair = (pair.1, pair.0);
            }
            t.weight = t.weight.conj();
        }
        terms.sort_by(|a, b| compare_destinations(a.ops(), b.ops()));
        let mut groups = Vec::new();
        let mut start = 0;
        for group in terms.chunk_by(|a, b| compare_destinations(a.ops(), b.ops()).is_eq()) {
            groups.push(start..start + group.len());
            start += group.len();
        }
        Self { terms, groups }
    }

    fn groups(&self) -> impl Iterator<Item = &[Term]> {
        self.groups.iter().map(|range| &self.terms[range.clone()])
    }

    /// For device packing. The boolean marks the start of a new destination.
    /// Apply the (from, to) moves in order and merge only applicable weights
    /// after computing each fermion sign for the current configuration.
    pub fn terms(&self) -> impl Iterator<Item = (bool, &[(usize, usize)], C)> {
        self.groups().flat_map(|g| {
            g.iter()
                .enumerate()
                .map(|(i, t)| (i == 0, t.ops(), t.weight))
        })
    }

    /// Visit one contribution per nonzero merged destination of a sorted
    /// occupation list. Different operator strings can reach the same state.
    pub fn visit_row(&self, x: &[usize], mut visit: impl FnMut(&[usize], C)) -> Result<(), String> {
        use super::hamiltonian::sum;
        let mut weights = Vec::new();
        for group in self.groups() {
            weights.clear();
            let mut dest = None;
            for term in group {
                if let Some((y, w)) = apply_bra(x, term.ops(), term.weight) {
                    weights.push(w);
                    dest = Some(y);
                }
            }
            if let Some(y) = dest {
                let w = C::new(
                    sum(weights.iter().map(|w| w.re))?,
                    sum(weights.iter().map(|w| w.im))?,
                );
                if w != C::ZERO {
                    visit(&y, w);
                }
            }
        }
        Ok(())
    }
}
