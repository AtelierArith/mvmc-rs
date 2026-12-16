//! Model preparation shared by CPU and resident CUDA. C v1.5.0
//! classic_krylov_model.c sorts coefficients *before* checking Hermiticity.
use mvmc_expert_parsers::{
    CoulombInterTerm, CoulombIntraTerm, ExchangeTerm, ExpertModeData, HundTerm, TransferTerm,
};
use num_complex::Complex64 as C;

/// Only the five tables consumed by the classic Krylov builder. The independent
/// Ls operators have their own input order and do not use this builder.
pub struct ClassicHamiltonian {
    transfer: Vec<TransferTerm>,
    intra: Vec<CoulombIntraTerm>,
    inter: Vec<CoulombInterTerm>,
    hund: Vec<HundTerm>,
    exchange: Vec<ExchangeTerm>,
}

pub(super) fn add_real(sum: &mut f64, correction: &mut f64, value: f64) {
    let next = *sum + value;
    *correction += if sum.abs() >= value.abs() {
        (*sum - next) + value
    } else {
        (value - next) + *sum
    };
    *sum = next;
}

// C add_real. Keep the two components separate and reject intermediate
// overflow even if the remaining terms would cancel it.
pub(super) fn sum(values: impl Iterator<Item = f64>) -> Result<f64, String> {
    let (mut total, mut correction) = (0.0_f64, 0.0);
    for x in values {
        add_real(&mut total, &mut correction, x);
        if !total.is_finite() || !correction.is_finite() {
            return Err("nonfinite stabilized coupling sum".into());
        }
    }
    let result = total + correction;
    if !result.is_finite() {
        return Err("nonfinite stabilized coupling sum".into());
    }
    Ok(result)
}

fn compact<K: Ord + Copy>(rows: impl Iterator<Item = (K, C)>) -> Result<Vec<(K, C)>, String> {
    let mut rows: Vec<_> = rows.collect();
    if rows.iter().any(|(_, z)| !z.is_finite()) {
        return Err("invalid nonfinite stabilized Hamiltonian coefficient".into());
    }
    // C compares signed zeros as equal before proceeding to the imaginary part.
    rows.sort_unstable_by(|(a, x), (b, y)| {
        a.cmp(b)
            .then_with(|| x.re.partial_cmp(&y.re).unwrap())
            .then_with(|| x.im.partial_cmp(&y.im).unwrap())
    });
    let mut write = 0;
    let mut start = 0;
    while start < rows.len() {
        let key = rows[start].0;
        let mut end = start + 1;
        while end < rows.len() && rows[end].0 == key {
            end += 1;
        }
        let group = &rows[start..end];
        let value = C::new(
            sum(group.iter().map(|x| x.1.re))?,
            sum(group.iter().map(|x| x.1.im))?,
        );
        if value != C::ZERO {
            rows[write] = (key, value);
            write += 1;
        }
        start = end;
    }
    rows.truncate(write);
    Ok(rows)
}

fn pairs<T>(
    ns: i64,
    rows: impl Iterator<Item = (i64, i64, f64)>,
    build: impl Fn(i64, i64, f64) -> T,
) -> Result<Vec<T>, String> {
    let mut keyed = Vec::with_capacity(rows.size_hint().0);
    for (i, j, x) in rows {
        if i.min(j) < 0 || i.max(j) >= ns {
            return Err("invalid stabilized pair site".into());
        }
        keyed.push(((i.min(j), i.max(j)), C::from(x)));
    }
    Ok(compact(keyed.into_iter())?
        .into_iter()
        .map(|((i, j), x)| build(i, j, x.re))
        .collect())
}

impl ClassicHamiltonian {
    // The independent driver also constructs a classic bridge for proposals.
    // Only the physical Trans table enters that bridge.
    pub(crate) fn compact_transfer(data: &ExpertModeData) -> Result<Vec<TransferTerm>, String> {
        let rows = compact(
            data.transfer_terms
                .iter()
                .map(|t| ((t.site1, t.spin1.as_code(), t.site2), t.value)),
        )?;
        let mut transfer = Vec::with_capacity(rows.len());
        for &((i, s, j), value) in &rows {
            // Exact equality of the compacted input coefficients is C's
            // admission rule, including a real diagonal.
            let reverse = rows.binary_search_by_key(&(j, s, i), |r| r.0);
            if reverse.map(|k| rows[k].1).ok() != Some(value.conj()) {
                return Err(format!(
                    "non-Hermitian stabilized Trans at ({i},{s},{j},{s})"
                ));
            }
            let spin = mvmc_expert_parsers::Spin::from_code(s.into()).unwrap();
            transfer.push(TransferTerm {
                site1: i,
                spin1: spin,
                site2: j,
                spin2: spin,
                value,
            });
        }
        Ok(transfer)
    }

    /// Validate the raw domain before eliminating any zero rows.
    pub fn new(data: &ExpertModeData) -> Result<Self, String> {
        let ns = data.modpara.nsite;
        let pure_spin = data.modpara.nex_update_path == 2;
        let bad = |i: i64| !(0..ns).contains(&i);
        if data
            .transfer_terms
            .iter()
            .any(|t| bad(t.site1) || bad(t.site2))
            || data.coulomb_intra_terms.iter().any(|t| bad(t.site))
        {
            return Err("invalid stabilized Hamiltonian site".into());
        }
        if data.transfer_terms.iter().any(|t| t.spin1 != t.spin2)
            || (pure_spin
                && (!data.transfer_terms.is_empty() || !data.coulomb_intra_terms.is_empty()))
            || (!pure_spin && !data.exchange_terms.is_empty())
            || !data.pair_hop_terms.is_empty()
            || !data.inter_all_terms.is_empty()
            || !data.n_body_inter_all.is_empty()
        {
            return Err("unsupported stabilized Hamiltonian for this spin sector".into());
        }
        let transfer = Self::compact_transfer(data)?;
        let intra = compact(
            data.coulomb_intra_terms
                .iter()
                .map(|t| (t.site, C::from(t.value))),
        )?
        .into_iter()
        .map(|(site, z)| CoulombIntraTerm { site, value: z.re })
        .collect();
        let inter = pairs(
            ns,
            data.coulomb_inter_terms
                .iter()
                .map(|t| (t.site1, t.site2, t.value)),
            |site1, site2, value| CoulombInterTerm {
                site1,
                site2,
                value,
            },
        )?;
        let hund = pairs(
            ns,
            data.hund_terms.iter().map(|t| (t.site1, t.site2, t.value)),
            |site1, site2, value| HundTerm {
                site1,
                site2,
                value,
            },
        )?;
        let exchange = pairs(
            ns,
            data.exchange_terms
                .iter()
                .map(|t| (t.site1, t.site2, t.value)),
            |site1, site2, value| ExchangeTerm {
                site1,
                site2,
                value,
            },
        )?;
        Ok(Self {
            transfer,
            intra,
            inter,
            hund,
            exchange,
        })
    }

    /// Install the prepared tables without cloning the orbital model. Swap
    /// again before returning to an in-place caller or invoking a callback.
    pub fn swap_terms(&mut self, data: &mut ExpertModeData) {
        use std::mem::swap;
        swap(&mut self.transfer, &mut data.transfer_terms);
        swap(&mut self.intra, &mut data.coulomb_intra_terms);
        swap(&mut self.inter, &mut data.coulomb_inter_terms);
        swap(&mut self.hund, &mut data.hund_terms);
        swap(&mut self.exchange, &mut data.exchange_terms);
    }
}

/// Terms that return to the same configuration in the classic bounded
/// Krylov engine. The two spin orbitals index the occupation vector.
/// A single number operator uses the same orbital twice (n² = n).
pub struct ClassicDiagonal(Vec<(usize, usize, f64)>);

impl ClassicDiagonal {
    /// Use after installing the compacted, validated classic Hamiltonian.
    pub fn new(data: &ExpertModeData) -> Self {
        let n = data.modpara.nsite as usize;
        let mut terms = Vec::new();
        for t in &data.transfer_terms {
            if t.site1 == t.site2 && t.spin1 == t.spin2 {
                let i = t.site1 as usize + n * t.spin1.as_code() as usize;
                terms.push((i, i, -t.value.re));
            }
        }
        // bounded_krylov_engine.c term_compare_model puts two operators
        // before four, then compares orbital sequences and coefficient bits.
        terms.sort_unstable_by_key(|&(i, _, _)| i);
        let start = terms.len();
        for t in &data.coulomb_intra_terms {
            let i = t.site as usize;
            terms.push((i, i + n, t.value));
        }
        for t in &data.coulomb_inter_terms {
            for s in [0, n] {
                for u in [0, n] {
                    terms.push((t.site1 as usize + s, t.site2 as usize + u, t.value));
                }
            }
        }
        for t in &data.hund_terms {
            for s in [0, n] {
                terms.push((t.site1 as usize + s, t.site2 as usize + s, -t.value));
            }
        }
        terms[start..].sort_unstable_by_key(|&(i, j, w)| (i, j, w.to_bits()));
        Self(terms)
    }

    /// Ordered (orbital, orbital, signed coefficient) triples for device evaluation.
    pub fn terms(&self) -> &[(usize, usize, f64)] {
        &self.0
    }

    pub(crate) fn occupied<'a>(&'a self, num: &'a [i64]) -> impl Iterator<Item = f64> + 'a {
        self.0
            .iter()
            .filter_map(|&(i, j, w)| (num[i] != 0 && num[j] != 0).then_some(w))
    }

    /// C merge_neighbors compensates the coincident weights before applying
    /// the amplitude. Reducing the potential separately loses small residuals.
    pub fn evaluate(&self, num: &[i64]) -> Result<f64, String> {
        sum(self.occupied(num))
    }
}
