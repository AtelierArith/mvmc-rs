//! Fixed-sector proposals and absolute H^k amplitudes on sorted Fock states.
use super::bounded::{Bounded, OrderedSum};
use super::*;
use crate::observables::spin_code;
use crate::sampling::projection::{log_proj_val, make_proj_cnt};

/// Borrow the canonical stabilized estimator's full projection weights
/// and the matching tenferro-backed Slater table for CPU or CUDA setup.
pub struct StabilizedPlanes<'a> {
    weights: &'a [C],
    state: &'a VmcOptimizationState,
}

impl<'a> StabilizedPlanes<'a> {
    /// Call after the QP weight and Slater updates. C 1.5.0 checks the
    /// combined weights, so imaginary factors may cancel (classic_krylov_amplitude.c:541).
    pub fn new(data: &'a ExpertModeData, state: &'a VmcOptimizationState) -> Result<Self, String> {
        let weights = &data
            .qp_weights
            .as_ref()
            .ok_or("missing QP weights")?
            .qp_full_weight;
        if weights.len() != state.slater_matrix.slater_elm.n_qp_full() {
            return Err("inconsistent QP plane count".into());
        }
        if !state.all_complex && weights.iter().any(|w| w.im != 0.) {
            return Err("real stabilized Lanczos requires real full projection weights".into());
        }
        Ok(Self { weights, state })
    }

    /// Weights in the same sector order as the Slater planes.
    pub fn weights(&self) -> &[C] {
        self.weights
    }

    /// C vmcmain.c:1517–1523 takes the real part after parameter
    /// normalization and translation, even for a restart with complex entries.
    #[inline]
    pub fn element(&self, qp: usize, row: usize, col: usize) -> C {
        let table = &self.state.slater_matrix;
        if self.state.all_complex {
            table.slater_elm.get(qp, row, col)
        } else {
            table.slater_elm_real.get(qp, row, col).into()
        }
    }
}

pub(super) struct Canonical<'a> {
    // Each bin has immutable orbitals and coefficients. Bound the memoized
    // powers by both the number of entries and the size of a Fock key.
    pub cache: std::cell::RefCell<std::collections::BTreeMap<Vec<usize>, Vec<Bounded>>>,
    pub data: &'a ExpertModeData,
    pub prime: Option<IndependentRows>,
    pub classic: Option<(ClassicRows, ClassicDiagonal)>,
    pub planes: StabilizedPlanes<'a>,
}

impl Canonical<'_> {
    pub(super) fn powers(&self, x: &[usize], order: usize) -> Result<Vec<Bounded>, String> {
        if let Some(values) = self.cache.borrow().get(x) {
            if values.len() > order {
                return Ok(values[..=order].to_vec());
            }
        }
        let result = self.compute(x, order)?;
        let mut cache = self.cache.borrow_mut();
        if cache.len() >= 4 * 1024 * 1024 / (192 + 8 * x.len()) {
            cache.clear();
        }
        cache.insert(x.to_vec(), result.clone());
        Ok(result)
    }
    fn compute(&self, x: &[usize], order: usize) -> Result<Vec<Bounded>, String> {
        let data = self.data;
        let n = data.modpara.nsite as usize;
        let mut num = vec![0; 2 * n];
        for &i in x {
            num[i] = 1;
        }
        let mut counts = vec![0; data.projection_layout().n_proj];
        make_proj_cnt(&mut counts, &num, data);
        let mut projection = OrderedSum::EMPTY;
        let mut m = Vec::with_capacity(x.len() * x.len());
        for (qp, w) in self.planes.weights().iter().enumerate() {
            m.clear();
            for &j in x {
                for &i in x {
                    m.push(-self.planes.element(qp, i, j));
                }
            }
            projection.add_weight(
                Bounded::pfaffian(Amplitude::pfaffian(&mut m, x.len()), x.len() / 2),
                *w,
            );
        }
        let base = projection.finish()?.project(log_proj_val(&counts, data))?;
        let mut result = Vec::with_capacity(order + 1);
        result.push(base);
        if order == 0 {
            return Ok(result);
        }
        let mut sums = vec![OrderedSum::EMPTY; order];
        let (rows, diagonal) = self.classic.as_ref().ok_or("missing classic row model")?;
        let diag = diagonal.evaluate(&num)?;
        let mut status = Ok(());
        rows.visit_row(x, diag, |y, weight| {
            if status.is_err() {
                return;
            }
            // The diagonal must use completed lower powers, not the partial
            // row sum. At depth one the bare amplitude is already available.
            if order == 1 && x == y {
                sums[0].add_weight(base, weight);
                return;
            }
            let child = match self.powers(y, order - 1) {
                Ok(values) => values,
                Err(e) => {
                    status = Err(e);
                    return;
                }
            };
            for (z, v) in sums.iter_mut().zip(child) {
                z.add_weight(v, weight);
            }
        });
        status?;
        for sum in sums {
            result.push(sum.finish()?);
        }
        Ok(result)
    }
}
impl Model for Canonical<'_> {
    fn initial(&self, rng: &mut Rng) -> Result<Vec<usize>, String> {
        let p = &self.data.modpara;
        let n = p.nsite as usize;
        let mut x = Vec::new();
        for s in 0..2 {
            let mut need = p.nelec as usize;
            for i in 0..n {
                if s == 1 && p.nex_update_path == 2 {
                    if x.binary_search(&i).is_err() {
                        x.push(n + i);
                    }
                } else if need > 0 && (need == n - i || rng.bounded(n - i) < need) {
                    x.push(s * n + i);
                    need -= 1;
                }
            }
        }
        Ok(x)
    }
    fn propose(&self, x: &[usize], rng: &mut Rng) -> Result<Vec<usize>, String> {
        let p = &self.data.modpara;
        let n = p.nsite as usize;
        let ne = p.nelec as usize;
        let spin = p.nex_update_path == 2;
        let choices = ne * (n - ne) * if spin { 1 } else { 2 };
        if choices == 0 {
            return Err("empty Lanczos proposal neighborhood".into());
        }
        if rng.bounded(16) == 0 {
            return self.initial(rng);
        }
        let k = rng.bounded(choices);
        let idx = k / (n - ne);
        let src = x[idx];
        let offset = src / n * n;
        let dst = (offset..offset + n)
            .filter(|i| x.binary_search(i).is_err())
            .nth(k % (n - ne))
            .unwrap();
        let mut y = x.to_vec();
        y[idx] = dst;
        if spin {
            y[x.binary_search(&(dst + n)).unwrap()] = src + n;
        }
        y.sort_unstable();
        Ok(y)
    }
    fn evaluate(&self, x: &[usize], order: usize) -> Result<Vec<Amplitude>, String> {
        if self.data.independent_lanczos() {
            return Ok(independent::basis(self, x)?.map(|v| v.value).to_vec());
        }
        Ok(self
            .powers(x, order)?
            .into_iter()
            .map(|v| v.value)
            .collect())
    }
    fn transactional_draws(&self) -> bool {
        self.classic.is_some()
    }
    fn final_evaluate(&self, x: &[usize], coeff: &[Amplitude]) -> Result<FinalValue, String> {
        if self.classic.is_none() {
            // Independent Ls operators use their own streamed H and H′ rows.
            return independent::final_value(self, x, coeff);
        }
        bounded::combine(
            &self.powers(x, coeff.len())?,
            coeff,
            "stabilized power-Lanczos failed: amplitude failure",
        )
    }
    fn image(&self, x: &[usize], v: &[Amplitude]) -> Result<(Vec<Amplitude>, usize), String> {
        if self.prime.is_none() {
            return Ok((v[1..].to_vec(), 0));
        }
        let (image, count) = independent::image(self, x, false)?;
        Ok((image.map(|r| r.value).to_vec(), count))
    }
}

/// Visit nonzero canonical row terms of H or H′ in C order, excluding
/// the separate classic diagonal. Occupied spin sites must be sorted.
/// The return value counts terms before combining identical endpoints.
pub fn visit_canonical_row(
    data: &ExpertModeData,
    x: &[usize],
    prime: bool,
    mut apply: impl FnMut(&[usize], C),
) -> usize {
    let mut terms = 0;
    visit_canonical_terms(data, prime, |ops, weight| {
        if let Some((y, weight)) = rows::apply_bra(x, ops, weight) {
            terms += 1;
            apply(&y, weight);
        }
    });
    terms
}

/// Visit the ordered operator strings before applying occupation-dependent
/// signs and Pauli exclusions. Each pair moves a bra electron from a to b.
/// Classic diagonal transfers go through [ClassicDiagonal]. Independent
/// operators retain each nonzero transfer. For the bounded H′ use
/// [IndependentRows::visit_row] to also merge coincident destinations.
pub fn visit_canonical_terms(
    data: &ExpertModeData,
    prime: bool,
    mut visit: impl FnMut(&[(usize, usize)], C),
) {
    if prime {
        for (_, ops, w) in IndependentRows::new(data).terms() {
            visit(ops, w);
        }
    } else {
        visit_raw_terms(data, false, visit);
    }
}

pub(super) fn visit_raw_terms(
    data: &ExpertModeData,
    prime: bool,
    mut visit: impl FnMut(&[(usize, usize)], C),
) {
    let n = data.modpara.nsite as usize;
    let (transfer, inter) = if prime {
        (&data.ls_transfer_terms, &data.ls_inter_all_terms)
    } else {
        (&data.transfer_terms, &data.inter_all_terms)
    };
    let physical_stream = !prime && data.independent_lanczos();
    let classic = !prime && !physical_stream;
    let mut visit = |ops: &[(usize, usize)], weight: C| {
        if physical_stream {
            // power_lanczos_independent.c:120–144,494, in input order.
            let mut moves = [(0, 0); 2];
            for (pair, &(a, b)) in moves.iter_mut().zip(ops.iter().rev()) {
                *pair = (b, a);
            }
            visit(&moves[..ops.len()], weight.conj());
        } else {
            visit(ops, weight);
        }
    };
    for t in transfer {
        if classic && t.site1 == t.site2 {
            continue;
        }
        let off = n * spin_code(t.spin1) as usize;
        visit(
            &[(off + t.site1 as usize, off + t.site2 as usize)],
            -t.value,
        );
    }

    let site = |i: i64, s: i64| i as usize + n * s as usize;
    for t in inter {
        visit(
            &[
                (site(t.site0, t.spin0), site(t.site1, t.spin1)),
                (site(t.site2, t.spin2), site(t.site3, t.spin3)),
            ],
            t.value,
        );
    }
    if !classic {
        return;
    }
    for t in &data.exchange_terms {
        let (i, j) = (t.site1 as usize, t.site2 as usize);
        for (a, b) in [(i, j), (j, i)] {
            visit(&[(a, b), (b + n, a + n)], C::from(t.value));
        }
    }
}
