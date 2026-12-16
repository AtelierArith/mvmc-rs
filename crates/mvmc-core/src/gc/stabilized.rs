//! Even-parity Fock proposals and number statistics for the stabilized
//! first-step estimator (mVMC 1.5.0 gc_krylov_proposal.c, vmcmain.c).
use super::{
    counts,
    sampling::{occupancy, ordered, Chain},
    ExpertModeData, Reducer, VmcOptimizationState, Wave, C,
};
use crate::{
    lanczos::stabilized::{log_add, Amplitude, ClassicDiagonal, Model, Rng},
    sampling::projection::log_proj_val,
};
use std::{cell::Cell, collections::BTreeMap, fmt::Write, path::Path};

#[cfg(test)]
mod diagonal_tests;
#[cfg(feature = "gc-refinement")]
mod refinement;

/// A cancellation in a sum is distinct from a structural node. Carry
/// mvmc_scaled_complex_sum_ordered's 32-epsilon disk through each row.
#[derive(Clone, Copy)]
struct Estimate {
    value: Amplitude,
    log_error: f64,
}

impl Default for Estimate {
    fn default() -> Self {
        Self {
            value: Amplitude::ZERO,
            log_error: f64::NEG_INFINITY,
        }
    }
}

impl Estimate {
    fn add(&mut self, factor: C, child: Self) {
        self.add_scaled(Amplitude::new(factor, 0.), child);
    }

    fn add_scaled(&mut self, factor: Amplitude, child: Self) {
        let term = child.value.multiply_scaled(factor);
        self.value.add(term);
        self.log_error = log_add(
            self.log_error,
            log_add(
                factor.log_abs() + child.log_error,
                (32. * f64::EPSILON).ln() + term.log_abs(),
            ),
        );
    }

    fn unresolved(self) -> bool {
        self.log_error > f64::NEG_INFINITY && self.value.log_abs() <= self.log_error
    }
}

struct Grand<'a> {
    data: &'a ExpertModeData,
    diagonal: ClassicDiagonal,
    wave: Wave<'a>,
    chain: Chain,
    sectors: Vec<usize>,
    // The final bootstrap reuses the successful initial sector.
    selected: Cell<usize>,
}

pub(crate) fn model<'a>(
    data: &'a ExpertModeData,
    state: &'a VmcOptimizationState,
) -> Result<impl Model + 'a, String> {
    grand(data, state)
}

fn grand<'a>(
    data: &'a ExpertModeData,
    state: &'a VmcOptimizationState,
) -> Result<Grand<'a>, String> {
    let chain = Chain::new(data)?;
    let wave = Wave::new(data, &state.slater_matrix)?;
    let sectors = chain.sectors(None, &|x| wave.log_abs(x))?;
    Ok(Grand {
        data,
        diagonal: ClassicDiagonal::new(data),
        wave,
        chain,
        selected: Cell::new(sectors[0]),
        sectors,
    })
}

fn distinct(rng: &mut Rng, n: usize) -> (usize, usize) {
    let a = rng.bounded(n);
    let b = rng.bounded(n - 1);
    (a, b + usize::from(b >= a))
}

impl Grand<'_> {
    /// Uniform over all N. In the balanced sector choose L positions
    /// among the L up particles and L down holes.
    fn uniform(&self, rng: &mut Rng) -> Vec<usize> {
        let n = self.chain.sites;
        let mut x = Vec::new();
        if self.chain.anti {
            let mut remaining = n;
            for i in 0..2 * n {
                let selected = rng.bounded(2 * n - i) < remaining;
                remaining -= usize::from(selected);
                if selected == (i < n) {
                    x.push(i);
                }
            }
        } else {
            for i in 0..2 * n - 1 {
                if rng.bounded(2) != 0 {
                    x.push(i);
                }
            }
            if x.len() % 2 != 0 {
                x.push(2 * n - 1);
            }
        }
        x
    }

    fn start(&self, count: usize, rng: &mut Rng) -> Vec<usize> {
        let n = self.chain.sites;
        if let Some(s) = self.chain.spin.filter(|&s| s > 0) {
            let mut mask = vec![false; 2 * n];
            let low = count.saturating_sub(n);
            let high = count / 2 - s;
            let doubles = if high == low {
                low
            } else {
                low + rng.bounded(high - low + 1)
            };
            let singles = count / 2 - doubles;
            // Select disjoint sets. Forced choices consume no random word.
            for (mut k, up, down) in [
                (doubles, true, true),
                (singles, true, false),
                (singles, false, true),
            ] {
                let mut remaining = (0..n).filter(|&i| !mask[i] && !mask[i + n]).count();
                for i in 0..n {
                    if k == 0 {
                        break;
                    }
                    if mask[i] || mask[i + n] {
                        continue;
                    }
                    if k == remaining || rng.bounded(remaining) < k {
                        mask[i] = up;
                        mask[i + n] = down;
                        k -= 1;
                    }
                    remaining -= 1;
                }
            }
            return ordered(&mask);
        }
        let mut x = Vec::with_capacity(count);
        let groups = if self.chain.anti { 2 } else { 1 };
        let width = 2 * n / groups;
        for spin in 0..groups {
            let mut remaining = count / groups;
            for i in 0..width {
                // The unrestricted start draws even for a forced choice.
                if rng.bounded(width - i) < remaining {
                    x.push(i + spin * width);
                    remaining -= 1;
                }
            }
        }
        x
    }

    /// Off-diagonal H[x,y] = conj(H[y,x]). A hop removes an occupied j, then inserts i
    /// into the reduced sorted list. Fermionic phases count both crossings.
    fn transfers(&self, x: &[usize], num: &[i64], mut apply: impl FnMut(Vec<usize>, C)) {
        let n = self.chain.sites;
        for t in &self.data.transfer_terms {
            let i = t.site1 as usize + n * t.spin1.as_code() as usize;
            let j = t.site2 as usize + n * t.spin2.as_code() as usize;
            if num[j] == 0 || num[i] != 0 {
                continue;
            }
            let mut y = x.to_vec();
            let a = y.partition_point(|&k| k < j);
            y.remove(a);
            let b = y.partition_point(|&k| k < i);
            y.insert(b, i);
            let sign = if (a + b).is_multiple_of(2) { -1. } else { 1. };
            apply(y, sign * t.value.conj());
        }
    }

    fn row(&self, x: &[usize], num: &[i64]) -> Result<BTreeMap<Vec<usize>, C>, String> {
        let mut row = BTreeMap::new();
        let diagonal = self.diagonal.evaluate(num)?;
        if diagonal != 0. {
            row.insert(x.to_vec(), C::from(diagonal));
        }
        self.transfers(x, num, |y, h| *row.entry(y).or_default() += h);
        Ok(row)
    }

    fn base(&self, x: &[usize], cnt: &[i64]) -> Estimate {
        let mut psi = Estimate::default();
        if self.wave.forbidden(x) {
            return psi;
        }
        for (qp, &w) in self
            .data
            .qp_weights
            .as_ref()
            .unwrap()
            .qp_full_weight
            .iter()
            .enumerate()
        {
            let mut a = self.wave.occupied(qp, x);
            let value = Amplitude::pfaffian(&mut a, x.len());
            psi.add(
                w,
                Estimate {
                    value,
                    ..Estimate::default()
                },
            );
        }
        let proj = log_proj_val(cnt, self.data);
        psi.value = psi.value.project(proj);
        psi.log_error += proj;
        psi
    }

    // Compute absolute amplitudes, never divide by an intermediate overlap.
    // Cache for one walk through a Hamiltonian row only.
    fn powers(
        &self,
        x: &[usize],
        order: usize,
        cache: &mut BTreeMap<Vec<usize>, Vec<Estimate>>,
    ) -> Result<Vec<Estimate>, String> {
        if let Some(v) = cache.get(x).filter(|v| v.len() > order) {
            return Ok(v[..=order].to_vec());
        }
        let (num, cnt) = counts(self.data, x);
        let mut values = cache
            .get(x)
            .cloned()
            .unwrap_or_else(|| vec![self.base(x, &cnt)]);
        if values.len() <= order {
            let first = values.len();
            values.resize(order + 1, Estimate::default());
            for (y, h) in self.row(x, &num)? {
                if h == C::ZERO {
                    continue;
                }
                let child = self.powers(&y, order - 1, cache)?;
                for k in first..=order {
                    values[k].add(h, child[k - 1]);
                }
            }
        }
        if values
            .iter()
            .any(|v| !v.value.is_finite() || v.log_error.is_nan() || v.log_error == f64::INFINITY)
        {
            return Err("nonfinite GC Krylov amplitude".into());
        }
        for v in &mut values {
            if v.unresolved() {
                v.log_error = log_add(v.log_error, v.value.log_abs());
                v.value = Amplitude::ZERO;
            }
        }
        cache.insert(x.to_vec(), values.clone());
        values.truncate(order + 1);
        Ok(values)
    }
}

/// Resolve a device first-step cancellation with the same exact evaluator as
/// the CPU sampler. Masks pack the up then down occupations, low word first.
/// The returned log magnitude is in the scaled device basis.
/// Use the same compacted classic Hamiltonian as the device sampler.
/// Refinement evaluates those rounded coefficients in exact arithmetic.
#[cfg(feature = "gc-refinement")]
pub fn refine_stabilized_move(
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    fit: &crate::lanczos::StabilizedFit,
    scales: [f64; 2],
    masks: [&[u64]; 2],
    draw: f64,
) -> Result<Option<(f64, C)>, String> {
    let sites = data.modpara.nsite;
    if sites <= 0
        || sites.checked_mul(2).and_then(|n| usize::try_from(n).ok())
            != Some(state.slater_matrix.slater_elm.n_site2())
        || fit.coeff.len() != 2
        || !scales.iter().all(|x| x.is_finite())
        || !(0.0..1.0).contains(&draw)
        || masks.iter().any(|mask| {
            let bits = 2 * sites as usize;
            mask.len() != bits.div_ceil(64)
                || (!bits.is_multiple_of(64) && mask[bits / 64] >> (bits % 64) != 0)
                || mask.iter().map(|word| word.count_ones()).sum::<u32>() % 2 != 0
        })
    {
        return Err("invalid GC refinement request".into());
    }
    let model = grand(data, state)?;
    let [current, trial] = masks.map(|key| {
        (0..2 * model.chain.sites)
            .filter(|i| key[i / 64] & (1 << (i % 64)) != 0)
            .collect::<Vec<usize>>()
    });
    let coeff = fit.physical_coefficients(&scales);
    let (accept, amp, energy) = refinement::decide(&model, &current, &trial, &coeff, draw)?;
    let peak = fit
        .coeff
        .iter()
        .zip(scales)
        .map(|(c, s)| c.norm().ln() + s)
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(accept.then(|| (amp.log_abs() + peak, energy)))
}

#[cfg(all(test, feature = "gc-refinement"))]
#[test]
fn gc_refinement_uses_both_spins_at_the_highest_site() {
    use crate::lanczos::StabilizedFit;
    use mvmc_expert_parsers::types::CoulombIntraTerm;
    let mut blocks = [C::ZERO; 4 * 12];
    for block in blocks.as_chunks_mut::<12>().0 {
        for (i, x) in [(0, 1.), (3, 1.), (4, -1.), (7, 2.), (8, 1.), (11, 4.)] {
            block[i] = C::from(x);
        }
    }
    let mut fit = StabilizedFit::from_blocks(2, &blocks).unwrap();
    // Unit coefficients keep the threshold independent of log/exp roundoff.
    fit.coeff = vec![C::ONE, -C::ONE];
    for n in (1..=32).chain([33, 40, 64, 65, 128, 129, 256, 257, 512, 513, 1024]) {
        let mut data = ExpertModeData::new();
        data.modpara.nsite = n as i64;
        data.modpara.nmp_trans = 1;
        data.modpara.nsp_gauss_leg = 1;
        data.para_qp_trans = vec![C::ONE];
        data.orbital_idx_matrix = Some(vec![vec![0; n]; n]);
        data.orbital_sgn_matrix = Some(vec![vec![1; n]; n]);
        crate::qp::init_qp_weight(&mut data);
        data.coulomb_intra_terms.push(CoulombIntraTerm {
            site: n as i64 - 1,
            value: 0.5,
        });
        let mut state = VmcOptimizationState::zeros(n, 1, 0, 1, 1, 1, true, false);
        let (up, down) = (n - 1, 2 * n - 1);
        state
            .slater_matrix
            .slater_elm
            .set(0, up, down, C::from(0.5));
        state
            .slater_matrix
            .slater_elm
            .set(0, down, up, C::from(-0.5));
        let vacuum = vec![0u64; (2 * n).div_ceil(64)];
        let mut pair = vacuum.clone();
        pair[up / 64] |= 1 << (up % 64);
        pair[down / 64] |= 1 << (down % 64);
        // Vacuum amplitude 1. The only pair has Pfaffian 1/2 and U=1/2,
        // so (1-H) gives amplitude 1/4, acceptance threshold 1/16.
        let refine =
            |masks, draw| refine_stabilized_move(&data, &state, &fit, [0.; 2], masks, draw);
        let (log_abs, energy) = refine([&vacuum, &pair], 0.03125).unwrap().unwrap();
        assert!((log_abs - 0.25f64.ln()).abs() < 8. * f64::EPSILON);
        assert!((energy - C::from(0.5)).norm() < 8. * f64::EPSILON);
        assert!(refine([&vacuum, &pair], 0.0625).unwrap().is_none());
        assert!(refine([&pair, &vacuum], 0.5).unwrap().is_some());
        // Even parity cannot make out-of-range bits legal on either side.
        let mut odd = vacuum.clone();
        odd[down / 64] |= 1 << (down % 64);
        let mut invalid_masks = vec![odd, vec![], vec![0; vacuum.len() + 1]];
        if 2 * n % 64 != 0 {
            let mut outside = vacuum.clone();
            outside[0] |= 1;
            outside[2 * n / 64] |= 1 << (2 * n % 64);
            invalid_masks.push(outside);
        }
        for invalid in &invalid_masks {
            assert!(refine([invalid, &vacuum], 0.).is_err());
            assert!(refine([&vacuum, invalid], 0.).is_err());
        }
        data.coulomb_intra_terms[0].value = 1.;
        // Exact cancellation in (1-H) must reject even at draw zero.
        assert!(
            refine_stabilized_move(&data, &state, &fit, [0.; 2], [&vacuum, &pair], 0.)
                .unwrap()
                .is_none()
        );
    }
}

/// Visit sorted Fock states once during device preparation. Each callback
/// receives its projection log, selection-rule mask and ordered Hamiltonian
/// row with coincident targets combined in C order.
/// For a production GC input, install the classic Hamiltonian returned by
/// [crate::validation::prepare_phys_cal] before visiting any rows.
pub fn visit_stabilized_rows(
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    states: impl IntoIterator<Item = Vec<usize>>,
    mut visit: impl FnMut(f64, bool, BTreeMap<Vec<usize>, C>),
) -> Result<(), String> {
    let model = grand(data, state)?;
    for x in states {
        if !x.len().is_multiple_of(2)
            || x.last().is_some_and(|&k| k >= 2 * model.chain.sites)
            || x.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err("expected increasing even GC Fock state".into());
        }
        let (num, cnt) = counts(data, &x);
        visit(
            log_proj_val(&cnt, data),
            model.wave.forbidden(&x),
            model.row(&x, &num)?,
        );
    }
    Ok(())
}

impl Model for Grand<'_> {
    fn initial(&self, rng: &mut Rng) -> Result<Vec<usize>, String> {
        if self.chain.spin.unwrap_or(0) == 0 {
            return Ok(self.start(self.sectors[0], rng));
        }
        for &n in &self.sectors {
            for _ in 0..100 {
                let x = self.start(n, rng);
                if !self.evaluate(&x, 0)?[0].is_zero() {
                    self.selected.set(n);
                    return Ok(x);
                }
            }
        }
        Err("GC Lanczos initialization exhausted all permitted spin sectors".into())
    }

    fn bootstrap(&self, attempt: usize, rng: &mut Rng) -> Result<Vec<usize>, String> {
        Ok(if attempt.is_multiple_of(2) {
            self.start(self.selected.get(), rng)
        } else {
            self.uniform(rng)
        })
    }

    fn propose(&self, x: &[usize], rng: &mut Rng) -> Result<Vec<usize>, String> {
        let n = self.chain.sites;
        let finite = self.chain.spin.unwrap_or(0) > 0;
        let kind = rng.bounded(16);
        if kind == 0 {
            return Ok(self.uniform(rng));
        }
        let mut mask = occupancy(x, n);
        if (finite || self.chain.triplet) && kind <= 8 {
            if n >= 2 {
                let (a, b) = distinct(rng, n);
                let (c, d) = distinct(rng, n);
                let four = [a, b, c + n, d + n];
                if four.iter().all(|&i| mask[i] == mask[a]) {
                    for i in four {
                        mask[i] ^= true;
                    }
                }
            }
        } else if finite && kind <= 10 {
            let up: Vec<_> = (0..n).filter(|&i| mask[i] && !mask[i + n]).collect();
            let down: Vec<_> = (0..n).filter(|&i| mask[i + n] && !mask[i]).collect();
            if !up.is_empty() && !down.is_empty() {
                let a = up[rng.bounded(up.len())];
                let b = down[rng.bounded(down.len())];
                for i in [a, b, a + n, b + n] {
                    mask[i] ^= true;
                }
            }
        } else if !self.chain.anti {
            let (a, b) = distinct(rng, 2 * n);
            mask[a] ^= true;
            mask[b] ^= true;
        } else if rng.bounded(2) == 0 {
            let a = rng.bounded(n);
            let b = rng.bounded(n) + n;
            if mask[a] == mask[b] {
                mask[a] ^= true;
                mask[b] ^= true;
            }
        } else {
            let offset = rng.bounded(2) * n;
            if n >= 2 {
                let (a, b) = distinct(rng, n);
                mask.swap(offset + a, offset + b);
            }
        }
        Ok(ordered(&mask))
    }

    fn evaluate(&self, x: &[usize], order: usize) -> Result<Vec<Amplitude>, String> {
        Ok(self
            .powers(x, order, &mut BTreeMap::new())?
            .into_iter()
            .map(|v| v.value)
            .collect())
    }

    fn final_evaluate(&self, x: &[usize], coeff: &[Amplitude]) -> Result<Vec<Amplitude>, String> {
        let basis = self.powers(x, coeff.len(), &mut BTreeMap::new())?;
        let combination = |from: usize| {
            let mut z = Estimate::default();
            for (&c, &v) in coeff.iter().zip(&basis[from..]) {
                z.add_scaled(c, v);
            }
            z
        };
        let amplitude = combination(0);
        if amplitude.unresolved() || (!amplitude.value.is_zero() && combination(1).unresolved()) {
            return Err("GC numeric zero".into());
        }
        Ok(basis.into_iter().map(|v| v.value).collect())
    }

    #[cfg(feature = "gc-refinement")]
    fn refine(
        &self,
        current: &[usize],
        proposal: &[usize],
        coeff: &[Amplitude],
        uniform: f64,
    ) -> Result<Option<(bool, Amplitude, C)>, String> {
        refinement::decide(self, current, proposal, coeff, uniform).map(Some)
    }
}

/// Number moments on the final chain conditional on its fixed coefficients.
pub(crate) struct Numbers {
    hist: Vec<i64>,
    blocks: Vec<[f64; 3]>,
}

impl Numbers {
    pub(crate) fn new(nsite: usize, blocks: usize) -> Self {
        Self {
            hist: vec![0; 2 * nsite + 1],
            blocks: vec![[0.; 3]; blocks],
        }
    }

    pub(crate) fn record(&mut self, block: usize, n: usize) {
        self.hist[n] += 1;
        let n = n as f64;
        self.blocks[block][0] += 1.;
        self.blocks[block][1] += n;
        self.blocks[block][2] += n * n;
    }

    pub(crate) fn reduce(&mut self, r: &(impl Reducer + ?Sized)) {
        r.allreduce_sum_i64(&mut self.hist);
        r.allreduce_sum_f64(self.blocks.as_flattened_mut());
    }

    pub(crate) fn moments(&self, total: usize) -> [f64; 2] {
        [1, 2].map(|k| self.blocks.iter().map(|b| b[k]).sum::<f64>() / total as f64)
    }

    pub(crate) fn write(
        &self,
        path: &Path,
        chains: usize,
        samples_per_chain: usize,
        coeff: &[Amplitude],
    ) -> Result<(), String> {
        let coefficients = coeff.iter().map(|c| c.as_complex()).collect::<Vec<_>>();
        let s = self.format(chains, samples_per_chain, &coefficients)?;
        std::fs::write(path, s).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn format(
        &self,
        chains: usize,
        samples_per_chain: usize,
        coeff: &[C],
    ) -> Result<String, String> {
        let sites = self.hist.len() / 2;
        let total = chains
            .checked_mul(samples_per_chain)
            .ok_or("GC Lanczos sample count overflow")?;
        let blocks = self.blocks.len();
        if blocks < 2
            || total == 0
            || coeff.len() != 2
            || self.hist.iter().sum::<i64>() != total as i64
            || self.blocks.iter().any(|b| b[0] != (total / blocks) as f64)
        {
            return Err("invalid GC Lanczos number block counts".into());
        }
        let means = self.moments(total);
        let moment = |k: usize| {
            let mean = means[k - 1];
            let ss = self
                .blocks
                .iter()
                .map(|b| (b[k] / b[0] - mean).powi(2))
                .sum::<f64>();
            (mean, (ss / (blocks * (blocks - 1)) as f64).sqrt())
        };
        let (mean, se) = moment(1);
        let (square, se2) = moment(2);
        let variance = square - mean * mean;
        if variance < -64. * f64::EPSILON * square.max(mean * mean).max(1.) {
            return Err("negative GC Lanczos number variance".into());
        }
        let mut s=format!("# gc_power_lanczos_number source=final error=conditional_fixed_coefficients sites={sites} chains={chains} samples_per_chain={samples_per_chain} final_samples={total} blocks={blocks}\n");
        let c0 = coeff[0];
        let c1 = coeff[1];
        writeln!(
            s,
            "# c0_re={:.18e} c0_im={:.18e} c1_re={:.18e} c1_im={:.18e}",
            c0.re, c0.im, c1.re, c1.im
        )
        .unwrap();
        writeln!(s, "# summary N_mean N_se N2_mean N2_se N_var total_samples").unwrap();
        writeln!(
            s,
            "summary {mean:.18e} {se:.18e} {square:.18e} {se2:.18e} {:.18e} {total}",
            variance.max(0.)
        )
        .unwrap();
        writeln!(s, "# hist N count").unwrap();
        for (n, count) in self.hist.iter().enumerate() {
            writeln!(s, "hist {n} {count}").unwrap();
        }
        writeln!(s, "# block global_block_id count sum_N sum_N2").unwrap();
        for (id, [count, sum, sq]) in self.blocks.iter().enumerate() {
            writeln!(s, "block {id} {count:.0} {sum:.18e} {sq:.18e}").unwrap();
        }
        Ok(s)
    }
}

/// Format GC number statistics from resident stabilized chains.
pub fn stabilized_number_report(
    hist: Vec<i64>,
    blocks: Vec<[f64; 3]>,
    chains: usize,
    samples: usize,
    coeff: [C; 2],
) -> Result<String, String> {
    Numbers { hist, blocks }.format(chains, samples, &coeff)
}
