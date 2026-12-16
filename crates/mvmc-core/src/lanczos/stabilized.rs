//! C 1.5.0 power_lanczos_stabilized.c. A positive guide samples the entire
//! Krylov basis, including configurations on nodes of the original state.
//! A fresh stream measures the energy of the fitted linear combination.
mod bounded;
#[cfg(test)]
mod cancellation_tests;
mod canonical;
mod products;
mod rows;
pub(crate) use rows::compare_destinations;
pub use rows::{ClassicRows, IndependentRows};
mod hamiltonian;
mod independent;
#[cfg(test)]
mod independent_tests;
pub use canonical::{visit_canonical_row, visit_canonical_terms, StabilizedPlanes};
pub use hamiltonian::{ClassicDiagonal, ClassicHamiltonian};
mod scaled;
mod solver;
use crate::{reducer::Reducer, run::collective_result, state::VmcOptimizationState};
use mvmc_expert_parsers::ExpertModeData;
use num_complex::Complex64 as C;
pub(crate) use scaled::Amplitude;
use std::path::Path;

const EPS: f64 = 1. / (1u64 << 40) as f64;
const GAMMA: u64 = 0x9e3779b97f4a7c15;
#[derive(Clone, Copy)]
pub(crate) struct Rng(u64, #[cfg(test)] u64);
fn mix(x: u64) -> u64 {
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
impl Rng {
    fn new(seed: u64, chain: usize, domain: u64) -> Self {
        let value = seed ^ domain ^ (chain as u64).wrapping_mul(GAMMA);
        Self(
            mix(value.wrapping_add(GAMMA)).max(1) ^ mix(domain.wrapping_add(GAMMA)),
            #[cfg(test)]
            0,
        )
    }
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(GAMMA);
        #[cfg(test)]
        {
            self.1 += 1;
        }
        mix(self.0)
    }
    pub(crate) fn bounded(&mut self, n: usize) -> usize {
        let n = n as u64;
        loop {
            let x = self.next();
            if x >= n.wrapping_neg() % n {
                return (x % n) as usize;
            }
        }
    }
    pub(crate) fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Clone, Copy)]
pub(crate) enum FinalValue {
    Resolved(Amplitude, C),
    NumericZero(&'static str),
    IndependentNonfinite,
}

impl FinalValue {
    fn accept(self, current: Amplitude, u: f64) -> Result<(bool, Amplitude, C), String> {
        if !(0.0..1.0).contains(&u) {
            return Err("invalid Lanczos acceptance uniform".into());
        }
        match self {
            Self::IndependentNonfinite => Err(independent::NONFINITE.into()),
            Self::NumericZero(reason) => Err(reason.into()),
            Self::Resolved(a, _) if a.is_zero() => Ok((false, a, C::ZERO)),
            Self::Resolved(a, e) if a.is_finite() && e.is_finite() => {
                Ok((u.ln() < 2. * (a.log_abs() - current.log_abs()), a, e))
            }
            _ => Err("nonfinite final local energy".into()),
        }
    }
}

pub(crate) trait Model {
    fn initial(&self, rng: &mut Rng) -> Result<Vec<usize>, String>;
    fn bootstrap(&self, _attempt: usize, rng: &mut Rng) -> Result<Vec<usize>, String> {
        self.initial(rng)
    }
    fn propose(&self, x: &[usize], rng: &mut Rng) -> Result<Vec<usize>, String>;
    fn evaluate(&self, x: &[usize], order: usize) -> Result<Vec<Amplitude>, String>;
    fn image(&self, _x: &[usize], v: &[Amplitude]) -> Result<(Vec<Amplitude>, usize), String> {
        Ok((v[1..].to_vec(), 0))
    }
    fn final_evaluate(&self, x: &[usize], coeff: &[Amplitude]) -> Result<FinalValue, String>;
    fn transactional_draws(&self) -> bool {
        false
    }
    fn refine(
        &self,
        _current: &[usize],
        _proposal: &[usize],
        _coeff: &[Amplitude],
        _uniform: f64,
    ) -> Result<Option<(bool, Amplitude, C)>, String> {
        Ok(None)
    }
}
struct Chain {
    x: Vec<usize>,
    values: Vec<Amplitude>,
    rng: Rng,
}
// Include zero amplitudes without ever forming their reciprocal or squaring
// an unscaled value. A common scale cancels in each weighted matrix sample.
pub(crate) fn log_add(a: f64, b: f64) -> f64 {
    if b == f64::NEG_INFINITY {
        return a;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}
fn rescale(z: C, log_factor: f64) -> C {
    let mag = z.norm();
    if mag == 0. {
        C::ZERO
    } else {
        (z / mag) * (mag.ln() + log_factor).exp()
    }
}
fn guide(values: &[Amplitude], log_scale: &[f64], floor: f64) -> Result<f64, String> {
    let mut g = floor.ln();
    for (v, s) in values.iter().zip(log_scale) {
        if !v.is_finite() {
            return Err("nonfinite Krylov amplitude".into());
        }
        let t = 2. * (v.log_abs() + s);
        g = log_add(g, t);
    }
    Ok(g)
}
impl Chain {
    fn advance(
        &mut self,
        model: &dyn Model,
        log_scale: &[f64],
        floor: f64,
        steps: usize,
    ) -> Result<f64, String> {
        let mut log = guide(&self.values, log_scale, floor)?;
        for _ in 0..steps {
            let y = model.propose(&self.x, &mut self.rng)?;
            let u = self.rng.uniform();
            let v = model.evaluate(&y, log_scale.len() - 1)?;
            let next = guide(&v, log_scale, floor)?;
            if u.ln() < next - log {
                self.x = y;
                self.values = v;
                log = next;
            }
        }
        Ok(log)
    }
}
struct Final {
    x: Vec<usize>,
    amp: Amplitude,
    energy: C,
}
pub(crate) fn combine(
    model: &dyn Model,
    x: &[usize],
    coeff: &[Amplitude],
    v: &[Amplitude],
) -> Result<FinalValue, String> {
    let sum = |values: &[Amplitude]| {
        let mut total = Amplitude::ZERO;
        for (&c, &a) in coeff.iter().zip(values) {
            total.add(a.multiply_scaled(c));
        }
        total
    };
    let amp = sum(v);
    Ok(FinalValue::Resolved(
        amp,
        sum(&model.image(x, v)?.0).ratio(amp),
    ))
}
impl Final {
    fn start(model: &dyn Model, rng: &mut Rng, coeff: &[Amplitude]) -> Result<Self, String> {
        for attempt in 0..1024 {
            let x = model.bootstrap(attempt, rng)?;
            // The independent C driver retries failed starts and preserves
            // the last status if all attempts fail (lines 645–659).
            let trial = model.final_evaluate(&x, coeff)?;
            #[cfg(test)]
            independent_tests::record(&x, *rng, trial, None);
            let (amp, energy) = match trial {
                FinalValue::Resolved(a, e) => (a, e),
                FinalValue::IndependentNonfinite if attempt == 1023 => {
                    return Err(independent::NONFINITE.into())
                }
                _ => continue,
            };
            if !amp.is_zero() && amp.is_finite() && energy.is_finite() {
                return Ok(Self { x, amp, energy });
            }
        }
        Err("Lanczos final bootstrap exhausted".into())
    }
    fn advance(
        &mut self,
        model: &dyn Model,
        rng: &mut Rng,
        coeff: &[Amplitude],
        steps: usize,
    ) -> Result<(), String> {
        for _ in 0..steps {
            // C commits the classic final-chain RNG only after a successful
            // sampler step. GC and independent operators draw before evaluation.
            let mut pending = *rng;
            let draws = if model.transactional_draws() {
                &mut pending
            } else {
                &mut *rng
            };
            let x = model.propose(&self.x, draws)?;
            let u = draws.uniform();
            let trial = model.final_evaluate(&x, coeff)?;
            #[cfg(test)]
            independent_tests::record(&x, *draws, trial, Some(u));
            let decision = match trial {
                FinalValue::Resolved(a, e) if !a.is_zero() && a.is_finite() && e.is_finite() => {
                    trial.accept(self.amp, u)
                }
                _ => match model.refine(&self.x, &x, coeff, u)? {
                    Some(refined) => Ok(refined),
                    None => trial.accept(self.amp, u),
                },
            };
            if model.transactional_draws() {
                #[cfg(test)]
                let before = *rng;
                if decision.is_ok() {
                    *rng = pending;
                }
                #[cfg(test)]
                cancellation_tests::record(
                    &self.x,
                    &x,
                    [before, pending, *rng],
                    u,
                    decision.is_err(),
                );
            }
            let (accept, amp, energy) = decision?;
            if accept {
                *self = Self { x, amp, energy };
            }
        }
        Ok(())
    }
}

fn effective(series: &[f64]) -> f64 {
    let n = series.len();
    // A rounded sum of identical samples can yield a spurious positive variance (#1086).
    if let Some(&first) = series.first() {
        if first.is_finite() && series.iter().all(|&x| x == first) {
            return n as f64;
        }
    }
    let mean = series.iter().sum::<f64>() / n as f64;
    let cov = |lag: usize| {
        series
            .iter()
            .zip(&series[lag..])
            .map(|(x, y)| (x - mean) * (y - mean))
            .sum::<f64>()
            / n as f64
    };
    let var = cov(0);
    if var == 0. {
        return n as f64;
    }
    let sum = (0..n)
        .step_by(2)
        .map(|l| (cov(l) + cov(l + 1)) / var)
        .take_while(|x| *x > 0.)
        .sum::<f64>();
    n as f64 / (2. * sum - 1.).max(1.)
}

struct Schedule {
    independent: bool,
    n: usize,
    warm: usize,
    interval: usize,
    samples: usize,
    chains: usize,
    chain: usize,
    blocks: usize,
    leader: bool,
    seed: u64,
}
impl Schedule {
    fn block(&self, i: usize) -> usize {
        (self.chain * self.samples + i) / (self.samples * self.chains / self.blocks)
    }
    fn stream(&self, domain: u64) -> Rng {
        Rng::new(self.seed, self.chain, domain)
    }
    fn pilot(&self, model: &dyn Model) -> Result<(Chain, Vec<f64>), String> {
        if self.independent {
            let x = model.initial(&mut self.stream(0x494e44424f4f5431))?;
            let values = model.evaluate(&x, 1)?;
            return Ok((
                Chain {
                    x,
                    values,
                    rng: self.stream(0x494e44434f454631),
                },
                vec![0.; 2],
            ));
        }
        let x = model.initial(&mut self.stream(0x504c424f4f545354))?;
        let values = model.evaluate(&x, self.n)?;
        let mut chain = Chain {
            x,
            values,
            rng: self.stream(0x504c434f45464631),
        };
        let mut log_scale = vec![0.; self.n + 1];
        log_scale[0] = 0.5 * EPS.ln();
        chain.advance(model, &log_scale, EPS, self.warm.min(256))?;
        let mut sums = vec![f64::NEG_INFINITY; self.n + 1];
        for _ in 0..self.samples.min(256) {
            chain.advance(model, &log_scale, EPS, 1)?;
            if self.leader {
                for (s, z) in sums.iter_mut().zip(&chain.values) {
                    *s = log_add(*s, 2. * z.log_abs());
                }
            }
        }
        Ok((chain, sums))
    }
    fn matrices(
        &self,
        model: &dyn Model,
        mut chain: Chain,
        log_scale: &[f64],
    ) -> Result<(Vec<C>, i64), String> {
        let mut terms = 0;
        let n = self.n;
        let floor = EPS * if self.independent { 1. } else { (n + 1) as f64 };
        chain.advance(model, log_scale, floor, self.warm)?;
        let width = 3 * n * n;
        let mut m = vec![products::Sum::default(); self.blocks * width];
        for i in 0..self.samples {
            let log = chain.advance(model, log_scale, floor, self.interval)?;
            if !self.leader {
                continue;
            }
            #[cfg(test)]
            trace(&chain.x, &chain.rng);
            let v = &chain.values;
            let (h, t) = model.image(&chain.x, v)?;
            terms += t as i64;
            let mut basis = [C::ZERO; 3];
            let mut image = [C::ZERO; 3];
            for k in 0..n {
                let factor = log_scale[k] - 0.5 * log;
                basis[k] = v[k].materialize(factor);
                image[k] = h[k].materialize(factor);
            }
            let start = self.block(i) * width;
            products::accumulate(
                &mut m[start..start + width],
                &basis[..n],
                &image[..n],
                self.independent,
            );
        }
        // C folds compensation into each local block before the MPI reduction.
        Ok((m.into_iter().map(products::Sum::value).collect(), terms))
    }
    fn measure(
        &self,
        model: &dyn Model,
        coeff: &[Amplitude],
        mut record: impl FnMut(usize, usize),
    ) -> Result<(Vec<C>, f64), String> {
        let mut rng = self.stream(if self.independent {
            0x494e4446494e4131
        } else {
            0x504c46494e414c31
        });
        let mut state = Final::start(model, &mut rng, coeff)?;
        state.advance(model, &mut rng, coeff, self.warm)?;
        let mut series = Vec::new();
        let mut sums = vec![C::ZERO; self.blocks];
        for i in 0..self.samples {
            state.advance(model, &mut rng, coeff, self.interval)?;
            if self.leader {
                let b = self.block(i);
                sums[b] += state.energy;
                series.push(state.energy.re);
                record(b, state.x.len());
                #[cfg(test)]
                trace(&state.x, &rng);
            }
        }
        Ok((sums, if self.leader { effective(&series) } else { 0. }))
    }
}

/// Shared tenferro fit of the aggregated coefficient-chain moments.
/// Only block totals are needed, so a device sampler can retain the chain.
#[derive(Debug)]
pub struct StabilizedFit {
    /// Eigenvector in the scaled basis, phase fixed at its largest component.
    pub coeff: Vec<C>,
    /// Physical second moment of the fitted state.
    pub second: C,
    /// Jackknife standard error of the real second moment.
    pub second_se: f64,
    /// Retained overlap rank.
    pub rank: usize,
    /// Condition number of the retained, equilibrated overlap.
    pub condition: f64,
    /// Relative GEVP residual.
    pub residual: f64,
    blocks: usize,
}

/// Final-chain estimates in the stabilized estimator's output convention.
#[derive(Debug)]
pub struct StabilizedStatistics {
    /// Mean complex energy over the final samples.
    pub energy: C,
    /// Fitted second moment minus squared final mean energy.
    pub variance: C,
    /// Standard error of the real block means.
    pub energy_se: f64,
    /// Combined uncertainty from jackknife fits and final block means.
    pub variance_se: f64,
}

impl StabilizedFit {
    pub(crate) fn physical_coefficients(&self, log_scale: &[f64]) -> Vec<Amplitude> {
        let max = self
            .coeff
            .iter()
            .zip(log_scale)
            .map(|(c, s)| c.norm().ln() + s)
            .fold(f64::NEG_INFINITY, f64::max);
        self.coeff
            .iter()
            .zip(log_scale)
            .map(|(&c, &s)| {
                let scale = s - max;
                if c == C::ZERO || c.norm().ln() + scale >= f64::MIN_POSITIVE.ln() {
                    Amplitude::new(rescale(c, scale), 0.)
                } else {
                    Amplitude::new(c, scale)
                }
            })
            .collect()
    }

    /// Format the C version-two report for a completed fit and final chain.
    pub fn format_report(
        &self,
        stats: &StabilizedStatistics,
        chains: usize,
        samples: usize,
        ess: f64,
        streamed_row_terms: Option<i64>,
    ) -> String {
        let total = chains * samples;
        let blocks = self.blocks;
        let StabilizedStatistics {
            energy,
            variance,
            energy_se,
            variance_se,
        } = *stats;
        let fit = self;
        let n = self.coeff.len();
        let tau = total as f64 / (2. * ess);
        let rank = fit.rank;
        let order = n - 1;
        let (header, label, extra) = if let Some(terms) = streamed_row_terms {
            (
                "independent_power_lanczos version=2 basis={Psi,HprimePsi}".to_owned(),
                " streamed_row_terms",
                format!(" {terms}"),
            )
        } else {
            (
                format!("stabilized_power_lanczos version=2 order={order}"),
                "",
                "".into(),
            )
        };
        format!("# {header} chains={chains} samples_per_chain={samples} coefficient_samples={total} final_samples={total} blocks={blocks}\n\
        # energy energy_se variance variance_se energy_imag variance_imag tau_int effective_samples retained_rank condition gevp_residual{label}\n\
        {:.18e} {energy_se:.18e} {:.18e} {variance_se:.18e} {:.18e} {:.18e} {tau:.18e} {ess:.18e} {rank} {:.18e} {:.18e}{extra}\n",
        energy.re,variance.re,energy.im,variance.im,fit.condition,fit.residual)
    }

    /// C 1.5.0 vmcmain.c assigns rank r to group r / NSplitSize.
    /// Each group, including a partial last group, owns one sampling stream.
    pub fn chain_count(ranks: usize, split: i64) -> Result<usize, String> {
        if !(1..=i32::MAX as usize).contains(&ranks) {
            return Err("--mpi-ranks must be a positive 32-bit integer".into());
        }
        if !(1..=i64::from(i32::MAX)).contains(&split) {
            return Err("NSplitSize must be a positive 32-bit integer".into());
        }
        Ok(ranks.div_ceil(split as usize))
    }

    /// Return the total sample count and number of equal-sized jackknife blocks.
    ///
    /// `samples` is the length of each independent sampling chain. Set
    /// `independent` for a separate Lanczos operator (LsTrans or LsInterAll).
    pub fn block_layout(
        samples: usize,
        chains: usize,
        independent: bool,
    ) -> Result<(usize, usize), String> {
        if chains == 0 {
            return Err("stabilized Lanczos requires at least one chain".into());
        }
        // C 1.5.0 vmcmain.c checks the per-chain divisor for canonical and
        // GC runs. Independent operators only require the minimum length.
        if independent {
            if samples < 8 {
                return Err("independent Lanczos requires NVMCSample >= 8".into());
            }
        } else {
            Self::block_count(samples)?;
        }
        // Both drivers partition the concatenated chains for jackknifing.
        let total = samples
            .checked_mul(chains)
            .ok_or("Lanczos sample overflow")?;
        Ok((total, Self::block_count(total)?))
    }

    /// C uses the largest divisor in 4..=16 with at least two samples per block.
    pub fn block_count(length: usize) -> Result<usize, String> {
        (4..=(length/2).min(16)).rev().find(|&b|length.is_multiple_of(b))
            .ok_or_else(|| "stabilized Lanczos requires at least 8 samples divisible into 4..16 blocks of at least two".into())
    }

    /// Fit order one (n=2) or two (n=3) from 4 to 16 equal-size blocks.
    /// Each block concatenates the column-major overlap, unsymmetrized
    /// Hamiltonian and squared Hamiltonian matrices in the scaled basis.
    pub fn from_blocks(n: usize, matrices: &[C]) -> Result<Self, String> {
        Self::fit(n, matrices, false)
    }

    /// Fit the independent basis (Psi, H′ Psi) with the same block layout
    /// as [Self::from_blocks] and the independent driver's jackknife.
    pub fn from_independent_blocks(matrices: &[C]) -> Result<Self, String> {
        Self::fit(2, matrices, true)
    }

    fn fit(n: usize, matrices: &[C], independent: bool) -> Result<Self, String> {
        if !(2..=3).contains(&n) {
            return Err("stabilized Lanczos requires dimension two or three".into());
        }
        let width = 3 * n * n;
        let blocks = matrices.len() / width;
        if !matrices.len().is_multiple_of(width) || !(4..=16).contains(&blocks) {
            return Err("expected 4 to 16 complete stabilized Lanczos blocks".into());
        }
        if !matrices.iter().all(|z| z.is_finite()) {
            return Err("nonfinite stabilized Lanczos block".into());
        }
        let combine = |omitted: Option<usize>| {
            let mut sums = vec![C::ZERO; width];
            for (index, block) in matrices.chunks_exact(width).enumerate() {
                if Some(index) == omitted {
                    continue;
                }
                for (s, v) in sums.iter_mut().zip(block) {
                    *s += v;
                }
            }
            sums
        };
        let sums = combine(None);
        let mut engine = crate::tenferro_engine::SerialEngine::new();
        let fit = solver::solve(&mut engine, &sums, n)?;
        let mut leave = Vec::with_capacity(blocks);
        for (index, b) in matrices.chunks_exact(width).enumerate() {
            // C power_lanczos_independent_driver.c:141–162 resums the
            // retained blocks. A dominant omitted block can round away the
            // rest of an overlap diagonal in the full sum. Classic and GC
            // use matrix_block_without in power_lanczos_stabilized.c.
            let without = if independent {
                combine(Some(index))
            } else {
                sums.iter().zip(b).map(|(s, x)| s - x).collect()
            };
            leave.push(solver::solve(&mut engine, &without, n)?.second.re);
        }
        let count = blocks as f64;
        let mean = leave.iter().sum::<f64>() / count;
        let second_se =
            ((count - 1.) / count * leave.iter().map(|x| (x - mean).powi(2)).sum::<f64>()).sqrt();
        Ok(Self {
            coeff: fit.coeff,
            second: fit.second,
            second_se,
            rank: fit.rank,
            condition: fit.condition,
            residual: fit.residual,
            blocks,
        })
    }

    /// Combine final-chain block sums with the jackknife from the fit.
    pub fn statistics(&self, energies: &[C], total: usize) -> Result<StabilizedStatistics, String> {
        let blocks = self.blocks;
        if energies.len() != blocks || !total.is_multiple_of(blocks) || total / blocks < 2 {
            return Err("incompatible stabilized Lanczos final blocks".into());
        }
        if !energies.iter().all(|z| z.is_finite()) {
            return Err("nonfinite stabilized Lanczos energy".into());
        }
        let count = blocks as f64;
        let energy = energies.iter().sum::<C>() / total as f64;
        let variance = self.second - energy * energy;
        let energy_se = (energies
            .iter()
            .map(|v| (v.re / (total / blocks) as f64 - energy.re).powi(2))
            .sum::<f64>()
            / (count * (count - 1.)))
            .sqrt();
        let variance_se = self.second_se.hypot(2. * energy.norm() * energy_se);
        Ok(StabilizedStatistics {
            energy,
            variance,
            energy_se,
            variance_se,
        })
    }
}

#[test]
fn stabilized_chain_count_includes_a_partial_last_group() {
    let count = StabilizedFit::chain_count;
    for (ranks, split, chains) in [(1, 4, 1), (3, 2, 2), (4, 2, 2), (5, 2, 3), (5, 1, 5)] {
        assert_eq!(count(ranks, split).unwrap(), chains);
    }
    for (ranks, split) in [(0, 1), (usize::MAX, 1), (1, 0), (1, -1), (2, i64::MAX)] {
        assert!(count(ranks, split).is_err());
    }
}

#[test]
fn stabilized_block_layout_checks_chain_lengths_then_partitions_all_samples() {
    assert_eq!(StabilizedFit::block_layout(8, 1, false).unwrap(), (8, 4));
    assert_eq!(StabilizedFit::block_layout(8, 2, false).unwrap(), (16, 8));
    // Two chains of 11 can form eleven blocks of two, but only the
    // independent driver permits a prime per-chain count.
    assert!(StabilizedFit::block_layout(11, 2, false).is_err());
    assert_eq!(StabilizedFit::block_layout(11, 2, true).unwrap(), (22, 11));
    assert!(StabilizedFit::block_layout(7, 2, true).is_err());
    assert!(StabilizedFit::block_layout(11, 1, true).is_err());
    assert!(StabilizedFit::block_layout(8, 0, false).is_err());
    assert!(StabilizedFit::block_layout(8, usize::MAX, false).is_err());
}

#[test]
fn stabilized_fit_validates_block_layout_before_solving() {
    let mut blocks = [C::ZERO; 4 * 12];
    for (n, len) in [(usize::MAX, 0), (1, 12), (2, 36), (2, 47), (3, 48)] {
        assert!(StabilizedFit::from_blocks(n, &blocks[..len]).is_err());
    }
    // S = I, H = diag(-1, 2), H^2 = diag(1, 4) in every block.
    for block in blocks.as_chunks_mut::<12>().0 {
        for (i, x) in [(0, 1.), (3, 1.), (4, -1.), (7, 2.), (8, 1.), (11, 4.)] {
            block[i] = C::from(x);
        }
    }
    let fit = StabilizedFit::from_blocks(2, &blocks).unwrap();
    assert!(fit.statistics(&[C::ZERO; 3], 8).is_err());
    assert!(fit.statistics(&[C::ZERO; 4], 9).is_err());
    let stats = fit.statistics(&[C::from(-2.); 4], 8).unwrap();
    assert!(stats.variance.norm() < 32. * f64::EPSILON);
    assert!(stats.variance_se < 32. * f64::EPSILON);
    blocks[1] = C::from(f64::NAN);
    assert!(StabilizedFit::from_blocks(2, &blocks).is_err());
}

pub(crate) struct Moments {
    pub energy: C,
    pub second: C,
    pub weight: f64,
    pub number: Option<[f64; 2]>,
}

/// Derive the stabilized SplitMix domain seed for a C output index.
pub fn stabilized_seed(rnd_seed: i64, idx: i64, independent: bool) -> u64 {
    let seed = ((rnd_seed as u32 as u64) << 32)
        ^ (idx.wrapping_add(1) as u32 as u64)
        ^ if independent {
            0x494e444c414e4331
        } else {
            0x504c534c494d5631
        };
    seed.max(1)
}

pub(crate) fn run(
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    sample: usize,
    dir: Option<&Path>,
    r: &(impl Reducer + ?Sized),
) -> Result<Moments, String> {
    let p = &data.modpara;
    let idx = p
        .n_data_idx_start
        .checked_add(sample as i64)
        .ok_or("Lanczos index overflow")?;
    let independent = data.independent_lanczos();
    let seed = stabilized_seed(p.rnd_seed, idx, independent);
    if p.nvmc_warmup < 0 || p.nvmc_interval <= 0 {
        return Err("invalid stabilized Lanczos controls".into());
    }
    let samples = usize::try_from(p.nvmc_sample).map_err(|_| "invalid NVMCSample")?;
    let chains = StabilizedFit::chain_count(r.reduction_size(), p.nsplit_size)?;
    let (total, blocks) = StabilizedFit::block_layout(samples, chains, independent)?;
    let interval = (p.nvmc_interval as usize)
        .checked_mul(p.nsite as usize)
        .filter(|&v| v > 0)
        .ok_or("invalid Lanczos sweep")?;
    let warm = interval
        .checked_mul(p.nvmc_warmup as usize)
        .ok_or("Lanczos warm-up overflow")?;
    let n = p.lanczos_step as usize + 1;
    let leader = !r.supports_grouped_sampling() || r.rank() == 0;
    let schedule = Schedule {
        independent,
        n,
        warm,
        interval,
        samples,
        chains,
        chain: r.seed_offset(),
        blocks,
        leader,
        seed,
    };
    let gc;
    let canonical;
    let model: &dyn Model = if p.grand_canonical {
        gc = collective_result(
            crate::gc::stabilized::model(data, state),
            r,
            "GC Lanczos initialization",
        )?;
        &gc
    } else {
        canonical = canonical::Canonical {
            prime: independent.then(|| IndependentRows::new(data)),
            classic: (!independent).then(|| (ClassicRows::new(data), ClassicDiagonal::new(data))),
            data,
            planes: collective_result(
                StabilizedPlanes::new(data, state),
                r,
                "canonical Lanczos initialization",
            )?,
            cache: Default::default(),
        };
        &canonical
    };
    let mut numbers = p
        .grand_canonical
        .then(|| crate::gc::stabilized::Numbers::new(p.nsite as usize, blocks));
    let (chain, mut log_scale) = collective_result(schedule.pilot(model), r, "Lanczos pilot")?;
    if !independent {
        // Gather at most four log sums per rank. Followers contributed log(0).
        if let Some(rows) = r.gather_f64_to_root(&log_scale)? {
            log_scale.fill(f64::NEG_INFINITY);
            for row in rows.chunks_exact(n + 1) {
                for (s, v) in log_scale.iter_mut().zip(row) {
                    *s = log_add(*s, *v);
                }
            }
            let log_count = ((samples.min(256) * chains) as f64).ln();
            for x in &mut log_scale {
                *x = if *x == f64::NEG_INFINITY {
                    0.
                } else {
                    0.5 * (log_count - *x)
                };
            }
        }
        r.broadcast_f64(0, &mut log_scale)?;
    }
    let (mut matrices, mut terms) = collective_result(
        schedule.matrices(model, chain, &log_scale),
        r,
        "Lanczos coefficient chain",
    )?;
    if independent {
        r.allreduce_sum_i64(std::slice::from_mut(&mut terms));
    }
    r.allreduce_sum_c64(&mut matrices);
    let fit = if independent {
        StabilizedFit::from_independent_blocks(&matrices)
    } else {
        StabilizedFit::from_blocks(n, &matrices)
    };
    let fit = collective_result(fit, r, "Lanczos GEVP")?;
    let coeff: Vec<_> = if independent {
        fit.coeff.iter().map(|&c| Amplitude::new(c, 0.)).collect()
    } else {
        fit.physical_coefficients(&log_scale)
    };
    let (mut energies, mut ess) = collective_result(
        schedule.measure(model, &coeff, |b, n| {
            if let Some(x) = &mut numbers {
                x.record(b, n);
            }
        }),
        r,
        "Lanczos final chain",
    )?;
    r.allreduce_sum_c64(&mut energies);
    if let Some(x) = &mut numbers {
        x.reduce(r);
    }
    r.allreduce_sum_f64(std::slice::from_mut(&mut ess));
    let stats = fit.statistics(&energies, total)?;
    let energy = stats.energy;
    let text = fit.format_report(&stats, chains, samples, ess, independent.then_some(terms));
    let output = (|| {
        if let Some(dir) = dir.filter(|_| r.is_output_root()) {
            let head = &p.c_data_file_head;
            if let Some(x) = &numbers {
                x.write(
                    &dir.join(format!("{head}_gc_pl_number_{idx:03}.dat")),
                    chains,
                    samples,
                    &coeff,
                )?;
            }
            std::fs::write(dir.join(format!("{head}_pl_out_{idx:03}.dat")), text)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    })();
    collective_result(output, r, "Lanczos output")?;
    Ok(Moments {
        energy,
        second: fit.second,
        weight: total as f64,
        number: numbers.map(|x| x.moments(total)),
    })
}

#[cfg(test)]
thread_local! {static TRACE:std::cell::RefCell<Vec<[u64;3]>>=const{std::cell::RefCell::new(Vec::new())};}
#[cfg(test)]
fn trace(x: &[usize], rng: &Rng) {
    let mask = x
        .iter()
        .filter(|&&i| i < 64)
        .fold(0u64, |a, i| a | (1 << i));
    TRACE.with_borrow_mut(|rows| rows.push([mask, rng.0, rng.1]));
}
#[test]
fn stabilized_real_restart_uses_real_planes_and_checks_combined_weights() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/stabilized_809");
    let input = root.join("real_restart");
    let prepare = |name: &str| {
        crate::prepare_phys_cal_from_namelist(
            input.join("namelist.def"),
            input.join(name),
            "real",
            None,
        )
        .unwrap()
    };
    let valid = prepare("real_weight.dat");
    assert!(valid.data.slater_params[0].im.abs() > 0.1);
    let check = |prepared| {
        check_c_stabilized_run(
            prepared,
            &root.join("real2.dat"),
            &root.join("state.txt"),
            512,
        )
    };
    check(valid);
    let invalid = prepare("imaginary_weight.dat");
    let err = crate::run::vmc_phys_cal_with_reducer_and_callback(
        invalid,
        None,
        &crate::SingleProcessReducer,
        None,
    )
    .expect_err("nonreal full weight must fail before sampling");
    assert!(err.contains("real full projection weights"), "{err}");

    // Only the product needs to be real. The optimized weight is
    // proportional to 1 + 0.5i after restart normalization.
    let mut cancelled = prepare("imaginary_weight.dat");
    cancelled.data.para_qp_trans[0] = C::new(0.8, -0.4);
    check(cancelled);
}

#[test]
fn stabilized_chains_follow_c_splitmix_state_and_occupations() {
    check_c_stabilized_trace(
        "stabilized_809/real2.dat",
        "stabilized_809/state.txt",
        |_| {},
    );
}

#[test]
fn stabilized_diagonal_cancellation_preserves_c_splitmix_and_occupations() {
    use mvmc_expert_parsers::{HundTerm, Spin, TransferTerm};
    check_c_stabilized_trace(
        "stabilized_809/real2.dat",
        "stabilized_809/state.txt",
        |data| {
            let big = (1u64 << 54) as f64;
            for i in 0..4 {
                data.transfer_terms.push(TransferTerm {
                    site1: i,
                    spin1: Spin::Down,
                    site2: i,
                    spin2: Spin::Down,
                    value: big.into(),
                });
                for j in i + 1..4 {
                    data.hund_terms.push(HundTerm {
                        site1: i,
                        site2: j,
                        value: -big,
                    });
                }
            }
        },
    );
}

#[test]
fn stabilized_projection_retains_amplitudes_outside_binary64() {
    for (name, projection) in [("projection-high", 400.), ("projection-low", -400.)] {
        check_c_stabilized_trace(
            &format!("stabilized_range_817/{name}.dat"),
            &format!("stabilized_range_817/{name}.state"),
            |data| data.gutzwiller_terms[0].value = C::from(projection),
        );
    }
}

#[test]
fn stabilized_gc_coincident_diagonal_matches_c_chain() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    for case in ["ap", "general"] {
        let base = root.join("krylov_1138").join(case);
        let prepared = crate::prepare_phys_cal_from_namelist(
            base.join("namelist_pl.def"),
            root.join("gc_811").join(case).join("initial.def"),
            "cmp",
            None,
        )
        .unwrap();
        check_c_stabilized_run(
            prepared,
            &base.join("zvo_pl_out_001.dat"),
            &base.join("trace.state"),
            128,
        );
    }
}

#[test]
fn stabilized_gc_projection_retains_amplitudes_outside_binary64() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    for (case, namelist, name, projection) in [
        ("ap", "namelist_pl.def", "gc-projection-high", 400.),
        ("general", "namelist_pl.def", "gc-projection-low", -400.),
        #[cfg(feature = "gc-refinement")]
        (
            "s1",
            "namelist_refine.def",
            "gc-refined-projection-low",
            -400.,
        ),
    ] {
        let base = root.join("gc_811").join(case);
        let mut prepared = crate::prepare_phys_cal_from_namelist(
            base.join(namelist),
            base.join("initial.def"),
            "cmp",
            None,
        )
        .unwrap();
        prepared.data.gutzwiller_terms[0].value = C::from(projection);
        if case == "general" {
            prepared.data.transfer_terms.clear();
        }
        check_c_stabilized_run(
            prepared,
            &root.join(format!("stabilized_range_817/{name}.dat")),
            &root.join(format!("stabilized_range_817/{name}.state")),
            128,
        );
    }
}

#[cfg(test)]
fn check_c_stabilized_trace(output: &str, trace: &str, edit: impl FnOnce(&mut ExpertModeData)) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let base = root.join("lanczos2_809/real");
    let mut prepared = crate::prepare_phys_cal_from_namelist(
        base.join("namelist.def"),
        base.join("zqp_opt.dat"),
        "real",
        None,
    )
    .unwrap();
    prepared.data.modpara.lanczos_estimator_mode = 1;
    edit(&mut prepared.data);
    check_c_stabilized_run(prepared, &root.join(output), &root.join(trace), 512);
}

#[cfg(test)]
fn check_c_stabilized_run(
    prepared: crate::run::PhysCalPreparation,
    output: &Path,
    trace: &Path,
    samples: usize,
) {
    TRACE.with_borrow_mut(Vec::clear);
    let mut observed = Vec::new();
    let result = crate::run::vmc_phys_cal_with_reducer_and_callback(
        prepared,
        None,
        &crate::SingleProcessReducer,
        Some(&mut |i, _, energy, _| {
            observed.push((i, energy));
            Ok(())
        }),
    )
    .unwrap();
    let output = std::fs::read_to_string(output).unwrap();
    let reference: Vec<f64> = output
        .lines()
        .last()
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let e = result.state.energy;
    assert_eq!(observed.len(), 1);
    assert_eq!(observed[0].0, 0);
    // Includes scale alignment and exponentiation at log amplitudes of order
    // 10^3 in the range fixtures, followed by a small Krylov eigensystem.
    assert!((observed[0].1.re - reference[0]).abs() < 2e-12);
    assert!((e.etot.re - reference[0]).abs() < 2e-12);
    assert!((e.etot.im - reference[4]).abs() < 2e-12);
    let variance = e.etot2 - e.etot * e.etot;
    assert!((variance.re - reference[2]).abs() < 2e-12);
    assert!((variance.im - reference[5]).abs() < 2e-12);
    let expected = std::fs::read_to_string(trace).unwrap();
    TRACE.with_borrow(|rows| {
        assert_eq!(rows.len(), samples);
        assert_eq!(rows.len(), expected.lines().count());
        for (i, (row, line)) in rows.iter().zip(expected.lines()).enumerate() {
            let values: Vec<u64> = line
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            assert_eq!(row.as_slice(), values, "sample {i}");
        }
    });
}

#[test]
fn log_guide_survives_squares_outside_the_binary64_range() {
    let values = [C::from(1e200), C::new(0., 1e-200), C::ZERO].map(|v| Amplitude::new(v, 0.));
    let log_scale = [-1e200_f64.ln(), -1e-200_f64.ln(), 0.];
    let weight = guide(&values, &log_scale, EPS).unwrap();
    // The scaled nonzero values have unit magnitude. Allow log and exp roundoff.
    assert!((weight - (2. + EPS).ln()).abs() < 8. * f64::EPSILON);
    for (z, s) in values.iter().zip(log_scale).take(2) {
        let v = z.materialize(s - 0.5 * weight);
        assert!((v.norm_sqr() - 1. / (2. + EPS)).abs() < 2. * f64::EPSILON * s.abs());
    }
}

#[test]
fn stabilized_ess_distinguishes_constant_and_small_fluctuations() {
    for energy in [-1.7, -1.75, -1.75 + f64::EPSILON] {
        assert!((effective(&[energy; 64]) - 64.).abs() < 1e-13);
    }
    // Samples in units of f64::EPSILON are [-1; 4] then [+1; 4]. The first four
    // lag products sum to 8, 5, 2, -1 respectively. Later pairs are negative.
    let mut step = [-f64::EPSILON; 8];
    step[4..].fill(f64::EPSILON);
    assert!((effective(&step) - 3.2).abs() < 1e-14);
}
