//! C 1.5.0 power_lanczos_stabilized.c. A positive guide samples the entire
//! Krylov basis, including configurations on nodes of the original state.
//! A fresh stream measures the energy of the fitted linear combination.
mod canonical;
mod solver;
use crate::{reducer::Reducer, run::collective_result, state::VmcOptimizationState};
use mvmc_expert_parsers::ExpertModeData;
use num_complex::Complex64 as C;
use std::path::Path;

const EPS: f64 = 1. / (1u64 << 40) as f64;
const GAMMA: u64 = 0x9e3779b97f4a7c15;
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

pub(crate) trait Model {
    fn initial(&self, rng: &mut Rng) -> Result<Vec<usize>, String>;
    fn bootstrap(&self, _attempt: usize, rng: &mut Rng) -> Result<Vec<usize>, String> {
        self.initial(rng)
    }
    fn propose(&self, x: &[usize], rng: &mut Rng) -> Result<Vec<usize>, String>;
    fn evaluate(&self, x: &[usize], order: usize) -> Result<Vec<C>, String>;
    fn image(&self, _x: &[usize], v: &[C]) -> (Vec<C>, usize) {
        (v[1..].to_vec(), 0)
    }
    fn final_evaluate(&self, x: &[usize], coeff: &[C]) -> Result<Vec<C>, String> {
        self.evaluate(x, coeff.len())
    }
    fn refine(
        &self,
        _current: &[usize],
        _proposal: &[usize],
        _coeff: &[C],
        _uniform: f64,
    ) -> Result<Option<(bool, C, C)>, String> {
        Ok(None)
    }
}
struct Chain {
    x: Vec<usize>,
    values: Vec<C>,
    rng: Rng,
}
// Include zero amplitudes without ever forming their reciprocal or squaring
// an unscaled value. A common scale cancels in each weighted matrix sample.
fn log_add(a: f64, b: f64) -> f64 {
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
fn guide(values: &[C], log_scale: &[f64], floor: f64) -> Result<f64, String> {
    let mut g = floor.ln();
    for (v, s) in values.iter().zip(log_scale) {
        if !v.is_finite() {
            return Err("nonfinite Krylov amplitude".into());
        }
        let t = 2. * (v.norm().ln() + s);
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
    amp: C,
    energy: C,
}
fn combine(model: &dyn Model, x: &[usize], coeff: &[C], v: &[C]) -> (C, C) {
    let sum = |x: &[C]| coeff.iter().zip(x).map(|(c, a)| c * a).sum::<C>();
    let amp = sum(v);
    (amp, sum(&model.image(x, v).0) / amp)
}
impl Final {
    fn start(model: &dyn Model, rng: &mut Rng, coeff: &[C]) -> Result<Self, String> {
        for attempt in 0..1024 {
            let x = model.bootstrap(attempt, rng)?;
            let values = match model.final_evaluate(&x, coeff) {
                Err(e) if e == "GC numeric zero" => continue,
                r => r?,
            };
            let (amp, energy) = combine(model, &x, coeff, &values);
            if amp != C::ZERO && energy.is_finite() {
                return Ok(Self { x, amp, energy });
            }
        }
        Err("Lanczos final bootstrap exhausted".into())
    }
    fn advance(
        &mut self,
        model: &dyn Model,
        rng: &mut Rng,
        coeff: &[C],
        steps: usize,
    ) -> Result<(), String> {
        for _ in 0..steps {
            let x = model.propose(&self.x, rng)?;
            let u = rng.uniform();
            let trial = model
                .final_evaluate(&x, coeff)
                .map(|v| combine(model, &x, coeff, &v));
            let (accept, amp, energy) = match trial {
                Ok((a, e)) if a != C::ZERO && e.is_finite() => {
                    (u.ln() < 2. * (a.norm().ln() - self.amp.norm().ln()), a, e)
                }
                Err(ref msg) if msg != "GC numeric zero" => return Err(msg.clone()),
                _ => match model.refine(&self.x, &x, coeff, u)? {
                    Some(refined) => refined,
                    None => {
                        let (a, _) = trial?;
                        if a != C::ZERO {
                            return Err("nonfinite final local energy".into());
                        }
                        continue;
                    }
                },
            };
            if accept {
                *self = Self { x, amp, energy };
            }
        }
        Ok(())
    }
}

fn effective(series: &[f64]) -> f64 {
    let n = series.len();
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
                    *s = log_add(*s, 2. * z.norm().ln());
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
        let mut m = vec![C::ZERO; self.blocks * 3 * n * n];
        for i in 0..self.samples {
            let log = chain.advance(model, log_scale, floor, self.interval)?;
            if !self.leader {
                continue;
            }
            #[cfg(test)]
            trace(&chain.x, &chain.rng);
            let v = &chain.values;
            let (h, t) = model.image(&chain.x, v);
            terms += t as i64;
            let mut basis = [C::ZERO; 3];
            let mut image = [C::ZERO; 3];
            for k in 0..n {
                let factor = log_scale[k] - 0.5 * log;
                basis[k] = rescale(v[k], factor);
                image[k] = rescale(h[k], factor);
            }
            let start = self.block(i) * 3 * n * n;
            for j in 0..n {
                for k in 0..n {
                    let idx = start + j + k * n;
                    m[idx] += basis[j].conj() * basis[k];
                    m[idx + n * n] += basis[j].conj() * image[k];
                    m[idx + 2 * n * n] += image[j].conj() * image[k];
                }
            }
        }
        Ok((m, terms))
    }
    fn measure(
        &self,
        model: &dyn Model,
        coeff: &[C],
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

pub(crate) struct Moments {
    pub energy: C,
    pub second: C,
    pub weight: f64,
    pub number: Option<[f64; 2]>,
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
    let seed = ((p.rnd_seed as u32 as u64) << 32)
        ^ (idx.wrapping_add(1) as u32 as u64)
        ^ if independent {
            0x494e444c414e4331
        } else {
            0x504c534c494d5631
        };
    if p.nvmc_warmup < 0 || p.nvmc_interval <= 0 || p.nvmc_sample < 8 {
        return Err("invalid stabilized Lanczos controls, require NVMCSample >= 8".into());
    }
    let samples = p.nvmc_sample as usize;
    let chains = r.reduction_size().div_ceil(p.nsplit_size as usize);
    let total = samples
        .checked_mul(chains)
        .ok_or("Lanczos sample overflow")?;
    let length = if independent { total } else { samples };
    let blocks=(4..=(length/2).min(16)).rev().find(|&b|length.is_multiple_of(b))
        .ok_or("stabilized Lanczos requires at least 8 samples divisible into 4..16 blocks of at least two")?;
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
        seed: seed.max(1),
    };
    let gc;
    let canonical = canonical::Canonical {
        data,
        state,
        cache: Default::default(),
    };
    let model: &dyn Model = if p.grand_canonical {
        gc = collective_result(
            crate::gc::stabilized::model(data, state),
            r,
            "GC Lanczos initialization",
        )?;
        &gc
    } else {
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
    let mut sums = vec![C::ZERO; 3 * n * n];
    for block in matrices.chunks_exact(sums.len()) {
        for (s, v) in sums.iter_mut().zip(block) {
            *s += v;
        }
    }
    let fit = (|| {
        let fit = solver::solve(&sums, n)?;
        let mut leave = Vec::new();
        for b in matrices.chunks_exact(sums.len()) {
            let without: Vec<_> = sums.iter().zip(b).map(|(s, x)| s - x).collect();
            leave.push(solver::solve(&without, n)?.second.re);
        }
        Ok((fit, leave))
    })();
    let (fit, leave) = collective_result(fit, r, "Lanczos GEVP")?;
    let count = blocks as f64;
    let mean = leave.iter().sum::<f64>() / count;
    let second_se =
        ((count - 1.) / count * leave.iter().map(|x| (x - mean).powi(2)).sum::<f64>()).sqrt();
    let mut coeff = fit.coeff;
    if !independent {
        let max = coeff
            .iter()
            .zip(&log_scale)
            .map(|(c, s)| c.norm().ln() + s)
            .fold(f64::NEG_INFINITY, f64::max);
        for (c, s) in coeff.iter_mut().zip(log_scale) {
            let updated = rescale(*c, s - max);
            if *c != C::ZERO && updated == C::ZERO {
                return Err("Lanczos coefficient underflow".into());
            }
            *c = updated;
        }
    }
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
    let energy = energies.iter().sum::<C>() / total as f64;
    let variance = fit.second - energy * energy;
    let energy_se = (energies
        .iter()
        .map(|v| (v.re / (total / blocks) as f64 - energy.re).powi(2))
        .sum::<f64>()
        / (count * (count - 1.)))
        .sqrt();
    let variance_se = second_se.hypot(2. * energy.norm() * energy_se);
    let tau = total as f64 / (2. * ess);
    let rank = fit.rank;
    let order = n - 1;
    let (header, label, extra) = if independent {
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
    let text=format!("# {header} chains={chains} samples_per_chain={samples} coefficient_samples={total} final_samples={total} blocks={blocks}\n\
        # energy energy_se variance variance_se energy_imag variance_imag tau_int effective_samples retained_rank condition gevp_residual{label}\n\
        {:.18e} {energy_se:.18e} {:.18e} {variance_se:.18e} {:.18e} {:.18e} {tau:.18e} {ess:.18e} {rank} {:.18e} {:.18e}{extra}\n",
        energy.re,variance.re,energy.im,variance.im,fit.condition,fit.residual);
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
fn stabilized_chains_follow_c_splitmix_state_and_occupations() {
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
    let output = std::fs::read_to_string(root.join("stabilized_809/real2.dat")).unwrap();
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
    assert!((observed[0].1.re - reference[0]).abs() < 2e-12);
    assert!((e.etot.re - reference[0]).abs() < 2e-12);
    assert!((e.etot2.re - e.etot.re.powi(2) - reference[2]).abs() < 2e-12);
    let expected = std::fs::read_to_string(root.join("stabilized_809/state.txt")).unwrap();
    TRACE.with_borrow(|rows| {
        assert_eq!(rows.len(), 512);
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
    let values = [C::from(1e200), C::new(0., 1e-200), C::ZERO];
    let log_scale = [-1e200_f64.ln(), -1e-200_f64.ln(), 0.];
    let weight = guide(&values, &log_scale, EPS).unwrap();
    // The scaled nonzero values have unit magnitude. Allow log and exp roundoff.
    assert!((weight - (2. + EPS).ln()).abs() < 8. * f64::EPSILON);
    for (z, s) in values.iter().zip(log_scale).take(2) {
        let v = rescale(*z, s - 0.5 * weight);
        assert!((v.norm_sqr() - 1. / (2. + EPS)).abs() < 2. * f64::EPSILON * s.abs());
    }
}
