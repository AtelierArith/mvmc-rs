//! Grand-canonical sampling, observables and dense SR (mVMC 1.5.0).
mod sampling;
pub(crate) mod stabilized;
pub(crate) mod wave;

use crate::{
    observables,
    reducer::Reducer,
    sampling::{
        projection::{log_proj_ratio, make_proj_cnt},
        rng::SamplingRng,
        SampleStats,
    },
    state::VmcOptimizationState,
};
use mvmc_expert_parsers::ExpertModeData;
use num_complex::Complex64 as C;
pub use sampling::{initial_support, restored_spin_support};
#[cfg(feature = "gc-refinement")]
pub use stabilized::refine_stabilized_move;
pub use stabilized::{stabilized_number_report, visit_stabilized_rows, StabilizedHop};
use wave::Wave;
pub use wave::{exact_zero as translation_sum_is_zero, orbital_spin_factors};

/// The grand-canonical chain stores only occupied spin orbitals in electron-slot order.
#[derive(Debug, Clone, Default)]
pub struct GrandCanonical {
    /// Occupied sites plus spin times Nsite. The last state seeds the next bin.
    pub samples: Vec<Vec<usize>>,
    /// First and second raw moments of the total particle number.
    pub number: [f64; 2],
    /// Pair creation and annihilation averages in AnomalousG order.
    pub anomalous: Vec<C>,
    /// Fingerprint for detecting a corrupted finite-spin restart (vmcmake_gc.c).
    burn_hash: Option<u64>,
}

/// Fingerprint for C finite-spin restored-row checks, shared with CUDA.
pub fn burn_hash(data: &ExpertModeData) -> Option<u64> {
    (data.i_flg_orbital_general == 0 && data.modpara.nsp_gauss_leg > 1 && data.modpara.nsp_stot > 0)
        .then(|| {
            // GCSlaterHash uses the in-memory byte order of double complex.
            data.slater_params
                .iter()
                .flat_map(|z| z.re.to_ne_bytes().into_iter().chain(z.im.to_ne_bytes()))
                .fold(1469598103934665603u64, |h, byte| {
                    (h ^ u64::from(byte)).wrapping_mul(1099511628211)
                })
        })
}

pub(crate) fn sample(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    rng: &mut impl SamplingRng,
) -> Result<SampleStats, String> {
    let wave = Wave::new(data, &state.slater_matrix)?;
    let hash = burn_hash(data);
    let burn = state.gc.samples.last().map(|labels| sampling::Burn {
        labels,
        unchanged: hash.is_some() && hash == state.gc.burn_hash,
    });
    state.gc.samples = sampling::sample(
        data,
        burn,
        rng,
        |x| wave.log_abs(x),
        &mut state.electron_config.sampled_log_weight,
    )?;
    state.gc.burn_hash = hash;
    Ok(SampleStats {
        accepted: 0,
        saved: state.gc.samples.len(),
    })
}

fn counts(data: &ExpertModeData, x: &[usize]) -> (Vec<i64>, Vec<i64>) {
    let mut num = vec![0; 2 * data.modpara.nsite as usize];
    for &i in x {
        num[i] = 1;
    }
    let mut cnt = vec![0; data.projection_layout().n_proj];
    make_proj_cnt(&mut cnt, &num, data);
    (num, cnt)
}

// Evaluate products on a sorted Fock basis. Inserting or removing at position p
// crosses p occupied orbitals. No intermediate overlap is needed at nodes.
struct Green<'a> {
    data: &'a ExpertModeData,
    wave: &'a Wave<'a>,
    x: &'a [usize],
    cnt: &'a [i64],
    ip: C,
    n: usize,
}
impl Green<'_> {
    fn product(&self, ops: impl DoubleEndedIterator<Item = (usize, bool)>) -> C {
        let mut y = self.x.to_vec();
        let mut sign = 1.;
        for (id, create) in ops.rev() {
            let pos = match (y.binary_search(&id), create) {
                (Ok(p), false) => {
                    y.remove(p);
                    p
                }
                (Err(p), true) => {
                    y.insert(p, id);
                    p
                }
                _ => return C::ZERO,
            };
            if pos % 2 != 0 {
                sign = -sign;
            }
        }
        if y == self.x {
            return C::from(sign);
        }
        let (_, cnt) = counts(self.data, &y);
        let ratio = sign * log_proj_ratio(&cnt, self.cnt, self.data).exp();
        crate::c_complex::divide(ratio * self.wave.pf(&y), self.ip).conj()
    }
    fn normal(&self, factors: &[[usize; 4]]) -> C {
        self.product(
            factors
                .iter()
                .flat_map(|&[i, s, j, t]| [(i + s * self.n, true), (j + t * self.n, false)]),
        )
    }
    fn pair(&self, [kind, i, s, j, t]: [usize; 5]) -> C {
        self.product([(i + s * self.n, kind == 1), (j + t * self.n, kind == 1)].into_iter())
    }
    fn energy(&self, num: &[i64]) -> C {
        let data = self.data;
        let mut e = observables::calculate_hamiltonian_diagonal(num, data);
        for t in &data.transfer_terms {
            e -= t.value
                * self.normal(&[[
                    t.site1 as usize,
                    t.spin1.as_code() as usize,
                    t.site2 as usize,
                    t.spin2.as_code() as usize,
                ]]);
        }
        for t in &data.pair_hop_terms {
            let (i, j) = (t.site1 as usize, t.site2 as usize);
            e += t.value * self.normal(&[[i, 0, j, 0], [i, 1, j, 1]]);
        }
        for t in &data.exchange_terms {
            let (i, j) = (t.site1 as usize, t.site2 as usize);
            e += t.value
                * (self.normal(&[[i, 0, j, 0], [j, 1, i, 1]])
                    + self.normal(&[[i, 1, j, 1], [j, 0, i, 0]]));
        }
        for t in &data.inter_all_terms {
            e += t.value
                * self.normal(&[
                    [t.site0, t.spin0, t.site1, t.spin1].map(|i| i as usize),
                    [t.site2, t.spin2, t.site3, t.spin3].map(|i| i as usize),
                ]);
        }
        for (f, z) in &data.n_body_inter_all {
            e += z * self.normal(f);
        }
        for &(f, z) in &data.anomalous_terms {
            e += z * self.pair(f);
        }
        e
    }
}

pub(crate) fn measure<R: Reducer + ?Sized>(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    reducer: &R,
) -> Result<(), String> {
    let wave = Wave::new(data, &state.slater_matrix)?;
    let gc = &mut state.gc;
    gc.number = [0.; 2];
    gc.anomalous = vec![C::ZERO; data.anomalous_g.len()];
    let mut engine = None;
    let len = gc.samples.len();
    let range = if reducer.supports_grouped_sampling() {
        crate::parallel::partition_range(len, reducer.world_size(), reducer.rank())
    } else {
        0..len
    };
    let n = data.modpara.nsite as usize;
    let sr = &mut state.sr_opt;
    // GC optimization requires direct SR even for caller-supplied state.
    if data.modpara.vmc_calc_mode == 0 {
        sr.ensure_direct_moments();
    }
    let store = data.modpara.nstore_o != 0 && data.modpara.vmc_calc_mode == 0;
    if store {
        sr.sr_opt_o_store.fill(C::ZERO);
    }
    for sample in range {
        let mut x = gc.samples[sample].clone();
        x.sort_unstable();
        let ip = wave.pf(&x);
        if !ip.is_finite() || ip == C::ZERO {
            return Err(format!("invalid GC overlap at sample {sample}"));
        }
        let (num, cnt) = counts(data, &x);
        let w = if data.modpara.reweight == 1 {
            // vmccal_gc.c measures in electron-slot order. Green products below
            // use the sorted Fock basis, which can change rounding of the Pfaffian.
            let rebuilt = if x == gc.samples[sample] {
                ip
            } else {
                wave.pf(&gc.samples[sample])
            };
            if !rebuilt.is_finite() || rebuilt == C::ZERO {
                return Err(format!("invalid GC overlap at sample {sample}"));
            }
            let projection = crate::sampling::projection::log_proj_val(&cnt, data);
            let log_weight =
                2.0 * (mvmc_expert_parsers::utils::c_math::log(rebuilt.norm()) + projection);
            let w = mvmc_expert_parsers::utils::c_math::exp(
                log_weight - state.electron_config.sampled_log_weight[sample],
            );
            if !w.is_finite() {
                return Err(format!("nonfinite GC reweight factor at sample {sample}"));
            }
            w
        } else {
            1.0
        };
        let g = Green {
            data,
            wave: &wave,
            x: &x,
            cnt: &cnt,
            ip,
            n,
        };
        let e = g.energy(&num);
        if !e.is_finite() {
            return Err(format!("nonfinite GC local energy at sample {sample}"));
        }
        let sz = 0.5 * observables::calculate_sz(&num, n);
        let energy = &mut state.energy;
        energy.wc += w;
        energy.etot += w * e;
        energy.etot2 += w * e.norm_sqr();
        energy.sztot += w * sz;
        energy.sztot2 += w * sz * sz;
        let particles = x.len() as f64;
        gc.number[0] += w * particles;
        gc.number[1] += w * particles * particles;
        if let Some(p) = state.phys_quantities.as_mut() {
            for (i, t) in data.green_one_terms.iter().enumerate() {
                let value = g.normal(&[[
                    t.site1 as usize,
                    t.spin1.as_code() as usize,
                    t.site2 as usize,
                    t.spin2.as_code() as usize,
                ]]);
                p.local_cis_ajs[i] = value;
                p.phys_cis_ajs[i] += w * value;
            }
            for (i, &(a, b)) in data.green_two_ex_indices.iter().enumerate() {
                p.phys_cis_ajs_ckt_alt[i] += w * p.local_cis_ajs[a] * p.local_cis_ajs[b].conj();
            }
            for (i, t) in data.green_two_terms.iter().enumerate() {
                p.phys_cis_ajs_ckt_alt_dc[i] += w * g.normal(&[
                    [
                        t.site1 as usize,
                        t.spin1.as_code() as usize,
                        t.site2 as usize,
                        t.spin2.as_code() as usize,
                    ],
                    [
                        t.site3 as usize,
                        t.spin3.as_code() as usize,
                        t.site4 as usize,
                        t.spin4.as_code() as usize,
                    ],
                ]);
            }
            observables::accumulate_twist(&mut p.phys_twist, data, &num, w);
            for (dst, f) in p.phys_n_body_g.iter_mut().zip(&data.n_body_g) {
                *dst += w * g.normal(f);
            }
            for (dst, &f) in gc.anomalous.iter_mut().zip(&data.anomalous_g) {
                *dst += w * g.pair(f);
            }
        } else {
            observables::set_projection_diff(&mut sr.sr_opt_o, &cnt, cnt.len());
            sr.sr_opt_o[2 * (1 + cnt.len())..].copy_from_slice(&wave.gradient(
                engine.get_or_insert_with(crate::tenferro_engine::SerialEngine::new),
                &x,
                ip,
            ));
            if store {
                observables::calculate_oo_store(
                    &mut sr.sr_opt_ho,
                    &mut sr.sr_opt_o_store,
                    &sr.sr_opt_o,
                    w,
                    e,
                    sample,
                    sr.sr_opt_size,
                );
            } else {
                observables::calculate_oo(
                    &mut sr.sr_opt_oo,
                    &mut sr.sr_opt_ho,
                    &sr.sr_opt_o,
                    w,
                    e,
                    sr.sr_opt_size,
                );
            }
        }
    }
    if store {
        observables::finalize_oo_store(
            &mut sr.sr_opt_oo,
            &sr.sr_opt_o_store,
            sr.sr_opt_size,
            len,
            observables::StoreFinalization {
                sample_start: 0,
                diagonal_only: false,
                reweight: data.modpara.reweight == 1,
            },
        );
    }
    Ok(())
}

// The common reducer sums normal Green functions after this division by global Wc.
pub(crate) fn reduce<R: Reducer + ?Sized>(state: &mut VmcOptimizationState, reducer: &R, w: f64) {
    reducer.allreduce_sum_f64(&mut state.gc.number);
    for x in &mut state.gc.number {
        *x /= w;
    }
    if let Some(p) = state.phys_quantities.as_mut() {
        reducer.allreduce_sum_c64(&mut state.gc.anomalous);
        for values in [
            &mut state.gc.anomalous,
            &mut p.phys_cis_ajs,
            &mut p.phys_cis_ajs_ckt_alt,
            &mut p.phys_cis_ajs_ckt_alt_dc,
            &mut p.phys_n_body_g,
            &mut p.phys_twist,
        ] {
            for x in values {
                *x /= w;
            }
        }
    }
}
