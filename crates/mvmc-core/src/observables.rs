//! `<H>`, `<H^2>`, `<Sz>`, `<Sz^2>` + 1- and 2-body Green-function accumulators.
//!
//! Port targets: `MVMCOptimizers.jl/src/{vmc_main_cal.jl,green_func_calc.jl}`
//! (~3.2k LOC).
//!
//! Phase 4.4 ships the Heisenberg / Hubbard model path needed by the
//! upstream `examples/inputs/*` cases: diagonal CoulombIntra,
//! CoulombInter, Hund (cheap density-density), Exchange (uses the 2-body
//! Green function), plus the `(set_projection_diff, calculate_oo_real,
//! calculate_oo, finalize_oo_store)` accumulators that feed the SR step.
//! Transfer and general fixed-Sz/FSZ Green ratios and InterAll local energy are
//! implemented. The normal real InterAll path preserves C's scalar arithmetic.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::items_after_test_module
)]

use num_complex::Complex64;

use mvmc_expert_parsers::{ExpertModeData, Spin};

use crate::c_timer::CTimer;
use crate::sampling::projection::{update_proj_cnt, update_proj_cnt_fsz};
use crate::sampling::updates::{
    calculate_new_pf_m2_complex_flat, calculate_new_pf_m2_fsz_complex_flat,
    calculate_new_pf_m2_fsz_real_flat, calculate_new_pf_m2_ip_real_flat,
    calculate_new_pf_m2_real_flat, calculate_new_pf_m_two2_complex_flat,
    calculate_new_pf_m_two2_real_flat,
};
use crate::state::{TransferGreenScratch as GreenScratch, VmcOptimizationState};
use mvmc_expert_parsers::utils::c_math::exp as c_exp;

mod fsz_energy;
mod fsz_green;
mod fsz_lanczos;
mod fsz_nbody;
pub use fsz_green::{green_func2_fsz, green_func2_fsz_complex, green_func2_fsz_real};
mod fsz_measurements;
mod green_measurements;
mod lanczos_nodal;
mod rows;
mod third_power;
pub use fsz_measurements::{
    calculate_green_func_fsz, calculate_green_func_fsz_timed, weight_average_green_func_fsz,
};
pub(crate) use green_measurements::ordinary_green_values;
pub(crate) use lanczos_nodal::NodalContext;
pub(crate) use rows::{accumulate_row, store_and_accumulate_row};

/// C GreenFunc1/2 apply the rightmost hop first to a copy of the saved fields.
fn with_rbm_hops(
    projection_ratio: f64,
    old_num: &[i64],
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    hops: &[(usize, usize, u8)],
    new: &mut Vec<Complex64>,
) -> Complex64 {
    let mut ratio = Complex64::new(projection_ratio, 0.0);
    if data.has_rbm_terms() {
        let cfg = crate::sampling::RbmConfig::from(data);
        let old = state.electron_config.rbm_fields(old_num, &cfg);
        new.clear();
        new.extend_from_slice(&old);
        for &(from, to, spin) in hops {
            crate::sampling::rbm::apply_hop(new, from as i64, to as i64, spin, &cfg);
        }
        ratio *= crate::sampling::rbm_math::exp(crate::sampling::log_rbm_ratio(new, &old, &cfg));
    }
    ratio
}

/// Higher-order Green functions rebuild the moved fields (C locgrn.c).
pub(crate) fn with_rbm_ratio(
    projection_ratio: f64,
    new_num: &[i64],
    old_num: &[i64],
    state: &VmcOptimizationState,
    data: &ExpertModeData,
) -> Complex64 {
    let mut ratio = Complex64::new(projection_ratio, 0.0);
    if data.has_rbm_terms() {
        let cfg = crate::sampling::rbm::RbmConfig::from(data);
        let new = crate::sampling::rbm::make_rbm_cnt(new_num, &cfg);
        let old = state.electron_config.rbm_fields(old_num, &cfg);
        ratio *=
            crate::sampling::rbm_math::exp(crate::sampling::rbm::log_rbm_ratio(&new, &old, &cfg));
    }
    ratio
}

/// Reset the accumulators that `vmc_main_cal!` clears at the top of each
/// SR step (`clear_phys_quantity!` in upstream).
pub fn clear_phys_quantity(state: &mut VmcOptimizationState) {
    state.energy.wc = Complex64::new(0.0, 0.0);
    state.energy.etot = Complex64::new(0.0, 0.0);
    state.energy.etot2 = Complex64::new(0.0, 0.0);
    state.energy.sztot = Complex64::new(0.0, 0.0);
    state.energy.sztot2 = Complex64::new(0.0, 0.0);
    for x in state.sr_opt.sr_opt_oo.iter_mut() {
        *x = Complex64::new(0.0, 0.0);
    }
    for x in state.sr_opt.sr_opt_ho.iter_mut() {
        *x = Complex64::new(0.0, 0.0);
    }
    for x in state.sr_opt.sr_opt_o.iter_mut() {
        *x = Complex64::new(0.0, 0.0);
    }
    for x in state.sr_opt.sr_opt_oo_real.iter_mut() {
        *x = 0.0;
    }
    for x in state.sr_opt.sr_opt_ho_real.iter_mut() {
        *x = 0.0;
    }
    for x in state.sr_opt.sr_opt_o_real.iter_mut() {
        *x = 0.0;
    }
    if let Some(phys) = state.phys_quantities.as_mut() {
        phys.phys_lanczos_qqqq.fill(Complex64::new(0.0, 0.0));
        phys.phys_lanczos_qcisajsq.fill(Complex64::new(0.0, 0.0));
        phys.phys_lanczos_qcisajscktaltq
            .fill(Complex64::new(0.0, 0.0));
        phys.phys_lanczos_qcisajscktaltq_dc
            .fill(Complex64::new(0.0, 0.0));
        phys.local_cis_ajs.fill(Complex64::new(0.0, 0.0));
        phys.phys_cis_ajs.fill(Complex64::new(0.0, 0.0));
        phys.phys_cis_ajs_ckt_alt.fill(Complex64::new(0.0, 0.0));
        phys.local_cis_ajs_ckt_alt_dc.fill(Complex64::new(0.0, 0.0));
        phys.phys_n_body_g.fill(Complex64::ZERO);
        phys.phys_twist.fill(Complex64::ZERO);
        phys.phys_cis_ajs_ckt_alt_dc.fill(Complex64::new(0.0, 0.0));
    }
}

/// Accumulate one sampled TwoBodyGEx product in canonical term order.
///
/// Julia forms the product from the same sample and conjugates the second
/// one-body factor before adding it to the weighted accumulator.
pub fn accumulate_two_body_gex_sample(
    accumulator: &mut [Complex64],
    one_body_values: &[Complex64],
    canonical_indices: &[(usize, usize)],
    weight: Complex64,
) {
    for (slot, &(first, second)) in canonical_indices.iter().enumerate() {
        if slot >= accumulator.len()
            || first >= one_body_values.len()
            || second >= one_body_values.len()
        {
            continue;
        }
        accumulator[slot] += weight * one_body_values[first] * one_body_values[second].conj();
    }
}

/// `calculate_ip_real(pf_m_real, qp_start, qp_end, data)` mirror.
pub fn calculate_ip_real(
    pf_m_real: &[f64],
    qp_start: usize,
    qp_end: usize,
    data: &ExpertModeData,
) -> f64 {
    let weights = match data.qp_weights.as_ref() {
        Some(w) => w,
        None => return 0.0,
    };
    let mut ip = 0.0;
    for qpidx in qp_start..qp_end {
        if qpidx < weights.qp_full_weight.len() && qpidx < pf_m_real.len() {
            ip += weights.qp_full_weight[qpidx].re * pf_m_real[qpidx];
        }
    }
    ip
}

/// Complex `calculate_ip_fcmp` mirror.
pub fn calculate_ip_complex(
    pf_m: &[Complex64],
    qp_start: usize,
    qp_end: usize,
    data: &ExpertModeData,
) -> Complex64 {
    let weights = match data.qp_weights.as_ref() {
        Some(w) => w,
        None => return Complex64::new(0.0, 0.0),
    };
    let mut ip = Complex64::new(0.0, 0.0);
    for qpidx in qp_start..qp_end {
        if qpidx < weights.qp_full_weight.len() && qpidx < pf_m.len() {
            ip += weights.qp_full_weight[qpidx] * pf_m[qpidx];
        }
    }
    ip
}

/// Real part of C's `clog(ip)` double return, preserving zero as `-inf`.
pub fn calculate_log_ip_real(
    pf_m_real: &[f64],
    qp_start: usize,
    qp_end: usize,
    data: &ExpertModeData,
) -> f64 {
    let ip = calculate_ip_real(pf_m_real, qp_start, qp_end, data);
    mvmc_expert_parsers::utils::c_math::log(ip.abs())
}

/// Complex `calculate_log_ip_fcmp` mirror.
pub fn calculate_log_ip_complex(
    pf_m: &[Complex64],
    qp_start: usize,
    qp_end: usize,
    data: &ExpertModeData,
) -> Complex64 {
    let ip = calculate_ip_complex(pf_m, qp_start, qp_end, data);
    // Julia's complex path takes log(ip) directly, including log(0).
    // A nonfinite initial overlap triggers the sampler's original remake.
    let mag = ip.norm();
    Complex64::new(mag.ln(), ip.arg())
}

/// `calculate_sz_fsz(ele_num, n_site)` mirror.
pub fn calculate_sz(ele_num: &[i64], n_site: usize) -> f64 {
    let mut sz = 0i64;
    for ri in 0..n_site {
        sz += ele_num[ri] - ele_num[ri + n_site];
    }
    sz as f64
}

/// `set_projection_diff!(sr_opt_o, ele_proj_cnt, n_proj)` mirror.
pub fn set_projection_diff(sr_opt_o: &mut [Complex64], ele_proj_cnt: &[i64], n_proj: usize) {
    if sr_opt_o.len() < 2 {
        return;
    }
    sr_opt_o[0] = Complex64::new(1.0, 0.0);
    sr_opt_o[1] = Complex64::new(0.0, 0.0);
    for i in 0..n_proj {
        let cnt = ele_proj_cnt.get(i).copied().unwrap_or(0);
        let r = (i + 1) * 2;
        if r + 1 >= sr_opt_o.len() {
            break;
        }
        sr_opt_o[r] = Complex64::new(cnt as f64, 0.0);
        sr_opt_o[r + 1] = Complex64::new(0.0, 0.0);
    }
}

thread_local! {
    static REAL_OPERAND: std::cell::Cell<Vec<f64>> = const { std::cell::Cell::new(Vec::new()) };
    static COMPLEX_OPERANDS: std::cell::Cell<Vec<Complex64>> = const { std::cell::Cell::new(Vec::new()) };
}

// Do not hold the process-wide SR engine lock across a Rayon region. Taking
// the vector also lets a nested call on this thread borrow its own operands.
fn with_sample_buffer<T: Default + Copy + 'static>(
    cache: &'static std::thread::LocalKey<std::cell::Cell<Vec<T>>>,
    len: usize,
    fill_and_use: impl FnOnce(&mut [T]),
) {
    let mut buffer = cache.take();
    if buffer.len() < len {
        buffer.resize(len, T::default());
    }
    fill_and_use(&mut buffer[..len]);
    cache.set(buffer);
}

/// Real-mode `calculate_oo_real!(sr_opt_oo_real, sr_opt_ho_real, o, w, e, sr_opt_size)`.
pub fn calculate_oo_real(
    sr_opt_oo: &mut [f64],
    sr_opt_ho: &mut [f64],
    sr_opt_o: &[f64],
    w: f64,
    e: f64,
    sr_opt_size: usize,
) {
    let we = w * e;
    let lda = sr_opt_size;
    if lda > 0 {
        with_sample_buffer(&REAL_OPERAND, lda, |left| {
            // The real weighting and HO loops are independent observed regions.
            crate::threading::for_each_mut(left, 1, |i, v| *v = w * sr_opt_o[i]);
            crate::sr::tenferro::shared()
                .add_real_sample(left, &sr_opt_o[..lda], &mut sr_opt_oo[..lda * lda])
                .expect("real SR outer product failed");
        });
    }
    crate::threading::for_each_mut(&mut sr_opt_ho[..sr_opt_size], 2, |i, ho| {
        *ho += we * sr_opt_o[i]
    });
}

/// Complex `calculate_oo!` (single-sample, no store).
pub fn calculate_oo(
    sr_opt_oo: &mut [Complex64],
    sr_opt_ho: &mut [Complex64],
    sr_opt_o: &[Complex64],
    w: f64,
    e: Complex64,
    sr_opt_size: usize,
) {
    let n = 2 * sr_opt_size;
    if n == 0 {
        return;
    }
    let (first, rest) = sr_opt_oo.split_at_mut(n);
    let mut first_moments = |left: &[Complex64]| {
        crate::threading::for_each_pair_mut(first, &mut sr_opt_ho[..n], 4, |j, oo, ho| {
            *oo += left[j];
            *ho += e * left[j];
        });
    };
    if n == 2 {
        // No variational parameters, so there is no outer product to form.
        return first_moments(&[sr_opt_o[0] * w, sr_opt_o[1] * w]);
    }
    with_sample_buffer(&COMPLEX_OPERANDS, n + (n - 2), |buffer| {
        let (left, right) = buffer.split_at_mut(n);
        // vmccal.c (1.4.0:814 and 1.5.0:1187) weights O[j] before each
        // product. Scaling the completed matrix can underflow or overflow.
        crate::sr::tenferro::weight_complex_sample(w, &sr_opt_o[..n], left)
            .expect("complex SR sample scaling failed");
        first_moments(left);
        // Keep the observed region over columns 2..n. A serial conj_read_into
        // would bypass the worker partition and its entry counts (#182).
        crate::threading::for_each_mut(right, 1, |i, v| *v = sr_opt_o[i + 2].conj());
        // The first column holds O. Skip the reserved second column and
        // update exactly n - 2 columns, preserving any trailing storage.
        crate::sr::tenferro::shared()
            .add_complex_sample(left, right, &mut rest[n..n * (n - 1)])
            .expect("complex SR outer product failed");
    });
}

/// Active sample window and SR-CG finalization mode.
#[derive(Debug, Default, Clone, Copy)]
pub struct StoreFinalization {
    /// Zero-based first stored sample, used by grouped/MPI sample ranges.
    pub sample_start: usize,
    /// Materialize only the mean and diagonal blocks needed by SR-CG.
    pub diagonal_only: bool,
    /// In SR-CG, recover sqrt(w) from the stored constant derivative (vmccal.c).
    pub reweight: bool,
}

/// Store sqrt(weight)*O and accumulate weight*energy*O in real mode.
pub fn calculate_oo_store_real(
    sr_opt_ho: &mut [f64],
    sr_opt_o_store: &mut [f64],
    sr_opt_o: &[f64],
    w: f64,
    e: f64,
    sample: usize,
    sr_opt_size: usize,
) {
    let we = w * e;
    let sqrtw = w.sqrt();
    let store = &mut sr_opt_o_store[sample * sr_opt_size..(sample + 1) * sr_opt_size];
    crate::threading::for_each_pair_mut(
        store,
        &mut sr_opt_ho[..sr_opt_size],
        3,
        |i, stored, ho| {
            *stored = sqrtw * sr_opt_o[i];
            *ho += we * sr_opt_o[i];
        },
    );
}

/// Finalize real O*O^T with tenferro, preserving extra buffer slots.
/// SR-CG writes just the first two blocks, in sample order as in Julia.
pub fn finalize_oo_store_real(
    sr_opt_oo: &mut [f64],
    sr_opt_o_store: &[f64],
    sr_opt_size: usize,
    sample_size: usize,
    options: StoreFinalization,
) {
    let n = sr_opt_size;
    if options.diagonal_only {
        let (mean_block, rest) = sr_opt_oo.split_at_mut(n);
        crate::threading::for_each_pair_mut(
            mean_block,
            &mut rest[..n],
            2 * sample_size,
            |i, mean_out, diagonal_out| {
                let mut mean = 0.0;
                let mut diagonal = 0.0;
                for sample in options.sample_start..options.sample_start + sample_size {
                    let o = sr_opt_o_store[i + sample * n];
                    mean += if options.reweight {
                        sr_opt_o_store[sample * n] * o
                    } else {
                        o
                    };
                    diagonal += o * o;
                }
                *mean_out = mean;
                *diagonal_out = diagonal;
            },
        );
        return;
    }
    if n == 0 {
        return;
    }
    if sample_size == 0 {
        sr_opt_oo[..n * n].fill(0.0);
        return;
    }
    let active =
        &sr_opt_o_store[options.sample_start * n..(options.sample_start + sample_size) * n];
    // The Gram product runs on the tenferro SR stage (issues #421, #775).
    crate::sr::tenferro::shared()
        .gram_real(active, n, sample_size, &mut sr_opt_oo[..n * n])
        .expect("SR Gram failed");
}

/// Complex `calculate_oo_store!` mirror (stores `sqrt(w) * O`).
pub fn calculate_oo_store(
    sr_opt_ho: &mut [Complex64],
    sr_opt_o_store: &mut [Complex64],
    sr_opt_o: &[Complex64],
    w: f64,
    e: Complex64,
    sample: usize,
    sr_opt_size: usize,
) {
    let we = w * e;
    let sqrtw = w.sqrt();
    let size_2 = 2 * sr_opt_size;
    let store = &mut sr_opt_o_store[sample * size_2..(sample + 1) * size_2];
    crate::threading::for_each_pair_mut(store, &mut sr_opt_ho[..size_2], 6, |i, stored, ho| {
        *stored = sqrtw * sr_opt_o[i];
        *ho += we * sr_opt_o[i];
    });
}

/// Complex `finalize_oo_store!` mirror — sums `O * O^H` from the sample
/// store back into `sr_opt_oo`.
///
/// `sr_opt_oo` is column-major with leading dimension `2 * sr_opt_size`, in C's orientation:
/// `sr_opt_oo[i + j * n] = sum_s O[i,s] conj(O[j,s])`, which is what C's
/// `calculateOO_Store` (`ZGEMM('N', 'C', ...)`) and the per-sample `calculateOO`
/// (`srOptOO[i*n+j] += w*O[j]*conj(O[i])`) both store (issue #759).
pub fn finalize_oo_store(
    sr_opt_oo: &mut [Complex64],
    sr_opt_o_store: &[Complex64],
    sr_opt_size: usize,
    sample_size: usize,
    options: StoreFinalization,
) {
    let size_2 = 2 * sr_opt_size;
    if options.diagonal_only {
        let (mean_block, rest) = sr_opt_oo.split_at_mut(size_2);
        crate::threading::for_each_pair_mut(
            mean_block,
            &mut rest[..size_2],
            4 * sample_size,
            |i, mean_out, diagonal_out| {
                let mut mean = Complex64::new(0.0, 0.0);
                let mut diagonal = 0.0;
                for sample in options.sample_start..options.sample_start + sample_size {
                    let o = sr_opt_o_store[i + sample * size_2];
                    mean += if options.reweight {
                        sr_opt_o_store[sample * size_2].re * o
                    } else {
                        o
                    };
                    diagonal += o.norm_sqr();
                }
                *mean_out = mean;
                *diagonal_out = Complex64::new(diagonal, 0.0);
            },
        );
        return;
    }
    if size_2 == 0 {
        return;
    }
    if sample_size == 0 {
        sr_opt_oo[..size_2 * size_2].fill(Complex64::ZERO);
        return;
    }

    // Sample order of the Gram sum: see the module docs of `sr::tenferro` (`dot_general` may
    // reassociate C's sequential per-entry sum).
    crate::sr::tenferro::shared()
        .gram_complex(
            &sr_opt_o_store
                [options.sample_start * size_2..(options.sample_start + sample_size) * size_2],
            size_2,
            sample_size,
            sr_opt_oo,
        )
        .expect("SR store Gram must run");
}

/// Diagonal-only Hamiltonian terms (no off-diagonal Green-function calls).
/// Mirrors the CoulombIntra / CoulombInter / Hund sums in
/// `calculate_hamiltonian`.
///
/// Shared with the tenferro measurement stage (issue #518), which starts from the same
/// diagonal and adds the tensor-formulated transfer energy.
pub fn calculate_hamiltonian_diagonal(ele_num: &[i64], data: &ExpertModeData) -> Complex64 {
    let n_site = data.modpara.nsite.max(0) as usize;
    if n_site == 0 || ele_num.len() < 2 * n_site {
        return Complex64::new(0.0, 0.0);
    }
    let (n0, n1) = ele_num.split_at(n_site);
    let n1 = &n1[..n_site];
    let mut e = Complex64::new(0.0, 0.0);
    let intra = |term: &mvmc_expert_parsers::CoulombIntraTerm| -> Option<Complex64> {
        if term.site >= 0 && (term.site as usize) < n_site {
            let ri = term.site as usize;
            Some(Complex64::new(term.value * (n0[ri] * n1[ri]) as f64, 0.0))
        } else {
            None
        }
    };
    let inter = |term: &mvmc_expert_parsers::CoulombInterTerm| -> Option<Complex64> {
        if term.site1 >= 0
            && term.site2 >= 0
            && (term.site1 as usize) < n_site
            && (term.site2 as usize) < n_site
        {
            let ri = term.site1 as usize;
            let rj = term.site2 as usize;
            let occ_i = (n0[ri] + n1[ri]) as f64;
            let occ_j = (n0[rj] + n1[rj]) as f64;
            Some(Complex64::new(term.value * occ_i * occ_j, 0.0))
        } else {
            None
        }
    };
    let hund = |term: &mvmc_expert_parsers::HundTerm| -> Option<Complex64> {
        if term.site1 >= 0
            && term.site2 >= 0
            && (term.site1 as usize) < n_site
            && (term.site2 as usize) < n_site
        {
            let ri = term.site1 as usize;
            let rj = term.site2 as usize;
            let s_up = (n0[ri] * n0[rj]) as f64;
            let s_down = (n1[ri] * n1[rj]) as f64;
            Some(Complex64::new(term.value * (s_up + s_down), 0.0))
        } else {
            None
        }
    };
    // C `calculate_hamiltonian` reduces these index loops with OpenMP; the pooled
    // path adds the per-term values serially in term order (same bits as serial).
    macro_rules! accumulate {
        ($terms:expr, $value:expr, $op:tt) => {
            if let Some(values) =
                crate::threading::collect_terms($terms.len(), 10, || (), |_, i| $value(&$terms[i]))
            {
                for value in values.into_iter().flatten() {
                    e $op value;
                }
            } else {
                for term in &$terms {
                    if let Some(value) = $value(term) {
                        e $op value;
                    }
                }
            }
        };
    }
    accumulate!(data.coulomb_intra_terms, intra, +=);
    accumulate!(data.coulomb_inter_terms, inter, +=);
    accumulate!(data.hund_terms, hund, -=);
    e
}

/// Fixed-Sz ratio for `c†(ri,spin) c(rj,spin)
/// c†(rk,spin_other) c(rl,spin_other)`, matching Julia's `green_func2`.
/// Coincident indices reduce to densities or one-body ratios before hopping.
#[allow(clippy::too_many_arguments)]
pub fn green_func2(
    ri: usize,
    rj: usize,
    rk: usize,
    rl: usize,
    spin: u8,
    spin_other: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
) -> Complex64 {
    green_func2_impl::<false>(
        ri,
        rj,
        rk,
        rl,
        spin,
        spin_other,
        ip,
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
    )
}

/// C 1.5.0's `GreenFunc2_real`: scalar Pfaffian reduction, real quotient
/// and RBM correction.
#[allow(clippy::too_many_arguments)]
pub fn green_func2_real(
    ri: usize,
    rj: usize,
    rk: usize,
    rl: usize,
    spin: u8,
    spin_other: u8,
    ip: f64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
) -> f64 {
    green_func2_impl::<true>(
        ri,
        rj,
        rk,
        rl,
        spin,
        spin_other,
        Complex64::new(ip, 0.0),
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
    )
    .re
}

/// C's complex `GreenFunc2`, including its scaled complex quotient.
/// Projection count and Pfaffian operation order match the native kernel.
#[allow(clippy::too_many_arguments)]
pub fn green_func2_complex(
    ri: usize,
    rj: usize,
    rk: usize,
    rl: usize,
    spin: u8,
    spin_other: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
) -> Complex64 {
    green_func2_impl::<true>(
        ri,
        rj,
        rk,
        rl,
        spin,
        spin_other,
        ip,
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
    )
}

/// C 1.5.0 sector_projection.h. Project after each complete operator,
/// never between the two hops of a pair or exchange.
fn sector_allowed(data: &ExpertModeData, num: &[i64]) -> bool {
    let ns = data.modpara.nsite as usize;
    match data.modpara.nex_update_path {
        4 | 5 => (0..ns).all(|r| num[r] + num[r + ns] <= 1),
        6 => num[..ns] == num[ns..2 * ns],
        _ => true,
    }
}

pub(crate) fn sector_allows_hop(
    data: &ExpertModeData,
    num: &[i64],
    dst: usize,
    src: usize,
) -> bool {
    let ns = data.modpara.nsite as usize;
    match data.modpara.nex_update_path {
        4 | 5 => dst % ns == src % ns || num[(dst + ns) % (2 * ns)] == 0,
        6 => dst == src,
        _ => true,
    }
}

#[allow(clippy::too_many_arguments)]
fn green_func2_impl<const C_KERNEL: bool>(
    ri: usize,
    rj: usize,
    rk: usize,
    rl: usize,
    spin: u8,
    spin_other: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
) -> Complex64 {
    let n_site = data.modpara.nsite as usize;
    let n_elec = data.modpara.nelec as usize;
    let n_qp_full = state.slater_matrix.pf_m.len();
    if n_elec == 0 || n_site == 0 {
        return Complex64::new(0.0, 0.0);
    }
    let one = |ri, rj, s, state: &VmcOptimizationState| {
        green_func1_impl::<false, false, C_KERNEL>(
            ri,
            rj,
            s,
            s,
            ip,
            data,
            state,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
            &mut GreenScratch::default(),
            &mut CTimer::<false>::new(),
        )
    };
    let zero = Complex64::new(0.0, 0.0);
    let rsi = ri + spin as usize * n_site;
    let rsj = rj + spin as usize * n_site;
    let rtk = rk + spin_other as usize * n_site;
    if spin == spin_other {
        if rk == rl {
            return if ele_num[rtk] == 0 {
                zero
            } else {
                one(ri, rj, spin, state)
            };
        } else if rj == rl {
            return zero;
        } else if ri == rl {
            return if ele_num[rsi] == 0 {
                zero
            } else if rj == rk {
                Complex64::new((1 - ele_num[rsj]) as f64, 0.0)
            } else {
                -one(rk, rj, spin, state)
            };
        } else if rj == rk {
            return if ele_num[rsj] == 1 {
                zero
            } else {
                one(ri, rl, spin, state)
            };
        } else if ri == rk {
            return zero;
        } else if ri == rj {
            return if ele_num[rsi] == 0 {
                zero
            } else {
                one(rk, rl, spin, state)
            };
        }
    } else if rk == rl {
        return if ele_num[rtk] == 0 {
            zero
        } else if ri == rj {
            Complex64::new(ele_num[rsi] as f64, 0.0)
        } else {
            one(ri, rj, spin, state)
        };
    } else if ri == rj {
        return if ele_num[rsi] == 0 {
            zero
        } else {
            one(rk, rl, spin_other, state)
        };
    }
    // General case: apply the rightmost hop before the leftmost hop.
    if ele_num[ri + spin as usize * n_site] != 0
        || ele_num[rj + spin as usize * n_site] != 1
        || ele_num[rk + spin_other as usize * n_site] != 0
        || ele_num[rl + spin_other as usize * n_site] != 1
    {
        return Complex64::new(0.0, 0.0);
    }

    let n_proj = ele_proj_cnt.len();
    let mut my_ele_idx = ele_idx.to_vec();
    let mut my_ele_num = ele_num.to_vec();
    let mut proj_mid = vec![0_i64; n_proj];
    let mut proj_final = vec![0_i64; n_proj];

    let mj = ele_cfg[rj + spin as usize * n_site];
    let mi = ele_cfg[rl + spin_other as usize * n_site];
    if mj < 0 || mi < 0 {
        return Complex64::new(0.0, 0.0);
    }
    let (mj, mi) = (mj as usize, mi as usize);
    let msj = mj + spin as usize * n_elec;
    let msi = mi + spin_other as usize * n_elec;

    // Preserve Julia's hop order in projection and Pfaffian updates.
    my_ele_idx[msi] = rk as i64;
    my_ele_num[rl + spin_other as usize * n_site] = 0;
    my_ele_num[rk + spin_other as usize * n_site] = 1;
    update_proj_cnt(
        rl as i64,
        rk as i64,
        spin_other,
        &mut proj_mid,
        ele_proj_cnt,
        &my_ele_num,
        data,
    );
    my_ele_idx[msj] = ri as i64;
    my_ele_num[rj + spin as usize * n_site] = 0;
    my_ele_num[ri + spin as usize * n_site] = 1;
    if !sector_allowed(data, &my_ele_num) {
        return zero;
    }
    update_proj_cnt(
        rj as i64,
        ri as i64,
        spin,
        &mut proj_final,
        &proj_mid,
        &my_ele_num,
        data,
    );

    let log_proj_delta =
        crate::sampling::projection::log_proj_ratio(&proj_final, ele_proj_cnt, data);
    // C 1.5.0 includes the RBM correction in the real projection ratio.
    let proj_ratio = with_rbm_hops(
        if C_KERNEL {
            log_proj_delta.exp()
        } else {
            c_exp(log_proj_delta)
        },
        ele_num,
        data,
        state,
        &[(rl, rk, spin_other), (rj, ri, spin)],
        &mut Vec::new(),
    );

    if data.backflow.is_some() {
        let new_ip = crate::backflow::overlap(data, &my_ele_idx, &my_ele_num, state.all_complex);
        return crate::c_complex::divide(proj_ratio * new_ip, ip).conj();
    }
    // Fast path: rank-2 Woodbury Pfaffian update for real mode.
    //
    // Port of `calculate_new_pf_m_two2_real!` from upstream
    // `MVMCOptimizers.jl/src/vmc_sampling.jl`. Uses the cached
    // `inv_m_real` and `slater_elm_real` to compute the new Pfaffian in
    // O(N²), using the same two-electron proposal kernels as sampling.
    //
    // `mi` (spin_other) hops rl→rk first, then `mj` (spin) hops rj→ri.
    // After both hops, `my_ele_idx` holds
    // the updated electron positions, from which `rsa` and `rsb` are
    // derived inside `calculate_new_pf_m_two2_real_flat`.
    if !state.slater_matrix.pf_m_real.is_empty() {
        let inv_stride = state.slater_matrix.inv_m_real.qp_stride();
        let mut pf_m_new_real = vec![0.0_f64; n_qp_full];
        calculate_new_pf_m_two2_real_flat::<C_KERNEL>(
            mi,
            spin_other,
            mj,
            spin,
            &mut pf_m_new_real,
            &my_ele_idx,
            &state.slater_matrix.slater_elm_real,
            state.slater_matrix.inv_m_real.as_slice(),
            inv_stride,
            &state.slater_matrix.pf_m_real,
            0,
            n_qp_full,
            n_site,
            n_elec,
        );
        let new_ip_real = calculate_ip_real(&pf_m_new_real, 0, n_qp_full, data);
        return if C_KERNEL {
            Complex64::new(proj_ratio.re * new_ip_real / ip.re, 0.0)
        } else {
            // In real mode all quantities are real, so conj is a no-op.
            // Return as Complex64 to match the function signature.
            crate::julia_complex::divide(proj_ratio * Complex64::new(new_ip_real, 0.0), ip).conj()
        };
    }

    let mut new_pf = vec![Complex64::new(0.0, 0.0); n_qp_full];
    calculate_new_pf_m_two2_complex_flat(
        mi,
        spin_other,
        mj,
        spin,
        &mut new_pf,
        &my_ele_idx,
        &state.slater_matrix.slater_elm,
        state.slater_matrix.inv_m.as_slice(),
        state.slater_matrix.inv_m.qp_stride(),
        &state.slater_matrix.pf_m,
        0,
        n_qp_full,
        n_site,
        n_elec,
    );
    let new_ip = calculate_ip_complex(&new_pf, 0, n_qp_full, data);
    if C_KERNEL {
        crate::c_complex::divide(proj_ratio * new_ip, ip).conj()
    } else {
        crate::julia_complex::divide(proj_ratio * new_ip, ip).conj()
    }
}

/// Non-FSZ Slater-parameter derivative block (`SlaterElmDiff_fcmp!`).
///
/// `sr_opt_o` is the view starting at the first Slater parameter slot,
/// i.e. index `2 * (1 + n_proj)` of the full `SROptO` array. For every
/// unique orbital parameter `k`, this writes `O_re[k]` and `O_im[k]` as
/// adjacent complex slots, matching the upstream real/imag packed layout.
pub fn slater_elm_diff(
    sr_opt_o: &mut [Complex64],
    ip: Complex64,
    ele_idx: &[i64],
    data: &ExpertModeData,
    state: &VmcOptimizationState,
) {
    let mut scratch = crate::slater_derivative::SlaterDerivativeScratch::new();
    let mut timer = crate::c_timer::CTimer::<false>::new();
    crate::slater_derivative::slater_elm_diff_with_scratch_timed::<false>(
        sr_opt_o,
        ip,
        ele_idx,
        data,
        &state.slater_matrix,
        false,
        &mut scratch,
        &mut timer,
        None,
    )
    .expect("scalar Slater derivative requires no tensor backend");
}

pub(crate) fn spin_code(spin: Spin) -> u8 {
    match spin {
        Spin::Up => 0,
        Spin::Down => 1,
    }
}

/// OptTrans derivative components in sector order, using fixed QP weights.
/// Each sector writes the (value, i*value) pair of its real/imaginary
/// components, as in C v1.5.0 `calculateOptTransDiff` after the #370 fix.
pub fn opt_trans_diff(
    sr_opt_o: &mut [Complex64],
    ip: Complex64,
    data: &ExpertModeData,
    pf_m: &[Complex64],
) {
    let Some(weights) = data.qp_weights.as_ref() else {
        return;
    };
    let n_fix = weights.qp_fix_weight.len();
    if n_fix == 0 {
        return;
    }
    for sector in 0..data.count_opt_trans_parameters() {
        let mut acc = Complex64::new(0.0, 0.0);
        for (j, &weight) in weights.qp_fix_weight.iter().enumerate() {
            if let Some(&pf) = pf_m.get(sector * n_fix + j) {
                acc += weight * pf;
            }
        }
        let value = crate::julia_complex::divide(acc, ip);
        let real = 2 * sector;
        if real + 1 < sr_opt_o.len() {
            sr_opt_o[real] = value;
            sr_opt_o[real + 1] = Complex64::new(0.0, 1.0) * value;
        }
    }
}

/// FSZ one-body Green function for `<c†_{ri,s} c_{rj,t}> / <x>`.
#[allow(clippy::too_many_arguments)]
pub fn green_func1_fsz(
    ri: usize,
    rj: usize,
    spin_create: u8,
    spin_annihilate: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    ele_spn: &[i64],
) -> Complex64 {
    green_func1_fsz_impl::<false, false, false>(
        ri,
        rj,
        spin_create,
        spin_annihilate,
        ip,
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        ele_spn,
    )
}

/// Native C complex FSZ one-body kernel, including spin-changing hops.
///
/// Uses the supplied complex Pfaffians and inverses even for real Slater input.
/// The C FSZ source has no RBM factor; its supported projection uses real parts.
/// Panics if RBM terms are supplied, before evaluating any operator.
#[allow(clippy::too_many_arguments)]
pub fn green_func1_fsz_complex(
    ri: usize,
    rj: usize,
    spin_create: u8,
    spin_annihilate: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    ele_spn: &[i64],
) -> Complex64 {
    assert!(
        !data.has_rbm_terms(),
        "native C FSZ Green kernel does not support RBM"
    );
    green_func1_fsz_impl::<true, false, false>(
        ri,
        rj,
        spin_create,
        spin_annihilate,
        ip,
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        ele_spn,
    )
}

/// Native C real FSZ one-body kernel, including spin-changing hops.
///
/// Uses only real Slater, inverse and Pfaffian buffers and scalar arithmetic.
/// Panics if RBM terms are supplied, before evaluating any operator.
#[allow(clippy::too_many_arguments)]
pub fn green_func1_fsz_real(
    ri: usize,
    rj: usize,
    spin_create: u8,
    spin_annihilate: u8,
    ip: f64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    ele_spn: &[i64],
) -> f64 {
    assert!(
        !data.has_rbm_terms(),
        "native C FSZ Green kernel does not support RBM"
    );
    green_func1_fsz_impl::<true, true, false>(
        ri,
        rj,
        spin_create,
        spin_annihilate,
        Complex64::new(ip, 0.0),
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        ele_spn,
    )
    .re
}

#[allow(clippy::too_many_arguments)]
fn green_func1_fsz_impl<const C_KERNEL: bool, const C_REAL: bool, const PF_ONLY: bool>(
    ri: usize,
    rj: usize,
    spin_create: u8,
    spin_annihilate: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    ele_spn: &[i64],
) -> Complex64 {
    let n_site = data.modpara.nsite as usize;
    let n_elec = data.modpara.nelec as usize;
    let n_qp_full = if C_REAL {
        state.slater_matrix.pf_m_real.len()
    } else {
        state.slater_matrix.pf_m.len()
    };
    if !C_KERNEL && ip.norm() == 0.0 {
        return Complex64::new(0.0, 0.0);
    }
    let dst = ri + spin_create as usize * n_site;
    let src = rj + spin_annihilate as usize * n_site;
    if spin_create == spin_annihilate && ri == rj {
        return Complex64::new(ele_num[dst] as f64, 0.0);
    }
    if ele_num[dst] == 1 || ele_num[src] == 0 || !sector_allows_hop(data, ele_num, dst, src) {
        return Complex64::new(0.0, 0.0);
    }
    let mj = ele_cfg[src];
    if mj < 0 {
        return Complex64::new(0.0, 0.0);
    }
    let mj = mj as usize;
    let mut my_ele_idx = ele_idx.to_vec();
    let mut my_ele_spn = ele_spn.to_vec();
    let mut my_ele_num = ele_num.to_vec();
    let mut proj_new = vec![0_i64; ele_proj_cnt.len()];
    my_ele_idx[mj] = ri as i64;
    my_ele_spn[mj] = spin_create as i64;
    my_ele_num[src] = 0;
    my_ele_num[dst] = 1;

    let proj_ratio = if PF_ONLY || (!C_KERNEL && ri == rj && data.spinjastrow_params.is_empty()) {
        1.0
    } else {
        update_proj_cnt_fsz(
            rj as i64,
            ri as i64,
            spin_annihilate,
            spin_create,
            &mut proj_new,
            ele_proj_cnt,
            &my_ele_num,
            data,
        );
        let log_ratio = crate::sampling::projection::log_proj_ratio(&proj_new, ele_proj_cnt, data);
        if C_KERNEL {
            log_ratio.exp()
        } else {
            c_exp(log_ratio)
        }
    };

    if data.backflow.is_some() {
        // GreenFunc1BF_fsz2 changes the pairing of spectators as well.
        let z = crate::backflow::fsz::overlap(data, &my_ele_idx, &my_ele_num, &my_ele_spn);
        return crate::c_complex::divide(proj_ratio * z, ip).conj();
    }
    if C_REAL {
        let mut new_pf = vec![0.0; n_qp_full];
        calculate_new_pf_m2_fsz_real_flat(
            mj,
            spin_create,
            &mut new_pf,
            &my_ele_idx,
            &my_ele_spn,
            &state.slater_matrix.slater_elm_real,
            state.slater_matrix.inv_m_real.as_slice(),
            state.slater_matrix.inv_m_real.qp_stride(),
            &state.slater_matrix.pf_m_real,
            0,
            n_qp_full,
            n_site,
            n_elec,
        );
        return Complex64::new(
            proj_ratio * calculate_ip_real(&new_pf, 0, n_qp_full, data) / ip.re,
            0.0,
        );
    }
    let proj_ratio = if C_KERNEL {
        Complex64::new(proj_ratio, 0.0)
    } else {
        with_rbm_ratio(proj_ratio, &my_ele_num, ele_num, state, data)
    };
    let mut new_pf = vec![Complex64::new(0.0, 0.0); n_qp_full];
    calculate_new_pf_m2_fsz_complex_flat(
        mj,
        spin_create,
        &mut new_pf,
        &my_ele_idx,
        &my_ele_spn,
        &state.slater_matrix.slater_elm,
        state.slater_matrix.inv_m.as_slice(),
        state.slater_matrix.inv_m.qp_stride(),
        &state.slater_matrix.pf_m,
        0,
        n_qp_full,
        n_site,
        n_elec,
    );
    let numerator = proj_ratio * calculate_ip_complex(&new_pf, 0, n_qp_full, data);
    if C_KERNEL {
        crate::c_complex::divide(numerator, ip).conj()
    } else {
        crate::julia_complex::divide(numerator, ip).conj()
    }
}

/// FSZ local Hamiltonian, including general four-spin InterAll contributions.
pub fn calculate_local_energy_fsz(
    ip: Complex64,
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    ele_spn: &[i64],
) -> Complex64 {
    calculate_local_energy_fsz_timed(
        ip,
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        ele_spn,
        &mut CTimer::<false>::new(),
    )
}

/// Evaluate this kernel with call-site-specific section and diagnostic timers.
/// Direct callers must validate the state's declared mode before this
/// infallible numerical kernel; public runners do so collectively.
pub fn calculate_local_energy_fsz_timed<const TIMED: bool>(
    ip: Complex64,
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    ele_spn: &[i64],
    timer: &mut CTimer<TIMED>,
) -> Complex64 {
    if !data.has_rbm_terms() {
        // VMC_BF_MainCal_fsz uses CalculateHamiltonianBF_fsz and complex
        // Pfaffians even for real-valued parameters.
        return if state.all_complex || data.backflow.is_some() {
            fsz_energy::native_energy::<false, TIMED>(
                ip,
                data,
                state,
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
                ele_spn,
                timer,
            )
        } else {
            fsz_energy::native_energy::<true, TIMED>(
                ip,
                data,
                state,
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
                ele_spn,
                timer,
            )
        };
    }
    // Preserve the Julia RBM extension separately: upstream C FSZ has no RBM.
    timer.start(70);
    let mut e = calculate_hamiltonian_diagonal(ele_num, data);
    timer.stop(70);
    timer.start(71);
    for term in &data.transfer_terms {
        if term.site1 >= 0 && term.site2 >= 0 {
            let ri = term.site1 as usize;
            let rj = term.site2 as usize;
            if ri < data.modpara.nsite as usize && rj < data.modpara.nsite as usize {
                e += -term.value
                    * green_func1_fsz(
                        ri,
                        rj,
                        spin_code(term.spin1),
                        spin_code(term.spin2),
                        ip,
                        data,
                        state,
                        ele_idx,
                        ele_cfg,
                        ele_num,
                        ele_proj_cnt,
                        ele_spn,
                    );
            }
        }
    }
    timer.stop(71);
    timer.start(72);
    for term in &data.pair_hop_terms {
        let n_site = data.modpara.nsite;
        if !(0..n_site).contains(&term.site1) || !(0..n_site).contains(&term.site2) {
            continue;
        }
        let ri = term.site1 as usize;
        let rj = term.site2 as usize;
        e += term.value
            * green_func2_fsz(
                ri,
                rj,
                ri,
                rj,
                0,
                0,
                1,
                1,
                ip,
                data,
                state,
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
                ele_spn,
            );
    }
    if !data.exchange_terms.is_empty() && ip.norm() > 0.0 {
        let n_site = data.modpara.nsite as usize;
        for term in &data.exchange_terms {
            let ri = term.site1;
            let rj = term.site2;
            if ri < 0 || rj < 0 || (ri as usize) >= n_site || (rj as usize) >= n_site {
                continue;
            }
            let g01 = green_func2_fsz(
                ri as usize,
                rj as usize,
                rj as usize,
                ri as usize,
                0,
                0,
                1,
                1,
                ip,
                data,
                state,
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
                ele_spn,
            );
            let g10 = green_func2_fsz(
                ri as usize,
                rj as usize,
                rj as usize,
                ri as usize,
                1,
                1,
                0,
                0,
                ip,
                data,
                state,
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
                ele_spn,
            );
            e += term.value * (g01 + g10);
        }
    }
    for term in &data.inter_all_terms {
        let sites = [term.site0, term.site1, term.site2, term.site3];
        if sites
            .iter()
            .any(|&site| site < 0 || site >= data.modpara.nsite)
        {
            continue;
        }
        let spins = [term.spin0, term.spin1, term.spin2, term.spin3];
        assert!(
            spins.iter().all(|spin| (0..=1).contains(spin)),
            "invalid InterAll spin index"
        );
        e += term.value
            * green_func2_fsz(
                sites[0] as usize,
                sites[1] as usize,
                sites[2] as usize,
                sites[3] as usize,
                spins[0] as u8,
                spins[1] as u8,
                spins[2] as u8,
                spins[3] as u8,
                ip,
                data,
                state,
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
                ele_spn,
            );
    }
    NodalContext {
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        ip,
    }
    .add_n_body_energy(&mut e, Some(ele_spn));
    timer.stop(72);
    e
}

/// Non-FSZ 1-body Green function `<c†_{ri,spin} c_{rj,spin}> / <Ψ|x>`.
///
/// Mirrors `green_func1` from `MVMCOptimizers.jl/src/vmc_main_cal.jl`
/// for the non-FSZ (i_flg_orbital_general == 0) path. The calculation
/// applies to same-spin hops (spin_create == spin_annihilate); for
/// different-spin Transfer terms (spin-flip hops) in a non-FSZ basis the
/// electron-block layout is incompatible, so this function returns 0 —
/// only the FSZ path handles those.
///
/// Return value: `conj((proj_ratio * ip_new) / ip_old)`, matching the
/// `green_func1` upstream convention used by the Transfer accumulator.
#[allow(clippy::too_many_arguments)]
pub fn green_func1(
    ri: usize,
    rj: usize,
    spin_create: u8,
    spin_annihilate: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
) -> Complex64 {
    let mut scratch = GreenScratch::default();
    green_func1_impl::<false, false, false>(
        ri,
        rj,
        spin_create,
        spin_annihilate,
        ip,
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        &mut scratch,
        &mut CTimer::<false>::new(),
    )
}

fn transfer_cache_signature(data: &ExpertModeData, all_complex: bool) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    let mut mix = |value: u64| {
        hash ^= value;
        hash = hash.wrapping_mul(0x100000001b3);
    };
    mix(data.modpara.nsite as u64);
    mix(data.modpara.nelec as u64);
    mix(u64::from(all_complex));
    for term in &data.transfer_terms {
        mix(term.site1 as u64);
        mix(term.site2 as u64);
        mix(term.spin1.as_code() as u64);
        mix(term.spin2.as_code() as u64);
        mix(term.value.re.to_bits());
        mix(term.value.im.to_bits());
    }
    for term in &data.gutzwiller_terms {
        mix(term.value.re.to_bits());
        mix(term.value.im.to_bits());
    }
    for term in &data.jastrow_terms {
        mix(term.value.re.to_bits());
        mix(term.value.im.to_bits());
    }
    mix(data.rbm_params.len() as u64);
    for value in &data.rbm_params {
        mix(value.re.to_bits());
        mix(value.im.to_bits());
    }
    mix(u64::from(data.has_rbm_terms()));
    mix(data.gutzwiller_idx.len() as u64);
    mix(data.n_gutzwiller_idx as u64);
    for &index in &data.gutzwiller_idx {
        mix(index as u64);
    }
    mix(data.jastrow_idx.size() as u64);
    mix(data.n_jastrow_idx as u64);
    mix(data.spinjastrow_params.len() as u64);
    for row in data.jastrow_idx.rows() {
        mix(row.len() as u64);
        for &index in row {
            mix(index as u64);
        }
    }
    mix(data.doublon_holon_2site_indices.len() as u64);
    for table in &data.doublon_holon_2site_indices {
        mix(table.neighbors.len() as u64);
        for row in &table.neighbors {
            for &site in row {
                mix(site as u64);
            }
        }
    }
    mix(data.doublon_holon_2site_params.len() as u64);
    mix(data.doublon_holon_4site_indices.len() as u64);
    for table in &data.doublon_holon_4site_indices {
        mix(table.neighbors.len() as u64);
        for row in &table.neighbors {
            for &site in row {
                mix(site as u64);
            }
        }
    }
    mix(data.doublon_holon_4site_params.len() as u64);
    hash
}

pub(crate) fn refresh_transfer_cache(data: &ExpertModeData, state: &mut VmcOptimizationState) {
    let signature = transfer_cache_signature(data, state.all_complex);
    if state.transfer_cache.signature == signature {
        return;
    }
    // RBM requires the generic Green kernel. Both paths accumulate terms
    // directly into the diagonal energy in serial C order.
    let all_real = !data.has_rbm_terms()
        && !state.all_complex
        && data.transfer_terms.iter().all(|term| term.value.im == 0.0);
    let n_site = data.modpara.nsite.max(0) as usize;
    let direct_projection_eligible = !data.has_rbm_terms()
        && data.spinjastrow_params.is_empty()
        && data.doublon_holon_2site_indices.is_empty()
        && data.doublon_holon_2site_params.is_empty()
        && data.doublon_holon_4site_indices.is_empty()
        && data.doublon_holon_4site_params.is_empty()
        && (data.n_gutzwiller_idx == 0 || data.gutzwiller_idx.len() >= n_site)
        && (data.n_jastrow_idx == 0 || data.jastrow_idx.size() >= n_site);
    state.transfer_cache.terms = data
        .transfer_terms
        .iter()
        .filter_map(|term| {
            if term.site1 < 0
                || term.site2 < 0
                || term.site1 as usize >= n_site
                || term.site2 as usize >= n_site
            {
                return None;
            }
            Some(crate::state::TransferTermMetadata {
                site1: term.site1 as usize,
                site2: term.site2 as usize,
                spin1: term.spin1.as_code(),
                spin2: term.spin2.as_code(),
                value: term.value,
            })
        })
        .collect();
    state.transfer_cache.signature = signature;
    state.transfer_cache.all_real = all_real;
    state.transfer_cache.direct_projection_eligible = direct_projection_eligible;
    state.transfer_cache.direct_tables = if direct_projection_eligible {
        build_direct_projection_tables(data)
    } else {
        None
    };
}

/// Flatten the Gutzwiller and Jastrow lookups of the direct projection ratio, or
/// `None` when the indices are inconsistent (the generic ratio is used then).
fn build_direct_projection_tables(
    data: &ExpertModeData,
) -> Option<crate::state::DirectProjectionTables> {
    let n = data.modpara.nsite as usize;
    let ng = data.n_gutzwiller_idx.max(0) as usize;
    let nj = data.n_jastrow_idx.max(0) as usize;
    if data.has_rbm_terms()
        || !data.spinjastrow_params.is_empty()
        || !data.doublon_holon_2site_indices.is_empty()
        || !data.doublon_holon_2site_params.is_empty()
        || !data.doublon_holon_4site_indices.is_empty()
        || !data.doublon_holon_4site_params.is_empty()
        || (ng == 0 && !data.gutzwiller_terms.is_empty())
        || (nj == 0 && !data.jastrow_terms.is_empty())
        || ng > data.gutzwiller_terms.len()
        || nj > data.jastrow_terms.len()
        || (ng > 0 && data.gutzwiller_idx.len() < n)
        || (nj > 0 && data.jastrow_idx.size() < n)
    {
        return None;
    }
    let gutzwiller = (0..n)
        .map(|site| {
            if ng == 0 {
                return 0.0;
            }
            let index = data.gutzwiller_idx[site];
            if index < 0 || index as usize >= ng {
                0.0
            } else {
                data.gutzwiller_terms[index as usize].value.re
            }
        })
        .collect();
    let mut jastrow = vec![0.0; n * n];
    if nj > 0 {
        for col in 0..n {
            for row in 0..n {
                if row == col {
                    continue;
                }
                let index = data.jastrow_idx[(row.min(col), row.max(col))];
                if index >= 0 && (index as usize) < nj {
                    jastrow[row + n * col] = data.jastrow_terms[index as usize].value.re;
                }
            }
        }
    }
    Some(crate::state::DirectProjectionTables {
        n_site: n,
        gutzwiller,
        jastrow,
    })
}

// The cached real Transfer path evaluates the moved configuration directly.
// Its Jastrow subtraction must precede multiplication by the site charge.
fn calh1_direct_projection_ratio(
    source: usize,
    dest: usize,
    ele_num: &[i64],
    tables: &crate::state::DirectProjectionTables,
) -> f64 {
    let n = tables.n_site;
    let charge = |site: usize| ele_num[site] + ele_num[n + site] - 1;
    let (col_dest, col_source) = (
        &tables.jastrow[dest * n..(dest + 1) * n],
        &tables.jastrow[source * n..(source + 1) * n],
    );
    let mut z = 0.0;
    z -= tables.gutzwiller[source] * (ele_num[source] + ele_num[n + source]) as f64;
    z += tables.gutzwiller[dest] * (ele_num[dest] * ele_num[n + dest]) as f64;
    z += col_source[dest] * (charge(source) - charge(dest) + 1) as f64;
    for site in 0..n {
        if site != source && site != dest {
            z += (col_dest[site] - col_source[site]) * charge(site) as f64;
        }
    }
    c_exp(z)
}

/// [`calh1_direct_projection_ratio`] for the hop of one electron of `spin` from `source`
/// to `dest`, evaluated on the unmoved occupations (`ele_num` is not copied): only the
/// two touched `(site, spin)` entries differ, and only the source/dest terms read them.
pub(crate) fn calh1_direct_projection_ratio_moved(
    source: usize,
    dest: usize,
    spin: usize,
    ele_num: &[i64],
    tables: &crate::state::DirectProjectionTables,
) -> f64 {
    let n = tables.n_site;
    let (src_slot, dst_slot) = (source + spin * n, dest + spin * n);
    let occ = |slot: usize| {
        if slot == src_slot {
            0
        } else if slot == dst_slot {
            1
        } else {
            ele_num[slot]
        }
    };
    let charge_moved = |site: usize| occ(site) + occ(n + site) - 1;
    let charge = |site: usize| ele_num[site] + ele_num[n + site] - 1;
    let (col_dest, col_source) = (
        &tables.jastrow[dest * n..(dest + 1) * n],
        &tables.jastrow[source * n..(source + 1) * n],
    );
    let mut z = 0.0;
    z -= tables.gutzwiller[source] * (occ(source) + occ(n + source)) as f64;
    z += tables.gutzwiller[dest] * (occ(dest) * occ(n + dest)) as f64;
    z += col_source[dest] * (charge_moved(source) - charge_moved(dest) + 1) as f64;
    for site in 0..n {
        if site != source && site != dest {
            z += (col_dest[site] - col_source[site]) * charge(site) as f64;
        }
    }
    c_exp(z)
}

/// Serial real CalHamiltonian1 transfer section (Julia's CalH1 fast path, diagnostics
/// 925/926/929/935/936): the per-term `green_func1` real kernel without its scratch
/// copies, with the direct projection ratio and the fused `PfM2 + IP` kernel. Returns the
/// updated real energy with transfers folded into the diagonal in serial C
/// order. Requires `calh1_fast_path_available`.
#[allow(clippy::too_many_arguments)]
fn calh1_real_fast<const TIMED: bool>(
    mut energy: f64,
    ip: f64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_cfg: &[i64],
    ele_idx: &[i64],
    ele_num: &[i64],
    observed: &crate::threading::KernelObservation,
    timer: &mut CTimer<TIMED>,
) -> f64 {
    let diag = timer.diagnostics.calham1;
    timer.start_diag(925, diag);
    let n_site = data.modpara.nsite as usize;
    let n_elec = data.modpara.nelec as usize;
    let inv_stride = state.slater_matrix.inv_m_real.qp_stride();
    let tables = state
        .transfer_cache
        .direct_tables
        .as_ref()
        .expect("checked by calh1_fast_path_available");
    let weights: &[Complex64] = data
        .qp_weights
        .as_ref()
        .map_or(&[], |weights| &weights.qp_full_weight);
    let sm = &state.slater_matrix;
    timer.stop_diag(925, diag);
    timer.start_diag(926, diag);
    for term in &state.transfer_cache.terms {
        let _entry = observed.enter_item();
        let (ri, rj) = (term.site1, term.site2);
        let (spin_create, spin_annihilate) = (term.spin1, term.spin2);
        let dst = ri + spin_create as usize * n_site;
        let src = rj + spin_annihilate as usize * n_site;
        let g1 = if spin_create == spin_annihilate && ri == rj {
            ele_num[src] as f64
        } else if spin_create != spin_annihilate
            || ele_num[dst] == 1
            || ele_num[src] == 0
            || ele_cfg[src] < 0
            || !sector_allows_hop(data, ele_num, dst, src)
        {
            0.0
        } else {
            let mj = ele_cfg[src] as usize;
            let msj = mj + spin_annihilate as usize * n_elec;
            timer.start_diag(935, diag);
            let proj_ratio = calh1_direct_projection_ratio_moved(
                rj,
                ri,
                spin_annihilate as usize,
                ele_num,
                tables,
            );
            timer.stop_diag(935, diag);
            timer.start_diag(936, diag);
            let new_ip = calculate_new_pf_m2_ip_real_flat(
                mj,
                spin_annihilate,
                (msj, ri as i64),
                ele_idx,
                &sm.slater_elm_real,
                sm.inv_m_real.as_slice(),
                inv_stride,
                &sm.pf_m_real,
                weights,
                n_site,
                n_elec,
            );
            timer.stop_diag(936, diag);
            proj_ratio * new_ip / ip
        };
        energy -= term.value.re * g1;
    }
    timer.stop_diag(926, diag);
    energy
}

/// The serial CalH1 fast path applies to the real main calculation without RBM, with the
/// direct projection tables built and one real Pfaffian per full QP. Shared with the
/// tenferro measurement stage (issue #518), which evaluates the same fast path with the
/// `new_ip` ratios formulated as tensor contractions.
pub(crate) fn calh1_fast_path_available(state: &VmcOptimizationState) -> bool {
    state.transfer_cache.all_real
        && !state.all_complex
        && state.transfer_cache.direct_projection_eligible
        && state.transfer_cache.direct_tables.is_some()
        && !state.slater_matrix.pf_m_real.is_empty()
        && state.slater_matrix.pf_m_real.len() == state.slater_matrix.pf_m.len()
}

/// Scratch-free real Green ratio for an independent Transfer term. Uses the
/// same projection and PfM2/IP operations as the serial fast path; the caller
/// still folds term contributions in input order.
fn calh1_real_fast_green(
    index: usize,
    ip: f64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_cfg: &[i64],
    ele_idx: &[i64],
    ele_num: &[i64],
) -> f64 {
    let n_site = data.modpara.nsite as usize;
    let n_elec = data.modpara.nelec as usize;
    let term = &state.transfer_cache.terms[index];
    let (ri, rj) = (term.site1, term.site2);
    let (spin_create, spin_annihilate) = (term.spin1, term.spin2);
    let dst = ri + spin_create as usize * n_site;
    let src = rj + spin_annihilate as usize * n_site;
    if spin_create == spin_annihilate && ri == rj {
        return ele_num[src] as f64;
    }
    if spin_create != spin_annihilate
        || ele_num[dst] == 1
        || ele_num[src] == 0
        || ele_cfg[src] < 0
        || !sector_allows_hop(data, ele_num, dst, src)
    {
        return 0.0;
    }
    let mj = ele_cfg[src] as usize;
    let msj = mj + spin_annihilate as usize * n_elec;
    let tables = state
        .transfer_cache
        .direct_tables
        .as_ref()
        .expect("eligible real transfer");
    let proj_ratio =
        calh1_direct_projection_ratio_moved(rj, ri, spin_annihilate as usize, ele_num, tables);
    let weights = data
        .qp_weights
        .as_ref()
        .map_or(&[][..], |w| w.qp_full_weight.as_slice());
    let sm = &state.slater_matrix;
    let new_ip = calculate_new_pf_m2_ip_real_flat(
        mj,
        spin_annihilate,
        (msj, ri as i64),
        ele_idx,
        &sm.slater_elm_real,
        sm.inv_m_real.as_slice(),
        sm.inv_m_real.qp_stride(),
        &sm.pf_m_real,
        weights,
        n_site,
        n_elec,
    );
    proj_ratio * new_ip / ip
}

/// Evaluate Transfer's main-calculation one-body kernel with section timers.
/// Real mode follows its direct-projection and real-quotient arithmetic.
pub fn green_func1_timed<const TIMED: bool>(
    ri: usize,
    rj: usize,
    spin_create: u8,
    spin_annihilate: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    timer: &mut CTimer<TIMED>,
) -> Complex64 {
    let mut scratch = GreenScratch::default();
    green_func1_timed_with_scratch(
        ri,
        rj,
        spin_create,
        spin_annihilate,
        ip,
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        &mut scratch,
        timer,
    )
}

pub(crate) fn green_func1_timed_with_scratch<const TIMED: bool>(
    ri: usize,
    rj: usize,
    spin_create: u8,
    spin_annihilate: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    scratch: &mut GreenScratch,
    timer: &mut CTimer<TIMED>,
) -> Complex64 {
    green_func1_impl::<TIMED, true, false>(
        ri,
        rj,
        spin_create,
        spin_annihilate,
        ip,
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        scratch,
        timer,
    )
}

// C locgrn_real.c and locgrn.c divide the full Transfer numerator by ip,
// including the RBM factor. In real mode a rounded reciprocal followed by
// multiplication can leave a spurious residual in a cancelling local energy.
fn green_func1_impl<const TIMED: bool, const TRANSFER: bool, const C_KERNEL: bool>(
    ri: usize,
    rj: usize,
    spin_create: u8,
    spin_annihilate: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    scratch: &mut GreenScratch,
    timer: &mut CTimer<TIMED>,
) -> Complex64 {
    let diag = timer.diagnostics.calham1 && !state.all_complex;
    timer.start_diag(927, diag);
    let n_site = data.modpara.nsite as usize;
    let n_elec = data.modpara.nelec as usize;
    let n_qp_full = state.slater_matrix.pf_m.len();

    if ip.norm() == 0.0 {
        timer.stop_diag(927, diag);
        return Complex64::new(0.0, 0.0);
    }

    let dst = ri + spin_create as usize * n_site;
    let src = rj + spin_annihilate as usize * n_site;

    // Diagonal: <n_{ri,spin}>
    if spin_create == spin_annihilate && ri == rj {
        timer.stop_diag(927, diag);
        return Complex64::new(ele_num[src] as f64, 0.0);
    }

    // Spin-flip hops are not representable in the non-FSZ block layout.
    if spin_create != spin_annihilate {
        timer.stop_diag(927, diag);
        return Complex64::new(0.0, 0.0);
    }

    // Destination must be empty; source must be occupied.
    if ele_num[dst] == 1 || ele_num[src] == 0 || !sector_allows_hop(data, ele_num, dst, src) {
        timer.stop_diag(927, diag);
        return Complex64::new(0.0, 0.0);
    }

    // Find which electron (index within spin block) sits at rj.
    let mj_raw = ele_cfg[src];
    if mj_raw < 0 {
        timer.stop_diag(927, diag);
        return Complex64::new(0.0, 0.0);
    }
    let mj = mj_raw as usize;
    let msj = mj + spin_annihilate as usize * n_elec; // full index in ele_idx

    // Build proposed electron configuration: move electron msj from rj → ri.
    scratch.ele_idx.clear();
    scratch.ele_idx.extend_from_slice(ele_idx);
    scratch.ele_num.clear();
    scratch.ele_num.extend_from_slice(ele_num);
    scratch.ele_idx[msj] = ri as i64;
    scratch.ele_num[dst] = 1;
    scratch.ele_num[src] = 0;

    timer.stop_diag(927, diag);
    let n_proj = ele_proj_cnt.len();
    // The direct projection ratio reads the moved occupations only, so the
    // projection-count update below is needed just for the generic ratio.
    let direct_tables = if TRANSFER && !state.all_complex {
        state
            .transfer_cache
            .direct_tables
            .as_ref()
            .filter(|_| state.transfer_cache.direct_projection_eligible)
    } else {
        None
    };
    timer.start_diag(922, diag);
    let direct_ratio =
        direct_tables.map(|tables| calh1_direct_projection_ratio(rj, ri, &scratch.ele_num, tables));
    timer.stop_diag(922, diag);
    timer.start_diag(921, diag);
    if direct_ratio.is_none() || !scratch.skip_unused_proj {
        // Update projection counts for the hop rj -> ri (same spin).
        scratch.proj_new.resize(n_proj, 0);
        scratch.proj_new.fill(0);
        update_proj_cnt(
            rj as i64,
            ri as i64,
            spin_create,
            &mut scratch.proj_new,
            ele_proj_cnt,
            &scratch.ele_num,
            data,
        );
    }
    timer.stop_diag(921, diag);
    timer.start_diag(922, diag);
    let proj_ratio = if let Some(ratio) = direct_ratio {
        ratio
    } else if C_KERNEL {
        crate::sampling::projection::log_proj_ratio(&scratch.proj_new, ele_proj_cnt, data).exp()
    } else if n_proj > 0 {
        c_exp(crate::sampling::projection::log_proj_ratio(
            &scratch.proj_new,
            ele_proj_cnt,
            data,
        ))
    } else {
        1.0
    };

    // Include the RBM correction of the candidate configuration.
    let proj_ratio = with_rbm_hops(
        proj_ratio,
        ele_num,
        data,
        state,
        &[(rj, ri, spin_create)],
        &mut scratch.rbm_new,
    );
    timer.stop_diag(922, diag);
    if data.backflow.is_some() {
        let new_ip =
            crate::backflow::overlap(data, &scratch.ele_idx, &scratch.ele_num, state.all_complex);
        return crate::c_complex::divide(proj_ratio * new_ip, ip).conj();
    }
    if !state.slater_matrix.pf_m_real.is_empty() {
        scratch.new_pf_real.resize(n_qp_full, 0.0);
        scratch.new_pf_real.fill(0.0);
        timer.start_diag(923, diag);
        calculate_new_pf_m2_real_flat(
            mj,
            spin_annihilate,
            &mut scratch.new_pf_real,
            &scratch.ele_idx,
            &state.slater_matrix.slater_elm_real,
            state.slater_matrix.inv_m_real.as_slice(),
            state.slater_matrix.inv_m_real.qp_stride(),
            &state.slater_matrix.pf_m_real,
            0,
            n_qp_full,
            n_site,
            n_elec,
        );
        timer.stop_diag(923, diag);
        timer.start_diag(924, diag);
        let new_ip = calculate_ip_real(&scratch.new_pf_real, 0, n_qp_full, data);
        timer.stop_diag(924, diag);
        return if C_KERNEL || TRANSFER {
            Complex64::new(proj_ratio.re * new_ip / ip.re, 0.0)
        } else {
            crate::julia_complex::divide(proj_ratio * Complex64::new(new_ip, 0.0), ip).conj()
        };
    }
    scratch
        .new_pf_complex
        .resize(n_qp_full, Complex64::new(0.0, 0.0));
    scratch.new_pf_complex.fill(Complex64::new(0.0, 0.0));
    calculate_new_pf_m2_complex_flat(
        mj,
        spin_annihilate,
        &mut scratch.new_pf_complex,
        &scratch.ele_idx,
        &state.slater_matrix.slater_elm,
        state.slater_matrix.inv_m.as_slice(),
        state.slater_matrix.inv_m.qp_stride(),
        &state.slater_matrix.pf_m,
        0,
        n_qp_full,
        n_site,
        n_elec,
    );
    let new_ip = calculate_ip_complex(&scratch.new_pf_complex, 0, n_qp_full, data);
    if C_KERNEL || TRANSFER {
        crate::c_complex::divide(proj_ratio * new_ip, ip).conj()
    } else {
        crate::julia_complex::divide(proj_ratio * new_ip, ip).conj()
    }
}

/// Compute the local energy for a given sample. Non-FSZ path:
/// diagonal contributions (CoulombIntra / CoulombInter / Hund),
/// 1-body Transfer (kinetic hopping via `green_func1`),
/// and PairHop, Exchange and InterAll via general two-body Green ratios.
/// Direct callers must first use `state.validate_declared_mode(data)`.
pub fn calculate_local_energy(
    ip: Complex64,
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
) -> Complex64 {
    calculate_local_energy_timed(
        ip,
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        &mut CTimer::<false>::new(),
    )
}

/// Calculate the second Lanczos Hamiltonian moment for diagonal and transfer
/// terms. The moved configuration is evaluated with the same local-energy
/// kernel as the original sample, preserving the Julia operator order.
/// PairHop, Exchange and InterAll use sequential two-body moves;
/// FSZ callers remain outside this helper.
type LanczosMovedConfig = (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>);

type LanczosMovedTerm = (Complex64, LanczosMovedConfig);

fn lanczos_apply_one_body(
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    create_site: usize,
    annihilate_site: usize,
    spin: u8,
    data: &ExpertModeData,
) -> Option<LanczosMovedConfig> {
    let n_site = data.modpara.nsite.max(0) as usize;
    let n_elec = data.modpara.nelec.max(0) as usize;
    if create_site >= n_site
        || annihilate_site >= n_site
        || spin > 1
        || ele_num.len() < 2 * n_site
        || ele_cfg.len() < 2 * n_site
        || ele_idx.len() < 2 * n_elec
    {
        return None;
    }
    let dst = create_site + spin as usize * n_site;
    let src = annihilate_site + spin as usize * n_site;
    if create_site == annihilate_site {
        return (ele_num[dst] == 1).then(|| {
            (
                ele_idx.to_vec(),
                ele_cfg.to_vec(),
                ele_num.to_vec(),
                ele_proj_cnt.to_vec(),
            )
        });
    }
    if ele_num[dst] == 1 || ele_num[src] == 0 {
        return None;
    }
    let electron = usize::try_from(ele_cfg[src]).ok()?;
    if electron >= n_elec {
        return None;
    }
    let mut moved_idx = ele_idx.to_vec();
    let mut moved_cfg = ele_cfg.to_vec();
    let mut moved_num = ele_num.to_vec();
    let mut moved_proj = ele_proj_cnt.to_vec();
    moved_idx[electron + spin as usize * n_elec] = create_site as i64;
    moved_cfg[src] = -1;
    moved_cfg[dst] = electron as i64;
    moved_num[src] = 0;
    moved_num[dst] = 1;
    crate::sampling::projection::make_proj_cnt(&mut moved_proj, &moved_num, data);
    Some((moved_idx, moved_cfg, moved_num, moved_proj))
}

fn lanczos_apply_one_body_terms(
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    create_site: usize,
    annihilate_site: usize,
    spin: u8,
    data: &ExpertModeData,
) -> Vec<LanczosMovedTerm> {
    lanczos_apply_one_body(
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        create_site,
        annihilate_site,
        spin,
        data,
    )
    .into_iter()
    .map(|moved| (Complex64::new(1.0, 0.0), moved))
    .collect()
}

fn lanczos_apply_pair_hop(
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    destination: usize,
    source: usize,
    data: &ExpertModeData,
) -> Option<LanczosMovedConfig> {
    lanczos_apply_two_body(
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        destination,
        source,
        destination,
        source,
        0,
        1,
        data,
    )
}

fn lanczos_apply_two_body(
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    first_create: usize,
    first_annihilate: usize,
    second_create: usize,
    second_annihilate: usize,
    first_spin: u8,
    second_spin: u8,
    data: &ExpertModeData,
) -> Option<LanczosMovedConfig> {
    lanczos_apply_two_body_terms(
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        first_create,
        first_annihilate,
        second_create,
        second_annihilate,
        first_spin,
        second_spin,
        data,
    )
    .into_iter()
    .next()
    .map(|(_, moved)| moved)
}

/// Apply `c†_{ri,s} c_{rj,s} c†_{rk,t} c_{rl,t}` in Julia's operator order.
/// The special coincident-index branches preserve the fermionic signs and
/// diagonal coefficients used by `_lanczos_apply_two_body`.
fn lanczos_apply_two_body_terms(
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    first_create: usize,
    first_annihilate: usize,
    second_create: usize,
    second_annihilate: usize,
    first_spin: u8,
    second_spin: u8,
    data: &ExpertModeData,
) -> Vec<LanczosMovedTerm> {
    let n_site = data.modpara.nsite.max(0) as usize;
    if first_spin > 1
        || second_spin > 1
        || [
            first_create,
            first_annihilate,
            second_create,
            second_annihilate,
        ]
        .iter()
        .any(|&site| site >= n_site)
    {
        return Vec::new();
    }
    let first_dst = first_create + first_spin as usize * n_site;
    let first_src = first_annihilate + first_spin as usize * n_site;
    let second_dst = second_create + second_spin as usize * n_site;
    let second_src = second_annihilate + second_spin as usize * n_site;
    let occupied = |site: usize| ele_num.get(site).copied().unwrap_or(0) == 1;
    let empty = |site: usize| ele_num.get(site).copied().unwrap_or(0) == 0;
    let same = || {
        vec![(
            Complex64::new(1.0, 0.0),
            (
                ele_idx.to_vec(),
                ele_cfg.to_vec(),
                ele_num.to_vec(),
                ele_proj_cnt.to_vec(),
            ),
        )]
    };
    let one = |create: usize,
               annihilate: usize,
               spin: u8,
               idx: &[i64],
               cfg: &[i64],
               num: &[i64],
               proj: &[i64]| {
        lanczos_apply_one_body_terms(idx, cfg, num, proj, create, annihilate, spin, data)
    };
    if first_spin == second_spin {
        if second_create == second_annihilate {
            if empty(second_dst) {
                return Vec::new();
            }
            if first_create == first_annihilate {
                return if occupied(first_dst) {
                    same()
                } else {
                    Vec::new()
                };
            }
            return one(
                first_create,
                first_annihilate,
                first_spin,
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
            );
        }
        if first_create == first_annihilate {
            if empty(first_dst) {
                return Vec::new();
            }
            return one(
                second_create,
                second_annihilate,
                second_spin,
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
            );
        }
        if first_annihilate == second_annihilate
            || first_create == second_annihilate
            || first_create == second_create
        {
            return Vec::new();
        }
        if occupied(first_dst) || empty(first_src) || occupied(second_dst) || empty(second_src) {
            return Vec::new();
        }
        let mut result = Vec::new();
        for (coef2, (idx, cfg, num, proj)) in one(
            second_create,
            second_annihilate,
            second_spin,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
        ) {
            for (coef1, moved) in one(
                first_create,
                first_annihilate,
                first_spin,
                &idx,
                &cfg,
                &num,
                &proj,
            ) {
                result.push((coef1 * coef2, moved));
            }
        }
        return result;
    }

    if second_create == second_annihilate {
        if empty(second_dst) {
            return Vec::new();
        }
        if first_create == first_annihilate {
            return if occupied(first_dst) {
                same()
            } else {
                Vec::new()
            };
        }
        return one(
            first_create,
            first_annihilate,
            first_spin,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
        );
    }
    if first_create == first_annihilate {
        if empty(first_dst) {
            return Vec::new();
        }
        return one(
            second_create,
            second_annihilate,
            second_spin,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
        );
    }
    if occupied(first_dst) || empty(first_src) || occupied(second_dst) || empty(second_src) {
        return Vec::new();
    }
    let mut result = Vec::new();
    for (coef2, (idx, cfg, num, proj)) in one(
        second_create,
        second_annihilate,
        second_spin,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
    ) {
        for (coef1, moved) in one(
            first_create,
            first_annihilate,
            first_spin,
            &idx,
            &cfg,
            &num,
            &proj,
        ) {
            result.push((coef1 * coef2, moved));
        }
    }
    result
}

/// Per-task evaluation state for the pooled Lanczos Green terms: the Slater matrices and
/// Transfer cache the local energy reads, with every other buffer left empty.
fn lanczos_task_state(
    state: &VmcOptimizationState,
    n_site: usize,
    n_elec: usize,
) -> VmcOptimizationState {
    let mut task =
        VmcOptimizationState::zeros(n_site, n_elec, 0, 0, 0, 0, state.all_complex, false);
    task.slater_matrix = state.slater_matrix.clone();
    task.transfer_cache = state.transfer_cache.clone();
    task
}

/// Bring the Slater tables of `task` from the sample configuration `ele_idx` to `moved_idx`
/// the way C's `calHCA1`/`calHCACA1` do: a rank-one `UpdateMAll` for one moved electron and
/// the rank-two `UpdateMAllTwo` (electron `ml` of spin `second_spin` first, then `mj`) for two,
/// instead of a full Pfaffian and inverse recomputation per moved configuration. The caller
/// restores the tables afterwards (C's `copyMAll`). A configuration that differs in anything
/// else (more electrons, or two electrons of the same spin) falls back to the full
/// recomputation.
fn lanczos_move_tables(
    task: &mut VmcOptimizationState,
    ele_idx: &[i64],
    moved_idx: &[i64],
    second_spin: u8,
    all_complex: bool,
    n_site: usize,
    n_elec: usize,
    n_qp_full: usize,
    pool: &crate::state::ThreadedPfaPackWorkspace,
) -> bool {
    use crate::sampling::updates::{
        update_m_all_complex_flat, update_m_all_real_flat, update_m_all_two_complex_flat,
        update_m_all_two_real_flat,
    };
    let diffs: Vec<usize> = (0..ele_idx.len())
        .filter(|&slot| ele_idx[slot] != moved_idx[slot])
        .collect();
    let split = |slot: usize| (slot % n_elec, (slot / n_elec) as u8);
    let slater = &mut task.slater_matrix;
    let stride = if all_complex {
        slater.inv_m.qp_stride()
    } else {
        slater.inv_m_real.qp_stride()
    };
    match diffs.as_slice() {
        [] => true,
        &[slot] => {
            let (ma, spin) = split(slot);
            if all_complex {
                update_m_all_complex_flat(
                    ma,
                    spin,
                    moved_idx,
                    &slater.slater_elm,
                    slater.inv_m.as_mut_slice(),
                    stride,
                    &mut slater.pf_m,
                    0,
                    n_qp_full,
                    n_site,
                    n_elec,
                );
            } else {
                update_m_all_real_flat(
                    ma,
                    spin,
                    moved_idx,
                    &slater.slater_elm_real,
                    slater.inv_m_real.as_mut_slice(),
                    stride,
                    &mut slater.pf_m_real,
                    0,
                    n_qp_full,
                    n_site,
                    n_elec,
                );
            }
            true
        }
        &[first, second] if split(first).1 != split(second).1 => {
            let (l_slot, j_slot) = if split(first).1 == second_spin {
                (first, second)
            } else {
                (second, first)
            };
            let (ml, sk) = split(l_slot);
            let (mj, si) = split(j_slot);
            let rl = ele_idx[l_slot] as usize;
            let rj = ele_idx[j_slot] as usize;
            if all_complex {
                update_m_all_two_complex_flat(
                    ml,
                    sk,
                    mj,
                    si,
                    rl,
                    rj,
                    moved_idx,
                    &slater.slater_elm,
                    slater.inv_m.as_mut_slice(),
                    stride,
                    &mut slater.pf_m,
                    0,
                    n_qp_full,
                    n_site,
                    n_elec,
                );
            } else {
                update_m_all_two_real_flat(
                    ml,
                    sk,
                    mj,
                    si,
                    rl,
                    rj,
                    moved_idx,
                    &slater.slater_elm_real,
                    slater.inv_m_real.as_mut_slice(),
                    stride,
                    &mut slater.pf_m_real,
                    0,
                    n_qp_full,
                    n_site,
                    n_elec,
                );
            }
            true
        }
        _ => {
            if all_complex {
                crate::pfaffian::calc_m_all_complex_c_compat(
                    moved_idx,
                    &slater.slater_elm,
                    &mut slater.inv_m,
                    &mut slater.pf_m,
                    0,
                    n_qp_full,
                    n_site,
                    n_elec,
                    pool,
                )
                .is_ok()
            } else {
                crate::pfaffian::calc_m_all_real(
                    moved_idx,
                    &slater.slater_elm_real,
                    &mut slater.inv_m_real,
                    &mut slater.pf_m_real,
                    0,
                    n_qp_full,
                    n_site,
                    n_elec,
                    pool,
                )
                .is_ok()
            }
        }
    }
}

fn lanczos_evaluate_moved(
    ele_idx: &[i64],
    second_spin: u8,
    moved_idx: &[i64],
    moved_cfg: &[i64],
    moved_num: &[i64],
    moved_proj: &[i64],
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    original_slater: &crate::state::SlaterMatrixData,
    all_complex: bool,
    n_site: usize,
    n_elec: usize,
    n_qp_full: usize,
    pool: &crate::state::ThreadedPfaPackWorkspace,
) -> Option<Complex64> {
    if !sector_allowed(data, moved_num) {
        return None;
    }
    let moved = lanczos_move_tables(
        state,
        ele_idx,
        moved_idx,
        second_spin,
        all_complex,
        n_site,
        n_elec,
        n_qp_full,
        pool,
    );
    if !moved {
        state.slater_matrix.restore_tables_from(original_slater);
        return None;
    }
    let moved_ip = if all_complex {
        calculate_ip_complex(&state.slater_matrix.pf_m, 0, n_qp_full, data)
    } else {
        Complex64::new(
            calculate_ip_real(&state.slater_matrix.pf_m_real, 0, n_qp_full, data),
            0.0,
        )
    };
    let value = if moved_ip.norm() > 0.0 {
        Some(calculate_local_energy(
            moved_ip, data, state, moved_idx, moved_cfg, moved_num, moved_proj,
        ))
    } else {
        None
    };
    state.slater_matrix.restore_tables_from(original_slater);
    value
}

/// QPhysQ accumulators produced by Lanczos mode 2 for one sample.
#[derive(Debug, Default)]
pub(crate) struct LanczosGreenValues {
    pub(crate) one_body: Vec<Complex64>,
    pub(crate) factored_two_body: Vec<Complex64>,
    pub(crate) direct_two_body: Vec<Complex64>,
}

fn lanczos_local_value(value: Complex64, all_complex: bool) -> Complex64 {
    if all_complex {
        value
    } else {
        Complex64::new(value.re, 0.0)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn calculate_lanczos_green(
    h1: Complex64,
    ip: Complex64,
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    local_one_body: &[Complex64],
    local_direct_two_body: &[Complex64],
    all_complex: bool,
) -> LanczosGreenValues {
    let n_one = data.green_one_terms.len();
    let n_factored = data.green_two_ex_indices.len();
    let n_direct = data.green_two_terms.len();
    let mut result = LanczosGreenValues {
        one_body: vec![Complex64::new(0.0, 0.0); 4 * n_one],
        factored_two_body: vec![Complex64::new(0.0, 0.0); 4 * n_factored],
        direct_two_body: vec![Complex64::new(0.0, 0.0); 4 * n_direct],
    };
    if data.modpara.lanczos_mode < 2 {
        return result;
    }

    let original_slater = state.slater_matrix.clone();
    let n_site = data.modpara.nsite.max(0) as usize;
    let n_elec = data.modpara.nelec.max(0) as usize;
    let n_qp_full = state.slater_matrix.pf_m.len();
    let pool = crate::state::ThreadedPfaPackWorkspace::new(2 * n_elec, 1);
    let mut lslca = vec![Complex64::new(0.0, 0.0); 2 * n_one];
    for (index, value) in local_one_body.iter().copied().enumerate().take(n_one) {
        lslca[index] = lanczos_local_value(value, all_complex);
    }
    // C `lslocgrn*.c` evaluates the Green-function terms under `omp for`. Each term's
    // moved-configuration sum stays serial; terms run concurrently on per-task copies of
    // the (restored-after-use) Slater state and are stored by term index, so the result
    // equals the serial loop for every worker count.
    let one_body_value = |index: usize, task: &mut VmcOptimizationState| -> Option<Complex64> {
        let term = &data.green_one_terms[index];
        let (create, annihilate, spin) = lanczos_one_body_indices(term, n_site)?;
        // C `calHCA`: a hop with a vanishing Pfaffian ratio takes the `calHCA2` expansion.
        if let Some(nodal) = (lanczos_nodal::NodalContext {
            data,
            state: &*task,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
            ip,
        })
        .nodal_hca(create, annihilate, spin)
        {
            return Some(lanczos_local_value(nodal, all_complex));
        }
        let mut value = Complex64::new(0.0, 0.0);
        for (_coef, (moved_idx, moved_cfg, moved_num, moved_proj)) in lanczos_apply_one_body_terms(
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
            create,
            annihilate,
            spin,
            data,
        ) {
            if let Some(moved_h) = lanczos_evaluate_moved(
                ele_idx,
                0,
                &moved_idx,
                &moved_cfg,
                &moved_num,
                &moved_proj,
                data,
                task,
                &original_slater,
                all_complex,
                n_site,
                n_elec,
                n_qp_full,
                &pool,
            ) {
                // `local_one_body` is Julia's overlap ratio for this
                // operator; multiplying it by the moved configuration's
                // local Hamiltonian gives HCA.
                value += local_one_body.get(index).copied().unwrap_or_default() * moved_h;
            }
        }
        Some(lanczos_local_value(value, all_complex))
    };
    if let Some(values) = crate::threading::collect_terms(
        n_one,
        crate::pfaffian::pfaffian_qp_cost_ns(2 * n_elec),
        || lanczos_task_state(state, n_site, n_elec),
        |task, index| one_body_value(index, task),
    ) {
        for (index, value) in values.into_iter().enumerate() {
            if let Some(value) = value {
                lslca[n_one + index] = value;
            }
        }
    } else {
        for index in 0..n_one {
            if let Some(value) = one_body_value(index, state) {
                lslca[n_one + index] = value;
            }
        }
    }

    for rq in 0..2 {
        for rp in 0..2 {
            let block_one = n_one * (rp + 2 * rq);
            let right_q = if rp == 0 {
                Complex64::new(1.0, 0.0)
            } else {
                lanczos_local_value(h1, all_complex)
            };
            for index in 0..n_one {
                let left = lslca[rq * n_one + index];
                result.one_body[block_one + index] +=
                    lanczos_local_value(left, all_complex).conj() * right_q;
                if !all_complex {
                    result.one_body[block_one + index] =
                        Complex64::new(result.one_body[block_one + index].re, 0.0);
                }
            }
            for (index, &(idx0, idx1)) in data.green_two_ex_indices.iter().enumerate() {
                if idx0 >= n_one || idx1 >= n_one {
                    continue;
                }
                let left = lslca[rq * n_one + idx0];
                let right = lslca[rp * n_one + idx1];
                let left = if all_complex { left.conj() } else { left };
                let block_factored = n_factored * (rp + 2 * rq);
                result.factored_two_body[block_factored + index] += left * right;
            }
        }
    }

    let mut hca_direct = vec![Complex64::new(0.0, 0.0); n_direct];
    let direct_value = |index: usize, task: &mut VmcOptimizationState| -> Option<Complex64> {
        let term = &data.green_two_terms[index];
        let first_spin = term.spin1.as_code();
        let second_spin = term.spin3.as_code();
        let first_create = usize::try_from(term.site1).ok()?;
        let first_annihilate = usize::try_from(term.site2).ok()?;
        let second_create = usize::try_from(term.site3).ok()?;
        let second_annihilate = usize::try_from(term.site4).ok()?;
        // C `calHCACA`: coincident indices reduce to `calHCA`/`h1`; four distinct spin orbitals
        // take `calHCACA2` when the two-hop Pfaffian ratio vanishes.
        let ctx = lanczos_nodal::NodalContext {
            data,
            state: &*task,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
            ip,
        };
        match ctx.plan_hcaca(
            first_create,
            first_annihilate,
            second_create,
            second_annihilate,
            first_spin,
            second_spin,
        ) {
            lanczos_nodal::Reduced::Zero => return Some(Complex64::new(0.0, 0.0)),
            lanczos_nodal::Reduced::H1(sign) => {
                return Some(lanczos_local_value(h1 * sign, all_complex));
            }
            lanczos_nodal::Reduced::Hop { sign, ri, rj, s } => {
                let value = if let Some(nodal) = ctx.nodal_hca(ri, rj, s) {
                    nodal
                } else {
                    let green = ctx.green1(ri, rj, s);
                    let (moved_idx, moved_cfg, moved_num, moved_proj) = lanczos_apply_one_body(
                        ele_idx,
                        ele_cfg,
                        ele_num,
                        ele_proj_cnt,
                        ri,
                        rj,
                        s,
                        data,
                    )?;
                    let moved_h = lanczos_evaluate_moved(
                        ele_idx,
                        s,
                        &moved_idx,
                        &moved_cfg,
                        &moved_num,
                        &moved_proj,
                        data,
                        task,
                        &original_slater,
                        all_complex,
                        n_site,
                        n_elec,
                        n_qp_full,
                        &pool,
                    )
                    .unwrap_or_default();
                    green * moved_h
                };
                return Some(lanczos_local_value(value * sign, all_complex));
            }
            lanczos_nodal::Reduced::General => {
                if let Some(nodal) = ctx.nodal_hcaca(
                    first_create,
                    first_annihilate,
                    second_create,
                    second_annihilate,
                    first_spin,
                    second_spin,
                ) {
                    return Some(lanczos_local_value(nodal, all_complex));
                }
            }
        }
        let mut value = Complex64::new(0.0, 0.0);
        for (_coef, (moved_idx, moved_cfg, moved_num, moved_proj)) in lanczos_apply_two_body_terms(
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
            first_create,
            first_annihilate,
            second_create,
            second_annihilate,
            first_spin,
            second_spin,
            data,
        ) {
            if let Some(moved_h) = lanczos_evaluate_moved(
                ele_idx,
                second_spin,
                &moved_idx,
                &moved_cfg,
                &moved_num,
                &moved_proj,
                data,
                task,
                &original_slater,
                all_complex,
                n_site,
                n_elec,
                n_qp_full,
                &pool,
            ) {
                // As above, the direct Green value supplies the operator
                // overlap/sign while `moved_h` supplies the Hamiltonian.
                value += local_direct_two_body
                    .get(index)
                    .copied()
                    .unwrap_or_default()
                    * moved_h;
            }
        }
        Some(lanczos_local_value(value, all_complex))
    };
    if let Some(values) = crate::threading::collect_terms(
        n_direct,
        crate::pfaffian::pfaffian_qp_cost_ns(2 * n_elec),
        || lanczos_task_state(state, n_site, n_elec),
        |task, index| direct_value(index, task),
    ) {
        for (index, value) in values.into_iter().enumerate() {
            if let Some(value) = value {
                hca_direct[index] = value;
            }
        }
    } else {
        for index in 0..n_direct {
            if let Some(value) = direct_value(index, state) {
                hca_direct[index] = value;
            }
        }
    }
    for rq in 0..2 {
        for rp in 0..2 {
            let block = n_direct * (rp + 2 * rq);
            let right_q = if rp == 0 {
                Complex64::new(1.0, 0.0)
            } else {
                lanczos_local_value(h1, all_complex)
            };
            for index in 0..n_direct {
                let value = if rq == 0 {
                    local_direct_two_body
                        .get(index)
                        .copied()
                        .unwrap_or_default()
                } else {
                    hca_direct[index]
                };
                result.direct_two_body[block + index] +=
                    lanczos_local_value(value, all_complex) * right_q;
            }
        }
    }
    state.slater_matrix = original_slater;
    result
}

fn lanczos_one_body_indices(
    term: &mvmc_expert_parsers::GreenOneTerm,
    n_site: usize,
) -> Option<(usize, usize, u8)> {
    let create = usize::try_from(term.site1).ok()?;
    let annihilate = usize::try_from(term.site2).ok()?;
    if create >= n_site || annihilate >= n_site || term.spin1 != term.spin2 {
        return None;
    }
    Some((create, annihilate, term.spin1.as_code()))
}

/// None denotes C LSLANCZOS_NUMERIC_REJECT from a failed candidate rebuild.
/// A rebuilt but nonfinite vector is reported separately by the caller.
#[allow(clippy::too_many_arguments)]
pub(crate) fn calculate_lanczos_h2_transfer(
    h1: Complex64,
    ip: Complex64,
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    all_complex: bool,
) -> Option<Complex64> {
    let mut h2 = h1 * calculate_hamiltonian_diagonal(ele_num, data);
    if data.backflow.is_some() {
        // C LSLocalQBF. Green functions rebuild the occupied BackFlow
        // block from their arguments, so the original tables stay intact.
        let canonical = crate::lanczos::canonical_backflow(data);
        for term in &data.transfer_terms {
            let (i, j, spin) = (
                term.site1 as usize,
                term.site2 as usize,
                term.spin1.as_code(),
            );
            let Some((idx, cfg, num, proj)) =
                lanczos_apply_one_body(ele_idx, ele_cfg, ele_num, ele_proj_cnt, i, j, spin, data)
            else {
                continue;
            };
            let outer = if i == j {
                h1
            } else if !canonical
                && crate::c_complex::divide(
                    crate::backflow::overlap(data, &idx, &num, all_complex),
                    ip,
                )
                .norm()
                    <= lanczos_nodal::NODAL_THRESHOLD
            {
                NodalContext {
                    data,
                    state,
                    ele_idx,
                    ele_cfg,
                    ele_num,
                    ele_proj_cnt,
                    ip,
                }
                .cal_hca2(i, j, spin)
            } else {
                let Ok(moved_ip) =
                    crate::backflow::occupied_overlap(data, &idx, &num, all_complex, true)
                else {
                    // C LSLANCZOS_NUMERIC_REJECT discards the entire sample.
                    return None;
                };
                // Invertible projection sectors can cancel exactly. The generic
                // local energy skips transfers at zero overlap, but C's
                // GreenFunc1BFWorkspace divides by zero for any allowed hop.
                if moved_ip == Complex64::ZERO
                    && data.transfer_terms.iter().any(|inner| {
                        let offset = inner.spin1.as_code() as usize * data.modpara.nsite as usize;
                        num[offset + inner.site1 as usize] == 0
                            && num[offset + inner.site2 as usize] == 1
                    })
                {
                    return Some(Complex64::new(f64::NAN, 0.0));
                }
                let ratio =
                    crate::sampling::projection::log_proj_ratio(&proj, ele_proj_cnt, data).exp();
                let energy = calculate_local_energy(moved_ip, data, state, &idx, &cfg, &num, &proj);
                if all_complex {
                    energy * crate::c_complex::divide(ratio * moved_ip, ip).conj()
                } else {
                    Complex64::new(energy.re * ratio * moved_ip.re / ip.re, 0.0)
                }
            };
            h2 -= term.value * outer;
        }
        return Some(h2);
    }
    let original_slater = state.slater_matrix.clone();
    let n_site = data.modpara.nsite.max(0) as usize;
    let n_elec = data.modpara.nelec.max(0) as usize;
    let n_qp_full = state.slater_matrix.pf_m.len();
    let pool = crate::state::ThreadedPfaPackWorkspace::new(2 * n_elec, 1);

    // Moved-configuration Pfaffians for the current `moved_idx`; `task` is restored
    // by the caller after the local energy has been evaluated.
    let moved_ip_of =
        |task: &mut VmcOptimizationState, moved_idx: &[i64], second_spin: u8| -> Complex64 {
            let _ = lanczos_move_tables(
                task,
                ele_idx,
                moved_idx,
                second_spin,
                all_complex,
                n_site,
                n_elec,
                n_qp_full,
                &pool,
            );
            if all_complex {
                calculate_ip_complex(&task.slater_matrix.pf_m, 0, n_qp_full, data)
            } else {
                Complex64::new(
                    calculate_ip_real(&task.slater_matrix.pf_m_real, 0, n_qp_full, data),
                    0.0,
                )
            }
        };

    // C `calham*.c` runs the Hamiltonian term loops under `omp for`. Each term's value is
    // evaluated on a per-task copy of the Slater state (restored after every term) and
    // the values are added to `h2` serially in term order, so the sum is bit-identical
    // to the serial loops for every worker count.
    let transfer_term = |term: &mvmc_expert_parsers::TransferTerm,
                         task: &mut VmcOptimizationState,
                         scratch: &mut GreenScratch|
     -> Option<Complex64> {
        let ri = term.site1;
        let rj = term.site2;
        let spin_create = term.spin1.as_code();
        let spin_annihilate = term.spin2.as_code();
        if ri < 0
            || rj < 0
            || ri as usize >= n_site
            || rj as usize >= n_site
            || spin_create != spin_annihilate
        {
            return None;
        }
        if ri == rj {
            return Some(
                -term.value * h1 * ele_num[ri as usize + spin_create as usize * n_site] as f64,
            );
        }
        // C `calHCA`: the `calHCA2` expansion when the hopped Pfaffian ratio vanishes.
        if let Some(hca) = (lanczos_nodal::NodalContext {
            data,
            state: &*task,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
            ip,
        })
        .nodal_hca(ri as usize, rj as usize, spin_create)
        {
            let coefficient = if all_complex {
                term.value
            } else {
                Complex64::new(term.value.re, 0.0)
            };
            return Some(-coefficient * hca);
        }
        let green = green_func1_impl::<false, true, false>(
            ri as usize,
            rj as usize,
            spin_create,
            spin_annihilate,
            ip,
            data,
            task,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
            scratch,
            &mut CTimer::<false>::new(),
        );
        if green.norm() == 0.0 {
            return None;
        }
        let src = rj as usize + spin_annihilate as usize * n_site;
        let dst = ri as usize + spin_create as usize * n_site;
        let moved_idx = scratch.ele_idx.clone();
        let moved_num = scratch.ele_num.clone();
        let moved_proj = scratch.proj_new.clone();
        let mut moved_cfg = ele_cfg.to_vec();
        let electron = ele_cfg[src].checked_abs().map(|v| v as usize)?;
        moved_cfg[src] = -1;
        moved_cfg[dst] = electron as i64;
        let moved_ip = moved_ip_of(task, &moved_idx, 0);
        let mut contribution = None;
        if moved_ip.norm() > 0.0 {
            let moved_h = calculate_local_energy(
                moved_ip,
                data,
                task,
                &moved_idx,
                &moved_cfg,
                &moved_num,
                &moved_proj,
            );
            // Match C's calHCA: form the local H overlap first, then apply
            // the transfer coefficient.  The grouping is observable for the
            // ill-conditioned Full Lanczos alpha equation.
            let hca = moved_h * green;
            contribution = Some((-term.value) * hca);
        }
        task.slater_matrix.restore_tables_from(&original_slater);
        contribution
    };
    let pair_hop_term = |term: &mvmc_expert_parsers::PairHopTerm,
                         task: &mut VmcOptimizationState|
     -> Option<Complex64> {
        let destination = usize::try_from(term.site1).ok()?;
        let source = usize::try_from(term.site2).ok()?;
        let (moved_idx, moved_cfg, moved_num, moved_proj) = lanczos_apply_pair_hop(
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
            destination,
            source,
            data,
        )?;
        // C `calHCACA`: the `calHCACA2` expansion when the two-hop Pfaffian ratio vanishes.
        if let Some(hcaca) = (lanczos_nodal::NodalContext {
            data,
            state: &*task,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
            ip,
        })
        .nodal_hcaca(destination, source, destination, source, 0, 1)
        {
            return Some(term.value * hcaca);
        }
        let pairhop_green = if all_complex {
            green_func2_complex
        } else {
            green_func2
        };
        let green = pairhop_green(
            destination,
            source,
            destination,
            source,
            0,
            1,
            ip,
            data,
            task,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
        );
        if green.norm() == 0.0 {
            return None;
        }
        let moved_ip = moved_ip_of(task, &moved_idx, 1);
        let mut contribution = None;
        if moved_ip.norm() > 0.0 {
            let moved_h = calculate_local_energy(
                moved_ip,
                data,
                task,
                &moved_idx,
                &moved_cfg,
                &moved_num,
                &moved_proj,
            );
            let hcaca = moved_h * green;
            contribution = Some(term.value * hcaca);
        }
        task.slater_matrix.restore_tables_from(&original_slater);
        contribution
    };
    let exchange_term = |term: &mvmc_expert_parsers::ExchangeTerm,
                         task: &mut VmcOptimizationState|
     -> Option<Complex64> {
        let ri = usize::try_from(term.site1).ok()?;
        let rj = usize::try_from(term.site2).ok()?;
        // C's calculateHW accumulates both exchange spin channels into a
        // temporary before applying ParaExchange. Preserve that grouping.
        let mut exchange = Complex64::new(0.0, 0.0);
        for (first_spin, second_spin) in [(0_u8, 1_u8), (1_u8, 0_u8)] {
            let Some((moved_idx, moved_cfg, moved_num, moved_proj)) = lanczos_apply_two_body(
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
                ri,
                rj,
                rj,
                ri,
                first_spin,
                second_spin,
                data,
            ) else {
                continue;
            };
            if let Some(hcaca) = (lanczos_nodal::NodalContext {
                data,
                state: &*task,
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
                ip,
            })
            .nodal_hcaca(ri, rj, rj, ri, first_spin, second_spin)
            {
                exchange += hcaca;
                continue;
            }
            let green = green_func2(
                ri,
                rj,
                rj,
                ri,
                first_spin,
                second_spin,
                ip,
                data,
                task,
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
            );
            if green.norm() == 0.0 {
                continue;
            }
            if let Some(moved_h) = lanczos_evaluate_moved(
                ele_idx,
                second_spin,
                &moved_idx,
                &moved_cfg,
                &moved_num,
                &moved_proj,
                data,
                task,
                &original_slater,
                all_complex,
                n_site,
                n_elec,
                n_qp_full,
                &pool,
            ) {
                let hcaca = moved_h * green;
                exchange += hcaca;
            }
        }
        Some(term.value * exchange)
    };

    let inter_all_term = |term: &mvmc_expert_parsers::InterAllTerm,
                          task: &mut VmcOptimizationState|
     -> Option<Complex64> {
        let (ri, rj, rk, rl) = (
            usize::try_from(term.site0).ok()?,
            usize::try_from(term.site1).ok()?,
            usize::try_from(term.site2).ok()?,
            usize::try_from(term.site3).ok()?,
        );
        let (s, t) = (
            u8::try_from(term.spin1).ok()?,
            u8::try_from(term.spin3).ok()?,
        );
        let ctx = lanczos_nodal::NodalContext {
            data,
            state: &*task,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
            ip,
        };
        let hcaca = match ctx.plan_hcaca(ri, rj, rk, rl, s, t) {
            lanczos_nodal::Reduced::Zero => Complex64::new(0.0, 0.0),
            lanczos_nodal::Reduced::H1(sign) => h1 * sign,
            lanczos_nodal::Reduced::Hop { sign, ri, rj, s } => {
                if let Some(nodal) = ctx.nodal_hca(ri, rj, s) {
                    nodal * sign
                } else {
                    let green = ctx.green1(ri, rj, s);
                    let (idx, cfg, num, proj) = lanczos_apply_one_body(
                        ele_idx,
                        ele_cfg,
                        ele_num,
                        ele_proj_cnt,
                        ri,
                        rj,
                        s,
                        data,
                    )?;
                    let moved_h = lanczos_evaluate_moved(
                        ele_idx,
                        s,
                        &idx,
                        &cfg,
                        &num,
                        &proj,
                        data,
                        task,
                        &original_slater,
                        all_complex,
                        n_site,
                        n_elec,
                        n_qp_full,
                        &pool,
                    )?;
                    green * moved_h * sign
                }
            }
            lanczos_nodal::Reduced::General => {
                if let Some(nodal) = ctx.nodal_hcaca(ri, rj, rk, rl, s, t) {
                    nodal
                } else {
                    let green = if all_complex {
                        green_func2_complex
                    } else {
                        green_func2
                    }(
                        ri,
                        rj,
                        rk,
                        rl,
                        s,
                        t,
                        ip,
                        data,
                        task,
                        ele_idx,
                        ele_cfg,
                        ele_num,
                        ele_proj_cnt,
                    );
                    let (idx, cfg, num, proj) = lanczos_apply_two_body(
                        ele_idx,
                        ele_cfg,
                        ele_num,
                        ele_proj_cnt,
                        ri,
                        rj,
                        rk,
                        rl,
                        s,
                        t,
                        data,
                    )?;
                    let moved_h = lanczos_evaluate_moved(
                        ele_idx,
                        t,
                        &idx,
                        &cfg,
                        &num,
                        &proj,
                        data,
                        task,
                        &original_slater,
                        all_complex,
                        n_site,
                        n_elec,
                        n_qp_full,
                        &pool,
                    )?;
                    green * moved_h
                }
            }
        };
        let coefficient = if all_complex {
            term.value
        } else {
            Complex64::new(term.value.re, 0.0)
        };
        Some(coefficient * hcaca)
    };

    if let Some(values) = crate::threading::collect_terms(
        data.transfer_terms.len(),
        crate::pfaffian::pfaffian_qp_cost_ns(2 * n_elec),
        || {
            (
                lanczos_task_state(state, n_site, n_elec),
                GreenScratch::default(),
            )
        },
        |(task, scratch), index| transfer_term(&data.transfer_terms[index], task, scratch),
    ) {
        for value in values.into_iter().flatten() {
            h2 += value;
        }
    } else {
        let mut scratch = GreenScratch::default();
        for term in &data.transfer_terms {
            if let Some(value) = transfer_term(term, state, &mut scratch) {
                h2 += value;
            }
        }
    }
    if let Some(values) = crate::threading::collect_terms(
        data.pair_hop_terms.len(),
        crate::pfaffian::pfaffian_qp_cost_ns(2 * n_elec),
        || lanczos_task_state(state, n_site, n_elec),
        |task, index| pair_hop_term(&data.pair_hop_terms[index], task),
    ) {
        for value in values.into_iter().flatten() {
            h2 += value;
        }
    } else {
        for term in &data.pair_hop_terms {
            if let Some(value) = pair_hop_term(term, state) {
                h2 += value;
            }
        }
    }
    if let Some(values) = crate::threading::collect_terms(
        data.exchange_terms.len(),
        crate::pfaffian::pfaffian_qp_cost_ns(2 * n_elec),
        || lanczos_task_state(state, n_site, n_elec),
        |task, index| exchange_term(&data.exchange_terms[index], task),
    ) {
        for value in values.into_iter().flatten() {
            h2 += value;
        }
    } else {
        for term in &data.exchange_terms {
            if let Some(value) = exchange_term(term, state) {
                h2 += value;
            }
        }
    }
    if let Some(values) = crate::threading::collect_terms(
        data.inter_all_terms.len(),
        crate::pfaffian::pfaffian_qp_cost_ns(2 * n_elec),
        || lanczos_task_state(state, n_site, n_elec),
        |task, index| inter_all_term(&data.inter_all_terms[index], task),
    ) {
        for value in values.into_iter().flatten() {
            h2 += value;
        }
    } else {
        for term in &data.inter_all_terms {
            if let Some(value) = inter_all_term(term, state) {
                h2 += value;
            }
        }
    }
    state.slater_matrix = original_slater;
    Some(h2)
}

/// Evaluate this kernel with call-site-specific section and diagnostic timers.
/// Direct callers must validate the state's declared mode before this
/// infallible numerical kernel; public runners do so collectively.
pub fn calculate_local_energy_timed<const TIMED: bool>(
    ip: Complex64,
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    timer: &mut CTimer<TIMED>,
) -> Complex64 {
    timer.start(70);
    let mut e = calculate_hamiltonian_diagonal(ele_num, data);
    timer.stop(70);
    timer.start(71);

    // Transfer (kinetic hopping) terms: H = Σ T_ij c†_{i,s1} c_{j,s2}.
    // The convention in upstream Julia is `e_local += -T * G1` where G1 is
    // the 1-body Green function ratio. Same-spin hops only for non-FSZ.
    if !data.transfer_terms.is_empty() && ip.norm() > 0.0 {
        refresh_transfer_cache(data, state);
        let real_transfer = state.transfer_cache.all_real;
        // Keep the Julia-style reusable workspace in the optimization state.
        // Taking it out temporarily avoids aliasing the mutable state passed
        // to the Green kernel while preserving its capacities for the next
        // local-energy call.
        let mut green_scratch = std::mem::take(&mut state.transfer_scratch);
        green_scratch.skip_unused_proj = true;
        let parallel_transfer = real_transfer
            && !state.all_complex
            && !timer.diagnostics.calham1
            && crate::threading::inner_parallel_work(
                state.transfer_cache.terms.len(),
                crate::threading::green_cost_ns(ele_idx.len(), 1),
            );
        let _scope =
            crate::threading::profile_scope(parallel_transfer, state.transfer_cache.terms.len());
        let observed = crate::threading::observe_kernel(
            crate::threading::ObservedWork::Term,
            parallel_transfer,
        );
        // Serial real path: Julia's CalH1 fast path (no per-term scratch copies).
        let fast_transfer = data.backflow.is_none() && calh1_fast_path_available(state);
        if parallel_transfer && fast_transfer {
            green_scratch
                .values
                .resize(state.transfer_cache.terms.len(), Complex64::new(0.0, 0.0));
            let shared_state = &*state;
            crate::threading::par_chunks_mut(&mut green_scratch.values, 1, |index, value| {
                let _entry = observed.enter_item();
                value[0] = Complex64::new(
                    calh1_real_fast_green(
                        index,
                        ip.re,
                        data,
                        shared_state,
                        ele_cfg,
                        ele_idx,
                        ele_num,
                    ),
                    0.0,
                );
            });
        }
        let parallel_green = if parallel_transfer && !fast_transfer {
            let shared_state = &*state;
            let terms = &shared_state.transfer_cache.terms;
            // One scratch per static block, terms evaluated independently and returned in
            // term order (the caller reduces them serially in index order).
            let blocks = crate::threading::static_blocks(terms.len(), |start, end| {
                let mut scratch = GreenScratch {
                    skip_unused_proj: true,
                    ..GreenScratch::default()
                };
                terms[start..end]
                    .iter()
                    .map(|term| {
                        let _entry = observed.enter_item();
                        green_func1_impl::<false, true, false>(
                            term.site1,
                            term.site2,
                            term.spin1,
                            term.spin2,
                            ip,
                            data,
                            shared_state,
                            ele_idx,
                            ele_cfg,
                            ele_num,
                            ele_proj_cnt,
                            &mut scratch,
                            &mut CTimer::<false>::new(),
                        )
                    })
                    .collect::<Vec<_>>()
            });
            Some(blocks.into_iter().flatten().collect::<Vec<_>>())
        } else {
            None
        };
        if fast_transfer && !parallel_transfer {
            let combined = calh1_real_fast(
                e.re, ip.re, data, state, ele_cfg, ele_idx, ele_num, &observed, timer,
            );
            timer.start_diag(929, timer.diagnostics.calham1);
            e.re = combined;
            timer.stop_diag(929, timer.diagnostics.calham1);
        }
        let generic_terms = if fast_transfer && !parallel_transfer {
            0..0
        } else {
            0..state.transfer_cache.terms.len()
        };
        for index in generic_terms {
            let term = state.transfer_cache.terms[index];
            let ri = term.site1;
            let rj = term.site2;
            let spin_create = term.spin1;
            let spin_annihilate = term.spin2;
            let diag = timer.diagnostics.calham1 && !state.all_complex;
            timer.start_diag(920, diag);
            let g1 = if parallel_transfer && fast_transfer {
                green_scratch.values[index]
            } else if let Some(values) = &parallel_green {
                values[index]
            } else {
                let _entry = observed.enter_item();
                green_func1_timed_with_scratch(
                    ri,
                    rj,
                    spin_create,
                    spin_annihilate,
                    ip,
                    data,
                    state,
                    ele_idx,
                    ele_cfg,
                    ele_num,
                    ele_proj_cnt,
                    &mut green_scratch,
                    timer,
                )
            };
            timer.stop_diag(920, diag);
            if real_transfer {
                e.re -= term.value.re * g1.re;
            } else {
                e += -term.value * g1;
            }
        }
        green_scratch.skip_unused_proj = false;
        state.transfer_scratch = green_scratch;
    }

    timer.stop(71);
    add_two_body_energy(
        &mut e,
        ip,
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        timer,
    );
    e
}

/// The two-body section of [`calculate_local_energy_timed`] (C `calham*.c` section 72):
/// PairHop, then Exchange, then InterAll, each added to `e` in input order. Shared with the
/// tenferro measurement stage so both keep C's accumulation order after the transfer energy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_two_body_energy<const TIMED: bool>(
    e: &mut Complex64,
    ip: Complex64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    timer: &mut CTimer<TIMED>,
) {
    let n_site = data.modpara.nsite as usize;
    // Julia accumulates PairHop before Exchange in the two-body section.
    timer.start(72);
    let pairhop_green = if state.slater_matrix.pf_m_real.is_empty() {
        green_func2_complex
    } else {
        green_func2
    };
    let pair_hop_value = |term: &mvmc_expert_parsers::PairHopTerm| -> Option<Complex64> {
        if !(0..data.modpara.nsite).contains(&term.site1)
            || !(0..data.modpara.nsite).contains(&term.site2)
        {
            return None;
        }
        let ri = term.site1 as usize;
        let rj = term.site2 as usize;
        Some(
            term.value
                * pairhop_green(
                    ri,
                    rj,
                    ri,
                    rj,
                    0,
                    1,
                    ip,
                    data,
                    state,
                    ele_idx,
                    ele_cfg,
                    ele_num,
                    ele_proj_cnt,
                ),
        )
    };
    // C `calham*.c` runs these term loops under `omp for ... reduction(+:e)`. The
    // pooled path evaluates the terms concurrently and adds them serially in term
    // order, so the sum is bit-identical to the serial loop for any worker count.
    if let Some(values) = crate::threading::collect_terms(
        data.pair_hop_terms.len(),
        crate::threading::green_cost_ns(ele_idx.len(), 1),
        || (),
        |_, index| pair_hop_value(&data.pair_hop_terms[index]),
    ) {
        for value in values.into_iter().flatten() {
            *e += value;
        }
    } else {
        for term in &data.pair_hop_terms {
            if let Some(value) = pair_hop_value(term) {
                *e += value;
            }
        }
    }
    if !data.exchange_terms.is_empty() && ip.norm() > 0.0 {
        let exchange_value = |term: &mvmc_expert_parsers::ExchangeTerm| -> Option<Complex64> {
            let ri = term.site1;
            let rj = term.site2;
            if ri < 0 || rj < 0 || (ri as usize) >= n_site || (rj as usize) >= n_site {
                return None;
            }
            let g01 = green_func2(
                ri as usize,
                rj as usize,
                rj as usize,
                ri as usize,
                0,
                1,
                ip,
                data,
                state,
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
            );
            let g10 = green_func2(
                ri as usize,
                rj as usize,
                rj as usize,
                ri as usize,
                1,
                0,
                ip,
                data,
                state,
                ele_idx,
                ele_cfg,
                ele_num,
                ele_proj_cnt,
            );
            Some(term.value * (g01 + g10))
        };
        if let Some(values) = crate::threading::collect_terms(
            data.exchange_terms.len(),
            crate::threading::green_cost_ns(ele_idx.len(), 1),
            || (),
            |_, index| exchange_value(&data.exchange_terms[index]),
        ) {
            for value in values.into_iter().flatten() {
                *e += value;
            }
        } else {
            for term in &data.exchange_terms {
                if let Some(value) = exchange_value(term) {
                    *e += value;
                }
            }
        }
    }

    // C accumulates InterAll after PairHop and Exchange in input order.
    let real_inter_all = !state.slater_matrix.pf_m_real.is_empty();
    let inter_all_value = |term: &mvmc_expert_parsers::InterAllTerm| -> Option<Complex64> {
        if [term.site0, term.site1, term.site2, term.site3]
            .iter()
            .any(|&site| !(0..data.modpara.nsite).contains(&site))
        {
            return None;
        }
        let (ri, rj, rk, rl) = (
            term.site0 as usize,
            term.site1 as usize,
            term.site2 as usize,
            term.site3 as usize,
        );
        let (s, t) = (term.spin1 as u8, term.spin3 as u8);
        Some(if real_inter_all {
            // Native CalculateHamiltonian_real stores its accumulator in a
            // double, so the imaginary coupling does not enter the energy.
            Complex64::new(
                term.value.re
                    * green_func2_real(
                        ri,
                        rj,
                        rk,
                        rl,
                        s,
                        t,
                        ip.re,
                        data,
                        state,
                        ele_idx,
                        ele_cfg,
                        ele_num,
                        ele_proj_cnt,
                    ),
                0.0,
            )
        } else {
            term.value
                * green_func2_complex(
                    ri,
                    rj,
                    rk,
                    rl,
                    s,
                    t,
                    ip,
                    data,
                    state,
                    ele_idx,
                    ele_cfg,
                    ele_num,
                    ele_proj_cnt,
                )
        })
    };
    let accumulate = |e: &mut Complex64, value: Complex64| {
        if real_inter_all {
            e.re += value.re;
        } else {
            *e += value;
        }
    };
    if let Some(values) = crate::threading::collect_terms(
        data.inter_all_terms.len(),
        crate::threading::green_cost_ns(ele_idx.len(), 1),
        || (),
        |_, index| inter_all_value(&data.inter_all_terms[index]),
    ) {
        for value in values.into_iter().flatten() {
            accumulate(e, value);
        }
    } else {
        for term in &data.inter_all_terms {
            if let Some(value) = inter_all_value(term) {
                accumulate(e, value);
            }
        }
    }

    if !data.n_body_inter_all.is_empty() {
        let context = NodalContext {
            data,
            state,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
            ip,
        };
        context.add_n_body_energy(e, None);
    }
    timer.stop(72);
}

#[cfg(test)]
mod tests;

/// FSZ Slater-parameter derivative block (`SlaterElmDiff_fsz!`).
pub fn slater_elm_diff_fsz(
    sr_opt_o: &mut [Complex64],
    ip: Complex64,
    ele_idx: &[i64],
    ele_spn: &[i64],
    data: &ExpertModeData,
    state: &VmcOptimizationState,
) {
    let mut scratch = crate::slater_derivative::SlaterDerivativeScratch::new();
    crate::slater_derivative::slater_elm_diff_fsz_with_scratch(
        sr_opt_o,
        ip,
        ele_idx,
        ele_spn,
        data,
        &state.slater_matrix,
        &mut scratch,
        None,
    )
    .expect("scalar FSZ derivative requires no tensor backend");
}

/// Accumulate the occupation-diagonal polarization observable in definition row order.
pub(crate) fn accumulate_twist(
    values: &mut [Complex64],
    data: &ExpertModeData,
    occupations: &[i64],
    sample_weight: f64,
) {
    let Some(lattice) = &data.lattice else {
        return;
    };
    for (value, operator) in values.iter_mut().zip(&data.twist) {
        let mut turns = 0.0;
        for term in operator {
            let [x, y, z, _] = lattice.coordinates[term.site];
            let [wx, wy, wz] = term.phase;
            let phase = (f64::from(x) * wx + f64::from(y) * wy) + f64::from(z) * wz;
            let occupation = term.site + term.spin * lattice.coordinates.len();
            turns += phase * occupations[occupation] as f64;
        }
        *value += sample_weight * Complex64::from_polar(1.0, std::f64::consts::TAU * turns);
    }
}
