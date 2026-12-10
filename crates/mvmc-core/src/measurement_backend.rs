//! tenferro measurement stage (issue #518 milestone 1): local energy and the
//! Slater-parameter derivative of one real, non-FSZ sample as tensor contractions.
//!
//! The trait ([`MeasurementStages`](crate::stage_backend::MeasurementStages)) lives in
//! [`crate::stage_backend`] and its C-order oracle
//! ([`COrderMeasurement`](crate::accel_validation::COrderMeasurement)) in
//! [`crate::accel_validation`]. This module provides the
//! tenferro implementation on tenferro's direct (non-AD) API: every contraction runs on borrowed
//! views of the host buffers under one engine borrow (issue #753).
//!
//! # Formulation
//!
//! * Local energy: the diagonal Hamiltonian terms stay scalar on the host; the transfer
//!   (one-body) energy follows the C `CalHamiltonian1` fast path. Its per-term `new_ip`
//!   ratio is the C-order expression
//!   `new_ip = -sum_qp w_qp * pf_qp * (sum_msj inv_qp[msa,msj] * S_qp[rsa,rsj])`,
//!   evaluated for every Hamiltonian term at once as batched dot products over the
//!   electron-slot axis (`dot_general` with the term and QP axes as batch dimensions). The
//!   per-term projection ratio and the term-ordered `-value * proj_ratio * new_ip / ip`
//!   accumulation are unchanged host code.
//! * Slater derivative: `SlaterElmDiff`'s per-QP scatter
//!   `qp_orbital[qp,o] += (+-inv_qp[msj,msi]) * pf_qp * sp_qp * sgn`, followed by the QP
//!   fold `acc[o] = sum_qp weight_qp * qp_orbital[qp,o]`, is re-associated into per-sector
//!   QP reductions `A[block,msi,msj] = sum_qp weight*pf*sp * inv_qp[msi,msj]` (one batched
//!   `dot_general` of `[4, sp, T]` with a strided zero-copy view `[sp, n*n, T]` of the inverse
//!   planes, the translation sectors `T` as the batch axis) plus the host scatter over the
//!   orbital index table. The final `acc * reciprocal(ip)` arithmetic is unchanged.
//!
//! # Coverage (issue #778)
//!
//! The stage accepts every input C accepts. The tensor class is real (not all-complex),
//! non-FSZ, no RBM, with the real `CalH1` fast path available (direct projection tables) when
//! the transfer energy is evaluated. In that class the transfer energy and the Slater fold are
//! tensor contractions, and the two-body terms (PairHop, Exchange, InterAll) are added with the
//! C-order kernel after the transfer energy, in C's order. tenferro has no Pfaffian-ratio
//! operation, so every other sample (complex, FSZ, RBM, indirect projection tables, complex
//! Slater weights) runs the C-order kernels (`calculate_local_energy*`, `slater_elm_diff*`)
//! inside the stage, unchanged.
//!
//! # Numerical contract
//!
//! The tensor contractions re-associate sums that the C-order kernels evaluate as
//! sequential chains: the QP fold of the Slater derivative and the electron-slot dot
//! product of `new_ip`. Deviations are bounded by the reordering terms
//! (`n * eps * sum |a b|`), validated against [`COrderMeasurement`](crate::accel_validation::COrderMeasurement) with explicit
//! tolerances in `crates/mvmc-core/tests/measurement_tenferro_518.rs`. The C 1.4.0 fixtures stay
//! the numerical authority; since #778 this stage is the only production measurement.

use std::sync::Arc;

use num_complex::Complex64;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{DotGeneralConfig, Engine, TypedTensorView};

use crate::c_timer::CTimer;
use crate::observables;
use crate::slater_derivative;
use crate::stage_backend::{
    MeasurementInput, MeasurementOutput, MeasurementStages, MeasurementTiming, StageError,
};
use crate::state::VmcOptimizationState;
use mvmc_expert_parsers::ExpertModeData;

/// The interleaved `[re, im, re, im, ...]` `f64` storage of a complex slice.
fn complex_as_interleaved(values: &[Complex64]) -> &[f64] {
    // SAFETY: `Complex<f64>` is `#[repr(C)]` with fields `re`, `im`, so a slice of `len`
    // complex values is `2 len` contiguous, aligned `f64`s with the same lifetime.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<f64>(), 2 * values.len()) }
}

fn err(e: impl std::fmt::Display) -> StageError {
    StageError::Failed(e.to_string())
}

fn unsupported<T>(reason: impl std::fmt::Display) -> Result<T, StageError> {
    Err(StageError::Unsupported(reason.to_string()))
}

/// Batched contraction over the trailing axis of `[batch..., k]` operands.
fn batched_dot(lhs_dim: usize, batch: usize) -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [lhs_dim].into_iter().collect(),
        rhs_contracting_dims: [lhs_dim].into_iter().collect(),
        lhs_batch_dims: (0..batch).collect(),
        rhs_batch_dims: (0..batch).collect(),
    }
}

/// Per-sector QP reduction `A[trans, block, k] = sum_s w[block, s, trans] * plane_qp[k]` with
/// `qp = trans * n_sp + s`, read in place from padded `InvMColMajor` storage (plane stride
/// `nn + 1`) through a strided view. Returns the column-major `[4, nn, T]` result: `dot_general`
/// keeps the free axes in order and puts the batch axis last.
fn sector_qp_reduction(
    engine: &mut dyn Engine,
    w: &[f64],
    n_sp: usize,
    sectors: usize,
    nn: usize,
    inv_storage: &[f64],
) -> tenferro_tensor::Result<Vec<f64>> {
    let plane_stride = nn + 1;
    let w_shape = [4, n_sp, sectors];
    let inv_shape = [n_sp, nn, sectors];
    let inv_strides = [plane_stride as isize, 1, (n_sp * plane_stride) as isize];
    let w_t = TypedTensorView::from_col_major(&w_shape, w)?;
    let inv_t = TypedTensorView::from_slice(inv_shape, inv_strides, 0, inv_storage)?;
    // Contract the QP axis, batch over the sector axis.
    let config = DotGeneralConfig {
        lhs_contracting_dims: [1].into_iter().collect(),
        rhs_contracting_dims: [0].into_iter().collect(),
        lhs_batch_dims: [2].into_iter().collect(),
        rhs_batch_dims: [2].into_iter().collect(),
    };
    let a = w_t.dot_general(&inv_t, config, engine)?;
    Ok(a.host_data()?.to_vec())
}

/// Contraction of a trailing axis into a leading axis.
fn contract_into(contract_l: usize, contract_r: usize) -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [contract_l].into_iter().collect(),
        rhs_contracting_dims: [contract_r].into_iter().collect(),
        lhs_batch_dims: [].into_iter().collect(),
        rhs_batch_dims: [].into_iter().collect(),
    }
}

/// Measurement stage (local energy + Slater derivative) through tenferro's direct API on one
/// CPU engine.
pub struct TenferroMeasurement {
    engine: Arc<std::sync::Mutex<crate::engine_resource::EngineResource>>,
    label: String,
    /// CalH1 gather operands `[terms, n_qp, n_size]`, kept between samples: a fresh pair per
    /// sample is large enough to be mapped and zero-faulted by the allocator on every call,
    /// which cost more than the contraction (#753).
    new_ip_operands: (Vec<f64>, Vec<f64>),
    /// Scratch of the C-order Slater derivative, for the samples outside the tensor class.
    slater_scratch: slater_derivative::SlaterDerivativeScratch,
}

impl std::fmt::Debug for TenferroMeasurement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TenferroMeasurement")
            .field("label", &self.label)
            .finish()
    }
}

impl TenferroMeasurement {
    /// On a new serial CPU engine.
    pub fn new_cpu() -> Self {
        Self::with_engine(
            crate::sr::backend::cpu_engine(),
            "tenferro-measurement cpu".to_string(),
        )
    }

    /// The stage on a shared engine.
    pub fn with_engine(
        engine: Arc<std::sync::Mutex<crate::engine_resource::EngineResource>>,
        label: String,
    ) -> Self {
        Self {
            engine,
            label,
            new_ip_operands: Default::default(),
            slater_scratch: slater_derivative::SlaterDerivativeScratch::new(),
        }
    }

    /// Run `f` with the engine borrowed once.
    fn exec<T>(
        &self,
        f: impl FnOnce(&mut dyn Engine) -> tenferro_tensor::Result<T>,
    ) -> Result<T, StageError> {
        let mut engine = self.engine.lock().map_err(err)?;
        let result = f(&mut ***engine).map_err(err);
        crate::engine_resource::clear_upper_vector_state();
        result
    }

    fn run<const TIMED: bool>(
        &mut self,
        input: &mut MeasurementInput<'_>,
        slater_diff_len: usize,
        timer: &mut CTimer<TIMED>,
    ) -> Result<MeasurementOutput, StageError> {
        let tensor = tensor_class(input);
        let local_energy = if tensor {
            self.local_energy(input, timer)?
        } else {
            c_order_local_energy(input, timer)
        };
        let slater_diff = if slater_diff_len == 0 {
            Vec::new()
        } else if tensor {
            self.slater_diff(input, slater_diff_len, timer)?
        } else {
            self.c_order_slater_diff(input, slater_diff_len, timer)
        };
        Ok(MeasurementOutput {
            local_energy,
            slater_diff,
        })
    }

    /// Local energy: host diagonal terms plus the tensor-formulated real `CalH1` transfer
    /// energy, in the C `calculate_local_energy` section order (70 = diagonal, 71 = transfer).
    fn local_energy<const TIMED: bool>(
        &mut self,
        input: &mut MeasurementInput<'_>,
        timer: &mut CTimer<TIMED>,
    ) -> Result<Complex64, StageError> {
        let data = input.data;
        timer.start(70);
        let mut e = observables::calculate_hamiltonian_diagonal(input.ele_num, data);
        timer.stop(70);
        timer.start(71);
        let ip = input.ip;
        if !data.transfer_terms.is_empty() && ip.norm() != 0.0 {
            let transfer_energy = self.transfer_energy(input)?;
            e += Complex64::new(transfer_energy, 0.0);
        }
        timer.stop(71);
        observables::add_two_body_energy(
            &mut e,
            ip,
            data,
            input.state,
            input.ele_idx,
            input.ele_cfg,
            input.ele_num,
            input.ele_proj_cnt,
            timer,
        );
        Ok(e)
    }

    /// The real `CalH1` transfer energy through the tensor `new_ip` table (fast-path class).
    fn transfer_energy(&mut self, input: &mut MeasurementInput<'_>) -> Result<f64, StageError> {
        let data = input.data;
        let ctx = transfer_context(
            data,
            input.state,
            input.ele_idx,
            input.ele_cfg,
            input.ele_num,
        )?;
        let new_ip = self.transfer_new_ip(input, &ctx)?;
        Ok(fold_transfer_energy(input, &ctx, &new_ip))
    }

    /// Batched `new_ip` ratio table: for every active transfer term `t`,
    /// `new_ip[t] = -sum_qp w_qp * pf_qp * (sum_msj inv_qp[msa_t,msj] * S_qp[rsa_t,rsj])`,
    /// with the moved slot's column `msj == msa_t` reading the destination row `rsa_t` and
    /// every other column `msj` reading the unmoved `ele_idx`.
    fn transfer_new_ip(
        &mut self,
        input: &MeasurementInput<'_>,
        ctx: &TransferContext,
    ) -> Result<Vec<f64>, StageError> {
        let active = &ctx.active;
        if active.is_empty() || ctx.n_qp == 0 {
            return Ok(vec![0.0; active.len()]);
        }
        let (terms, n_qp, n_size, n_elec, n_site) =
            (active.len(), ctx.n_qp, ctx.n_size, ctx.n_elec, ctx.n_site);
        // Column-major [terms, n_qp, n_size]: index = t + terms * (qp + n_qp * msj). Every
        // element is written below, so the reused buffers need no clearing.
        let (mut a, mut b) = std::mem::take(&mut self.new_ip_operands);
        a.resize(terms * n_qp * n_size, 0.0);
        b.resize(terms * n_qp * n_size, 0.0);
        a.truncate(terms * n_qp * n_size);
        b.truncate(terms * n_qp * n_size);
        let slater = &input.state.slater_matrix.slater_elm_real;
        let inv = &input.state.slater_matrix.inv_m_real;
        let n_site2 = slater.n_site2();
        // Planes borrowed once (each `get` would re-borrow the host storage), and the term
        // axis innermost so the writes are contiguous.
        let inv_planes: Vec<&[f64]> = (0..n_qp).map(|qp| inv.qp_matrix_slice(qp)).collect();
        let slater_planes: Vec<&[f64]> = (0..n_qp).map(|qp| slater.qp_slice(qp)).collect();
        for msj in 0..n_size {
            let spin_offset = if msj < n_elec { 0 } else { n_site };
            let occupied = input.ele_idx[msj] as usize;
            for qp in 0..n_qp {
                let (inv_plane, slater_plane) = (inv_planes[qp], slater_planes[qp]);
                let start = terms * (qp + n_qp * msj);
                let (a_col, b_col) = (&mut a[start..start + terms], &mut b[start..start + terms]);
                for ((a_t, b_t), act) in a_col.iter_mut().zip(b_col.iter_mut()).zip(active) {
                    let site = if msj == act.msa { act.ri } else { occupied };
                    *a_t = inv_plane[act.msa * n_size + msj];
                    *b_t = slater_plane[act.rsa * n_site2 + site + spin_offset];
                }
            }
        }
        let weights = input
            .data
            .qp_weights
            .as_ref()
            .expect("n_qp > 0 requires QP weights");
        let weights = complex_as_interleaved(&weights.qp_full_weight[..n_qp]);
        let pf = &input.state.slater_matrix.pf_m_real[..n_qp];
        let (cube, qp_shape, weight_shape, weight_stride) =
            ([terms, n_qp, n_size], [n_qp], [n_qp], [2_isize]);
        let new_ip = self.exec(|engine| {
            let a_t = TypedTensorView::from_col_major(&cube, &a)?;
            let b_t = TypedTensorView::from_col_major(&cube, &b)?;
            let ratio = a_t.dot_general(&b_t, batched_dot(2, 2), engine)?;
            let pf_t = TypedTensorView::from_col_major(&qp_shape, pf)?;
            // The real parts of the complex QP weights, read in place (stride 2 over the
            // interleaved re/im pairs), not rebuilt per sample.
            let w_t = TypedTensorView::from_slice(weight_shape, weight_stride, 0, weights)?;
            // `new_pf = -(ratio * pf)` then `new_ip = sum_qp w * new_pf`: the C grouping,
            // with only the QP summation order left to the tensor reduction.
            let new_pf = ratio.mul(&pf_t, engine)?.neg(engine)?;
            let new_ip = new_pf.dot_general(&w_t, contract_into(1, 0), engine)?;
            Ok(new_ip.host_data()?.to_vec())
        });
        self.new_ip_operands = (a, b);
        new_ip
    }

    /// Slater-parameter derivative vector (the real QP-folded `SlaterElmDiff`).
    fn slater_diff<const TIMED: bool>(
        &mut self,
        input: &mut MeasurementInput<'_>,
        slater_diff_len: usize,
        timer: &mut CTimer<TIMED>,
    ) -> Result<Vec<Complex64>, StageError> {
        let mut out = vec![Complex64::new(0.0, 0.0); slater_diff_len];
        let data = input.data;
        let ip = input.ip;
        let n_site = data.modpara.nsite.max(0) as usize;
        let n_elec = data.modpara.nelec.max(0) as usize;
        if n_site == 0 || n_elec == 0 || ip.norm() == 0.0 {
            return Ok(out);
        }
        let weights = match data.qp_weights.as_ref() {
            Some(weights) => weights,
            None => return Ok(out),
        };
        let n_qp_full = weights
            .qp_full_weight
            .len()
            .min(input.state.slater_matrix.pf_m.len());
        let n_slater = mvmc_expert_parsers::utils::parameter_init::n_slater(data);
        if n_qp_full == 0 || n_slater == 0 || out.len() < 2 * n_slater {
            return Ok(out);
        }
        let n_sp_gauss_leg = data.modpara.nsp_gauss_leg.max(1) as usize;
        if !slater_derivative::real_slater_weights(weights, n_qp_full, n_sp_gauss_leg) {
            return Ok(self.c_order_slater_diff(input, slater_diff_len, timer));
        }
        if input.state.slater_matrix.pf_m_real.is_empty() {
            return Ok(self.c_order_slater_diff(input, slater_diff_len, timer));
        }
        timer.start_diag(930, timer.diagnostics.slater);
        // The translation/orbital tables are the exact construction of the C-order kernel.
        let tables = slater_derivative::build_trans_orb_tables(data, input.ele_idx);
        let complete_maps = slater_derivative::complete_translation_maps(data);
        let n_size = tables.n_size;
        let n_sp = tables.n_sp_gauss_leg;
        let n_slater = tables.n_slater;
        let nn = n_size * n_size;
        let mut acc = vec![0.0_f64; n_slater];
        let pf_m = &input.state.slater_matrix.pf_m_real;
        let inv = &input.state.slater_matrix.inv_m_real;
        // Translation sectors with any QP; sector `trans` owns QPs `trans*n_sp ..`.
        let sectors = tables.n_trans.min(n_qp_full.div_ceil(n_sp));
        if sectors * n_sp > inv.n_qp_full() {
            return unsupported("the inverse table holds fewer planes than the QP sectors");
        }
        let active = |trans: usize| complete_maps || trans < tables.n_mp_trans;
        // Column-major [4, n_sp, T]: block = (msi block) * 2 + (msj block) with the C
        // `SlaterElmDiff` coefficients cs / -cc / ss / -cs. Skipped sectors, QPs past
        // `n_qp_full` and missing spin-projection weights stay zero.
        let mut w = vec![0.0_f64; 4 * n_sp * sectors];
        for trans in (0..sectors).filter(|&t| active(t)) {
            for s in 0..n_sp {
                let qp = trans * n_sp + s;
                let spidx = qp % n_sp;
                if qp >= n_qp_full
                    || spidx >= weights.spgl_cos_sin.len()
                    || spidx >= weights.spgl_cos_cos.len()
                    || spidx >= weights.spgl_sin_sin.len()
                {
                    continue;
                }
                let pf = pf_m[qp];
                let wr = weights.qp_full_weight[qp].re;
                let cs = pf * weights.spgl_cos_sin[spidx].re;
                let cc = pf * weights.spgl_cos_cos[spidx].re;
                let ss = pf * weights.spgl_sin_sin[spidx].re;
                let k = 4 * (s + n_sp * trans);
                w[k] = wr * cs;
                w[k + 1] = -wr * cc;
                w[k + 2] = wr * ss;
                w[k + 3] = -wr * cs;
            }
        }
        // The inverse planes in place: element (s, k, trans) of the strided view is entry `k`
        // of the column-major plane `qp = trans * n_sp + s` in the padded `InvMColMajor`
        // storage (plane stride `n*n + 1`). One batched contraction over the QP axis.
        let a =
            self.exec(|engine| sector_qp_reduction(engine, &w, n_sp, sectors, nn, inv.as_slice()))?;
        // `a` is [4, n*n, T] (batch axis last): element (block, k, trans).
        for trans in (0..sectors).filter(|&t| active(t)) {
            let base = trans * nn;
            for msi in 0..n_size {
                for msj in 0..n_size {
                    let orbidx = tables.trans_orb_idx[base + msi * n_size + msj];
                    if orbidx < 0 || orbidx as usize >= n_slater {
                        continue;
                    }
                    let block = usize::from(msi >= n_elec) * 2 + usize::from(msj >= n_elec);
                    let sign = tables.trans_orb_sgn[base + msi * n_size + msj] as f64;
                    // The C kernel's index `plane[msj + msi * n_size]`.
                    let k = msj + n_size * msi;
                    acc[orbidx as usize] += a[block + 4 * (k + nn * trans)] * sign;
                }
            }
        }
        // The final normalization of `reduce_qp_weighted_real_into`, unchanged.
        let inv_ip = crate::julia_complex::reciprocal(ip);
        for (orbidx, &value) in acc.iter().enumerate() {
            let value = Complex64::new(value, 0.0) * inv_ip;
            out[2 * orbidx] = value;
            out[2 * orbidx + 1] = value * Complex64::new(0.0, 1.0);
        }
        timer.stop_diag(930, timer.diagnostics.slater);
        Ok(out)
    }
}

impl MeasurementStages for TenferroMeasurement {
    fn label(&self) -> String {
        self.label.clone()
    }
    fn provider(&self) -> String {
        "tenferro direct API (CoreOps) + CpuEngine; tensor ratio tables".to_string()
    }

    fn measure_sample(
        &mut self,
        input: &mut MeasurementInput<'_>,
        slater_diff_len: usize,
        timing: &mut dyn MeasurementTiming,
    ) -> Result<MeasurementOutput, StageError> {
        if timing.enabled() {
            let mut timer = CTimer::<true>::new();
            timer.diagnostics = timing.diagnostics();
            let out = self.run(input, slater_diff_len, &mut timer)?;
            timing.merge_elapsed(&timer.elapsed_ns);
            Ok(out)
        } else {
            let mut timer = CTimer::<false>::new();
            timer.diagnostics = timing.diagnostics();
            self.run(input, slater_diff_len, &mut timer)
        }
    }
}

// ---------------------------------------------------------------------------------------
// Shared host-side classification (tenferro and resident paths)
// ---------------------------------------------------------------------------------------

/// One transfer term whose Pfaffian ratio must be evaluated by the tensor contraction.
struct ActiveTerm {
    /// Electron slot `mj + spin * Ne` being moved.
    msa: usize,
    /// Destination Slater row `ri + spin * Nsite`.
    rsa: usize,
    /// Destination site `ri` (the special column of the moved slot).
    ri: usize,
    /// Direct projection ratio of the hop.
    proj_ratio: f64,
}

/// How a transfer term contributes to the energy: an immediate real `g1` (density or zero)
/// or a deferred tensor-table lookup.
enum TermOutcome {
    Immediate(f64),
    Deferred(usize),
}

/// Term classification and dimensions of one sample's transfer energy.
struct TransferContext {
    n_site: usize,
    n_elec: usize,
    n_size: usize,
    n_qp: usize,
    outcomes: Vec<TermOutcome>,
    active: Vec<ActiveTerm>,
}

/// Whether a sample is in the class of the tensor formulation: real (not all-complex), non-FSZ,
/// no RBM, and the real `CalH1` fast path (real transfer coefficients, direct projection
/// tables) whenever the transfer energy is evaluated. Two-body terms are in the class: the
/// stage adds them with the C-order kernel after the tensor transfer energy, in C's order.
fn tensor_class(input: &mut MeasurementInput<'_>) -> bool {
    let data = input.data;
    if data.i_flg_orbital_general != 0
        || input.state.all_complex
        || input.state.slater_matrix.pf_m_real.is_empty()
        || data.has_rbm_terms()
    {
        return false;
    }
    if data.transfer_terms.is_empty() || input.ip.norm() == 0.0 {
        return true;
    }
    observables::refresh_transfer_cache(data, input.state);
    observables::calh1_fast_path_available(input.state)
}

/// The C-order local energy (`calculate_local_energy*`) of a sample outside the tensor class.
fn c_order_local_energy<const TIMED: bool>(
    input: &mut MeasurementInput<'_>,
    timer: &mut CTimer<TIMED>,
) -> Complex64 {
    if input.data.i_flg_orbital_general != 0 {
        observables::calculate_local_energy_fsz_timed(
            input.ip,
            input.data,
            input.state,
            input.ele_idx,
            input.ele_cfg,
            input.ele_num,
            input.ele_proj_cnt,
            input.ele_spn,
            timer,
        )
    } else {
        observables::calculate_local_energy_timed(
            input.ip,
            input.data,
            input.state,
            input.ele_idx,
            input.ele_cfg,
            input.ele_num,
            input.ele_proj_cnt,
            timer,
        )
    }
}

impl TenferroMeasurement {
    /// The C-order Slater derivative (`slater_elm_diff*`) of a sample the tensor fold does
    /// not cover (FSZ, complex, complex weights).
    fn c_order_slater_diff<const TIMED: bool>(
        &mut self,
        input: &mut MeasurementInput<'_>,
        slater_diff_len: usize,
        timer: &mut CTimer<TIMED>,
    ) -> Vec<Complex64> {
        let mut out = vec![Complex64::new(0.0, 0.0); slater_diff_len];
        if input.data.i_flg_orbital_general != 0 {
            slater_derivative::slater_elm_diff_fsz_with_scratch(
                &mut out,
                input.ip,
                input.ele_idx,
                input.ele_spn,
                input.data,
                &input.state.slater_matrix,
                &mut self.slater_scratch,
            );
        } else {
            timer.start_diag(930, timer.diagnostics.slater);
            slater_derivative::slater_elm_diff_with_scratch_timed(
                &mut out,
                input.ip,
                input.ele_idx,
                input.data,
                &input.state.slater_matrix,
                !input.state.all_complex,
                &mut self.slater_scratch,
                timer,
            );
            timer.stop_diag(930, timer.diagnostics.slater);
        }
        out
    }
}

/// Classify the transfer terms of one sample in the exact order of `calh1_real_fast`: a term
/// either has an immediate real `g1` (density or zero) or defers to the `new_ip` ratio table.
fn transfer_context(
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
) -> Result<TransferContext, StageError> {
    let n_site = data.modpara.nsite.max(0) as usize;
    let n_elec = data.modpara.nelec.max(0) as usize;
    let n_size = 2 * n_elec;
    let pf_m_real = &state.slater_matrix.pf_m_real;
    let n_qp = data
        .qp_weights
        .as_ref()
        .map_or(0, |w| w.qp_full_weight.len().min(pf_m_real.len()));
    if ele_idx.len() < n_size
        || ele_idx
            .iter()
            .any(|&site| site < 0 || site as usize >= n_site)
    {
        return unsupported("the measurement stage requires a valid ele_idx");
    }
    let tables = state.transfer_cache.direct_tables.as_ref().ok_or_else(|| {
        StageError::Unsupported(
            "the measurement stage requires the real CalH1 fast path \
                 (real transfer coefficients, no RBM, direct projection tables)"
                .to_string(),
        )
    })?;
    let mut outcomes = Vec::with_capacity(state.transfer_cache.terms.len());
    let mut active: Vec<ActiveTerm> = Vec::new();
    for term in &state.transfer_cache.terms {
        let (ri, rj) = (term.site1, term.site2);
        let (spin_create, spin_annihilate) = (term.spin1, term.spin2);
        let dst = ri + spin_create as usize * n_site;
        let src = rj + spin_annihilate as usize * n_site;
        if spin_create == spin_annihilate && ri == rj {
            outcomes.push(TermOutcome::Immediate(ele_num[src] as f64));
        } else if spin_create != spin_annihilate
            || ele_num[dst] == 1
            || ele_num[src] == 0
            || ele_cfg[src] < 0
        {
            outcomes.push(TermOutcome::Immediate(0.0));
        } else {
            let mj = ele_cfg[src] as usize;
            let msa = mj + spin_annihilate as usize * n_elec;
            if msa >= n_size {
                return unsupported(
                    "the measurement stage requires a valid electron configuration",
                );
            }
            let proj_ratio = observables::calh1_direct_projection_ratio_moved(
                rj,
                ri,
                spin_annihilate as usize,
                ele_num,
                tables,
            );
            outcomes.push(TermOutcome::Deferred(active.len()));
            active.push(ActiveTerm {
                msa,
                rsa: ri + spin_annihilate as usize * n_site,
                ri,
                proj_ratio,
            });
        }
    }
    Ok(TransferContext {
        n_site,
        n_elec,
        n_size,
        n_qp,
        outcomes,
        active,
    })
}

/// The term-ordered transfer energy from a `new_ip` ratio table (the C fold):
/// `-sum_terms value * (immediate | proj_ratio * new_ip / ip)`.
fn fold_transfer_energy(
    input: &MeasurementInput<'_>,
    ctx: &TransferContext,
    new_ip: &[f64],
) -> f64 {
    let mut transfer_energy = 0.0;
    for (term, outcome) in input.state.transfer_cache.terms.iter().zip(&ctx.outcomes) {
        let g1 = match *outcome {
            TermOutcome::Immediate(value) => value,
            TermOutcome::Deferred(index) => {
                ctx.active[index].proj_ratio * new_ip[index] / input.ip.re
            }
        };
        transfer_energy -= term.value.re * g1;
    }
    transfer_energy
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    fn lcg(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        }
    }

    /// `[b, s] x [s, m, n] -> [b, m, n]` keeps the free dimensions in order (column-major).
    #[test]
    fn contract_into_keeps_free_dimension_order() {
        let mut engine = tenferro_cpu::CpuEngine::serial();
        for (b, s, m, n) in [(2usize, 3usize, 5usize, 7usize), (4, 8, 16, 16)] {
            let mut next = lcg(987_654_321);
            let lhs: Vec<f64> = (0..b * s).map(|_| next()).collect();
            let rhs: Vec<f64> = (0..s * m * n).map(|_| next()).collect();
            let (ls, rs) = ([b, s], [s, m, n]);
            let l = TypedTensorView::from_col_major(&ls, &lhs).unwrap();
            let r = TypedTensorView::from_col_major(&rs, &rhs).unwrap();
            let out = l.dot_general(&r, contract_into(1, 0), &mut engine).unwrap();
            let out = out.host_data().unwrap();
            assert_eq!(out.len(), b * m * n);
            for nn_ in 0..n {
                for mm in 0..m {
                    for bb in 0..b {
                        let expected: f64 = (0..s)
                            .map(|ss| lhs[bb + b * ss] * rhs[ss + s * (mm + m * nn_)])
                            .sum();
                        let actual = out[bb + b * (mm + m * nn_)];
                        assert!(
                            (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                            "b={bb} m={mm} n={nn_}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    /// The batched sector reduction on padded `InvMColMajor` storage against the explicit
    /// `SlaterElmDiff` sum, pinning the strided view (plane stride `n*n + 1`) and the
    /// `[4, n*n, T]` output order.
    #[test]
    fn sector_reduction_matches_the_slater_elm_diff_sum() {
        let mut engine = tenferro_cpu::CpuEngine::serial();
        for (n_sp, sectors, n) in [(1usize, 1usize, 4usize), (3, 2, 4), (2, 5, 6)] {
            let nn = n * n;
            let mut next = lcg(202_605_180);
            let w: Vec<f64> = (0..4 * n_sp * sectors).map(|_| next()).collect();
            // Padded storage; the pad slots hold values that must never be read.
            let storage: Vec<f64> = (0..n_sp * sectors * (nn + 1))
                .map(|k| if k % (nn + 1) == nn { f64::NAN } else { next() })
                .collect();
            let a = sector_qp_reduction(&mut engine, &w, n_sp, sectors, nn, &storage).unwrap();
            assert_eq!(a.len(), sectors * 4 * nn);
            for trans in 0..sectors {
                for block in 0..4 {
                    for k in 0..nn {
                        let expected: f64 = (0..n_sp)
                            .map(|s| {
                                let qp = trans * n_sp + s;
                                w[block + 4 * (s + n_sp * trans)] * storage[qp * (nn + 1) + k]
                            })
                            .sum();
                        let actual = a[block + 4 * (k + nn * trans)];
                        assert!(
                            (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                            "n_sp={n_sp} T={sectors} trans={trans} block={block} k={k}: \
                             {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}
