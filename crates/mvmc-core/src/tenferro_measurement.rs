//! tenferro measurement stage (issue #518 milestone 1): local energy and the
//! Slater-parameter derivative of one real, non-FSZ sample as tensor contractions.
//!
//! Every contraction uses tenferro's direct (non-AD) API on borrowed views of the host buffers
//! under one engine borrow (issue #753).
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
//!   orbital index table. The final normalization shares the C Slater reciprocal.
//!
//! # Coverage (issue #778)
//!
//! Real normal states with direct projection tables and no RBM use the tensor transfer
//! energy and sector contraction above. Two-body terms retain C section order.
//! Other inputs keep the C-order local energy for the specialized Pfaffian ratios.
//! Real normal RBM derivatives use the same sector contraction. For complex normal
//! and general orbitals we scatter into the ordered orbital table first, then
//! apply the QP weights with a nonconjugating tenferro product. Truncated CG retains
//! the ordered fold because reassociation can change its stopping decision.
//!
//! # Numerical contract
//!
//! The tensor contractions re-associate sums that the C-order kernels evaluate as
//! sequential chains: the QP fold of the Slater derivative and the electron-slot dot
//! product of `new_ip`. Deviations are bounded by the reordering terms
//! (`n * eps * sum |a b|`), validated against the C-order kernels with explicit
//! tolerances in `crates/mvmc-core/tests/measurement_tenferro_518.rs`. The C 1.4.0 fixtures stay
//! the numerical authority; since #778 this stage is the only production measurement.

use num_complex::Complex64;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{DotGeneralConfig, Engine, TypedTensorView};

use crate::c_timer::CTimer;
use crate::observables;
use crate::slater_derivative;
use crate::state::VmcOptimizationState;
use crate::tenferro_engine::{SerialEngine, StageError};
use crate::threading;
use mvmc_expert_parsers::ExpertModeData;

/// The interleaved `[re, im, re, im, ...]` `f64` storage of a complex slice.
fn complex_as_interleaved(values: &[Complex64]) -> &[f64] {
    // SAFETY: `Complex<f64>` is `#[repr(C)]` with fields `re`, `im`, so a slice of `len`
    // complex values is `2 len` contiguous, aligned `f64`s with the same lifetime.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<f64>(), 2 * values.len()) }
}

/// Inputs of one saved-sample measurement. The runner's working Slater tables
/// (already swapped in) hold the sample.
pub struct MeasurementInput<'a> {
    /// Immutable physics configuration.
    pub data: &'a ExpertModeData,
    /// Mutable optimizer state whose working Slater tables hold this sample.
    pub state: &'a mut VmcOptimizationState,
    /// Overlap `<phi|Psi>` of the sample.
    pub ip: Complex64,
    /// Electron sites `[2 * Ne]` of the sample.
    pub ele_idx: &'a [i64],
    /// Electron-configuration descriptors.
    pub ele_cfg: &'a [i64],
    /// Site occupation numbers.
    pub ele_num: &'a [i64],
    /// Projection counts.
    pub ele_proj_cnt: &'a [i64],
    /// Electron spins `[2 * Ne]` (FSZ mode; empty otherwise).
    pub ele_spn: &'a [i64],
}

/// Result of [`TenferroMeasurement::measure_sample`].
#[derive(Debug, Clone, PartialEq)]
pub struct MeasurementOutput {
    /// Local energy `<phi|H|Psi>/<phi|Psi>`.
    pub local_energy: Complex64,
    /// Slater-parameter derivative block (`2 * n_slater` real/imaginary pairs); empty when the
    /// runner did not request it.
    pub slater_diff: Vec<Complex64>,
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
    engine: SerialEngine,
    /// CalH1 gather operands `[terms, n_qp, n_size]`, kept between samples: a fresh pair per
    /// sample is large enough to be mapped and zero-faulted by the allocator on every call,
    /// which cost more than the contraction (#753).
    new_ip_operands: (Vec<f64>, Vec<f64>),
    /// Scratch of the C-order Slater derivative, for the samples outside the tensor class.
    slater_scratch: slater_derivative::SlaterDerivativeScratch,
}

impl Default for TenferroMeasurement {
    fn default() -> Self {
        Self::new()
    }
}

impl TenferroMeasurement {
    /// The stage on a new serial CPU engine.
    pub fn new() -> Self {
        Self {
            engine: SerialEngine::new(),
            new_ip_operands: Default::default(),
            slater_scratch: slater_derivative::SlaterDerivativeScratch::new(),
        }
    }

    /// Compute the local energy and (when `slater_diff_len > 0`) the Slater-parameter
    /// derivative of one sample. `slater_diff_len` is the number of complex slots the runner
    /// reserves for the derivative (the truncated length of the `SROptO` Slater block).
    pub fn measure_sample<const TIMED: bool>(
        &mut self,
        input: &mut MeasurementInput<'_>,
        slater_diff_len: usize,
        timer: &mut CTimer<TIMED>,
    ) -> Result<MeasurementOutput, StageError> {
        let tensor = input.data.backflow.is_none() && tensor_class(input);
        let local_energy = if tensor {
            self.local_energy(input, timer)?
        } else {
            c_order_local_energy(input, timer)
        };
        let slater_diff = if slater_diff_len == 0 {
            Vec::new()
        } else if tensor
            || (input.data.has_rbm_terms()
                && input.data.modpara.nsrcg == 0
                && input.data.i_flg_orbital_general == 0
                && !input.state.all_complex
                && input.data.backflow.is_none())
        {
            // RBM changes the local energy ratio but has no Slater derivative.
            self.slater_diff(input, slater_diff_len, timer)?
        } else {
            self.scatter_slater_diff(input, slater_diff_len, timer)?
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
            e.re = self.fold_transfers(e.re, input)?;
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

    /// Continue the real diagonal fold using the tensor `new_ip` table.
    fn fold_transfers(
        &mut self,
        energy: f64,
        input: &mut MeasurementInput<'_>,
    ) -> Result<f64, StageError> {
        let data = input.data;
        let ctx = transfer_context(
            data,
            input.state,
            input.ele_idx,
            input.ele_cfg,
            input.ele_num,
        )?;
        let new_ip = self.transfer_new_ip(input, &ctx)?;
        Ok(fold_transfer_energy(energy, input, &ctx, &new_ip))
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
                    *b_t = slater_plane[act.rsa + n_site2 * (site + spin_offset)];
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
        let new_ip = self.engine.exec(|engine| {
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
            return self.scatter_slater_diff(input, slater_diff_len, timer);
        }
        if input.state.slater_matrix.pf_m_real.is_empty() {
            return self.scatter_slater_diff(input, slater_diff_len, timer);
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
            return Err(StageError(
                "the inverse table holds fewer planes than the QP sectors".into(),
            ));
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
        let a = self
            .engine
            .exec(|engine| sector_qp_reduction(engine, &w, n_sp, sectors, nn, inv.as_slice()))?;
        // `a` is [4, n*n, T] (batch axis last): element (block, k, trans).
        for trans in (0..sectors).filter(|&t| active(t)) {
            for msi in 0..n_size {
                for msj in 0..n_size {
                    let idx = slater_derivative::trans_orb_offset(n_size, trans, msi, msj);
                    let orbidx = tables.trans_orb_idx[idx];
                    if orbidx < 0 || orbidx as usize >= n_slater {
                        continue;
                    }
                    let block = usize::from(msi >= n_elec) * 2 + usize::from(msj >= n_elec);
                    let sign = tables.trans_orb_sgn[idx] as f64;
                    // The C kernel's index `plane[msj + msi * n_size]`.
                    let k = msj + n_size * msi;
                    acc[orbidx as usize] += a[block + 4 * (k + nn * trans)] * sign;
                }
            }
        }
        // Share the normalization of `reduce_qp_weighted_real_into`.
        let inv_ip = slater_derivative::inverse_overlap(ip);
        for (orbidx, &value) in acc.iter().enumerate() {
            let value = Complex64::new(value, 0.0) * inv_ip;
            out[2 * orbidx] = value;
            out[2 * orbidx + 1] = value * Complex64::new(0.0, 1.0);
        }
        timer.stop_diag(930, timer.diagnostics.slater);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------
// Host-side classification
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
/// or a deferred tensor-table lookup. A deferred term carries its operands
/// until it gets a compact, input-ordered index in the active table.
enum TermOutcome<T> {
    Immediate(f64),
    Deferred(T),
}

/// Term classification and dimensions of one sample's transfer energy.
struct TransferContext {
    n_site: usize,
    n_elec: usize,
    n_size: usize,
    n_qp: usize,
    outcomes: Vec<TermOutcome<usize>>,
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
    /// Scatter orbital entries in C order before reducing the QP axis.
    fn scatter_slater_diff<const TIMED: bool>(
        &mut self,
        input: &mut MeasurementInput<'_>,
        slater_diff_len: usize,
        timer: &mut CTimer<TIMED>,
    ) -> Result<Vec<Complex64>, StageError> {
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
                (input.data.modpara.nsrcg == 0).then_some(&mut self.engine),
            )?;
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
                // Truncated CG is sensitive to reassociation of the QP sum.
                (input.data.modpara.nsrcg == 0).then_some(&mut self.engine),
            )?;
            timer.stop_diag(930, timer.diagnostics.slater);
        }
        Ok(out)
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
        return Err(StageError(
            "the measurement stage requires a valid ele_idx".into(),
        ));
    }
    let tables = state.transfer_cache.direct_tables.as_ref().ok_or_else(|| {
        StageError(
            "the measurement stage requires the real CalH1 fast path \
                 (real transfer coefficients, no RBM, direct projection tables)"
                .to_string(),
        )
    })?;
    let terms = &state.transfer_cache.terms;
    // Only independent host work runs on the inner pool. Each active hop
    // scans the Jastrow columns once, independent of the number of QPs.
    let cost = threading::scaled_cost_ns(n_size, n_site * threading::ELEMENT_COST_NS);
    let parallel = threading::inner_parallel_work(terms.len(), cost);
    let _scope = threading::profile_scope(parallel, terms.len());
    let observed = threading::observe_kernel(threading::ObservedWork::Term, parallel);
    let classify = |term: &crate::state::TransferTermMetadata| {
        let _entry = observed.enter_item();
        let (ri, rj) = (term.site1, term.site2);
        let (spin_create, spin_annihilate) = (term.spin1, term.spin2);
        let dst = ri + spin_create as usize * n_site;
        let src = rj + spin_annihilate as usize * n_site;
        if spin_create == spin_annihilate && ri == rj {
            Ok(TermOutcome::Immediate(ele_num[src] as f64))
        } else if spin_create != spin_annihilate
            || ele_num[dst] == 1
            || ele_num[src] == 0
            || ele_cfg[src] < 0
            || !observables::sector_allows_hop(data, ele_num, dst, src)
        {
            Ok(TermOutcome::Immediate(0.0))
        } else {
            let mj = ele_cfg[src] as usize;
            let msa = mj + spin_annihilate as usize * n_elec;
            if msa >= n_size {
                return Err(StageError(
                    "the measurement stage requires a valid electron configuration".into(),
                ));
            }
            let proj_ratio = observables::calh1_direct_projection_ratio_moved(
                rj,
                ri,
                spin_annihilate as usize,
                ele_num,
                tables,
            );
            Ok(TermOutcome::Deferred(ActiveTerm {
                msa,
                rsa: ri + spin_annihilate as usize * n_site,
                ri,
                proj_ratio,
            }))
        }
    };
    let mut outcomes = Vec::with_capacity(terms.len());
    let mut active = Vec::new();
    let mut record = |outcome| {
        outcomes.push(match outcome {
            TermOutcome::Immediate(value) => TermOutcome::Immediate(value),
            TermOutcome::Deferred(term) => {
                active.push(term);
                TermOutcome::Deferred(active.len() - 1)
            }
        });
    };
    if parallel {
        // Ordered blocks preserve both the first configuration error and
        // the serial order of the tenferro inputs and final energy fold.
        for block in threading::static_blocks(terms.len(), |start, end| {
            terms[start..end]
                .iter()
                .map(classify)
                .collect::<Result<Vec<_>, _>>()
        }) {
            for term in block? {
                record(term);
            }
        }
    } else {
        for term in terms {
            record(classify(term)?);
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

/// Serial C `calham_real.c` keeps `myEnergy` across the diagonal and transfer
/// loops. Only the Green ratios are independent of the preceding terms.
fn fold_transfer_energy(
    mut energy: f64,
    input: &MeasurementInput<'_>,
    ctx: &TransferContext,
    new_ip: &[f64],
) -> f64 {
    for (term, outcome) in input.state.transfer_cache.terms.iter().zip(&ctx.outcomes) {
        let g1 = match *outcome {
            TermOutcome::Immediate(value) => value,
            TermOutcome::Deferred(index) => {
                ctx.active[index].proj_ratio * new_ip[index] / input.ip.re
            }
        };
        energy -= term.value.re * g1;
    }
    energy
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
