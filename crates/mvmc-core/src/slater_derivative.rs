//! Slater-parameter derivative scratch and QP-weighted reductions.

use crate::tenferro_engine::{SerialEngine, StageError};
use mvmc_expert_parsers::ExpertModeData;
use num_complex::Complex64;
use tenferro_tensor::{
    DotGeneralConfig, TensorViewMut, TensorWrite, TypedTensor, TypedTensorView, TypedTensorViewMut,
};

use crate::c_timer::CTimer;
use crate::state::SlaterMatrixData;

type ComplexTensor = TypedTensor<Complex64>;

/// Both SlaterElmDiff_fcmp and SlaterElmDiff_fsz form the double-complex
/// reciprocal once, then multiply each derivative by it. Keep the C runtime
/// quotient order even for real input because centering amplifies roundoff.
pub(crate) fn inverse_overlap(ip: Complex64) -> Complex64 {
    crate::c_complex::divide(Complex64::ONE, ip)
}

pub(crate) struct SlaterDerivativeScratch {
    /// Real-mode QP/orbital accumulation (`[qp][orbital]`): the real main
    /// calculation has no imaginary parts, so it never touches `qp_orbital`.
    qp_orbital_real: Vec<f64>,
    qp_orbital: Option<ComplexTensor>,
    weighted_orbital: Option<ComplexTensor>,
    n_slater: usize,
    n_qp_full: usize,
}

impl SlaterDerivativeScratch {
    pub(crate) fn new() -> Self {
        Self {
            qp_orbital_real: Vec::new(),
            qp_orbital: None,
            weighted_orbital: None,
            n_slater: 0,
            n_qp_full: 0,
        }
    }

    pub(crate) fn ensure_shape(&mut self, n_slater: usize, n_qp_full: usize) {
        if self.qp_orbital.is_some() && self.n_slater == n_slater && self.n_qp_full == n_qp_full {
            return;
        }

        self.qp_orbital = Some(
            tenferro_tensor::TypedTensor::<Complex64>::from_vec_col_major(
                vec![n_slater, n_qp_full],
                vec![Complex64::new(0.0, 0.0); n_slater * n_qp_full],
            )
            .expect("SlaterDerivativeScratch shape and data length must match"),
        );
        self.weighted_orbital = Some(
            tenferro_tensor::TypedTensor::<Complex64>::from_vec_col_major(
                vec![n_slater],
                vec![Complex64::new(0.0, 0.0); n_slater],
            )
            .expect("SlaterDerivativeScratch weighted shape and data length must match"),
        );
        self.n_slater = n_slater;
        self.n_qp_full = n_qp_full;
    }

    pub(crate) fn zero_qp_orbital(&mut self) {
        let data = self
            .qp_orbital
            .as_mut()
            .expect("SlaterDerivativeScratch::ensure_shape must be called first")
            .host_data_mut()
            .expect("SlaterDerivativeScratch requires host-backed storage");
        data.fill(Complex64::new(0.0, 0.0));
    }

    pub(crate) fn zero_qp_orbital_real(&mut self, len: usize) {
        self.qp_orbital_real.clear();
        self.qp_orbital_real.resize(len, 0.0);
    }

    /// Real-mode counterpart of [`Self::reduce_qp_weighted_complex_into`]. The weights have
    /// zero imaginary parts (checked by the caller) and the buffer is real, so each
    /// complex term `w * b` has the real part `w.re * b` exactly and a zero imaginary
    /// part; folding the QP terms in the same order gives the identical real parts.
    pub(crate) fn reduce_qp_weighted_real_into(
        &self,
        weights: &[Complex64],
        ip: Complex64,
        sr_opt_o: &mut [Complex64],
    ) {
        if self.n_slater == 0 || self.n_qp_full == 0 || ip.norm() == 0.0 {
            return;
        }
        assert!(
            sr_opt_o.len() >= 2 * self.n_slater,
            "Slater derivative output must have real/imag slots for every orbital"
        );
        assert_eq!(weights.len(), self.n_qp_full);
        let inv_ip = inverse_overlap(ip);
        for orbidx in 0..self.n_slater {
            let mut acc = 0.0;
            for (qpidx, weight) in weights.iter().enumerate() {
                acc += weight.re * self.qp_orbital_real[qpidx * self.n_slater + orbidx];
            }
            let acc = Complex64::new(acc, 0.0) * inv_ip;
            sr_opt_o[2 * orbidx] = acc;
            sr_opt_o[2 * orbidx + 1] = acc * Complex64::new(0.0, 1.0);
        }
    }

    pub(crate) fn add_qp_orbital(&mut self, qpidx: usize, orbidx: usize, value: Complex64) {
        debug_assert!(qpidx < self.n_qp_full);
        debug_assert!(orbidx < self.n_slater);
        let offset = qpidx * self.n_slater + orbidx;
        let data = self
            .qp_orbital
            .as_mut()
            .expect("SlaterDerivativeScratch::ensure_shape must be called first")
            .host_data_mut()
            .expect("SlaterDerivativeScratch requires host-backed storage");
        data[offset] += value;
    }

    #[cfg(test)]
    fn qp_orbital_host_data(&self) -> &[Complex64] {
        self.qp_orbital
            .as_ref()
            .expect("SlaterDerivativeScratch::ensure_shape must be called first")
            .host_data()
            .expect("SlaterDerivativeScratch requires host-backed storage")
    }

    fn weighted_qp(
        &mut self,
        engine: Option<&mut SerialEngine>,
        weights: &[Complex64],
    ) -> Result<&[Complex64], StageError> {
        let buffer = self.qp_orbital.as_ref().unwrap().host_data().unwrap();
        let weighted = self
            .weighted_orbital
            .as_mut()
            .unwrap()
            .host_data_mut()
            .unwrap();
        if let Some(engine) = engine {
            // C SlaterElmDiff uses the QP phase directly, without conjugation.
            // Keep the ordered orbital scatter and write into reusable scratch.
            engine.exec(|e| {
                let a = TypedTensorView::from_col_major(&[self.n_slater, self.n_qp_full], buffer)?
                    .into_tensor_read()?;
                let w = TypedTensorView::from_col_major(&[self.n_qp_full], weights)?
                    .into_tensor_read()?;
                let out = TypedTensorViewMut::from_col_major(&[self.n_slater], weighted)?;
                let config = DotGeneralConfig {
                    lhs_contracting_dims: [1].into_iter().collect(),
                    rhs_contracting_dims: [0].into_iter().collect(),
                    lhs_batch_dims: Default::default(),
                    rhs_batch_dims: Default::default(),
                };
                e.dot_general_read_into(
                    a,
                    w,
                    &config,
                    TensorWrite::from_view(TensorViewMut::C64(out)),
                )
            })?;
        } else {
            // Julia _store_slater_sr_opt_o_fast! folds QP terms in order. A GEMM
            // contraction can reassociate/fuse this sum; a single ulp then changes
            // the truncated CG solution. Keep tensor storage and fold explicitly.
            for (orbidx, value) in weighted.iter_mut().enumerate() {
                let mut acc = Complex64::new(0.0, 0.0);
                for (qpidx, &weight) in weights.iter().enumerate() {
                    acc += weight * buffer[qpidx * self.n_slater + orbidx];
                }
                *value = acc;
            }
        }
        Ok(weighted)
    }

    pub(crate) fn reduce_qp_weighted_complex_into(
        &mut self,
        engine: Option<&mut SerialEngine>,
        weights: &[Complex64],
        ip: Complex64,
        sr_opt_o: &mut [Complex64],
    ) -> Result<(), StageError> {
        if self.n_slater == 0 || self.n_qp_full == 0 || ip.norm() == 0.0 {
            return Ok(());
        }
        assert!(
            sr_opt_o.len() >= 2 * self.n_slater,
            "Slater derivative output must have real/imag slots for every orbital"
        );
        assert_eq!(weights.len(), self.n_qp_full);
        let weighted_data = self.weighted_qp(engine, weights)?;
        let inv_ip = inverse_overlap(ip);
        for (orbidx, &value) in weighted_data.iter().enumerate() {
            let acc = value * inv_ip;
            sr_opt_o[2 * orbidx] = acc;
            sr_opt_o[2 * orbidx + 1] = acc * Complex64::new(0.0, 1.0);
        }
        Ok(())
    }
}

impl Default for SlaterDerivativeScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Column-major `[msi, msj, translation]`. Inverse entries keep their separate
/// C derivative convention, with msj as the first index.
#[inline]
pub(crate) fn trans_orb_offset(n: usize, trans: usize, msi: usize, msj: usize) -> usize {
    msi + n * (msj + n * trans)
}

/// Translation/orbital scatter tables of one sample, built identically by the C-order kernel
/// and the tenferro measurement stage (issue #518).
pub(crate) struct TransOrbTables {
    /// Orbital index by electron pair and translation (`-1` = no orbital).
    pub trans_orb_idx: Vec<i64>,
    /// Interaction sign in the same layout.
    pub trans_orb_sgn: Vec<i64>,
    /// QP sectors per Gaussian-Legendre point (`NSPGaussLeg`).
    pub n_sp_gauss_leg: usize,
    /// Fixed translation sectors (`NMPTrans`).
    pub n_mp_trans: usize,
    /// Total sectors of the tables (`n_mp_trans * n_qp_opt_trans`).
    pub n_trans: usize,
    /// Number of unique Slater parameters.
    pub n_slater: usize,
    /// `2 * Ne`.
    pub n_size: usize,
}

/// Build [`TransOrbTables`] for the real, non-FSZ measurement (the exact construction of
/// `slater_elm_diff_with_scratch_timed`).
pub(crate) fn build_trans_orb_tables(data: &ExpertModeData, ele_idx: &[i64]) -> TransOrbTables {
    let n_site = data.modpara.nsite.max(0) as usize;
    let n_elec = data.modpara.nelec.max(0) as usize;
    let n_size = 2 * n_elec;
    let n_mp_trans = data.modpara.nmp_trans.unsigned_abs() as usize;
    let n_sp_gauss_leg = data.modpara.nsp_gauss_leg.max(1) as usize;
    let n_slater = mvmc_expert_parsers::utils::parameter_init::n_slater(data);
    // The orbital index/sign matrices are fixed by the input; reuse the cached ones
    // instead of rebuilding them from the term list for every sample.
    let built;
    let (orbital_idx, orbital_sgn) = match (&data.orbital_idx_matrix, &data.orbital_sgn_matrix) {
        (Some(idx), Some(sgn)) if idx.size() >= n_site && sgn.size() >= n_site => (idx, sgn),
        _ => {
            built = data.build_orbital_matrices();
            (&built.0, &built.1)
        }
    };
    let n_trans = n_mp_trans * data.n_qp_opt_trans.max(1) as usize;
    let mut trans_orb_idx = vec![-1_i64; n_trans * n_size * n_size];
    let mut trans_orb_sgn = vec![1_i64; n_trans * n_size * n_size];
    let (sector_tri, sector_sgn) = build_sector_translation(data, ele_idx);
    for trans_idx in 0..n_trans {
        let sbase = trans_idx * n_size;
        // Each cell is assigned once. Build columns contiguously and keep the
        // derivative accumulation below in C order.
        for msj in 0..n_size {
            let trj = sector_tri[sbase + msj];
            if trj < 0 {
                continue;
            }
            let sgnj = sector_sgn[sbase + msj];
            let indices = orbital_idx.column(trj as usize);
            let signs = orbital_sgn.column(trj as usize);
            for msi in 0..n_size {
                let tri = sector_tri[sbase + msi];
                if tri < 0 {
                    continue;
                }
                let idx = trans_orb_offset(n_size, trans_idx, msi, msj);
                trans_orb_idx[idx] = indices[tri as usize];
                trans_orb_sgn[idx] = sector_sgn[sbase + msi] * sgnj * signs[tri as usize];
            }
        }
    }
    TransOrbTables {
        trans_orb_idx,
        trans_orb_sgn,
        n_sp_gauss_leg,
        n_mp_trans,
        n_trans,
        n_slater,
        n_size,
    }
}

/// Per-sector translation of the electron sites, the exact `translated_site` walk of
/// [`build_trans_orb_tables`]: `tri[trans * n_size + msi]` (flattened, `-1` = invalid or a
/// sector the incomplete-map fast path skips) and `sgn[..]` is the translation sign. This is
/// the per-sample input of the device-resident Slater derivative (issue #518 milestone 2).
pub(crate) fn build_sector_translation(
    data: &ExpertModeData,
    ele_idx: &[i64],
) -> (Vec<i64>, Vec<i64>) {
    let n_site = data.modpara.nsite.max(0) as usize;
    let n_size = ele_idx.len().min(2 * data.modpara.nelec.max(0) as usize);
    let n_mp_trans = data.modpara.nmp_trans.unsigned_abs() as usize;
    let n_trans = n_mp_trans * data.n_qp_opt_trans.max(1) as usize;
    let skip_incomplete = !complete_translation_maps(data);
    let mut tri = vec![-1_i64; n_trans * n_size];
    let mut sgn = vec![1_i64; n_trans * n_size];
    for trans_idx in 0..n_trans {
        if skip_incomplete && trans_idx >= n_mp_trans {
            continue;
        }
        let mpidx = trans_idx % n_mp_trans.max(1);
        let optidx = trans_idx / n_mp_trans.max(1);
        for msi in 0..n_size {
            let ri = ele_idx.get(msi).copied().unwrap_or(-1);
            if ri < 0 || ri as usize >= n_site {
                continue;
            }
            let (t, s) = crate::qp::translated_site(data, ri as usize, optidx, mpidx, false);
            if t < n_site {
                tri[trans_idx * n_size + msi] = t as i64;
                sgn[trans_idx * n_size + msi] = s;
            }
        }
    }
    (tri, sgn)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn slater_elm_diff_with_scratch_timed<const TIMED: bool>(
    sr_opt_o: &mut [Complex64],
    ip: Complex64,
    ele_idx: &[i64],
    data: &ExpertModeData,
    slater_matrix: &SlaterMatrixData,
    use_real: bool,
    scratch: &mut SlaterDerivativeScratch,
    timer: &mut CTimer<TIMED>,
    engine: Option<&mut SerialEngine>,
) -> Result<(), StageError> {
    let n_site = data.modpara.nsite.max(0) as usize;
    let n_elec = data.modpara.nelec.max(0) as usize;
    let n_size = 2 * n_elec;
    if n_site == 0 || n_elec == 0 || ip.norm() == 0.0 {
        return Ok(());
    }
    let weights = match data.qp_weights.as_ref() {
        Some(weights) => weights,
        None => return Ok(()),
    };
    let n_qp_full = weights.qp_full_weight.len().min(slater_matrix.pf_m.len());
    let n_sp_gauss_leg = data.modpara.nsp_gauss_leg.max(1) as usize;
    let n_mp_trans = data.modpara.nmp_trans.unsigned_abs() as usize;
    let n_slater = mvmc_expert_parsers::utils::parameter_init::n_slater(data);
    if n_qp_full == 0 || n_slater == 0 || sr_opt_o.len() < 2 * n_slater {
        return Ok(());
    }

    let diag = timer.diagnostics.slater;
    timer.start_diag(932, diag);
    // The orbital index/sign matrices and the per-sector translation tables are fixed by the
    // input; `build_trans_orb_tables` reuses the cached matrices instead of rebuilding them
    // from the term list for every sample.
    let tables = build_trans_orb_tables(data, ele_idx);
    debug_assert_eq!(
        tables.n_trans * tables.n_size * tables.n_size,
        tables.trans_orb_idx.len()
    );

    timer.stop_diag(932, diag);
    timer.start_diag(931, diag);
    scratch.ensure_shape(n_slater, n_qp_full);
    scratch.zero_qp_orbital();
    timer.stop_diag(931, diag);
    timer.start_diag(933, diag);
    let complete_maps = complete_translation_maps(data);
    if use_real
        && !slater_matrix.pf_m_real.is_empty()
        && real_slater_weights(weights, n_qp_full, n_sp_gauss_leg)
    {
        scratch.zero_qp_orbital_real(n_slater * n_qp_full);
        // Adjacent Gauss points share a map. Read each strided entry once for
        // four independent planes while retaining C addition order within each.
        let available = weights
            .spgl_cos_sin
            .len()
            .min(weights.spgl_cos_cos.len())
            .min(weights.spgl_sin_sin.len());
        let scatter = if available >= n_sp_gauss_leg
            && n_sp_gauss_leg.is_multiple_of(4)
            && n_qp_full.is_multiple_of(4)
        {
            accumulate_slater_diff_real::<4>
        } else {
            accumulate_slater_diff_real::<1>
        };
        scatter(
            scratch,
            weights,
            slater_matrix,
            &tables,
            n_qp_full,
            available,
            complete_maps,
        );
        timer.stop_diag(933, diag);
        timer.start_diag(934, diag);
        scratch.reduce_qp_weighted_real_into(&weights.qp_full_weight[..n_qp_full], ip, sr_opt_o);
        timer.stop_diag(934, diag);
        return Ok(());
    }
    for qpidx in 0..n_qp_full {
        let trans_idx = qpidx / n_sp_gauss_leg;
        // Julia's generic fallback drops later OptTrans sectors; its complete
        // cached-map path handles every sector.
        if !complete_maps && trans_idx >= n_mp_trans {
            continue;
        }
        let spidx = qpidx % n_sp_gauss_leg;
        if spidx >= weights.spgl_cos_sin.len()
            || spidx >= weights.spgl_cos_cos.len()
            || spidx >= weights.spgl_sin_sin.len()
        {
            continue;
        }
        let pf = slater_matrix.pf_m[qpidx];
        let cs = pf * weights.spgl_cos_sin[spidx];
        let cc = pf * weights.spgl_cos_cos[spidx];
        let ss = pf * weights.spgl_sin_sin[spidx];
        let inv_plane = slater_matrix.inv_m.qp_matrix_slice(qpidx);

        for msi in 0..n_elec {
            for msj in 0..n_elec {
                let idx = trans_orb_offset(n_size, trans_idx, msi, msj);
                accumulate_slater_diff(
                    scratch,
                    qpidx,
                    n_slater,
                    tables.trans_orb_idx[idx],
                    tables.trans_orb_sgn[idx],
                    inv_plane[msj + msi * n_size] * cs,
                );
            }
            for msj in n_elec..n_size {
                let idx = trans_orb_offset(n_size, trans_idx, msi, msj);
                accumulate_slater_diff(
                    scratch,
                    qpidx,
                    n_slater,
                    tables.trans_orb_idx[idx],
                    tables.trans_orb_sgn[idx],
                    -inv_plane[msj + msi * n_size] * cc,
                );
            }
        }
        for msi in n_elec..n_size {
            for msj in 0..n_elec {
                let idx = trans_orb_offset(n_size, trans_idx, msi, msj);
                accumulate_slater_diff(
                    scratch,
                    qpidx,
                    n_slater,
                    tables.trans_orb_idx[idx],
                    tables.trans_orb_sgn[idx],
                    inv_plane[msj + msi * n_size] * ss,
                );
            }
            for msj in n_elec..n_size {
                let idx = trans_orb_offset(n_size, trans_idx, msi, msj);
                accumulate_slater_diff(
                    scratch,
                    qpidx,
                    n_slater,
                    tables.trans_orb_idx[idx],
                    tables.trans_orb_sgn[idx],
                    -inv_plane[msj + msi * n_size] * cs,
                );
            }
        }
    }

    timer.stop_diag(933, diag);
    timer.start_diag(934, diag);
    scratch.reduce_qp_weighted_complex_into(
        engine,
        &weights.qp_full_weight[..n_qp_full],
        ip,
        sr_opt_o,
    )?;
    timer.stop_diag(934, diag);
    Ok(())
}

/// Whether the real main calculation can run the Slater derivative on the real inverse
/// and Pfaffian tables alone (the complex tables then need not be refreshed).
pub(crate) fn real_slater_derivative_available(data: &ExpertModeData, n_qp_full: usize) -> bool {
    let n_sp_gauss_leg = data.modpara.nsp_gauss_leg.max(1) as usize;
    data.qp_weights
        .as_ref()
        .is_none_or(|weights| real_slater_weights(weights, n_qp_full, n_sp_gauss_leg))
}

/// The real fast path needs every weight it multiplies to be purely real.
pub(crate) fn real_slater_weights(
    weights: &mvmc_expert_parsers::types::QuantumProjectionWeights,
    n_qp_full: usize,
    n_sp_gauss_leg: usize,
) -> bool {
    let real = |values: &[Complex64], n: usize| values.iter().take(n).all(|z| z.im == 0.0);
    real(&weights.qp_full_weight, n_qp_full)
        && real(&weights.spgl_cos_sin, n_sp_gauss_leg)
        && real(&weights.spgl_cos_cos, n_sp_gauss_leg)
        && real(&weights.spgl_sin_sin, n_sp_gauss_leg)
}

/// Whether every translation map and the cached orbital matrices cover the full sites, so
/// the measurement consumes all `n_mp_trans * n_qp_opt_trans` sectors. This is the exact
/// predicate of the C-order `SlaterElmDiff` fast path; the tenferro stage (issue #518) uses
/// it to decide which sectors its per-sector reductions include.
pub(crate) fn complete_translation_maps(data: &ExpertModeData) -> bool {
    let n_site = data.modpara.nsite.max(0) as usize;
    let n_opt = data.n_qp_opt_trans.max(1) as usize;
    let n_mp_trans = data.modpara.nmp_trans.unsigned_abs() as usize;
    data.qp_opt_trans.len() >= n_opt
        && data.qp_opt_trans_sgn.len() >= n_opt
        && data
            .qp_opt_trans
            .iter()
            .take(n_opt)
            .all(|row| row.len() >= n_site)
        && data
            .qp_opt_trans_sgn
            .iter()
            .take(n_opt)
            .all(|row| row.len() >= n_site)
        && data.qp_trans_entries.len() >= n_mp_trans
        && data
            .qp_trans_entries
            .iter()
            .take(n_mp_trans)
            .all(|t| t.site_map.len() >= n_site && t.site_sign.len() >= n_site)
        && [&data.orbital_idx_matrix, &data.orbital_sgn_matrix]
            .iter()
            .all(|matrix| {
                matrix
                    .as_ref()
                    .is_some_and(|matrix| matrix.size() >= n_site)
            })
}

/// Real-mode `accumulate_slater_diff` over all QPs: same loop order and the same
/// per-term products as the complex path on real data (`(+-inv) * c * sign`).
fn accumulate_slater_diff_real<const LANES: usize>(
    scratch: &mut SlaterDerivativeScratch,
    weights: &mvmc_expert_parsers::types::QuantumProjectionWeights,
    slater_matrix: &SlaterMatrixData,
    tables: &TransOrbTables,
    n_qp_full: usize,
    available: usize,
    complete_maps: bool,
) {
    let TransOrbTables {
        n_sp_gauss_leg,
        n_mp_trans,
        n_slater,
        n_size,
        ..
    } = *tables;
    let n_elec = n_size / 2;
    crate::threading::for_each_chunk_mut(
        &mut scratch.qp_orbital_real[..n_qp_full * n_slater],
        LANES * n_slater,
        crate::threading::scaled_cost_ns(n_size, LANES * 8 * n_size * n_size),
        |group, out| {
            let qpidx = group * LANES;
            if qpidx % n_sp_gauss_leg >= available {
                return;
            }
            let trans_idx = qpidx / n_sp_gauss_leg;
            if !complete_maps && trans_idx >= n_mp_trans {
                return;
            }
            let plane = |q: usize| {
                let sp = q % n_sp_gauss_leg;
                let pf = slater_matrix.pf_m_real[q];
                let cs = pf * weights.spgl_cos_sin[sp].re;
                let cc = pf * weights.spgl_cos_cos[sp].re;
                let ss = pf * weights.spgl_sin_sin[sp].re;
                (
                    slater_matrix.inv_m_real.qp_matrix_slice(q),
                    [(cs, cc), (ss, cs)],
                )
            };
            let planes: [_; LANES] = std::array::from_fn(|k| plane(qpidx + k));
            for msi in 0..n_size {
                let spin = usize::from(msi >= n_elec);
                let i = msi * n_size;
                for msj in 0..n_size {
                    let idx = trans_orb_offset(n_size, trans_idx, msi, msj);
                    let orb = tables.trans_orb_idx[idx] as usize;
                    if orb >= n_slater {
                        continue;
                    }
                    let sign = tables.trans_orb_sgn[idx] as f64;
                    let term = |x: f64, (up, down): (f64, f64)| {
                        if msj < n_elec {
                            x * up
                        } else {
                            -x * down
                        }
                    };
                    for (lane, (inv, coef)) in planes.iter().enumerate() {
                        out[lane * n_slater + orb] += term(inv[i + msj], coef[spin]) * sign;
                    }
                }
            }
        },
    );
}

fn accumulate_slater_diff(
    scratch: &mut SlaterDerivativeScratch,
    qpidx: usize,
    n_slater: usize,
    orbidx: i64,
    sign: i64,
    value: Complex64,
) {
    if orbidx >= 0 && (orbidx as usize) < n_slater {
        scratch.add_qp_orbital(
            qpidx,
            orbidx as usize,
            value * Complex64::new(sign as f64, 0.0),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn slater_elm_diff_fsz_with_scratch(
    sr_opt_o: &mut [Complex64],
    ip: Complex64,
    ele_idx: &[i64],
    ele_spn: &[i64],
    data: &ExpertModeData,
    slater_matrix: &SlaterMatrixData,
    scratch: &mut SlaterDerivativeScratch,
    engine: Option<&mut SerialEngine>,
) -> Result<(), StageError> {
    let n_site = data.modpara.nsite.max(0) as usize;
    let n_elec = data.modpara.nelec.max(0) as usize;
    let n_size = 2 * n_elec;
    if n_site == 0 || n_elec == 0 || ip.norm() == 0.0 {
        return Ok(());
    }
    let weights = match data.qp_weights.as_ref() {
        Some(weights) => weights,
        None => return Ok(()),
    };
    let n_qp_full = weights.qp_full_weight.len().min(slater_matrix.pf_m.len());
    let n_mp_trans = data.modpara.nmp_trans.unsigned_abs() as usize;
    let n_slater = mvmc_expert_parsers::utils::parameter_init::n_slater(data);
    if n_qp_full == 0 || n_slater == 0 || sr_opt_o.len() < 2 * n_slater {
        return Ok(());
    }
    let (orbital_idx, orbital_sgn, _) =
        crate::slater_update::build_orbital_idx_sgn_matrices_fsz(data, n_site);
    let n_trans = n_mp_trans * data.n_qp_opt_trans.max(1) as usize;
    let mut trans_orb_idx = vec![-1_i64; n_trans * n_size * n_size];
    let mut trans_orb_sgn = vec![1_i64; n_trans * n_size * n_size];

    for trans_idx in 0..n_trans {
        let mpidx = trans_idx % n_mp_trans.max(1);
        let optidx = trans_idx / n_mp_trans.max(1);
        for msi in 0..n_size {
            let ri = ele_idx[msi];
            let si = ele_spn[msi];
            if ri < 0 || si < 0 || ri as usize >= n_site || si > 1 {
                continue;
            }
            let (tri_site, sgni) =
                crate::qp::translated_site(data, ri as usize, optidx, mpidx, false);
            if tri_site >= n_site {
                continue;
            }
            let tri = tri_site + si as usize * n_site;
            for msj in 0..n_size {
                let rj = ele_idx[msj];
                let sj = ele_spn[msj];
                if rj < 0 || sj < 0 || rj as usize >= n_site || sj > 1 {
                    continue;
                }
                let (trj_site, sgnj) =
                    crate::qp::translated_site(data, rj as usize, optidx, mpidx, false);
                if trj_site >= n_site {
                    continue;
                }
                let trj = trj_site + sj as usize * n_site;
                let idx = trans_orb_offset(n_size, trans_idx, msi, msj);
                trans_orb_idx[idx] = orbital_idx[(tri, trj)];
                trans_orb_sgn[idx] = sgni * sgnj * orbital_sgn[(tri, trj)];
            }
        }
    }

    scratch.ensure_shape(n_slater, n_qp_full);
    scratch.zero_qp_orbital();
    let nsp = data.modpara.nsp_gauss_leg.max(1) as usize;
    for qpidx in 0..n_qp_full {
        // C SlaterElmDiff_fsz indexes the composed translation table by
        // qpidx / NSPGaussLeg (one spin point for general orbitals).
        let trans_idx = qpidx / nsp;
        if trans_idx >= n_trans {
            continue;
        }
        let pf = slater_matrix.pf_m[qpidx];
        let inv_plane = slater_matrix.inv_m.qp_matrix_slice(qpidx);
        for msi in 0..n_size {
            for msj in 0..n_size {
                let idx = trans_orb_offset(n_size, trans_idx, msi, msj);
                let orbidx = trans_orb_idx[idx];
                if orbidx >= 0 && (orbidx as usize) < n_slater {
                    let sign = trans_orb_sgn[idx];
                    let value =
                        -inv_plane[msj + msi * n_size] * pf * Complex64::new(sign as f64, 0.0);
                    scratch.add_qp_orbital(qpidx, orbidx as usize, value);
                }
            }
        }
    }
    // FSZ accumulates both component columns before multiplying by inv(ip).
    // Rotating the normalized column later changes signed zeros.
    let inv_ip = inverse_overlap(ip);
    if let Some(engine) = engine {
        // Rotate the weighted column before normalization, as in C.
        let sums = scratch.weighted_qp(Some(engine), &weights.qp_full_weight[..n_qp_full])?;
        for (slots, &z) in sr_opt_o.as_chunks_mut::<2>().0.iter_mut().zip(sums) {
            slots[0] = z * inv_ip;
            slots[1] = Complex64::new(-z.im, z.re) * inv_ip;
        }
        return Ok(());
    }
    let qp_orbital = scratch.qp_orbital.as_ref().unwrap().host_data().unwrap();
    for orb in 0..n_slater {
        let mut real = Complex64::new(0.0, 0.0);
        let mut imag = Complex64::new(0.0, 0.0);
        for (qp, &weight) in weights.qp_full_weight.iter().take(n_qp_full).enumerate() {
            let tmp = weight * qp_orbital[qp * n_slater + orb];
            real += tmp;
            imag += Complex64::new(-tmp.im, tmp.re);
        }
        sr_opt_o[2 * orb] = real * inv_ip;
        sr_opt_o[2 * orb + 1] = imag * inv_ip;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translated_orbitals_are_column_major_with_translation_last() {
        use mvmc_expert_parsers::types::QPTransEntry;

        let mut data = ExpertModeData::new();
        data.modpara.nsite = 2;
        data.modpara.nelec = 1;
        data.modpara.n_orbital_idx = 4;
        data.modpara.nmp_trans = -2;
        data.qp_trans_entries = vec![
            QPTransEntry {
                weight: Complex64::ONE,
                site_map: vec![0, 1],
                site_sign: vec![1, 1],
            },
            QPTransEntry {
                weight: Complex64::ONE,
                site_map: vec![1, 0],
                site_sign: vec![1, -1],
            },
        ];
        data.orbital_idx_matrix = Some(mvmc_expert_parsers::IndexTable::from_rows(vec![
            vec![0, 1],
            vec![2, 3],
        ]));
        data.orbital_sgn_matrix = Some(mvmc_expert_parsers::IndexTable::from_rows(vec![
            vec![1, -1],
            vec![1, 1],
        ]));

        // The second translation swaps both sites and changes the sign of
        // each off-diagonal pair. Check raw storage independently of the reader.
        let tables = build_trans_orb_tables(&data, &[0, 1]);
        assert_eq!(tables.trans_orb_idx, [0, 2, 1, 3, 3, 1, 2, 0]);
        assert_eq!(tables.trans_orb_sgn, [1, 1, -1, 1, 1, 1, -1, 1]);
    }

    #[test]
    fn slater_derivative_uses_c_overlap_reciprocal() {
        // One orbital scales the entire overlap. For c = 1 + 3*2^-28,
        // the exact normalized derivative is one. On GNU/Linux 1/c
        // rounds so that c*(1/c) rounds to one, whereas c/(c*c)
        // loses the low bit of c*c and gives a derivative of 1-2^-53.
        // Compiler-rt uses the latter expression for this real input.
        let c = 1. + 3. * 2.0_f64.powi(-28);
        let ip = Complex64::new(c, 0.);
        let mut scratch = SlaterDerivativeScratch::new();
        scratch.ensure_shape(1, 1);
        scratch.zero_qp_orbital_real(1);
        scratch.qp_orbital_real[0] = c;
        scratch.zero_qp_orbital();
        scratch.add_qp_orbital(0, 0, ip);
        let mut real = [Complex64::ZERO; 2];
        let mut complex = [Complex64::ZERO; 2];
        scratch.reduce_qp_weighted_real_into(&[Complex64::ONE], ip, &mut real);
        scratch
            .reduce_qp_weighted_complex_into(
                Some(&mut SerialEngine::new()),
                &[Complex64::ONE],
                ip,
                &mut complex,
            )
            .unwrap();
        let expected = if cfg!(all(target_os = "linux", target_env = "gnu")) {
            0.
        } else {
            -1.
        };
        for out in [real, complex] {
            let centered = 2.0_f64.powi(53) * (out[0].re - 1.);
            crate::numerical_comparison::assert_close(
                centered,
                expected,
                f64::EPSILON,
                0.,
                "centered Slater derivative",
            );
        }
    }

    #[test]
    fn fsz_slater_derivative_includes_translated_opttrans_plane() {
        // For one pair (0 up, 1 down), identity selects orbital a and
        // exchanging the sites selects b. The projected Pfaffian is a + i b.
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 2;
        data.modpara.nelec = 1;
        data.modpara.n_orbital_idx = 2;
        data.modpara.nsp_gauss_leg = 1;
        data.modpara.nmp_trans = 1;
        data.i_flg_orbital_general = 1;
        data.n_qp_opt_trans = 2;
        data.qp_opt_trans = vec![vec![0, 1], vec![1, 0]];
        data.qp_opt_trans_sgn = vec![vec![1; 2]; 2];
        data.para_qp_trans = vec![Complex64::ONE];
        data.opt_trans = vec![Complex64::ONE, Complex64::I];
        let mut index = vec![vec![-1; 4]; 4];
        index[0][3] = 0;
        index[1][2] = 1;
        data.orbital_idx_matrix = Some(mvmc_expert_parsers::IndexTable::from_rows(index));
        data.orbital_sgn_matrix = Some(mvmc_expert_parsers::IndexTable::filled(4, 1));
        crate::qp::init_qp_weight(&mut data);
        let mut matrix = SlaterMatrixData::zeros(2, 2, 1, true);
        for (q, pf) in [2., 4.].into_iter().enumerate() {
            matrix.pf_m[q] = Complex64::new(pf, 0.);
            let inv = matrix.inv_m.qp_matrix_slice_mut(q);
            inv[1] = Complex64::new(-1. / pf, 0.);
            inv[2] = -inv[1];
        }
        let ip = Complex64::new(2., 4.);
        let d = Complex64::ONE / ip;
        let expected = [d, Complex64::I * d, Complex64::I * d, -d];
        for engine in [None, Some(&mut SerialEngine::new())] {
            let mut got = [Complex64::ZERO; 4];
            slater_elm_diff_fsz_with_scratch(
                &mut got,
                ip,
                &[0, 1],
                &[0, 1],
                &data,
                &matrix,
                &mut SlaterDerivativeScratch::new(),
                engine,
            )
            .unwrap();
            // One complex division and a two-plane weighted sum.
            crate::numerical_comparison::assert_values_close(
                got.iter().flat_map(|z| [z.re, z.im]),
                expected.iter().flat_map(|z| [z.re, z.im]),
                8. * f64::EPSILON,
                8. * f64::EPSILON,
                "FSZ OptTrans derivative",
            );
        }
    }

    /// On real data the real fast path agrees with the complex path within
    /// arithmetic roundoff; it drops multiplications by zero imaginary parts.
    #[test]
    fn real_fast_path_matches_complex_path_on_real_data() {
        for n_site in [16, 32, 64] {
            check_real_fast_path_against_complex(n_site);
        }
    }

    fn check_real_fast_path_against_complex(n_site: usize) {
        let namelist = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../benchmark/hubbard_chain/inputs/hubbard_chain_L{n_site}/namelist.def"
        ));
        let mut data = mvmc_expert_parsers::parse_expert_mode_files(namelist).unwrap();
        crate::qp::init_qp_weight(&mut data);
        let weights = data.qp_weights.as_ref().expect("QP weights");
        assert!(real_slater_weights(
            weights,
            weights.qp_full_weight.len(),
            data.modpara.nsp_gauss_leg.max(1) as usize
        ));
        let n_site = data.modpara.nsite as usize;
        let n_elec = data.modpara.nelec as usize;
        let n_size = 2 * n_elec;
        let n_qp_full = weights.qp_full_weight.len();
        let n_slater = mvmc_expert_parsers::utils::parameter_init::n_slater(&data);
        let mut matrix = SlaterMatrixData::zeros(n_qp_full, n_site, n_elec, false);
        let mut seed = 99_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        for qp in 0..n_qp_full {
            matrix.pf_m_real[qp] = next();
            matrix.pf_m[qp] = Complex64::new(matrix.pf_m_real[qp], 0.0);
            for k in 0..n_size * n_size {
                let value = next();
                matrix.inv_m_real.qp_matrix_slice_mut(qp)[k] = value;
                matrix.inv_m.qp_matrix_slice_mut(qp)[k] = Complex64::new(value, 0.0);
            }
        }
        let ele_idx: Vec<i64> = (0..n_size).map(|m| ((m * 5 + 3) % n_site) as i64).collect();
        let ip = Complex64::new(1.375, 0.0);
        let mut complex_out = vec![Complex64::new(0.0, 0.0); 2 * n_slater];
        let mut real_out = complex_out.clone();
        let mut timer = CTimer::<false>::new();
        for (use_real, out) in [(false, &mut complex_out), (true, &mut real_out)] {
            let mut scratch = SlaterDerivativeScratch::new();
            slater_elm_diff_with_scratch_timed::<false>(
                out,
                ip,
                &ele_idx,
                &data,
                &matrix,
                use_real,
                &mut scratch,
                &mut timer,
                None,
            )
            .unwrap();
        }
        assert!(complex_out.iter().any(|z| z.re != 0.0));
        for (k, (a, b)) in complex_out.iter().zip(&real_out).enumerate() {
            // The real and complex paths preserve the same scatter/reduction
            // order. Allow only small arithmetic roundoff across platforms.
            let tolerance = 64.0 * f64::EPSILON * (1.0 + a.re.abs().max(b.re.abs()));
            assert!((a.re - b.re).abs() <= tolerance, "component {k} real part");
            assert_eq!(a.im, b.im, "component {k} imaginary part");
        }
    }

    #[test]
    fn scratch_weighted_reduction_preserves_tensor_layout() {
        let mut scratch = SlaterDerivativeScratch::new();
        scratch.ensure_shape(2, 3);
        scratch.zero_qp_orbital();
        scratch.add_qp_orbital(0, 0, Complex64::new(1.0, 0.0));
        scratch.add_qp_orbital(0, 1, Complex64::new(2.0, 1.0));
        scratch.add_qp_orbital(1, 0, Complex64::new(-1.0, 0.5));
        scratch.add_qp_orbital(1, 1, Complex64::new(0.0, -2.0));
        scratch.add_qp_orbital(2, 0, Complex64::new(3.0, 1.5));
        scratch.add_qp_orbital(2, 1, Complex64::new(-4.0, 0.25));

        let expected_legacy_flat = vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(2.0, 1.0),
            Complex64::new(-1.0, 0.5),
            Complex64::new(0.0, -2.0),
            Complex64::new(3.0, 1.5),
            Complex64::new(-4.0, 0.25),
        ];
        assert_eq!(
            scratch.qp_orbital_host_data(),
            expected_legacy_flat.as_slice()
        );

        let weights = vec![
            Complex64::new(0.5, 0.0),
            Complex64::new(-1.0, 1.0),
            Complex64::new(2.0, -0.5),
        ];
        let ip = Complex64::new(2.0, 0.0);
        let mut sr_opt_o = vec![Complex64::new(0.0, 0.0); 4];

        scratch
            .reduce_qp_weighted_complex_into(
                Some(&mut SerialEngine::new()),
                &weights,
                ip,
                &mut sr_opt_o,
            )
            .unwrap();

        let mut expected = [Complex64::new(0.0, 0.0); 4];
        for o in 0..2 {
            let mut acc = Complex64::new(0.0, 0.0);
            for q in 0..3 {
                acc += weights[q] * expected_legacy_flat[q * 2 + o];
            }
            acc /= ip;
            expected[2 * o] = acc;
            expected[2 * o + 1] = acc * Complex64::new(0.0, 1.0);
        }

        crate::numerical_comparison::assert_values_close(
            sr_opt_o.iter().flat_map(|z| [z.re, z.im]),
            expected.iter().flat_map(|z| [z.re, z.im]),
            32.0 * f64::EPSILON,
            32.0 * f64::EPSILON,
            "three-QP weighted derivative",
        );
    }
}
