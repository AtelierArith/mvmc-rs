//! Engine state types + storage-order newtypes.
//!
//! Port targets: `MVMCOptimizers.jl/src/{types,workspace}.jl`.
//!
//! Phase 4.1 lands the following surface, sized exactly the way upstream
//! sizes it (so the next sub-step can hand pointers to the kernels
//! without re-shaping anything):
//!
//! | Rust item | Upstream Julia |
//! |---|---|
//! | [`SlaterElmFlat`] | `slater_elm` (column-major `[ri+si*Nsite, rj+sj*Nsite, QPidx]`) |
//! | [`InvMColMajor`] | `inv_m` (column-major `[mi+si*Ne, mj+sj*Ne, QPidx]` + per-QP pad slot) |
//! | [`EnergyData`] | `EnergyData` |
//! | [`SROptData`] | `SROptData` |
//! | [`ElectronConfiguration`] | `ElectronConfiguration` |
//! | [`SlaterMatrixData`] | `SlaterMatrixData` |
//! | [`PfaPackWorkspace`] | `PfaPackWorkspace` |
//! | [`ThreadedPfaPackWorkspace`] | `ThreadedPfaPackWorkspace` |
//! | [`SamplingWorkspace`] | `SamplingWorkspace` |
//! | [`PhysicalQuantities`] | `PhysicalQuantities` |
//! | [`VmcOptimizationState`] | `VMCOptimizationState` |
//!
//! Both newtypes wrap column-major tenferro host tensors. The Slater table
//! uses site and spin indices. Inverse planes use electron indices and a pad slot.

use std::sync::Mutex;

use num_complex::Complex64;
use pfapack::PivotIndex1Based;
use tenferro_tensor::{TensorScalar, TypedTensor};

// ---------------------------------------------------------------------------
// Storage-order newtypes
// ---------------------------------------------------------------------------

/// Column-major Slater elements with shape `[2*Nsite, 2*Nsite, NQP]`.
/// The two orbital indices are ri + si*Nsite and rj + sj*Nsite, respectively.
/// Store both orientations directly so a lookup preserves C signed zeros.
#[derive(Debug)]
pub struct SlaterElmFlat<T> {
    data: TypedTensor<T>,
    n_qp_full: usize,
    n_site2: usize, // 2 * n_site
    real_skew: std::sync::OnceLock<bool>,
}

impl<T: TensorScalar + Default> SlaterElmFlat<T> {
    /// Allocate a zero-filled table for `n_qp_full` QPs and `n_site` sites.
    pub fn zeros(n_qp_full: usize, n_site: usize) -> Self {
        let n_site2 = 2 * n_site;
        Self {
            data: TypedTensor::from_vec_col_major(
                vec![n_site2, n_site2, n_qp_full],
                vec![T::default(); n_qp_full * n_site2 * n_site2],
            )
            .expect("SlaterElmFlat shape and data length must match"),
            n_qp_full,
            n_site2,
            real_skew: Default::default(),
        }
    }
}

impl<T: TensorScalar> SlaterElmFlat<T> {
    fn host_storage(&self) -> &[T] {
        self.data
            .host_data()
            .expect("SlaterElmFlat requires host-backed tenferro storage")
    }
}

impl<T: TensorScalar> SlaterElmFlat<T> {
    /// Number of QP planes.
    pub fn n_qp_full(&self) -> usize {
        self.n_qp_full
    }

    /// `2 * n_site`.
    pub fn n_site2(&self) -> usize {
        self.n_site2
    }

    /// Total entries (`n_qp_full * n_site2 * n_site2`).
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// True iff the table holds zero entries (only when `n_qp_full == 0`).
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    /// Column-major linear index, **0-based**. `row = ri + si * n_site`,
    /// `col = rj + sj * n_site`.
    #[inline]
    fn idx(&self, qp: usize, row: usize, col: usize) -> usize {
        debug_assert!(qp < self.n_qp_full);
        debug_assert!(row < self.n_site2);
        debug_assert!(col < self.n_site2);
        row + self.n_site2 * (col + self.n_site2 * qp)
    }

    /// Read `slater_elm[row, col, qp]`.
    #[inline]
    pub fn get(&self, qp: usize, row: usize, col: usize) -> T {
        self.as_slice()[self.idx(qp, row, col)]
    }

    /// Write `slater_elm[row, col, qp] = value`.
    #[inline]
    pub fn set(&mut self, qp: usize, row: usize, col: usize, value: T) {
        let k = self.idx(qp, row, col);
        self.as_mut_slice()[k] = value;
    }

    /// Borrow the whole backing storage.
    pub fn as_slice(&self) -> &[T] {
        self.host_storage()
    }

    /// Mutably borrow the whole backing storage.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.real_skew.take();
        self.data
            .host_data_mut()
            .expect("SlaterElmFlat::as_mut_slice requires host-backed storage")
    }

    /// Borrow a single QP plane (length `n_site2 * n_site2`, column-major).
    pub fn qp_slice(&self, qp: usize) -> &[T] {
        let stride = self.n_site2 * self.n_site2;
        let start = qp * stride;
        let end = start + stride;
        &self.as_slice()[start..end]
    }

    /// Mutably borrow a single QP plane.
    pub fn qp_slice_mut(&mut self, qp: usize) -> &mut [T] {
        let stride = self.n_site2 * self.n_site2;
        let start = qp * stride;
        let end = start + stride;
        &mut self.as_mut_slice()[start..end]
    }
}

impl SlaterElmFlat<f64> {
    /// Only skew planes allow a proposal dot product to use the opposite
    /// column. Arbitrary tables can be supplied via the public setters.
    pub(crate) fn skew_for_proposals(&self) -> bool {
        *self.real_skew.get_or_init(|| {
            let n = self.n_site2;
            n > 0
                && self.as_slice().chunks_exact(n * n).all(|a| {
                    (0..n).all(|j| {
                        (0..=j).all(|i| {
                            let x = a[i + n * j];
                            x.is_finite() && x == -a[j + n * i]
                        })
                    })
                })
        })
    }
}

impl<T: TensorScalar> Clone for SlaterElmFlat<T> {
    fn clone(&self) -> Self {
        Self {
            data: self
                .data
                .duplicate()
                .expect("SlaterElmFlat requires host-backed tenferro storage"),
            n_qp_full: self.n_qp_full,
            n_site2: self.n_site2,
            real_skew: self.real_skew.clone(),
        }
    }
}

impl<T: TensorScalar + PartialEq> PartialEq for SlaterElmFlat<T> {
    fn eq(&self, other: &Self) -> bool {
        self.n_qp_full == other.n_qp_full
            && self.n_site2 == other.n_site2
            && self.host_storage() == other.host_storage()
    }
}

/// Inverse-matrix table, **column-major** in `(mi + si * Ne, mj + sj * Ne)`
/// inside one QP plane, with the upstream `+1` pad slot per QP that
/// `vmc_sampling.jl:3236` reserves for the Pfaffian buffer.
///
/// For the occupied skew matrix `A` (upper triangle authoritative), the rebuilt
/// plane holds `-A^-1`, so `A * plane = -I`. A move of electron `msi` uses column
/// `msi`. Its entry at row `msj` equals `A^-1[msi, msj]` by skew symmetry.
#[derive(Debug)]
pub struct InvMColMajor<T> {
    data: TypedTensor<T>,
    n_qp_full: usize,
    n_size: usize, // 2 * n_elec
}

impl<T: TensorScalar + Default> InvMColMajor<T> {
    /// Allocate a zero-filled table for `n_qp_full` QPs and `n_elec` electrons.
    pub fn zeros(n_qp_full: usize, n_elec: usize) -> Self {
        let n_size = 2 * n_elec;
        Self {
            // n_qp_full * (n_size * n_size + 1) -- the trailing slot is
            // the Pfaffian buffer pad upstream relies on.
            data: TypedTensor::from_vec_col_major(
                vec![n_size * n_size + 1, n_qp_full],
                vec![T::default(); n_qp_full * (n_size * n_size + 1)],
            )
            .expect("InvMColMajor shape and data length must match"),
            n_qp_full,
            n_size,
        }
    }
}

impl<T: TensorScalar> InvMColMajor<T> {
    /// Read of the backing storage.
    fn raw(&self) -> &[T] {
        self.data
            .host_data()
            .expect("InvMColMajor requires host-backed tenferro storage")
    }

    /// Unchecked mutable access (writers that fully overwrite what they touch).
    fn raw_mut(&mut self) -> &mut [T] {
        self.data
            .host_data_mut()
            .expect("InvMColMajor::as_mut_slice requires host-backed storage")
    }

    fn host_storage(&self) -> &[T] {
        self.raw()
    }
}

impl<T: TensorScalar> InvMColMajor<T> {
    /// Number of QP planes.
    pub fn n_qp_full(&self) -> usize {
        self.n_qp_full
    }

    /// `2 * n_elec`.
    pub fn n_size(&self) -> usize {
        self.n_size
    }

    /// Distance between adjacent QP columns of the compact tenferro tensor.
    /// Each column stores a square inverse followed by one reserved slot.
    #[inline]
    pub(crate) fn qp_stride(&self) -> usize {
        self.data.shape()[0]
    }

    /// Total entries, including the per-QP pad slot.
    pub fn len(&self) -> usize {
        self.raw().len()
    }

    /// True iff the table holds zero entries.
    pub fn is_empty(&self) -> bool {
        self.raw().is_empty()
    }

    /// Column-major linear index, **0-based**. Within one QP plane the
    /// stride pattern is `data[row + col * n_size]`; the trailing pad
    /// slot (`n_size * n_size`) is reserved for Pfaffian scratch.
    #[inline]
    fn idx(&self, qp: usize, row: usize, col: usize) -> usize {
        debug_assert!(qp < self.n_qp_full);
        debug_assert!(row < self.n_size);
        debug_assert!(col < self.n_size);
        qp * self.qp_stride() + row + col * self.n_size
    }

    /// Read `inv_m[row, col, qp]` in the padded plane.
    #[inline]
    pub fn get(&self, qp: usize, row: usize, col: usize) -> T {
        self.raw()[self.idx(qp, row, col)]
    }

    /// Write `inv_m[row, col, qp] = value` in the padded plane.
    #[inline]
    pub fn set(&mut self, qp: usize, row: usize, col: usize, value: T) {
        let k = self.idx(qp, row, col);
        self.raw_mut()[k] = value;
    }

    /// Borrow the whole backing storage (including the per-QP pad slots).
    pub fn as_slice(&self) -> &[T] {
        self.host_storage()
    }

    /// Mutably borrow the whole backing storage.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.raw_mut()
    }

    /// Fully overwrite every matrix plane without reading the old host values.
    /// Pad slots may remain untouched, as with `qp_matrix_slice_mut`.
    pub(crate) fn overwrite_matrices(&mut self, write: impl FnOnce(&mut [T])) {
        write(self.raw_mut());
    }

    /// Borrow one QP plane as a contiguous column-major slice of length
    /// `n_size * n_size` (the pad slot is dropped).
    pub fn qp_matrix_slice(&self, qp: usize) -> &[T] {
        let stride = self.qp_stride();
        &self.raw()[qp * stride..(qp + 1) * stride - 1]
    }

    /// Mutably borrow one QP plane (matrix portion only). This is the full-overwrite writer
    /// of the recompute kernels: it does not read the old contents.
    pub fn qp_matrix_slice_mut(&mut self, qp: usize) -> &mut [T] {
        let stride = self.qp_stride();
        &mut self.raw_mut()[qp * stride..(qp + 1) * stride - 1]
    }

    /// Read the Pfaffian-pad slot for one QP.
    pub fn pad_slot(&self, qp: usize) -> T {
        self.raw()[(qp + 1) * self.qp_stride() - 1]
    }

    /// Write the Pfaffian-pad slot for one QP.
    pub fn set_pad_slot(&mut self, qp: usize, value: T) {
        let k = (qp + 1) * self.qp_stride() - 1;
        self.raw_mut()[k] = value;
    }
}

impl<T: TensorScalar + Copy> InvMColMajor<T> {
    /// Overwrite this table with `other` of the same shape, reusing the
    /// existing allocation. Equal to `*self = other.clone()` without the allocation and the
    /// tensor duplication (issue #448).
    pub fn copy_from(&mut self, other: &Self) {
        assert_eq!(
            (self.n_qp_full, self.n_size),
            (other.n_qp_full, other.n_size),
            "InvMColMajor::copy_from requires equal shapes"
        );
        self.raw_mut().copy_from_slice(other.raw());
    }
}

impl<T: TensorScalar> Clone for InvMColMajor<T> {
    fn clone(&self) -> Self {
        Self {
            data: self
                .data
                .duplicate()
                .expect("InvMColMajor requires host-backed tenferro storage"),
            n_qp_full: self.n_qp_full,
            n_size: self.n_size,
        }
    }
}

impl<T: TensorScalar + PartialEq> PartialEq for InvMColMajor<T> {
    fn eq(&self, other: &Self) -> bool {
        self.n_qp_full == other.n_qp_full
            && self.n_size == other.n_size
            && self.host_storage() == other.host_storage()
    }
}

// ---------------------------------------------------------------------------
// Scalar accumulators
// ---------------------------------------------------------------------------

/// Per-sample energy accumulator (`EnergyData` in upstream).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EnergyData {
    /// Correlation-sampling weight `wc`.
    pub wc: Complex64,
    /// `<H>`.
    pub etot: Complex64,
    /// `<H^2>`.
    pub etot2: Complex64,
    /// `<Sz>`.
    pub sztot: Complex64,
    /// `<Sz^2>`.
    pub sztot2: Complex64,
}

impl EnergyData {
    /// Mirror of `EnergyData()` -- all fields zero.
    pub fn new() -> Self {
        Self::default()
    }
}

// ---------------------------------------------------------------------------
// Stochastic-reconfiguration buffers
// ---------------------------------------------------------------------------

/// OO layout for allocation and MPI. Ranks can supply different capacity
/// workspaces, but must reduce the same number of moments for the same solve.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SrStorage {
    Direct,
    Sampled,
}

impl SrStorage {
    pub(crate) fn for_run(data: &mvmc_expert_parsers::ExpertModeData) -> Self {
        if data.modpara.vmc_calc_mode == 0 && data.modpara.nsrcg != 0 {
            Self::Sampled
        } else {
            Self::Direct
        }
    }

    /// C 1.5.0 setmemory.c:583–609 uses just two OO columns for sampled CG.
    /// HO and the current derivative have separate buffers here.
    pub(crate) fn oo_len(self, d: usize) -> usize {
        match self {
            Self::Direct => d * (d + 2),
            Self::Sampled => 2 * d,
        }
    }
}

/// Stochastic-reconfiguration optimisation buffers (`SROptData`).
///
/// `sr_opt_size = 1 + n_para` (matches upstream). Both modes need complex
/// derivative scratch. Only the active mode owns moments and saved samples.
#[derive(Debug, Clone, PartialEq)]
pub struct SROptData {
    /// `1 + n_para`.
    pub sr_opt_size: usize,

    // Complex moments and store are empty in real mode.
    /// Direct `<O† O>` matrix with two spare columns, or two sampled columns
    /// (mean and second moment). Each column has length `2 * sr_opt_size`.
    pub sr_opt_oo: Vec<Complex64>,
    /// `<H O>` vector (length `2*sr_opt_size`).
    pub sr_opt_ho: Vec<Complex64>,
    /// Per-sample calculation buffer (length `2*sr_opt_size`).
    pub sr_opt_o: Vec<Complex64>,
    /// All-sample storage (length `2*sr_opt_size * n_vmc_sample`).
    pub sr_opt_o_store: Vec<Complex64>,

    // Real SR buffers (empty when `all_complex == true`).
    /// Real `<O† O>` in the same layout, with column length `sr_opt_size`.
    pub sr_opt_oo_real: Vec<f64>,
    /// Real `<H O>` (length `sr_opt_size`).
    pub sr_opt_ho_real: Vec<f64>,
    /// Real per-sample calculation buffer (length `sr_opt_size`).
    pub sr_opt_o_real: Vec<f64>,
    /// Real all-sample storage (length `sr_opt_size * n_vmc_sample`).
    pub sr_opt_o_store_real: Vec<f64>,
}

impl SROptData {
    /// General-purpose workspace with the full direct-solver matrix.
    pub fn zeros(sr_opt_size: usize, n_vmc_sample: usize, all_complex: bool) -> Self {
        Self::with_storage(sr_opt_size, n_vmc_sample, all_complex, SrStorage::Direct)
    }

    /// A caller can remeasure a saved CG chain with the direct solver.
    /// Grow the moments before creating any worker-local copies of this state.
    pub(crate) fn ensure_direct_moments(&mut self) {
        let d = self.sr_opt_size;
        let complex_len = SrStorage::Direct.oo_len(2 * d);
        if !self.sr_opt_oo.is_empty() && self.sr_opt_oo.len() < complex_len {
            self.sr_opt_oo.resize(complex_len, Complex64::ZERO);
        }
        let real_len = SrStorage::Direct.oo_len(d);
        if !self.sr_opt_oo_real.is_empty() && self.sr_opt_oo_real.len() < real_len {
            self.sr_opt_oo_real.resize(real_len, 0.0);
        }
    }

    pub(crate) fn with_storage(
        sr_opt_size: usize,
        n_vmc_sample: usize,
        all_complex: bool,
        storage: SrStorage,
    ) -> Self {
        let complex = if all_complex { 2 * sr_opt_size } else { 0 };
        let real = if all_complex { 0 } else { sr_opt_size };
        Self {
            sr_opt_size,
            sr_opt_oo: vec![Complex64::ZERO; storage.oo_len(complex)],
            sr_opt_ho: vec![Complex64::ZERO; complex],
            sr_opt_o: vec![Complex64::ZERO; 2 * sr_opt_size],
            sr_opt_o_store: vec![Complex64::ZERO; complex * n_vmc_sample],
            sr_opt_oo_real: vec![0.; storage.oo_len(real)],
            sr_opt_ho_real: vec![0.; real],
            sr_opt_o_real: vec![0.; real],
            sr_opt_o_store_real: vec![0.; real * n_vmc_sample],
        }
    }

    /// Borrow one stored complex SR sample as a contiguous slice.
    #[inline]
    pub fn sr_opt_o_store_slice(&self, sample: usize) -> &[Complex64] {
        let stride = 2 * self.sr_opt_size;
        let start = sample * stride;
        &self.sr_opt_o_store[start..start + stride]
    }

    /// Borrow one stored complex SR sample mutably as a contiguous slice.
    #[inline]
    pub fn sr_opt_o_store_slice_mut(&mut self, sample: usize) -> &mut [Complex64] {
        let stride = 2 * self.sr_opt_size;
        let start = sample * stride;
        &mut self.sr_opt_o_store[start..start + stride]
    }

    /// Borrow one stored real SR sample as a contiguous slice.
    #[inline]
    pub fn sr_opt_o_store_real_slice(&self, sample: usize) -> &[f64] {
        let stride = self.sr_opt_size;
        let start = sample * stride;
        &self.sr_opt_o_store_real[start..start + stride]
    }

    /// Borrow one stored real SR sample mutably as a contiguous slice.
    #[inline]
    pub fn sr_opt_o_store_real_slice_mut(&mut self, sample: usize) -> &mut [f64] {
        let stride = self.sr_opt_size;
        let start = sample * stride;
        &mut self.sr_opt_o_store_real[start..start + stride]
    }
}

// ---------------------------------------------------------------------------
// Optimisation history
// ---------------------------------------------------------------------------

/// C StoreOptData's measured `(energy, energy_squared)` and post-SR parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct OptDataPoint {
    /// Energy at this iteration.
    pub energy: Complex64,
    /// Measured second energy moment before this iteration's SR update.
    pub energy_squared: Complex64,
    /// Synchronized parameters after the SR update for this measured energy.
    pub parameters: Vec<Complex64>,
}

// ---------------------------------------------------------------------------
// Electron configuration buffers
// ---------------------------------------------------------------------------

/// Per-sample / per-walker electron configuration (`ElectronConfiguration`).
///
/// The buffer sizes match upstream exactly. The `*_spn` arrays stay
/// empty when `use_fsz == false`, mirroring the Julia `Int[]` sentinel.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectronConfiguration {
    n_sample: usize,
    n_size: usize,
    n_site2: usize,
    n_proj: usize,

    /// Occupied sites in `[electron slot, sample]` order.
    pub ele_idx: Vec<i64>,
    /// Electron labels in `[site, spin, sample]` order.
    pub ele_cfg: Vec<i64>,
    /// Occupancies in `[site, spin, sample]` order.
    pub ele_num: Vec<i64>,
    /// Projection counts in `[projection, sample]` order.
    pub ele_proj_cnt: Vec<i64>,
    /// Saved log weight for drift, reweighting or near-zero guides.
    pub(crate) sampled_log_weight: Vec<f64>,
    /// Twice Re(LogWeightRBM) of the saved counters, shared by both log weights.
    pub(crate) sampled_rbm_log_weight: Vec<f64>,
    /// RBM counters in `[field, sample]` order, excluding implicit neutral padding.
    sampled_rbm: Vec<Complex64>,
    /// Set only while evaluating a normal sample in the measurement loop.
    pub(crate) rbm_sample: Option<usize>,
    /// Spins in `[electron slot, sample]` order, only for FSZ mode.
    pub ele_spn: Vec<i64>,

    /// Single-sample scratch index buffer.
    pub tmp_ele_idx: Vec<i64>,
    /// Single-sample scratch configuration.
    pub tmp_ele_cfg: Vec<i64>,
    /// Single-sample scratch electron count.
    pub tmp_ele_num: Vec<i64>,
    /// Single-sample scratch projection count.
    pub tmp_ele_proj_cnt: Vec<i64>,
    /// Single-sample scratch spin buffer (FSZ only).
    pub tmp_ele_spn: Vec<i64>,

    /// Combined burn-in storage (matches upstream layout).
    pub burn_ele_idx: Vec<i64>,
    /// Burn-in configuration.
    pub burn_ele_cfg: Vec<i64>,
    /// Burn-in electron-number buffer.
    pub burn_ele_num: Vec<i64>,
    /// Burn-in projection-count buffer.
    pub burn_ele_proj_cnt: Vec<i64>,
    /// Burn-in spin buffer (FSZ only).
    pub burn_ele_spn: Vec<i64>,

    /// Julia sampling counters 1–9, followed by counter 11's burn marker.
    /// Counter 10 is reserved in Julia and omitted here.
    pub counter: [i64; 10],
}

impl ElectronConfiguration {
    /// Mirror of `ElectronConfiguration(n_sample, n_site, n_elec, n_proj, use_fsz)`.
    pub fn zeros(
        n_sample: usize,
        n_site: usize,
        n_elec: usize,
        n_proj: usize,
        use_fsz: bool,
    ) -> Self {
        let n_size = 2 * n_elec;
        let n_site2 = 2 * n_site;
        let (ele_spn, tmp_ele_spn, burn_ele_spn, burn_total) = if use_fsz {
            (
                vec![0i64; n_sample * n_size],
                vec![0i64; n_size],
                vec![0i64; n_size],
                n_size + n_site2 + n_site2 + n_proj + n_size,
            )
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                n_size + n_site2 + n_site2 + n_proj,
            )
        };
        Self {
            n_sample,
            n_size,
            n_site2,
            n_proj,
            ele_idx: vec![0; n_sample * n_size],
            ele_cfg: vec![0; n_sample * n_site2],
            ele_num: vec![0; n_sample * n_site2],
            ele_proj_cnt: vec![0; n_sample * n_proj],
            sampled_log_weight: Vec::new(),
            sampled_rbm_log_weight: Vec::new(),
            sampled_rbm: Vec::new(),
            rbm_sample: None,
            ele_spn,
            tmp_ele_idx: vec![0; n_size],
            tmp_ele_cfg: vec![0; n_site2],
            tmp_ele_num: vec![0; n_site2],
            tmp_ele_proj_cnt: vec![0; n_proj],
            tmp_ele_spn,
            burn_ele_idx: vec![0; burn_total],
            burn_ele_cfg: vec![0; n_site2],
            burn_ele_num: vec![0; n_site2],
            burn_ele_proj_cnt: vec![0; n_proj],
            burn_ele_spn,
            counter: [0; 10],
        }
    }

    pub(crate) fn save_rbm(&mut self, sample: usize, fields: &[Complex64]) {
        let width = fields.len();
        self.sampled_rbm
            .resize(self.n_sample * width, Complex64::ZERO);
        self.sampled_rbm[sample * width..(sample + 1) * width].copy_from_slice(fields);
    }

    /// A moved Lanczos configuration or a standalone Green call can have
    /// occupations different from the current saved walker.
    pub(crate) fn rbm_fields(
        &self,
        num: &[i64],
        cfg: &crate::sampling::RbmConfig<'_>,
    ) -> std::borrow::Cow<'_, [Complex64]> {
        if let Some(sample) = self.rbm_sample {
            if !self.sampled_rbm.is_empty() && self.ele_num_slice(sample) == num {
                let width = self.sampled_rbm.len() / self.n_sample;
                return std::borrow::Cow::Borrowed(
                    &self.sampled_rbm[sample * width..(sample + 1) * width],
                );
            }
        }
        std::borrow::Cow::Owned(crate::sampling::make_rbm_cnt(num, cfg))
    }

    /// C saveEleConfig and saveEleConfig_fsz use the current chain amplitude.
    /// Keep the RBM term separately since vmccal.c reads the same saved counters.
    pub(crate) fn save_reweight(
        &mut self,
        data: &mvmc_expert_parsers::ExpertModeData,
        sample: usize,
        log_ip: f64,
        rbm: Option<f64>,
    ) {
        let x = crate::sampling::projection::log_proj_val(self.ele_proj_cnt_slice(sample), data);
        self.sampled_log_weight.resize(self.n_sample, 0.0);
        self.sampled_log_weight[sample] = 2.0 * (x + log_ip);
        if let Some(rbm) = rbm {
            self.sampled_rbm_log_weight.resize(self.n_sample, 0.);
            self.sampled_rbm_log_weight[sample] = 2.0 * rbm;
            self.sampled_log_weight[sample] += 2.0 * rbm;
        }
    }

    /// Julia burn storage: indices, configuration, occupancy, projection, optional FSZ spins.
    pub(crate) fn save_burn(&mut self) {
        let size = self.tmp_ele_idx.len()
            + self.tmp_ele_cfg.len()
            + self.tmp_ele_num.len()
            + self.tmp_ele_proj_cnt.len()
            + self.tmp_ele_spn.len();
        if self.burn_ele_idx.len() < size {
            self.burn_ele_idx.resize(size, 0);
        }
        let mut offset = 0;
        for values in [
            &self.tmp_ele_idx,
            &self.tmp_ele_cfg,
            &self.tmp_ele_num,
            &self.tmp_ele_proj_cnt,
            &self.tmp_ele_spn,
        ] {
            self.burn_ele_idx[offset..offset + values.len()].copy_from_slice(values);
            offset += values.len();
        }
    }

    /// Restore scratch buffers from canonical combined burn storage.
    pub(crate) fn restore_burn(&mut self) {
        let mut offset = 0;
        for values in [
            &mut self.tmp_ele_idx,
            &mut self.tmp_ele_cfg,
            &mut self.tmp_ele_num,
            &mut self.tmp_ele_proj_cnt,
            &mut self.tmp_ele_spn,
        ] {
            let len = values.len();
            values.copy_from_slice(&self.burn_ele_idx[offset..offset + len]);
            offset += len;
        }
    }

    /// Borrow one sample's electron-index block.
    #[inline]
    pub fn ele_idx_slice(&self, sample: usize) -> &[i64] {
        debug_assert!(sample < self.n_sample);
        let start = sample * self.n_size;
        &self.ele_idx[start..start + self.n_size]
    }

    /// Borrow one sample's electron-index block mutably.
    #[inline]
    pub fn ele_idx_slice_mut(&mut self, sample: usize) -> &mut [i64] {
        debug_assert!(sample < self.n_sample);
        let start = sample * self.n_size;
        &mut self.ele_idx[start..start + self.n_size]
    }

    /// Borrow one sample's configuration block.
    #[inline]
    pub fn ele_cfg_slice(&self, sample: usize) -> &[i64] {
        debug_assert!(sample < self.n_sample);
        let start = sample * self.n_site2;
        &self.ele_cfg[start..start + self.n_site2]
    }

    /// Borrow one sample's configuration block mutably.
    #[inline]
    pub fn ele_cfg_slice_mut(&mut self, sample: usize) -> &mut [i64] {
        debug_assert!(sample < self.n_sample);
        let start = sample * self.n_site2;
        &mut self.ele_cfg[start..start + self.n_site2]
    }

    /// Borrow one sample's electron-count block.
    #[inline]
    pub fn ele_num_slice(&self, sample: usize) -> &[i64] {
        debug_assert!(sample < self.n_sample);
        let start = sample * self.n_site2;
        &self.ele_num[start..start + self.n_site2]
    }

    /// Borrow one sample's electron-count block mutably.
    #[inline]
    pub fn ele_num_slice_mut(&mut self, sample: usize) -> &mut [i64] {
        debug_assert!(sample < self.n_sample);
        let start = sample * self.n_site2;
        &mut self.ele_num[start..start + self.n_site2]
    }

    /// Borrow one sample's projection-count block.
    #[inline]
    pub fn ele_proj_cnt_slice(&self, sample: usize) -> &[i64] {
        debug_assert!(sample < self.n_sample);
        let start = sample * self.n_proj;
        &self.ele_proj_cnt[start..start + self.n_proj]
    }

    /// Borrow one sample's projection-count block mutably.
    #[inline]
    pub fn ele_proj_cnt_slice_mut(&mut self, sample: usize) -> &mut [i64] {
        debug_assert!(sample < self.n_sample);
        let start = sample * self.n_proj;
        &mut self.ele_proj_cnt[start..start + self.n_proj]
    }

    /// Borrow one sample's spin block when FSZ is enabled.
    #[inline]
    pub fn ele_spn_slice(&self, sample: usize) -> &[i64] {
        if self.ele_spn.is_empty() {
            &self.ele_spn
        } else {
            debug_assert!(sample < self.n_sample);
            let start = sample * self.n_size;
            &self.ele_spn[start..start + self.n_size]
        }
    }

    /// Borrow one sample's spin block mutably when FSZ is enabled.
    #[inline]
    pub fn ele_spn_slice_mut(&mut self, sample: usize) -> &mut [i64] {
        if self.ele_spn.is_empty() {
            &mut self.ele_spn
        } else {
            debug_assert!(sample < self.n_sample);
            let start = sample * self.n_size;
            &mut self.ele_spn[start..start + self.n_size]
        }
    }
}

// ---------------------------------------------------------------------------
// Slater matrices
// ---------------------------------------------------------------------------

/// Slater-matrix / inverse / Pfaffian triple (`SlaterMatrixData`).
///
/// Both the complex and real blocks are always allocated when
/// `all_complex == false` (mirroring upstream: even in real mode the
/// optimizer keeps a complex working buffer). In all-complex mode the
/// real fields stay empty.
#[derive(Debug, Clone, PartialEq)]
pub struct SlaterMatrixData {
    /// Complex Slater elements.
    pub slater_elm: SlaterElmFlat<Complex64>,
    /// Complex inverse table.
    pub inv_m: InvMColMajor<Complex64>,
    /// One Pfaffian per QP plane.
    pub pf_m: Vec<Complex64>,

    /// Real Slater elements (empty in all-complex mode).
    pub slater_elm_real: SlaterElmFlat<f64>,
    /// Real inverse table (empty in all-complex mode).
    pub inv_m_real: InvMColMajor<f64>,
    /// Real Pfaffian buffer (empty in all-complex mode).
    pub pf_m_real: Vec<f64>,
}

impl SlaterMatrixData {
    /// Refresh every matching Slater entry with a single mutable table borrow
    /// and one skew cache invalidation (#550). A serial tenferro copy would
    /// bypass the Rayon partition and per-entry observation contract (#184).
    #[track_caller]
    pub(crate) fn refresh_real_slater(&mut self) {
        crate::threading::copy_complex_realpart(
            self.slater_elm_real.as_mut_slice(),
            self.slater_elm.as_slice(),
        );
    }

    /// Restore the tables that Pfaffian recomputation and local-energy evaluation overwrite
    /// (`inv_m`, `pf_m`, `inv_m_real`, `pf_m_real`) from `original`, reusing the allocations.
    /// The Slater elements are never written by those evaluations, so they are not copied:
    /// this equals `*self = original.clone()` for a state whose Slater elements are unchanged
    /// since `original` was taken (issue #448).
    pub fn restore_tables_from(&mut self, original: &Self) {
        self.inv_m.copy_from(&original.inv_m);
        self.pf_m.copy_from_slice(&original.pf_m);
        self.inv_m_real.copy_from(&original.inv_m_real);
        self.pf_m_real.copy_from_slice(&original.pf_m_real);
        debug_assert!(
            self.slater_elm.as_slice().len() == original.slater_elm.as_slice().len()
                && self.slater_elm_real.as_slice().len()
                    == original.slater_elm_real.as_slice().len()
        );
    }
}

impl SlaterMatrixData {
    /// Allocate zero-filled Slater helper buffers for the supplied QP count.
    ///
    /// Site and electron helper dimensions are normalized to at least one,
    /// following Julia's constructor architecture. Unlike Julia's minimum-one
    /// QP normalization, a zero QP count stays zero: C's projection-count and
    /// capacity calculations do not manufacture an identity sector. All complex
    /// buffers are empty in that case; real buffers are also empty in
    /// all-complex mode, regardless of the QP count.
    ///
    /// Representing empty storage is not validation of a zero-sector sampling
    /// model. Runner input validation remains a separate lifecycle boundary.
    pub fn zeros(n_qp_full: usize, n_site: usize, n_elec: usize, all_complex: bool) -> Self {
        let n_site = n_site.max(1);
        let n_elec = n_elec.max(1);
        let complex_slater = SlaterElmFlat::<Complex64>::zeros(n_qp_full, n_site);
        let complex_inv = InvMColMajor::<Complex64>::zeros(n_qp_full, n_elec);
        let complex_pf = vec![Complex64::new(0.0, 0.0); n_qp_full];
        let (real_slater, real_inv, real_pf) = if all_complex {
            (
                SlaterElmFlat::<f64>::zeros(0, 0),
                InvMColMajor::<f64>::zeros(0, 0),
                Vec::new(),
            )
        } else {
            (
                SlaterElmFlat::<f64>::zeros(n_qp_full, n_site),
                InvMColMajor::<f64>::zeros(n_qp_full, n_elec),
                vec![0.0; n_qp_full],
            )
        };
        Self {
            slater_elm: complex_slater,
            inv_m: complex_inv,
            pf_m: complex_pf,
            slater_elm_real: real_slater,
            inv_m_real: real_inv,
            pf_m_real: real_pf,
        }
    }
}

// ---------------------------------------------------------------------------
// PfaPack workspaces
// ---------------------------------------------------------------------------

/// Storage selector for [`PfaPackWorkspace`] / [`ThreadedPfaPackWorkspace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PfaPackMode {
    /// Allocate both real and complex scratch (matches the Julia default).
    Both,
    /// Allocate complex scratch only (`complex_only=true` in upstream).
    ComplexOnly,
    /// Allocate real scratch only (`real_only=true` in upstream).
    RealOnly,
}

/// Pre-allocated workspace for Pfaffian + inverse (`PfaPackWorkspace`).
#[derive(Debug, Clone, PartialEq)]
pub struct PfaPackWorkspace {
    /// Lazy reusable colmat rebuild scratch.
    #[cfg(feature = "faer-pfaffian")]
    pub(crate) faer_real: Option<pfapack::faer_pfaffian::RealPfaffianInverseWorkspace>,
    /// Lazy reusable complex colmat rebuild scratch.
    #[cfg(feature = "faer-pfaffian")]
    pub(crate) faer_complex: Option<pfapack::faer_pfaffian::ComplexPfaffianInverseWorkspace>,
    /// `n_size`-side square scratch (real).
    pub buf_m_real: Vec<f64>,
    /// `n_size - 1`-length tridiagonal scratch (real).
    pub v_t_real: Vec<f64>,
    /// `n_size`-side square scratch for `utu2inv!` or the pending colmat inverse (real).
    pub m_work_real: Vec<f64>,

    /// `n_size`-side square scratch (complex).
    pub buf_m_complex: Vec<Complex64>,
    /// `n_size - 1`-length tridiagonal scratch (complex).
    pub v_t_complex: Vec<Complex64>,
    /// `n_size`-side square scratch for `utu2inv!` or the pending colmat inverse (complex).
    pub m_work_complex: Vec<Complex64>,

    /// 1-based pivot indices shared by the real and complex paths.
    pub pivots: Vec<PivotIndex1Based>,

    /// Original `n_size` so the consumer can sanity-check.
    pub n_size: usize,
}

impl PfaPackWorkspace {
    /// Pre-allocate buffers for `n_size`-side matrices.
    pub fn new(n_size: usize, mode: PfaPackMode) -> Self {
        let n_size = n_size.max(2);
        let real_n2 = match mode {
            PfaPackMode::Both | PfaPackMode::RealOnly => n_size * n_size,
            PfaPackMode::ComplexOnly => 0,
        };
        let real_v_t = match mode {
            PfaPackMode::Both | PfaPackMode::RealOnly => n_size - 1,
            PfaPackMode::ComplexOnly => 0,
        };
        let cplx_n2 = match mode {
            PfaPackMode::Both | PfaPackMode::ComplexOnly => n_size * n_size,
            PfaPackMode::RealOnly => 0,
        };
        let cplx_v_t = match mode {
            PfaPackMode::Both | PfaPackMode::ComplexOnly => n_size - 1,
            PfaPackMode::RealOnly => 0,
        };
        Self {
            #[cfg(feature = "faer-pfaffian")]
            faer_real: None,
            #[cfg(feature = "faer-pfaffian")]
            faer_complex: None,
            buf_m_real: vec![0.0; real_n2],
            v_t_real: vec![0.0; real_v_t],
            m_work_real: vec![0.0; real_n2],
            buf_m_complex: vec![Complex64::new(0.0, 0.0); cplx_n2],
            v_t_complex: vec![Complex64::new(0.0, 0.0); cplx_v_t],
            m_work_complex: vec![Complex64::new(0.0, 0.0); cplx_n2],
            pivots: vec![PivotIndex1Based(0); n_size],
            n_size,
        }
    }
}

/// Thread-local container for [`PfaPackWorkspace`].
///
/// Phase 4.1 ships a single-process implementation: one workspace per
/// rayon worker (or just one for the main thread when rayon is not
/// active). The lock guards the lazy push-back when more workers show
/// up than were originally allocated.
pub struct ThreadedPfaPackWorkspace {
    workspaces: Mutex<Vec<PfaPackWorkspace>>,
    n_size: usize,
    mode: PfaPackMode,
}

impl ThreadedPfaPackWorkspace {
    /// Allocate one workspace per thread (`Both` mode).
    pub fn new(n_size: usize, n_threads: usize) -> Self {
        Self::with_mode(n_size, n_threads, PfaPackMode::Both)
    }

    /// Allocate one workspace per thread in `mode`.
    pub fn with_mode(n_size: usize, n_threads: usize, mode: PfaPackMode) -> Self {
        let n_threads = n_threads.max(1);
        let workspaces = (0..n_threads)
            .map(|_| PfaPackWorkspace::new(n_size, mode))
            .collect();
        Self {
            workspaces: Mutex::new(workspaces),
            n_size,
            mode,
        }
    }

    /// Current pool length.
    pub fn len(&self) -> usize {
        self.workspaces.lock().expect("pool lock poisoned").len()
    }

    /// Returns `true` iff the pool is empty.
    pub fn is_empty(&self) -> bool {
        self.workspaces
            .lock()
            .expect("pool lock poisoned")
            .is_empty()
    }

    /// Underlying matrix side length (`n_size`).
    pub fn n_size(&self) -> usize {
        self.n_size
    }

    /// Active allocation mode.
    pub fn mode(&self) -> PfaPackMode {
        self.mode
    }

    /// Ensure the pool has at least `n_threads` workspaces. Newly
    /// allocated workspaces inherit `n_size` and `mode`.
    pub fn ensure_capacity(&self, n_threads: usize) {
        let mut guard = self.workspaces.lock().expect("pool lock poisoned");
        while guard.len() < n_threads {
            guard.push(PfaPackWorkspace::new(self.n_size, self.mode));
        }
    }

    /// Move out one workspace (panics if the pool is empty). The
    /// caller is expected to return it via [`Self::release`] when the
    /// kernel finishes.
    pub fn take(&self) -> PfaPackWorkspace {
        let mut guard = self.workspaces.lock().expect("pool lock poisoned");
        guard
            .pop()
            .unwrap_or_else(|| PfaPackWorkspace::new(self.n_size, self.mode))
    }

    /// Return a workspace to the pool.
    pub fn release(&self, ws: PfaPackWorkspace) {
        let mut guard = self.workspaces.lock().expect("pool lock poisoned");
        guard.push(ws);
    }
}

impl std::fmt::Debug for ThreadedPfaPackWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThreadedPfaPackWorkspace")
            .field("len", &self.len())
            .field("n_size", &self.n_size)
            .field("mode", &self.mode)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Sampling workspace
// ---------------------------------------------------------------------------

/// Scratch for the sampling hot loop. The active inverse and Pfaffians
/// live in [`SlaterMatrixData`] throughout sampling and measurement.
#[derive(Debug)]
pub struct SamplingWorkspace {
    /// Per-sample projection scratch (length `n_proj`).
    pub proj_cnt_new: Vec<i64>,
    /// Per-sample new real Pfaffian scratch (length `n_qp_full`).
    pub pf_m_new_real: Vec<f64>,
    /// Per-sample new complex Pfaffian scratch (length `n_qp_full`).
    pub pf_m_new: Vec<Complex64>,

    /// Cached local-spin array (length `n_site`).
    pub loc_spn: Vec<i64>,

    /// Thread-local PfaPack pool.
    pub pfapack: ThreadedPfaPackWorkspace,

    /// Sizes captured for sanity checks downstream.
    pub n_size: usize,
    /// `n_qp_full` captured at construction.
    pub n_qp_full: usize,
}

impl SamplingWorkspace {
    /// Mirror of `SamplingWorkspace(n_size, n_qp_full, n_proj, n_site)`.
    pub fn zeros(n_size: usize, n_qp_full: usize, n_proj: usize, n_site: usize) -> Self {
        Self {
            proj_cnt_new: vec![0; n_proj],
            pf_m_new_real: vec![0.0; n_qp_full],
            pf_m_new: vec![Complex64::new(0.0, 0.0); n_qp_full],
            loc_spn: vec![0; n_site],
            pfapack: ThreadedPfaPackWorkspace::new(n_size, 1),
            n_size,
            n_qp_full,
        }
    }
}

// ---------------------------------------------------------------------------
// Physical-quantities accumulator
// ---------------------------------------------------------------------------

/// FSZ and normal BackFlow Lanczos diagnostics of a single bin, reduced before any output.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct LanczosAccounting {
    pub checked: i64,
    pub rejected: i64,
    pub fatal: Option<String>,
}

/// Physical-observable accumulators for `NVMCCalMode=1` (`PhysicalQuantities`).
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicalQuantities {
    /// Weighted-average flattened QQQQ moments for two-step Lanczos PhysCal.
    pub phys_lanczos_qqqq: Vec<Complex64>,
    /// Weighted-average Lanczos QPhysQ values for one-body Green functions.
    /// The four contiguous blocks correspond to `(rq, rp) = (0,0), (0,1),
    /// (1,0), (1,1)` in Julia's flattened order.
    pub phys_lanczos_qcisajsq: Vec<Complex64>,
    /// Weighted-average Lanczos QPhysQ values for factored two-body Green
    /// functions, in the same four-block order.
    pub phys_lanczos_qcisajscktaltq: Vec<Complex64>,
    /// Weighted-average Lanczos QPhysQ values for direct two-body Green
    /// functions, in the same four-block order.
    pub phys_lanczos_qcisajscktaltq_dc: Vec<Complex64>,
    /// Per-sample 1-body Green function (length `n_cis_ajs`).
    pub local_cis_ajs: Vec<Complex64>,
    /// Weighted-average 1-body Green function (length `n_cis_ajs`).
    pub phys_cis_ajs: Vec<Complex64>,

    /// Weighted-average 2-body product Green function (length `n_cis_ajs_ckt_alt`).
    pub phys_cis_ajs_ckt_alt: Vec<Complex64>,

    /// Per-sample direct 2-body Green function (length `n_cis_ajs_ckt_alt_dc`).
    pub local_cis_ajs_ckt_alt_dc: Vec<Complex64>,
    /// Weighted-average direct 2-body Green function (length `n_cis_ajs_ckt_alt_dc`).
    pub phys_cis_ajs_ckt_alt_dc: Vec<Complex64>,
    /// NBodyG averages in Expert input order.
    pub phys_n_body_g: Vec<Complex64>,
    /// Complex polarization averages in Twist index order.
    pub phys_twist: Vec<Complex64>,
    /// Support-audit rows of this rank's samples for the current bin, indexed by sample
    /// (develop `PowerLanczosSupportSampleData`, `NVMCSample` rows, #743). A sample that
    /// is not measured keeps a zero row, which the audit does not count.
    pub lanczos_support: Vec<crate::lanczos::support::SupportSample>,
    /// Valid rows across the definition group on the output root, zero elsewhere.
    pub lanczos_sample_count: usize,
    /// Near-zero guide diagnostics for the current PhysCal bin.
    pub(crate) guide: Option<crate::lanczos::guide::GuideStats>,
    pub(crate) lanczos_accounting: LanczosAccounting,
    /// Local powers 1, H, H², H³ and weights, pending the global energy shift.
    pub lanczos2_samples: Vec<([Complex64; 4], f64)>,
    /// Column-major shifted 4x4 moment matrix, normalized over the definition group.
    pub lanczos2_moment: [Complex64; 16],
    /// The first sample whose support row could not be recorded in this bin (C stops at
    /// it with `MPI_Abort`; Rust stops before the bin's output).
    pub lanczos_support_error: Option<(usize, crate::lanczos::support::SupportSampleError)>,
}

/// Cached immutable metadata for the real Transfer local-energy path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TransferTermMetadata {
    pub(crate) site1: usize,
    pub(crate) site2: usize,
    pub(crate) spin1: u8,
    pub(crate) spin2: u8,
    pub(crate) value: Complex64,
}

/// Transfer metadata and projection eligibility cache.
#[derive(Debug, Clone, Default)]
pub(crate) struct TransferKernelCache {
    pub(crate) signature: u64,
    pub(crate) terms: Vec<TransferTermMetadata>,
    pub(crate) direct_projection_eligible: bool,
    pub(crate) all_real: bool,
    /// Flattened Gutzwiller/Jastrow values for the direct projection ratio (`None`
    /// when the model is not eligible). Rebuilt whenever `signature` changes.
    pub(crate) direct_tables: Option<DirectProjectionTables>,
}

/// Dense Gutzwiller vector and symmetric Jastrow matrix (real parts) used by the
/// real Transfer path; entries equal what the indexed lookups would return.
#[derive(Debug, Clone, Default)]
pub(crate) struct DirectProjectionTables {
    pub(crate) n_site: usize,
    pub(crate) gutzwiller: Vec<f64>,
    /// Column-major `row + n_site * col`, with a zero diagonal.
    /// Symmetry lets Transfer read contiguous columns for either site.
    pub(crate) jastrow: Vec<f64>,
}

/// Reusable scratch buffers for the real/complex Transfer Green kernel.
///
/// Julia keeps these arrays in the main-calculation workspace and resizes them
/// only when the model requires more capacity. Keeping them in the Rust state
/// avoids allocating four temporary vectors for every local-energy evaluation.
#[derive(Debug, Default)]
pub(crate) struct TransferGreenScratch {
    /// Independent transfer ratios, retained across local-energy evaluations.
    pub(crate) values: Vec<Complex64>,
    pub(crate) ele_idx: Vec<i64>,
    pub(crate) ele_num: Vec<i64>,
    pub(crate) proj_new: Vec<i64>,
    pub(crate) rbm_new: Vec<Complex64>,
    pub(crate) new_pf_real: Vec<f64>,
    pub(crate) new_pf_complex: Vec<Complex64>,
    /// The caller reads only the Green value, not `proj_new`, so the projection-count
    /// update may be skipped when the direct projection ratio is used (Transfer energy).
    pub(crate) skip_unused_proj: bool,
}

impl PhysicalQuantities {
    /// Mirror of `PhysicalQuantities(n_cis_ajs, n_cis_ajs_ckt_alt, n_cis_ajs_ckt_alt_dc)`.
    pub fn zeros(n_cis_ajs: usize, n_cis_ajs_ckt_alt: usize, n_cis_ajs_ckt_alt_dc: usize) -> Self {
        Self {
            phys_lanczos_qqqq: vec![Complex64::new(0.0, 0.0); 16],
            phys_lanczos_qcisajsq: vec![Complex64::new(0.0, 0.0); 4 * n_cis_ajs],
            phys_lanczos_qcisajscktaltq: vec![Complex64::new(0.0, 0.0); 4 * n_cis_ajs_ckt_alt],
            phys_lanczos_qcisajscktaltq_dc: vec![
                Complex64::new(0.0, 0.0);
                4 * n_cis_ajs_ckt_alt_dc
            ],
            local_cis_ajs: vec![Complex64::new(0.0, 0.0); n_cis_ajs],
            phys_cis_ajs: vec![Complex64::new(0.0, 0.0); n_cis_ajs],
            phys_cis_ajs_ckt_alt: vec![Complex64::new(0.0, 0.0); n_cis_ajs_ckt_alt],
            local_cis_ajs_ckt_alt_dc: vec![Complex64::new(0.0, 0.0); n_cis_ajs_ckt_alt_dc],
            phys_n_body_g: Vec::new(),
            phys_twist: Vec::new(),
            phys_cis_ajs_ckt_alt_dc: vec![Complex64::new(0.0, 0.0); n_cis_ajs_ckt_alt_dc],
            lanczos_support: Vec::new(),
            lanczos_sample_count: 0,
            lanczos_accounting: LanczosAccounting::default(),
            guide: None,
            lanczos2_samples: Vec::new(),
            lanczos2_moment: [Complex64::ZERO; 16],
            lanczos_support_error: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Top-level container
// ---------------------------------------------------------------------------

/// Top-level VMC optimisation state (`VMCOptimizationState`).
///
/// Holds every per-iteration buffer the sampler / SR loop needs.
/// `phys_quantities` stays `None` for `NVMCCalMode=0` (optimisation)
/// and gets populated for `NVMCCalMode=1` (physics calc).
#[derive(Debug)]
pub struct VmcOptimizationState {
    /// Variable-length chain and particle-number observables.
    pub gc: crate::gc::GrandCanonical,
    /// Declared mode used to allocate this state's real/complex buffers.
    /// Numerical kernels use this already-resolved mode, not fallible parsing.
    pub(crate) all_complex: bool,
    /// Per-iteration energy accumulator.
    pub energy: EnergyData,
    /// Slater matrices.
    pub slater_matrix: SlaterMatrixData,
    /// Electron-configuration buffers.
    pub electron_config: ElectronConfiguration,
    /// SR buffers.
    pub sr_opt: SROptData,
    /// Optimisation history.
    pub opt_data: Vec<OptDataPoint>,
    /// Sampling workspace.
    pub workspace: SamplingWorkspace,
    /// Physical quantities (`Some` in measurement mode).
    pub phys_quantities: Option<PhysicalQuantities>,
    pub(crate) transfer_cache: TransferKernelCache,
    pub(crate) transfer_scratch: TransferGreenScratch,
    /// Reusable sample-batched measurement buffers (issue #422).
    pub(crate) measurement_batch: crate::measurement_batch::MeasurementBatchWorkspace,
}

impl VmcOptimizationState {
    /// Check declaration metadata and the mode used to allocate this state.
    /// Direct Slater/energy callers must check this before using their buffers;
    /// public runners perform it inside their collective preflight.
    pub fn validate_declared_mode(
        &self,
        data: &mvmc_expert_parsers::ExpertModeData,
    ) -> Result<(), String> {
        let declared = crate::run::get_all_complex_flag(data)?;
        if self.all_complex == declared {
            Ok(())
        } else {
            Err("state's allocated mode differs from model declaration".to_string())
        }
    }

    /// Mirror of `VMCOptimizationState(n_site, n_elec, n_proj, n_para,
    /// n_qp_full, n_vmc_sample, all_complex, use_fsz)`.
    #[allow(clippy::too_many_arguments)]
    pub fn zeros(
        n_site: usize,
        n_elec: usize,
        n_proj: usize,
        n_para: usize,
        n_qp_full: usize,
        n_vmc_sample: usize,
        all_complex: bool,
        use_fsz: bool,
    ) -> Self {
        Self::with_sr_data(
            n_site,
            n_elec,
            n_proj,
            SROptData::zeros(1 + n_para, n_vmc_sample, all_complex),
            n_qp_full,
            n_vmc_sample,
            all_complex,
            use_fsz,
        )
    }

    /// Construct the runner around its selected moments without first allocating
    /// the direct solver's quadratic workspace.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_sr_data(
        n_site: usize,
        n_elec: usize,
        n_proj: usize,
        sr_opt: SROptData,
        n_qp_full: usize,
        n_vmc_sample: usize,
        all_complex: bool,
        use_fsz: bool,
    ) -> Self {
        let n_size = 2 * n_elec;
        Self {
            all_complex,
            energy: EnergyData::new(),
            slater_matrix: SlaterMatrixData::zeros(n_qp_full, n_site, n_elec, all_complex),
            electron_config: ElectronConfiguration::zeros(
                n_vmc_sample,
                n_site,
                n_elec,
                n_proj,
                use_fsz,
            ),
            sr_opt,
            opt_data: Vec::new(),
            workspace: SamplingWorkspace::zeros(n_size, n_qp_full, n_proj, n_site),
            phys_quantities: None,
            transfer_cache: TransferKernelCache::default(),
            transfer_scratch: TransferGreenScratch::default(),
            measurement_batch: Default::default(),
            gc: Default::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_slater_refresh_invalidates_skew_and_preserves_unmatched_planes() {
        let mut matrix = SlaterMatrixData::zeros(1, 1, 1, false);
        matrix.slater_elm_real = SlaterElmFlat::zeros(2, 1);
        let tail = [0., -9., 9., 0.];
        matrix
            .slater_elm_real
            .qp_slice_mut(1)
            .copy_from_slice(&tail);
        assert!(matrix.slater_elm_real.skew_for_proposals());

        matrix.slater_elm.set(0, 0, 0, Complex64::new(-0., 1.));
        matrix.slater_elm.set(0, 0, 1, Complex64::new(3., 7.));
        let observer = crate::threading::start_observation();
        matrix.refresh_real_slater();
        let counts = observer.finish();
        assert_eq!(counts.serial_entry_items + counts.parallel_entry_items, 4);
        assert!(matrix.slater_elm_real.get(0, 0, 0).is_sign_negative());
        assert_eq!(matrix.slater_elm_real.get(0, 0, 1), 3.);
        assert!(!matrix.slater_elm_real.skew_for_proposals());

        matrix.slater_elm.set(0, 1, 0, Complex64::new(-3., 2.));
        matrix.refresh_real_slater();
        assert!(matrix.slater_elm_real.skew_for_proposals());
        assert_eq!(matrix.slater_elm_real.qp_slice(1), tail);
    }

    #[test]
    fn slater_elm_flat_column_major_indexing() {
        let n_qp_full = 2;
        let n_site = 3;
        let n_site2 = 2 * n_site;
        let mut a = SlaterElmFlat::<f64>::zeros(n_qp_full, n_site);
        a.set(0, 1, 4, 11.0);
        a.set(1, 5, 2, 22.0);
        // Column-major linearisation matches `row + n_site2 * (col + n_site2 * qp)`.
        let first = 1 + n_site2 * 4;
        let second = 5 + n_site2 * (2 + n_site2);
        assert_eq!(a.as_slice()[first], 11.0);
        assert_eq!(a.as_slice()[second], 22.0);
        assert_eq!(a.get(0, 1, 4), 11.0);
        assert_eq!(a.get(1, 5, 2), 22.0);
        assert_eq!(a.qp_slice(0).len(), n_site2 * n_site2);
        a.set(0, 4, 1, -0.0);
        assert!(a.get(0, 4, 1).is_sign_negative());
        assert!(a.get(0, 1, 4).is_sign_positive());
        assert_eq!(a.qp_slice(1).len(), n_site2 * n_site2);
    }

    #[test]
    fn inv_m_column_major_indexing_with_pad() {
        let n_qp_full = 2;
        let n_elec = 3;
        let n_size = 2 * n_elec;
        let mut a = InvMColMajor::<f64>::zeros(n_qp_full, n_elec);
        a.set(0, 1, 4, 11.0);
        a.set(1, 5, 2, 22.0);
        a.set_pad_slot(1, 99.0);
        // Column-major linearisation matches `qp * (n_size^2 + 1) + row + col * n_size`.
        let stride = n_size * n_size + 1;
        assert_eq!(a.qp_stride(), stride);
        assert_eq!(a.data.strides(), &[1, stride as isize]);
        assert_eq!(InvMColMajor::<f64>::zeros(0, n_elec).qp_stride(), stride);
        let first = 1 + 4 * n_size;
        let second = stride + 5 + 2 * n_size;
        assert_eq!(a.as_slice()[first], 11.0);
        assert_eq!(a.as_slice()[second], 22.0);
        assert_eq!(a.pad_slot(1), 99.0);
        assert_eq!(a.qp_matrix_slice(0).len(), n_size * n_size);
        assert_eq!(a.qp_matrix_slice(1).len(), n_size * n_size);
    }

    #[test]
    fn slater_elm_vec_layout_preserves_qp_column_major_planes() {
        let mut a = SlaterElmFlat::<f64>::zeros(2, 3);
        let n_site2 = 6;
        a.set(0, 1, 4, 11.0);
        a.set(1, 5, 2, 22.0);

        assert_eq!(a.as_slice()[1 + n_site2 * 4], 11.0);
        assert_eq!(a.as_slice()[5 + n_site2 * (2 + n_site2)], 22.0);
        assert_eq!(a.qp_slice(0)[1 + n_site2 * 4], 11.0);
        assert_eq!(a.qp_slice(1)[5 + 2 * n_site2], 22.0);
        assert_eq!(a.get(0, 1, 4), 11.0);
        assert_eq!(a.get(1, 5, 2), 22.0);
    }

    #[test]
    fn inv_m_vec_layout_preserves_qp_matrix_layout_and_pad_slot() {
        let mut a = InvMColMajor::<f64>::zeros(2, 3);
        a.set(0, 1, 4, 11.0);
        a.set(1, 5, 2, 22.0);
        a.set_pad_slot(0, 7.0);
        a.set_pad_slot(1, 8.0);

        let n_size = 6;
        assert_eq!(a.qp_matrix_slice(0)[1 + 4 * n_size], 11.0);
        assert_eq!(a.qp_matrix_slice(1)[5 + 2 * n_size], 22.0);
        assert_eq!(a.pad_slot(0), 7.0);
        assert_eq!(a.pad_slot(1), 8.0);
        assert_eq!(a.qp_matrix_slice(0).len(), n_size * n_size);
        assert_eq!(a.qp_matrix_slice(1).len(), n_size * n_size);
    }

    #[test]
    fn electron_config_sample_accessors_preserve_legacy_flat_order() {
        let mut cfg = ElectronConfiguration::zeros(3, 2, 2, 4, true);

        cfg.ele_idx_slice_mut(1)[0] = 11;
        cfg.ele_cfg_slice_mut(1)[3] = 22;
        cfg.ele_num_slice_mut(2)[1] = 33;
        cfg.ele_proj_cnt_slice_mut(0)[2] = 44;
        cfg.ele_spn_slice_mut(2)[1] = 55;

        assert_eq!(cfg.ele_idx_slice(1).len(), 4);
        assert_eq!(cfg.ele_cfg_slice(1).len(), 4);
        assert_eq!(cfg.ele_num_slice(2).len(), 4);
        assert_eq!(cfg.ele_proj_cnt_slice(0).len(), 4);
        assert_eq!(cfg.ele_spn_slice(2).len(), 4);
        let stride = 4;
        assert_eq!(cfg.ele_idx[stride], 11);
        assert_eq!(cfg.ele_cfg[stride + 3], 22);
        assert_eq!(cfg.ele_num[2 * 4 + 1], 33);
        assert_eq!(cfg.ele_proj_cnt[2], 44);
        assert_eq!(cfg.ele_spn[2 * stride + 1], 55);
    }

    #[test]
    fn sr_store_sample_accessors_preserve_component_major_order() {
        let mut sro = SROptData::zeros(4, 3, false);
        let mut complex = SROptData::zeros(4, 3, true);
        let sample = 2;
        complex.sr_opt_o_store_slice_mut(sample)[1] = Complex64::new(1.5, -2.5);
        sro.sr_opt_o_store_real_slice_mut(sample)[3] = 7.25;

        assert_eq!(complex.sr_opt_o_store_slice(sample).len(), 2 * 4);
        assert_eq!(sro.sr_opt_o_store_real_slice(sample).len(), 4);
        assert_eq!(
            complex.sr_opt_o_store[2 * (2 * 4) + 1],
            Complex64::new(1.5, -2.5)
        );
        assert_eq!(sro.sr_opt_o_store_real[2 * 4 + 3], 7.25);
    }

    #[test]
    fn sr_opt_real_mode_keeps_only_complex_derivative_scratch() {
        let sro = SROptData::zeros(5, 7, false);
        assert_eq!(sro.sr_opt_size, 5);
        assert_eq!(sro.sr_opt_oo.capacity(), 0);
        assert_eq!(sro.sr_opt_ho.capacity(), 0);
        assert_eq!(sro.sr_opt_o.len(), 2 * 5);
        assert_eq!(sro.sr_opt_o_store.capacity(), 0);
        assert_eq!(sro.sr_opt_oo_real.len(), 5 * (5 + 2));
        assert_eq!(sro.sr_opt_ho_real.len(), 5);
        assert_eq!(sro.sr_opt_o_real.len(), 5);
        assert_eq!(sro.sr_opt_o_store_real.len(), 5 * 7);
    }

    #[test]
    fn promoting_real_cg_moments_does_not_allocate_a_complex_matrix() {
        let mut sr = SROptData::with_storage(1024, 512, false, SrStorage::Sampled);
        assert_eq!(sr.sr_opt_oo_real.len(), 2048);
        sr.ensure_direct_moments();
        assert_eq!(sr.sr_opt_oo_real.len(), 1024 * 1026);
        assert_eq!(sr.sr_opt_oo.capacity(), 0);
        assert_eq!(sr.sr_opt_ho.capacity(), 0);
        assert_eq!(sr.sr_opt_o_store.capacity(), 0);
        assert_eq!(sr.sr_opt_o.len(), 2048);
    }

    #[test]
    fn sr_opt_all_complex_mode_drops_real_blocks() {
        let sro = SROptData::zeros(5, 7, true);
        assert!(sro.sr_opt_oo_real.is_empty());
        assert!(sro.sr_opt_ho_real.is_empty());
        assert!(sro.sr_opt_o_real.is_empty());
        assert!(sro.sr_opt_o_store_real.is_empty());
    }

    #[test]
    fn electron_config_fsz_allocates_spin_blocks() {
        let cfg = ElectronConfiguration::zeros(4, 3, 2, 5, true);
        let n_size = 2 * 2;
        let n_site2 = 2 * 3;
        assert_eq!(cfg.ele_idx.len(), 4 * n_size);
        assert_eq!(cfg.ele_cfg.len(), 4 * n_site2);
        assert_eq!(cfg.ele_spn.len(), 4 * n_size);
        assert_eq!(cfg.tmp_ele_spn.len(), n_size);
        // FSZ burn-in storage adds an extra n_size for the spin buffer.
        assert_eq!(
            cfg.burn_ele_idx.len(),
            n_size + n_site2 + n_site2 + 5 + n_size,
        );
    }

    #[test]
    fn electron_config_non_fsz_skips_spin_blocks() {
        let cfg = ElectronConfiguration::zeros(4, 3, 2, 5, false);
        assert!(cfg.ele_spn.is_empty());
        assert!(cfg.tmp_ele_spn.is_empty());
        assert!(cfg.burn_ele_spn.is_empty());
    }

    #[test]
    fn slater_matrix_real_mode_allocates_real_blocks() {
        let sm = SlaterMatrixData::zeros(2, 3, 4, false);
        assert!(!sm.slater_elm_real.is_empty());
        assert!(!sm.inv_m_real.is_empty());
        assert_eq!(sm.pf_m_real.len(), 2);
        // Sizes match Julia
        assert_eq!(sm.slater_elm.len(), 2 * 6 * 6);
        assert_eq!(sm.inv_m.len(), 2 * (8 * 8 + 1));
    }

    #[test]
    fn slater_matrix_all_complex_mode_drops_real_blocks() {
        let sm = SlaterMatrixData::zeros(2, 3, 4, true);
        assert!(sm.slater_elm_real.is_empty());
        assert!(sm.inv_m_real.is_empty());
        assert!(sm.pf_m_real.is_empty());
    }

    #[test]
    fn pfapack_workspace_lengths_match_upstream() {
        let ws = PfaPackWorkspace::new(8, PfaPackMode::Both);
        assert_eq!(ws.buf_m_real.len(), 64);
        assert_eq!(ws.v_t_real.len(), 7);
        assert_eq!(ws.m_work_real.len(), 64);
        assert_eq!(ws.buf_m_complex.len(), 64);
        assert_eq!(ws.v_t_complex.len(), 7);
        assert_eq!(ws.m_work_complex.len(), 64);
        assert_eq!(ws.pivots.len(), 8);

        let ws_real = PfaPackWorkspace::new(8, PfaPackMode::RealOnly);
        assert_eq!(ws_real.buf_m_complex.len(), 0);
        let ws_cplx = PfaPackWorkspace::new(8, PfaPackMode::ComplexOnly);
        assert_eq!(ws_cplx.buf_m_real.len(), 0);
    }

    #[test]
    fn threaded_pool_take_release_and_capacity() {
        let pool = ThreadedPfaPackWorkspace::new(4, 2);
        assert_eq!(pool.len(), 2);
        let ws = pool.take();
        assert_eq!(pool.len(), 1);
        pool.release(ws);
        assert_eq!(pool.len(), 2);
        pool.ensure_capacity(5);
        assert_eq!(pool.len(), 5);
    }

    #[test]
    fn vmc_state_top_level_sizing() {
        let state = VmcOptimizationState::zeros(
            /* n_site */ 6, /* n_elec */ 3, /* n_proj */ 2, /* n_para */ 7,
            /* n_qp_full */ 4, /* n_vmc_sample */ 10, /* all_complex */ false,
            /* use_fsz */ false,
        );
        assert_eq!(state.sr_opt.sr_opt_size, 1 + 7);
        assert_eq!(state.slater_matrix.slater_elm.n_qp_full(), 4);
        assert_eq!(state.slater_matrix.inv_m.n_size(), 6);
        assert_eq!(state.electron_config.ele_idx.len(), 10 * 6);
        assert_eq!(state.workspace.n_qp_full, 4);
        assert_eq!(state.workspace.n_size, 6);
        assert!(state.phys_quantities.is_none());
    }
}
