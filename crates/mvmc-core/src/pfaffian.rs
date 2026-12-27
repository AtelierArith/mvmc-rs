//! Pfaffian + inverse-matrix construction from Slater elements.
//!
//! Port target: `MVMCOptimizers.jl/src/calculate_m_all.jl` (~930 LOC,
//! `fcmp` / `real` / `fsz` variants). Re-uses `pfapack::{ltl, utu2}`.
//!
//! The QP loop defaults to the sequential path and can use the explicit
//! `MVMC_RS_INNER_THREADS`/`MVMC_RS_INNER_THRESHOLD` controls for independent
//! chunks. Each parallel chunk owns its temporary inverse and Pfaffian output;
//! chunks are copied back in QP order so the sampling/RNG contract is unchanged.
//!
//! Assembly follows `calculate_m_all_child_{fcmp,real}!`. With the default
//! `faer-pfaffian` feature, real matrices of order >=128 and complex matrices
//! of order >=64 share a panelized colmat factorization for Pfaffian and inverse.
//! Each worker retains its scratch; smaller matrices and failed colmat calls use
//! the C-order pipeline below. Failed calls recover from the original input.
//! Both paths preserve upper-triangle authority and the stored negative inverse.
//!
//! 1. Build `inv_m[msj, msi] = -slater_elm[ rsi + n_site2*rsj ]`
//!    (column-major store; the explicit transpose mirrors the
//!    "store column-major" comment in `calculate_m_all.jl`).
//! 2. Bail with [`CalcMAllError::AllZero`] if the assembled matrix is
//!    numerically zero (matches upstream's `max_abs2 < 1e-28` guard).
//! 3. LTL-decompose via [`pfapack::ltl::dsktf2_unscaled`] or
//!    [`pfapack::ltl::zsktf2_unscaled`], carrying any necessary
//!    equilibration through the inverse solve.
//! 4. Pull the Pfaffian out with [`pfapack::utu2pfa_real`] /
//!    [`pfapack::utu2pfa_complex`].
//! 5. Solve the inverse with [`pfapack::utu2inv_real`] /
//!    [`pfapack::utu2inv_complex`] or [`pfapack::utu2inv_complex_fsz`].
//! 6. Apply the `rmul!(inv_m, -1.0)` sign flip (`M_DSCAL` / `M_ZSCAL`
//!    in the C reference).
//!
//! See `matrix.c:285-387` for the C reference the upstream Julia port
//! traces back to.
//!
//! Preassembled real measurements and FSZ share `rebuild_real`. Ordinary sampling
//! gathers colmat input directly from Slater columns before C-order fallback.
//! The batch requests the true inverse and applies mVMC's sign when storing it.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use num_complex::Complex64;
use pfapack::ltl::{dsktf2_unscaled, zsktf2_unscaled, FactorizationMode};
use pfapack::range::{forced_pair_overflow, InverseSupport, RankUpdate, ScaleScalar, SkewScale};
use pfapack::{
    utu2inv_complex, utu2inv_complex_fsz, utu2inv_real, utu2pfa_complex, utu2pfa_real, SqMat,
};

use crate::state::{
    InvMColMajor, PfaPackMode, PfaPackWorkspace, SlaterElmFlat, SlaterMatrixData,
    ThreadedPfaPackWorkspace,
};

/// Lower bound on the squared Frobenius norm before we treat the
/// reconstructed `inv_m` as numerically zero. Matches the upstream
/// `max_abs2 < 1e-14^2` guard in `calculate_m_all_child_fcmp!`.
pub(crate) const MIN_ABS2: f64 = 1.0e-28;

/// Number of spin-adjusted Slater indices that fit in the local gather buffer.
const INLINE_SITES: usize = 256;

/// Per-QP outcome surfaced by [`calc_m_all_real`] / [`calc_m_all_complex`].
///
/// The Julia kernels return a single `Int` info code; we keep the same
/// information but split it into a typed enum so the caller does not
/// have to memorise the numeric meaning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalcMAllError {
    /// Checked input/storage precondition, not numeric INFO.
    InputShape {
        /// Invalid shape or range description.
        reason: &'static str,
    },
    /// An invalid site or spin was used to construct `rsi` or `rsj`.
    SiteOutOfRange {
        /// QP plane that hit the error.
        qp: usize,
        /// Spin-adjusted site index, saturated on overflow for FSZ.
        site: i64,
    },
    /// Reconstructed `inv_m` was numerically zero before LTL
    /// (matches upstream `return 2`).
    AllZero {
        /// QP plane that hit the error.
        qp: usize,
    },
    /// LTL decomposition encountered a zero pivot (`info > 0`).
    /// The wrapped value is the 1-based pivot row reported by
    /// [`pfapack::dsktf2`] / [`pfapack::zsktf2`].
    ZeroPivot {
        /// QP plane that hit the error.
        qp: usize,
        /// 1-based pivot row.
        info: usize,
    },
    /// The Pfaffian or an inverse entry was `NaN` or `±∞`.
    NonFinitePfaffian {
        /// QP plane that hit the error.
        qp: usize,
    },
}

impl core::fmt::Display for CalcMAllError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            CalcMAllError::InputShape { reason } => {
                write!(f, "calc_m_all: invalid input shape: {reason}")
            }
            CalcMAllError::SiteOutOfRange { qp, site } => {
                write!(
                    f,
                    "calc_m_all: rsi/rsj out of range at qp={qp}, site={site}"
                )
            }
            CalcMAllError::AllZero { qp } => {
                write!(f, "calc_m_all: assembled inv_m all zero at qp={qp}")
            }
            CalcMAllError::ZeroPivot { qp, info } => write!(
                f,
                "calc_m_all: LTL zero pivot at qp={qp}, info={info} (1-based)"
            ),
            CalcMAllError::NonFinitePfaffian { qp } => {
                write!(f, "calc_m_all: non-finite Pfaffian or inverse at qp={qp}")
            }
        }
    }
}

impl std::error::Error for CalcMAllError {}

/// Real `calculate_m_all` over the half-open QP range `[qp_start, qp_end)`.
///
/// `ele_idx` is the upstream electron-index buffer: 0-based site
/// indices indexed as `mi + si * n_elec` (so `ele_idx.len() ==
/// 2 * n_elec`, matching the upstream `n_size`). `slater_elm`,
/// `inv_m`, and `pf_m` are expected to be sized for the full QP range
/// (`slater_elm.n_qp_full() >= qp_end`, etc.); the kernel only touches
/// indices in `[qp_start, qp_end)`.
///
/// `n_elec` is the number of electrons **per spin** (i.e. `Ne` in the
/// C reference, *not* the doubled `Nsize`). The matrix side length is
/// `2 * n_elec`.
///
/// On success the per-QP slot `pf_m[qp]` holds the Pfaffian and the
/// QP plane `inv_m[qp]` holds the (sign-flipped) inverse, ready for
/// the sampler hot path.
pub fn calc_m_all_real(
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m: &mut InvMColMajor<f64>,
    pf_m: &mut [f64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    calc_m_all_real_with_status::<false, true>(
        ele_idx, slater_elm, inv_m, pf_m, qp_start, qp_end, n_site, n_elec, pool,
    )
}

/// C's distinct real setup, including scalar partial publication on failure.
/// Its caller ignores numeric INFO, not typed invalid-input errors.
pub(crate) fn calc_m_all_real_native_info(
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m: &mut InvMColMajor<f64>,
    pf_m: &mut [f64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<i32, CalcMAllError> {
    native_normal_preflight(
        ele_idx.len(),
        slater_elm.n_site2(),
        slater_elm.n_qp_full(),
        inv_m.n_size(),
        inv_m.n_qp_full(),
        pf_m.len(),
        qp_start,
        qp_end,
        n_site,
        n_elec,
        pool.n_size(),
    )?;
    // C passes N=LDA=0 to DSKTRF for an empty electron matrix. Its argument
    // validation reports INFO=-5 before the N==0 quick return (and before
    // utu2pfa/inverse). Do not call Rust inverse slices with n_size-1.
    if n_elec == 0 {
        return Ok(if qp_start < qp_end { -5 } else { 0 });
    }
    native_normal_info(
        calc_m_all_real_with_status::<true, false>(
            ele_idx, slater_elm, inv_m, pf_m, qp_start, qp_end, n_site, n_elec, pool,
        ),
        qp_start,
    )
}

/// C `CalculateMAll_real` INFO of a full rebuild of the sampler repair (#743).
///
/// This follows [`calc_m_all_real`] without its all-zero guard. The lowest failing
/// QP supplies the pivot of a failed factorization or `qp - qp_start + 1` for
/// a non-finite Pfaffian or inverse. On failure the parallel path publishes
/// nothing and the serial path publishes preceding planes. The repair stops.
pub(crate) fn calc_m_all_real_repair_info(
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m: &mut InvMColMajor<f64>,
    pf_m: &mut [f64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<i32, CalcMAllError> {
    native_normal_preflight(
        ele_idx.len(),
        slater_elm.n_site2(),
        slater_elm.n_qp_full(),
        inv_m.n_size(),
        inv_m.n_qp_full(),
        pf_m.len(),
        qp_start,
        qp_end,
        n_site,
        n_elec,
        pool.n_size(),
    )?;
    if n_elec == 0 {
        return Ok(if qp_start < qp_end { -5 } else { 0 });
    }
    native_normal_info(
        calc_m_all_real_with_status::<true, true>(
            ele_idx, slater_elm, inv_m, pf_m, qp_start, qp_end, n_site, n_elec, pool,
        ),
        qp_start,
    )
}

/// C `calculateMAll_child_real` of one component `qp` of the owned range
/// `[qp_start, qp_end)`: rebuilds inverse plane `qp` and writes its Pfaffian into `pf`,
/// leaving every other plane, the pad slots and `pf` itself (on failure) unchanged.
/// Returns the pivot of a failed factorization or `qp - qp_start + 1` for a
/// non-finite Pfaffian or inverse.
pub(crate) fn calc_m_all_real_component_info(
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m: &mut InvMColMajor<f64>,
    pf: &mut f64,
    qp: usize,
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<i32, CalcMAllError> {
    if qp < qp_start || qp >= qp_end {
        return Err(CalcMAllError::InputShape {
            reason: "component outside the owned QP range",
        });
    }
    native_normal_preflight(
        ele_idx.len(),
        slater_elm.n_site2(),
        slater_elm.n_qp_full(),
        inv_m.n_size(),
        inv_m.n_qp_full(),
        qp_end,
        qp_start,
        qp_end,
        n_site,
        n_elec,
        pool.n_size(),
    )?;
    if n_elec == 0 {
        return Ok(-5);
    }
    let mut ws = pool.take();
    let result =
        calc_m_all_child_real::<true>(qp, ele_idx, slater_elm, inv_m, pf, n_site, n_elec, &mut ws);
    pool.release(ws);
    native_normal_info(result, qp_start)
}

/// Estimated serial cost (ns) of one QP plane of `calculate_m_all`: the Pfaffian
/// factorization and inverse are O(`n_size^3`) with a large O(`n_size^2`) assembly share.
/// Fit to `MVMC_RS_INNER_PROFILE=1` serial timings (7.4/29.5/145 us at `n_size` 16/32/64).
pub(crate) fn pfaffian_qp_cost_ns(n_size: usize) -> usize {
    crate::threading::scaled_cost_ns(n_size, 28 * n_size * n_size + n_size * n_size * n_size / 8)
}

/// `NATIVE_STATUS` drops the all-zero guard that C does not have; `PARALLEL` allows the
/// staged parallel path, which publishes nothing when a plane fails.
fn calc_m_all_real_with_status<const NATIVE_STATUS: bool, const PARALLEL: bool>(
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m: &mut InvMColMajor<f64>,
    pf_m: &mut [f64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    let n_size = 2 * n_elec;
    debug_assert!(qp_start <= qp_end);
    debug_assert!(qp_end <= slater_elm.n_qp_full());
    debug_assert!(qp_end <= inv_m.n_qp_full());
    debug_assert!(pf_m.len() >= qp_end);
    debug_assert_eq!(ele_idx.len(), n_size);
    debug_assert_eq!(inv_m.n_size(), n_size);
    debug_assert_eq!(slater_elm.n_site2(), 2 * n_site);

    let parallel = PARALLEL
        && crate::threading::inner_parallel_work_cold(
            qp_end - qp_start,
            pfaffian_qp_cost_ns(n_size),
        );
    let _scope = crate::threading::profile_scope(parallel, qp_end - qp_start);
    let observed = crate::threading::observe_kernel(crate::threading::ObservedWork::Qp, parallel);
    if !parallel {
        let mut ws = pool.take();
        let result = (qp_start..qp_end).try_for_each(|qp| {
            let _entry = observed.enter_item();
            calc_m_all_child_real::<NATIVE_STATUS>(
                qp,
                ele_idx,
                slater_elm,
                inv_m,
                &mut pf_m[qp],
                n_site,
                n_elec,
                &mut ws,
            )
        });
        pool.release(ws);
        return result;
    }

    run_staged_planes(
        &STAGE_REAL,
        qp_start..qp_end,
        n_size * n_size,
        pool,
        true,
        |qp, plane, pf_slot, ws| {
            let _entry = observed.enter_item();
            calc_m_all_plane_real::<NATIVE_STATUS>(
                qp, ele_idx, slater_elm, plane, pf_slot, n_site, n_elec, ws,
            )
        },
    )?
    .publish(inv_m, pf_m);
    Ok(())
}

type PlaneCache<T> = std::cell::RefCell<(Vec<T>, Vec<T>)>;

thread_local! {
    static STAGE_REAL: PlaneCache<f64> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    static STAGE_COMPLEX: PlaneCache<Complex64> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Compact, unpublished results for one QP range, with no inverse padding.
/// Real FSZ can hold the complex stage until the real shadow has also succeeded.
struct StagedPlanes<T: 'static> {
    cache: &'static std::thread::LocalKey<PlaneCache<T>>,
    matrices: Vec<T>,
    pfaffians: Vec<T>,
    start: usize,
    plane_len: usize,
    parallel: bool,
}

impl<T> Drop for StagedPlanes<T> {
    fn drop(&mut self) {
        // Reuse both allocations even if this stage or a later one failed.
        self.cache.set((
            std::mem::take(&mut self.matrices),
            std::mem::take(&mut self.pfaffians),
        ));
    }
}

impl<T: tenferro_tensor::TensorScalar> StagedPlanes<T> {
    fn publish(self, inv_m: &mut InvMColMajor<T>, pf_m: &mut [T]) {
        let start = self.start;
        let count = self.pfaffians.len();
        pf_m[start..start + count].copy_from_slice(&self.pfaffians);
        let stride = inv_m.qp_stride();
        let len = self.plane_len;
        debug_assert_eq!(len + 1, stride);
        let table = &mut inv_m.as_mut_slice()[start * stride..(start + count) * stride];
        let copy_plane = |j: usize, window: &mut [T]| {
            window[..len].copy_from_slice(&self.matrices[j * len..(j + 1) * len]);
        };
        if self.parallel {
            // Keep the compute partition so each worker publishes its own planes.
            crate::threading::par_chunks_mut(table, stride, copy_plane);
        } else {
            for (j, window) in table.chunks_mut(stride).enumerate() {
                copy_plane(j, window);
            }
        }
    }
}

/// Compute into disjoint, range-local windows. The kernel receives the global
/// QP index for Slater reads and diagnostics. Only the caller publishes results.
fn run_staged_planes<T>(
    cache: &'static std::thread::LocalKey<PlaneCache<T>>,
    range: std::ops::Range<usize>,
    plane_len: usize,
    pool: &ThreadedPfaPackWorkspace,
    parallel: bool,
    kernel: impl Fn(usize, &mut [T], &mut T, &mut PfaPackWorkspace) -> Result<(), CalcMAllError> + Sync,
) -> Result<StagedPlanes<T>, CalcMAllError>
where
    T: tenferro_tensor::TensorScalar + Default,
{
    let count = range.len();
    let start = range.start;
    let (mut matrices, mut pfaffians) = cache.take();
    matrices.resize(count * plane_len, T::default());
    pfaffians.resize(count, T::default());
    let mut stage = StagedPlanes {
        cache,
        matrices,
        pfaffians,
        start,
        plane_len,
        parallel,
    };
    let planes = stage
        .matrices
        .chunks_exact_mut(plane_len)
        .zip(&mut stage.pfaffians);
    if parallel {
        pool.ensure_capacity(crate::threading::inner_worker_count(count));
        let items: Vec<_> = planes.map(std::sync::Mutex::new).collect();
        let results = crate::threading::static_blocks(count, |first, last| {
            let mut ws = pool.take();
            let result = (first..last).try_for_each(|j| {
                let mut guard = items[j].lock().unwrap();
                let (plane, pf_slot) = &mut *guard;
                kernel(start + j, plane, pf_slot, &mut ws)
            });
            pool.release(ws);
            result
        });
        // Blocks are ordered and contiguous. Select the lowest failing QP
        // after every worker has returned its workspace.
        results.into_iter().collect::<Result<(), _>>()?;
    } else {
        let mut ws = pool.take();
        let result = range
            .zip(planes)
            .try_for_each(|(qp, (plane, pf_slot))| kernel(qp, plane, pf_slot, &mut ws));
        pool.release(ws);
        result?;
    }
    Ok(stage)
}

/// Complex `calculate_m_all` over the half-open QP range `[qp_start, qp_end)`.
///
/// Mirrors [`calc_m_all_real`] but operates on the complex Slater /
/// inverse blocks. Same `n_elec` (= per-spin) convention.
pub fn calc_m_all_complex(
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m: &mut InvMColMajor<Complex64>,
    pf_m: &mut [Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    calc_m_all_complex_with_kernel::<false, false>(
        ele_idx, slater_elm, inv_m, pf_m, qp_start, qp_end, n_site, n_elec, pool,
    )
}

/// Complex `calculate_m_all` using the operation order from C's `ZSKTRF` path.
///
/// Production sampling, the PhysCal refresh and Full Lanczos use this order (#449); the
/// Julia-compatible kernel above is a historical opt-in.
pub(crate) fn calc_m_all_complex_c_compat(
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m: &mut InvMColMajor<Complex64>,
    pf_m: &mut [Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    calc_m_all_complex_with_kernel::<true, false>(
        ele_idx, slater_elm, inv_m, pf_m, qp_start, qp_end, n_site, n_elec, pool,
    )
}

/// Complex `CalculateMAll` of the production sampler and PhysCal refresh, in the C operation
/// order (issue #449).
pub(crate) fn calc_m_all_complex_production(
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m: &mut InvMColMajor<Complex64>,
    pf_m: &mut [Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    calc_m_all_complex_c_compat(
        ele_idx, slater_elm, inv_m, pf_m, qp_start, qp_end, n_site, n_elec, pool,
    )
}

/// Native normal-complex validation status, without a Julia-only norm cutoff.
///
/// INFO is the factorization's code, or owned-range-relative QP+1 for a
/// nonfinite Pfaffian or inverse. Invalid Rust/input preconditions remain typed errors.
/// This does not promise C's timing-dependent choice among concurrent errors.
/// Validation uses the scalar QP path so failed calls retain the same ordered
/// partial publication as C with OMP_NUM_THREADS=1, not all-chunk rollback.
pub(crate) fn calc_m_all_complex_native_info(
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m: &mut InvMColMajor<Complex64>,
    pf_m: &mut [Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<i32, CalcMAllError> {
    native_normal_preflight(
        ele_idx.len(),
        slater_elm.n_site2(),
        slater_elm.n_qp_full(),
        inv_m.n_size(),
        inv_m.n_qp_full(),
        pf_m.len(),
        qp_start,
        qp_end,
        n_site,
        n_elec,
        pool.n_size(),
    )?;
    // Same ZSKTRF argument validation: LDA=0 is illegal even when N=0.
    // This is a native signed status, not a successful zero-size Pfaffian.
    if n_elec == 0 {
        return Ok(if qp_start < qp_end { -5 } else { 0 });
    }
    native_normal_info(
        calc_m_all_complex_with_kernel::<true, true>(
            ele_idx, slater_elm, inv_m, pf_m, qp_start, qp_end, n_site, n_elec, pool,
        ),
        qp_start,
    )
}

/// Validate before handling empty owned ranges or the N=0 native INFO.
/// All failures leave Pf/Inv untouched and remain typed, not numeric status.
#[allow(clippy::too_many_arguments)]
fn native_normal_preflight(
    ele_len: usize,
    site2: usize,
    slater_qp: usize,
    inv_size: usize,
    inv_qp: usize,
    pf_len: usize,
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool_size: usize,
) -> Result<(), CalcMAllError> {
    let error = |reason| CalcMAllError::InputShape { reason };
    let n_size = n_elec
        .checked_mul(2)
        .ok_or_else(|| error("Nsize overflow"))?;
    let n_site2 = n_site
        .checked_mul(2)
        .ok_or_else(|| error("Nsite2 overflow"))?;
    if n_elec > n_site {
        return Err(error("normal Ne exceeds Nsite"));
    }
    if n_size >= i32::MAX as usize || slater_qp >= i32::MAX as usize || inv_qp >= i32::MAX as usize
    {
        return Err(error("native INFO dimension domain"));
    }
    if qp_start > qp_end || qp_end > slater_qp || qp_end > inv_qp || qp_end > pf_len {
        return Err(error("owned QP range"));
    }
    if ele_len != n_size || inv_size != n_size || pool_size != n_size || site2 != n_site2 {
        return Err(error("electron/slater/inverse/workspace dimensions"));
    }
    Ok(())
}

fn native_normal_info(
    result: Result<(), CalcMAllError>,
    qp_start: usize,
) -> Result<i32, CalcMAllError> {
    match result {
        Ok(()) => Ok(0),
        Err(error @ CalcMAllError::ZeroPivot { info, .. }) => {
            i32::try_from(info).map_err(|_| error)
        }
        Err(error @ CalcMAllError::NonFinitePfaffian { qp }) => qp
            .checked_sub(qp_start)
            .and_then(|relative| relative.checked_add(1))
            .and_then(|info| i32::try_from(info).ok())
            .ok_or(error),
        Err(error) => Err(error),
    }
}

fn calc_m_all_complex_with_kernel<const C_COMPAT: bool, const NATIVE_STATUS: bool>(
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m: &mut InvMColMajor<Complex64>,
    pf_m: &mut [Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    let n_size = 2 * n_elec;
    debug_assert!(qp_start <= qp_end);
    debug_assert!(qp_end <= slater_elm.n_qp_full());
    debug_assert!(qp_end <= inv_m.n_qp_full());
    debug_assert!(pf_m.len() >= qp_end);
    debug_assert_eq!(ele_idx.len(), n_size);
    debug_assert_eq!(inv_m.n_size(), n_size);
    debug_assert_eq!(slater_elm.n_site2(), 2 * n_site);

    let parallel = !NATIVE_STATUS
        && crate::threading::inner_parallel_work_cold(
            qp_end - qp_start,
            pfaffian_qp_cost_ns(n_size),
        );
    let _scope = crate::threading::profile_scope(parallel, qp_end - qp_start);
    let observed = crate::threading::observe_kernel(crate::threading::ObservedWork::Qp, parallel);
    if !parallel {
        let mut ws = pool.take();
        let result = (qp_start..qp_end).try_for_each(|qp| {
            let _entry = observed.enter_item();
            calc_m_all_child_complex::<C_COMPAT, NATIVE_STATUS>(
                qp,
                ele_idx,
                slater_elm,
                inv_m,
                &mut pf_m[qp],
                n_site,
                n_elec,
                &mut ws,
            )
        });
        pool.release(ws);
        return result;
    }

    run_staged_planes(
        &STAGE_COMPLEX,
        qp_start..qp_end,
        n_size * n_size,
        pool,
        true,
        |qp, plane, pf_slot, ws| {
            let _entry = observed.enter_item();
            calc_m_all_plane_complex::<C_COMPAT, NATIVE_STATUS>(
                qp, ele_idx, slater_elm, plane, pf_slot, n_site, n_elec, ws,
            )
        },
    )?
    .publish(inv_m, pf_m);
    Ok(())
}

/// Complex FSZ `calculate_m_all_fsz!` over `[qp_start, qp_end)`.
///
/// Unlike [`calc_m_all_complex`], electron spin is read from `ele_spn[mi]`
/// instead of deriving it from `mi / n_elec`. Invalid QP ranges or mismatched
/// matrix and electron dimensions return [`CalcMAllError::InputShape`] before
/// changing either output.
pub fn calc_m_all_fsz_complex(
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m: &mut InvMColMajor<Complex64>,
    pf_m: &mut [Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    calc_m_all_fsz(
        ele_idx,
        ele_spn,
        slater_elm,
        inv_m,
        pf_m,
        None,
        qp_start..qp_end,
        n_site,
        n_elec,
        pool,
    )
}

/// Real FSZ `CalculateMAll_fsz_real` over `[qp_start, qp_end)`.
///
/// The real Pfaffian/inverse shadows follow C `matrix.c:182-278`: they are computed by
/// the real kernels (spin-indexed assembly, DSKTRF, `utu2pfa_d`, `utu2inv_d`, sign
/// flip) from `creal(SlaterElm)`, exactly as C's `vmcmain.c` refreshes `SlaterElm_real`
/// before the call. C returns the DSKTRF `INFO` for a zero pivot, so a singular matrix
/// is a failure here too (`CalcMAllError::ZeroPivot`) and initialization retries.
///
/// The complex `pf_m`/`inv_m` planes are the Julia-compatible complex computation, kept
/// for consumers of the complex arrays (C does not maintain them in real mode). A
/// complex-valued Slater table is outside C's real-mode input contract: only its real
/// part enters the real shadows. Only the half-open QP range is written, inverse
/// scratch pads are left untouched, and a failure publishes neither the complex planes
/// nor the real shadows.
pub fn calc_m_all_fsz_real(
    ele_idx: &[i64],
    ele_spn: &[i64],
    matrix: &mut SlaterMatrixData,
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    calc_m_all_fsz(
        ele_idx,
        ele_spn,
        &matrix.slater_elm,
        &mut matrix.inv_m,
        &mut matrix.pf_m,
        Some((&mut matrix.inv_m_real, &mut matrix.pf_m_real)),
        qp_start..qp_end,
        n_site,
        n_elec,
        pool,
    )
}

fn calc_m_all_fsz(
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater: &SlaterElmFlat<Complex64>,
    inv_m: &mut InvMColMajor<Complex64>,
    pf_m: &mut [Complex64],
    real: Option<(&mut InvMColMajor<f64>, &mut [f64])>,
    range: std::ops::Range<usize>,
    n_site: usize,
    n_elec: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    // Validate both destinations before computing either stage. An oversized
    // inverse would accept a partial plane, and a short complex output could
    // fail after publishing the real shadow.
    if range.start > range.end
        || range.end > slater.n_qp_full()
        || range.end > inv_m.n_qp_full()
        || range.end > pf_m.len()
        || real
            .as_ref()
            .is_some_and(|(inv, pf)| range.end > inv.n_qp_full() || range.end > pf.len())
    {
        return Err(CalcMAllError::InputShape {
            reason: "FSZ QP range",
        });
    }
    if range.is_empty() {
        return Ok(());
    }
    // C 1.5.0 readdef.c:1507 rejects Ne=0 in canonical calculations.
    // The FSZ child would pass LDA=0 to SKTRF for a nonempty QP range.
    if n_elec == 0 {
        return Err(CalcMAllError::InputShape {
            reason: "FSZ requires at least one electron pair",
        });
    }
    let n = inv_m.n_size();
    if n_elec.checked_mul(2) != Some(n)
        || n_site.checked_mul(2) != Some(slater.n_site2())
        || ele_idx.len() != n
        || ele_spn.len() != n
        || real.as_ref().is_some_and(|(inv, _)| inv.n_size() != n)
    {
        return Err(CalcMAllError::InputShape {
            reason: "FSZ electron/spin/slater/inverse dimensions",
        });
    }

    // The spin-selected indices are shared by all QPs and both scalar types.
    // Report bad sites inside the observed kernel at the original global QP.
    let mut local = [0; INLINE_SITES];
    let mut large;
    let indices = if n <= INLINE_SITES {
        &mut local[..n]
    } else {
        large = vec![0; n];
        &mut large[..]
    };
    let sites = fsz_sites(ele_idx, ele_spn, n_site, indices);
    let complex = {
        let parallel =
            crate::threading::inner_parallel_work_cold(range.len(), pfaffian_qp_cost_ns(n));
        let _scope = crate::threading::profile_scope(parallel, range.len());
        let observed =
            crate::threading::observe_kernel(crate::threading::ObservedWork::Qp, parallel);
        run_staged_planes(
            &STAGE_COMPLEX,
            range.clone(),
            n * n,
            pool,
            parallel,
            |qp, plane, pf, ws| {
                let _entry = observed.enter_item();
                solve_slater_plane(
                    qp,
                    plane,
                    pf,
                    n,
                    |a| assemble_inv_m_fsz(qp, sites, slater, a, |z| -z),
                    |a, pf, _upper_only| {
                        // A rank retry has chosen the upper elimination
                        // order. Running the lower panel again on the
                        // scaled candidate can erase the same cofactor.
                        #[cfg(feature = "faer-pfaffian")]
                        if !_upper_only && n >= COMPLEX_COLMAT_MIN {
                            ensure_workspace_complex(ws, n);
                            if let Some(value) = faer_rebuild_complex(a, n, ws) {
                                *pf = value;
                                return Ok(());
                            }
                        }
                        invert_complex::<false, true>(qp, a, n, pf, ws)
                    },
                )
            },
        )?
    };
    if let Some((inv_real, pf_real)) = real {
        // C's real shadow is serial and does not count as another observed QP
        // region. Nothing has been published if either stage fails.
        let shadow = run_staged_planes(
            &STAGE_REAL,
            range,
            n * n,
            pool,
            false,
            |qp, plane, pf, ws| {
                assemble_inv_m_fsz(qp, sites, slater, plane, |z| -z.re)?;
                invert_real::<true>(qp, plane, n, pf, ws)
            },
        )?;
        shadow.publish(inv_real, pf_real);
    }
    complex.publish(inv_m, pf_m);
    Ok(())
}

// ---------------------------------------------------------------------------
// Per-QP child kernels
// ---------------------------------------------------------------------------

fn calc_m_all_child_real<const NATIVE_STATUS: bool>(
    qp: usize,
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m: &mut InvMColMajor<f64>,
    pf_slot: &mut f64,
    n_site: usize,
    n_elec: usize,
    ws: &mut PfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    let plane = inv_m.qp_matrix_slice_mut(qp);
    calc_m_all_plane_real::<NATIVE_STATUS>(
        qp, ele_idx, slater_elm, plane, pf_slot, n_site, n_elec, ws,
    )
}

/// One QP plane of `calculate_m_all` on its own matrix window (so parallel blocks can fill
/// disjoint planes of the inverse table in place).
fn calc_m_all_plane_real<const NATIVE_STATUS: bool>(
    qp: usize,
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    plane: &mut [f64],
    pf_slot: &mut f64,
    n_site: usize,
    n_elec: usize,
    ws: &mut PfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    let ne = n_elec; // electrons per spin
    let n_size = 2 * ne;
    let n_site2 = 2 * n_site;

    #[cfg(feature = "faer-pfaffian")]
    if n_size >= REAL_COLMAT_MIN {
        ensure_workspace_real(ws, n_size);
        let lower = &mut ws.buf_m_real[..n_size * n_size];
        if gather_slater_lower(
            lower,
            slater_elm.qp_slice(qp),
            ele_idx,
            n_site,
            n_size,
            NATIVE_STATUS,
            |x| x * x >= MIN_ABS2,
        ) {
            let provider = real_provider(&mut ws.faer_real, n_size);
            if let Ok(pf) = provider.compute(lower, plane) {
                for x in plane {
                    *x = -*x;
                }
                *pf_slot = pf;
                return Ok(());
            }
        }
        // A failed provider may have written part of the inverse. Reassemble
        // both halves from the unmodified Slater table before C recovery.
    }
    solve_slater_plane(
        qp,
        plane,
        pf_slot,
        n_size,
        |a| {
            let fused =
                assemble_inv_m_real_plane(qp, ele_idx, slater_elm, a, n_site, ne, n_size, n_site2)?;
            if !NATIVE_STATUS && fused.unwrap_or_else(|| max_abs2_real(a)) < MIN_ABS2 {
                return Err(CalcMAllError::AllZero { qp });
            }
            Ok(())
        },
        |a, pf, _| invert_real::<false>(qp, a, n_size, pf, ws),
    )
}

// The Slater table remains available after destructive factorization.
// Reassemble only on failure or to certify a near-limit Pfaffian.
#[inline]
fn solve_slater_plane<T: ScaleScalar>(
    qp: usize,
    plane: &mut [T],
    pf_slot: &mut T,
    n: usize,
    assemble: impl Fn(&mut [T]) -> Result<(), CalcMAllError>,
    mut invert: impl FnMut(&mut [T], &mut T, bool) -> Result<(), CalcMAllError>,
) -> Result<(), CalcMAllError> {
    assemble(plane)?;
    // The upper solve destroys its input. Capture only exact constraints
    // and let the solver report its own INFO before acting on them.
    let support = InverseSupport::from_upper(n, |i, j| plane[i + j * n]);
    let bridge = pfapack::range::BridgeScale::lift(n, plane);
    let retry = RankUpdate::prepare(n, plane);
    let original = || {
        let mut a = vec![T::default(); n * n];
        assemble(&mut a)?;
        Ok::<_, CalcMAllError>(a)
    };
    let mut solve = |a: &mut [T], upper_only| {
        let mut pf = T::default();
        invert(a, &mut pf, upper_only)?;
        Ok(pf)
    };
    let pf = match solve(plane, false) {
        Ok(pf) => {
            // A growth retry below uses the reassembled, unscaled input.
            let pf = retry_rank_update(plane, retry, |a| solve(a, true).ok()).unwrap_or(pf);
            if let Some(scale) = bridge {
                scale.restore(plane);
            }
            pf
        }
        Err(CalcMAllError::ZeroPivot { info, .. })
            if !info.is_multiple_of(2)
                && support
                    .as_ref()
                    .and_then(InverseSupport::overflowing_inverse_pfaffian)
                    .is_some() =>
        {
            return Err(CalcMAllError::NonFinitePfaffian { qp });
        }
        // Near f64::MAX the final product can overflow even when every
        // individual paired pivot is finite.
        Err(error)
            if matches!(error, CalcMAllError::NonFinitePfaffian { .. })
                || upper_overflowed(plane, n) =>
        {
            retry_growth(plane, n, original()?, |a| solve(a, false).ok()).ok_or(error)?
        }
        Err(error) => return Err(error),
    };
    if pf.has_top_exponent() {
        let a = original()?;
        if forced_pair_overflow(n, |i, j| a[i + j * n]) {
            return Err(CalcMAllError::NonFinitePfaffian { qp });
        }
    }
    if !support.is_some_and(|s| s.restore_sampler_inverse(plane)) {
        return Err(CalcMAllError::NonFinitePfaffian { qp });
    }
    *pf_slot = pf;
    Ok(())
}

// A tiny ratio can round a rank-two update before the tridiagonal
// solve sees it. Keep the original diagnostic and inverse until the
// transformed solve also returns a complete finite result.
fn retry_rank_update<T: ScaleScalar>(
    plane: &mut [T],
    retry: Option<(RankUpdate, Vec<T>)>,
    solve: impl FnOnce(&mut [T]) -> Option<T>,
) -> Option<T> {
    let (plan, mut candidate) = retry?;
    let pf = solve(&mut candidate)?;
    let pf = plan.restore(pf, &mut candidate, plane)?;
    plane[..candidate.len()].copy_from_slice(&candidate);
    Some(pf)
}

#[cold]
fn upper_overflowed<T: ScaleScalar>(plane: &[T], n: usize) -> bool {
    // A zero separator can mask an overflowing rank-two update. Inspect
    // the factors even on INFO > 0, but never retry a finite singularity.
    plane.chunks_exact(n).take(n).enumerate().any(|(j, col)| {
        col[..j]
            .iter()
            .any(|x| !x.scale_components().into_iter().all(f64::is_finite))
    })
}

// Keep the first failure's INFO and partial writes if the one scaled
// attempt cannot represent either output. Padding is never overwritten.
#[cold]
fn retry_growth<T: ScaleScalar>(
    plane: &mut [T],
    n: usize,
    mut a: Vec<T>,
    invert: impl FnOnce(&mut [T]) -> Option<T>,
) -> Option<T> {
    let scale = SkewScale::from_upper(&a, n)?;
    if !scale.apply_upper(&mut a) {
        return None;
    }
    let pf = invert(&mut a)?;
    let pf = scale.restore(pf, &mut a)?;
    plane[..n * n].copy_from_slice(&a);
    Some(pf)
}

// C v1.5.0 matrix.c fullSkewPairedPivots*. Full SKTRF can report a zero
// separator between invertible blocks. INFO names only the first zero.
// Check *all* divisors of utu2inv before recovering, even after a separator.
fn recover_separator<T: Copy>(
    status: Result<(), usize>,
    a: &SqMat<'_, T>,
    usable: impl Fn(T) -> bool,
) -> Result<(), usize> {
    status.or_else(|info| {
        let n = a.n();
        if n > 0 && n.is_multiple_of(2) && (0..n).step_by(2).all(|i| usable(a.get(i, i + 1))) {
            Ok(())
        } else {
            Err(info)
        }
    })
}

// A finite Pfaffian can accompany an overflowing inverse even with INFO=0
// (#1438). Check each entry during the sampler's final sign change.
fn finalize_inverse<T: Copy + std::ops::Neg<Output = T>, const NEGATIVE: bool>(
    plane: &mut [T],
    finite: impl Fn(T) -> bool,
) -> bool {
    let mut valid = true;
    for x in plane {
        if NEGATIVE {
            *x = -*x;
        }
        valid &= finite(*x);
    }
    valid
}

fn invert_real<const FSZ: bool>(
    qp: usize,
    plane: &mut [f64],
    n_size: usize,
    pf_slot: &mut f64,
    ws: &mut PfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    *pf_slot = if FSZ {
        rebuild_real::<true>(plane, n_size, ws)
    } else {
        ensure_workspace_real(ws, n_size);
        rebuild_real_c::<true>(plane, n_size, ws)
    }
    .map_err(|error| match error {
        RealRebuildError::ZeroPivot(info) => CalcMAllError::ZeroPivot { qp, info },
        RealRebuildError::NonFinite(_) => CalcMAllError::NonFinitePfaffian { qp },
    })?;
    Ok(())
}

pub(crate) enum RealRebuildError {
    ZeroPivot(usize),
    // The batched API publishes the computed Pfaffian even on this failure.
    NonFinite(f64),
}

/// Both CPU callers read the strict upper triangle. The sampler stores -X^-1,
/// whereas the public batch returns X^-1. Apply the sign once for either provider.
pub(crate) fn rebuild_real<const NEGATIVE_INVERSE: bool>(
    plane: &mut [f64],
    n_size: usize,
    ws: &mut PfaPackWorkspace,
) -> Result<f64, RealRebuildError> {
    ensure_workspace_real(ws, n_size);
    #[cfg(feature = "faer-pfaffian")]
    if n_size >= REAL_COLMAT_MIN {
        if let Some(value) = faer_rebuild_real::<NEGATIVE_INVERSE>(plane, n_size, ws) {
            return Ok(value);
        }
    }
    // The destructive batch has no Slater table to rebuild from. Both it
    // and the real FSZ shadow have idle colmat scratch for a retry.
    let len = n_size * n_size;
    ws.buf_m_real[..len].copy_from_slice(&plane[..len]);
    let pf = match rebuild_real_c::<NEGATIVE_INVERSE>(plane, n_size, ws) {
        Ok(pf) => retry_rank_update(plane, RankUpdate::prepare(n_size, &ws.buf_m_real), |a| {
            rebuild_real_c::<NEGATIVE_INVERSE>(a, n_size, ws).ok()
        })
        .unwrap_or(pf),
        Err(error)
            if matches!(error, RealRebuildError::NonFinite(pf) if !pf.is_finite())
                || upper_overflowed(plane, n_size) =>
        {
            retry_growth(plane, n_size, ws.buf_m_real[..len].to_vec(), |a| {
                rebuild_real_c::<NEGATIVE_INVERSE>(a, n_size, ws).ok()
            })
            .ok_or(error)?
        }
        Err(error) => return Err(error),
    };
    let upper = |i, j| ws.buf_m_real[i + j * n_size];
    if pf.has_top_exponent() && forced_pair_overflow(n_size, upper) {
        return Err(RealRebuildError::NonFinite(f64::INFINITY.copysign(pf)));
    }
    if !InverseSupport::restore_finite_from_upper(n_size, upper, plane, NEGATIVE_INVERSE) {
        return Err(RealRebuildError::NonFinite(pf));
    }
    Ok(pf)
}

fn rebuild_real_c<const NEGATIVE_INVERSE: bool>(
    plane: &mut [f64],
    n_size: usize,
    ws: &mut PfaPackWorkspace,
) -> Result<f64, RealRebuildError> {
    let mut a = SqMat::new(plane, n_size);
    let pivots = &mut ws.pivots[..n_size];
    recover_separator(dsktf2_unscaled(&mut a, pivots), &a, |x| {
        x.is_finite() && x != 0.
    })
    .map_err(RealRebuildError::ZeroPivot)?;
    let pf_value = utu2pfa_real(&a, pivots);
    if !pf_value.is_finite() {
        return Err(RealRebuildError::NonFinite(pf_value));
    }

    let mut m_work = SqMat::new(&mut ws.m_work_real[..n_size * n_size], n_size);
    utu2inv_real(&mut a, pivots, &mut ws.v_t_real[..n_size - 1], &mut m_work);
    if !finalize_inverse::<_, NEGATIVE_INVERSE>(plane, f64::is_finite) {
        return Err(RealRebuildError::NonFinite(pf_value));
    }
    Ok(pf_value)
}

fn calc_m_all_child_complex<const C_COMPAT: bool, const NATIVE_STATUS: bool>(
    qp: usize,
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m: &mut InvMColMajor<Complex64>,
    pf_slot: &mut Complex64,
    n_site: usize,
    n_elec: usize,
    ws: &mut PfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    let plane = inv_m.qp_matrix_slice_mut(qp);
    calc_m_all_plane_complex::<C_COMPAT, NATIVE_STATUS>(
        qp, ele_idx, slater_elm, plane, pf_slot, n_site, n_elec, ws,
    )
}

/// One QP plane of the complex `calculate_m_all` on its own matrix window (parallel blocks
/// fill disjoint planes of the table in place).
fn calc_m_all_plane_complex<const C_COMPAT: bool, const NATIVE_STATUS: bool>(
    qp: usize,
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    plane: &mut [Complex64],
    pf_slot: &mut Complex64,
    n_site: usize,
    n_elec: usize,
    ws: &mut PfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    let ne = n_elec; // electrons per spin
    let n_size = 2 * ne;
    let n_site2 = 2 * n_site;

    #[cfg(feature = "faer-pfaffian")]
    if n_size >= COMPLEX_COLMAT_MIN {
        ensure_workspace_complex(ws, n_size);
        let lower = &mut ws.buf_m_complex[..n_size * n_size];
        if gather_slater_lower(
            lower,
            slater_elm.qp_slice(qp),
            ele_idx,
            n_site,
            n_size,
            NATIVE_STATUS,
            |z| z.norm_sqr() >= MIN_ABS2,
        ) {
            let provider = complex_provider(&mut ws.faer_complex, n_size);
            // colmat's pfaffian_inverse already rejects nonfinite components.
            let combined = if C_COMPAT {
                provider.compute(lower, plane)
            } else {
                provider.compute_for_turbo(lower, plane)
            };
            if let Ok(pf) = combined {
                for x in plane {
                    *x = -*x;
                }
                *pf_slot = pf;
                return Ok(());
            }
        }
    }
    solve_slater_plane(
        qp,
        plane,
        pf_slot,
        n_size,
        |a| {
            assemble_inv_m_complex_plane(qp, ele_idx, slater_elm, a, n_site, ne, n_size, n_site2)?;
            if !NATIVE_STATUS && max_abs2_complex(a) < MIN_ABS2 {
                return Err(CalcMAllError::AllZero { qp });
            }
            Ok(())
        },
        |a, pf, _| invert_complex::<C_COMPAT, false>(qp, a, n_size, pf, ws),
    )
}

fn invert_complex<const C_COMPAT: bool, const FSZ: bool>(
    qp: usize,
    plane: &mut [Complex64],
    n_size: usize,
    pf_slot: &mut Complex64,
    ws: &mut PfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    ensure_workspace_complex(ws, n_size);
    let pf_value = {
        let mut a = SqMat::new(&mut *plane, n_size);
        let mode = if FSZ {
            FactorizationMode::Fsz(fsz_divide)
        } else if C_COMPAT {
            FactorizationMode::C
        } else {
            FactorizationMode::Turbo
        };
        let result = zsktf2_unscaled(&mut a, &mut ws.pivots[..n_size], mode);
        recover_separator(result, &a, |x| x.is_finite() && x != Complex64::ZERO)
            .map_err(|info| CalcMAllError::ZeroPivot { qp, info })?;
        utu2pfa_complex(&a, &ws.pivots[..n_size])
    };
    // C matrix.c adds the two components on the ordinary path. That sum
    // can overflow even when both components and the inverse are finite (#1381).
    if !pf_value.is_finite() {
        return Err(CalcMAllError::NonFinitePfaffian { qp });
    }

    {
        let mut a = SqMat::new(&mut *plane, n_size);
        let mut m_work = SqMat::new(&mut ws.m_work_complex[..n_size * n_size], n_size);
        let pivots = &ws.pivots[..n_size];
        let v_t = &mut ws.v_t_complex[..n_size - 1];
        if FSZ {
            utu2inv_complex_fsz(&mut a, pivots, v_t, &mut m_work, fsz_divide);
        } else {
            utu2inv_complex(&mut a, pivots, v_t, &mut m_work);
        }
    }

    // `M_ZSCAL(&nsq, &minus_one, invM, &one)` -- final sign flip.
    if !finalize_inverse::<_, true>(plane, Complex64::is_finite) {
        return Err(CalcMAllError::NonFinitePfaffian { qp });
    }
    *pf_slot = pf_value;
    Ok(())
}

// FSZ ZSKTF2 and the tridiagonal inverse share the platform quotient.
// GNU/Linux uses libgcc's Smith ratio; macOS ARM uses compiler-rt's FMA
// quotient. Intel macOS retains its archived arithmetic for ordinary divisors.
fn fsz_divide(a: Complex64, b: Complex64) -> Complex64 {
    // Both the platform numerator and norm can lose the last finite
    // quotient or conceal a true overflow for a complex pivot.
    if let Some(q) = pfapack::julia_complex::range_quotient(a, b) {
        return q;
    }
    // On other platforms the unscaled quotient would turn 1/b into zero
    // when only the squared norm of a finite divisor overflows.
    if cfg!(any(
        all(target_os = "linux", target_env = "gnu"),
        all(target_os = "macos", target_arch = "aarch64")
    )) || (b.is_finite() && b.norm_sqr().is_infinite())
    {
        crate::c_complex::divide(a, b)
    } else {
        a / b
    }
}

// ---------------------------------------------------------------------------
// inv_m assembly + diagnostics
// ---------------------------------------------------------------------------

#[cfg(test)]
fn assemble_inv_m_real(
    qp: usize,
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m: &mut InvMColMajor<f64>,
    n_site: usize,
    ne: usize,
    n_size: usize,
    n_site2: usize,
) -> Result<Option<f64>, CalcMAllError> {
    let plane = inv_m.qp_matrix_slice_mut(qp);
    assemble_inv_m_real_plane(qp, ele_idx, slater_elm, plane, n_site, ne, n_size, n_site2)
}

pub(crate) fn assemble_inv_m_real_plane(
    qp: usize,
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    plane: &mut [f64],
    n_site: usize,
    ne: usize,
    n_size: usize,
    n_site2: usize,
) -> Result<Option<f64>, CalcMAllError> {
    // Plane slices instead of per-element `get`/`set` (each of which re-resolves
    // the tensor storage); same visiting order, so an out-of-range site leaves the same
    // partially written plane as before.
    let slater = slater_elm.qp_slice(qp);
    // Fast path: the spin-shifted source indices depend only on the electron slot, so
    // resolve and validate them once per plane instead of once per matrix entry. When
    // every index is in range the plane is the same; otherwise fall through to the
    // incremental loop below, which reports the first bad site after the same partial
    // writes as before.
    if n_size <= INLINE_SITES && ele_idx.len() >= n_size {
        let mut cols = [0usize; INLINE_SITES];
        let mut valid = true;
        for msi in 0..n_size {
            let rsi = ele_idx[msi] + ((msi / ne) as i64) * (n_site as i64);
            if rsi < 0 || rsi >= n_site2 as i64 {
                valid = false;
                break;
            }
            cols[msi] = rsi as usize;
        }
        if valid {
            let cols = &cols[..n_size];
            // Largest squared entry of the plane (the all-zero check), accumulated
            // in the plane's column-major order like `frobenius_norm_sqr_real`.
            // A maximum does not depend on the visiting order (`f64::max` skips NaN
            // and `v * v` is never -0), so four running maxima give the same value
            // without one serial max dependency per entry.
            let mut acc = [0.0_f64; 4];
            for (&rsi, out) in cols.iter().zip(plane.chunks_exact_mut(n_size)) {
                let (out4, out_tail) = out.as_chunks_mut::<4>();
                let (cols4, cols_tail) = cols.as_chunks::<4>();
                for (o, c) in out4.iter_mut().zip(cols4) {
                    for k in 0..4 {
                        let v = -slater[rsi + n_site2 * c[k]];
                        o[k] = v;
                        acc[k] = acc[k].max(v * v);
                    }
                }
                for (o, &rsj) in out_tail.iter_mut().zip(cols_tail) {
                    let v = -slater[rsi + n_site2 * rsj];
                    *o = v;
                    acc[0] = acc[0].max(v * v);
                }
            }
            return Ok(Some(acc[0].max(acc[1]).max(acc[2].max(acc[3]))));
        }
    }
    for msi in 0..n_size {
        let si = msi / ne; // spin index (0 or 1)
        let ri = ele_idx[msi];
        let rsi = ri + (si as i64) * (n_site as i64);
        if rsi < 0 || rsi >= n_site2 as i64 {
            return Err(CalcMAllError::SiteOutOfRange { qp, site: rsi });
        }
        for msj in 0..n_size {
            let sj = msj / ne;
            let rj = ele_idx[msj];
            let rsj = rj + (sj as i64) * (n_site as i64);
            if rsj < 0 || rsj >= n_site2 as i64 {
                return Err(CalcMAllError::SiteOutOfRange { qp, site: rsj });
            }
            // Upstream stores column-major: inv_m[msj, msi] = -value.
            plane[msj + msi * n_size] = -slater[rsi as usize + n_site2 * rsj as usize];
        }
    }
    Ok(None)
}

fn assemble_inv_m_complex_plane(
    qp: usize,
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    plane: &mut [Complex64],
    n_site: usize,
    ne: usize,
    n_size: usize,
    n_site2: usize,
) -> Result<(), CalcMAllError> {
    // Plane slices instead of per-element `get`/`set` (each of which re-resolves
    // the tensor storage); same visiting order, so an out-of-range site leaves the same
    // partially written plane as before.
    let slater = slater_elm.qp_slice(qp);
    for msi in 0..n_size {
        let si = msi / ne;
        let ri = ele_idx[msi];
        let rsi = ri + (si as i64) * (n_site as i64);
        if rsi < 0 || rsi >= n_site2 as i64 {
            return Err(CalcMAllError::SiteOutOfRange { qp, site: rsi });
        }
        for msj in 0..n_size {
            let sj = msj / ne;
            let rj = ele_idx[msj];
            let rsj = rj + (sj as i64) * (n_site as i64);
            if rsj < 0 || rsj >= n_site2 as i64 {
                return Err(CalcMAllError::SiteOutOfRange { qp, site: rsj });
            }
            // Upstream stores column-major: inv_m[msj, msi] = -value.
            plane[msj + msi * n_size] = -slater[rsi as usize + n_site2 * rsj as usize];
        }
    }
    Ok(())
}

fn fsz_sites<'a>(
    ele_idx: &[i64],
    ele_spn: &[i64],
    n_site: usize,
    sites: &'a mut [usize],
) -> Result<&'a [usize], i64> {
    for (i, index) in sites.iter_mut().enumerate() {
        let (site, spin) = (ele_idx[i], ele_spn[i]);
        // Check each coordinate before flattening. For example (-1, 1)
        // would otherwise select a valid site of the opposite spin.
        if !(0..n_site as i64).contains(&site) || !matches!(spin, 0 | 1) {
            let packed = i128::from(site) + i128::from(spin) * n_site as i128;
            return Err(packed.clamp(i64::MIN as i128, i64::MAX as i128) as i64);
        }
        *index = site as usize + spin as usize * n_site;
    }
    Ok(sites)
}

/// FSZ uses the same spin-selected Slater entries for both stages. The
/// stored plane is column-major with M[msj,msi] = -Slater[rsi,rsj].
fn assemble_inv_m_fsz<T>(
    qp: usize,
    sites: Result<&[usize], i64>,
    slater: &SlaterElmFlat<Complex64>,
    plane: &mut [T],
    project: impl Fn(Complex64) -> T,
) -> Result<(), CalcMAllError> {
    let sites = sites.map_err(|site| CalcMAllError::SiteOutOfRange { qp, site })?;
    let stride = slater.n_site2();
    let slater = slater.qp_slice(qp);
    for (&rsi, column) in sites.iter().zip(plane.chunks_exact_mut(sites.len())) {
        for (&rsj, value) in sites.iter().zip(column) {
            *value = project(slater[rsi + stride * rsj]);
        }
    }
    Ok(())
}

#[cfg(test)]
fn frobenius_norm_sqr_real(inv_m: &InvMColMajor<f64>, qp: usize) -> f64 {
    max_abs2_real(inv_m.qp_matrix_slice(qp))
}

pub(crate) fn max_abs2_real(plane: &[f64]) -> f64 {
    // Column-major plane order, as the former `(col, row)` loops.
    plane
        .iter()
        .fold(0.0_f64, |max_abs2, &v| max_abs2.max(v * v))
}

fn max_abs2_complex(plane: &[Complex64]) -> f64 {
    plane
        .iter()
        .fold(0.0_f64, |max_abs2, v| max_abs2.max(v.norm_sqr()))
}

// M[i,j] = -Slater[site(j),site(i)]. For row > col, colmat reads
// -M[col,row] = Slater[site(row),site(col)]. Gather just these entries,
// walking each Slater column once. Never use M's ignored lower triangle.
// Invalid sites and inconclusive all-zero checks take the original assembly
// path so it can preserve partial writes and diagnose the whole input.
#[cfg(feature = "faer-pfaffian")]
fn gather_slater_lower<T: Copy>(
    lower: &mut [T],
    slater: &[T],
    ele_idx: &[i64],
    n_site: usize,
    n: usize,
    mut nonzero: bool,
    above_cutoff: impl Fn(T) -> bool,
) -> bool {
    if ele_idx.len() != n {
        return false;
    }
    let stride = 2 * n_site;
    let site = |i: usize| (ele_idx[i] + if i >= n / 2 { n_site as i64 } else { 0 }) as usize;
    if (0..n).any(|i| site(i) >= stride) {
        return false;
    }
    for (j, output) in lower.chunks_exact_mut(n).enumerate() {
        let offset = site(j) * stride;
        let column = &slater[offset..offset + stride];
        for i in j + 1..n {
            output[i] = column[site(i)];
        }
        if !nonzero {
            nonzero = output[j + 1..].iter().any(|&x| above_cutoff(x));
        }
    }
    nonzero
}

// ---------------------------------------------------------------------------
// Workspace sizing helpers (lazy grow if the pool was created for a
// smaller `n_size`).
// ---------------------------------------------------------------------------

#[cfg(feature = "faer-pfaffian")]
const REAL_COLMAT_MIN: usize = 128;
#[cfg(feature = "faer-pfaffian")]
const COMPLEX_COLMAT_MIN: usize = 64;
#[cfg(feature = "faer-pfaffian")]
fn real_provider(
    slot: &mut Option<pfapack::faer_pfaffian::RealPfaffianInverseWorkspace>,
    n: usize,
) -> &mut pfapack::faer_pfaffian::RealPfaffianInverseWorkspace {
    if slot.as_ref().is_none_or(|w| w.n() != n) {
        *slot = Some(pfapack::faer_pfaffian::RealPfaffianInverseWorkspace::new(n));
    }
    slot.as_mut().unwrap()
}

#[cfg(feature = "faer-pfaffian")]
fn complex_provider(
    slot: &mut Option<pfapack::faer_pfaffian::ComplexPfaffianInverseWorkspace>,
    n: usize,
) -> &mut pfapack::faer_pfaffian::ComplexPfaffianInverseWorkspace {
    if slot.as_ref().is_none_or(|w| w.n() != n) {
        *slot = Some(pfapack::faer_pfaffian::ComplexPfaffianInverseWorkspace::new(n));
    }
    slot.as_mut().unwrap()
}

// Preserve the C boundary on provider errors: INFO's row, partially published
// factor storage, and zero-product underflow all
// depend on the reference factorization. The shared provider reads the skew
// completion of C’s upper triangle and publishes the requested inverse only on success.
// Recovery sees the exact original plane, even if its ignored half is inconsistent.
#[cfg(feature = "faer-pfaffian")]
fn faer_rebuild_real<const NEGATIVE_INVERSE: bool>(
    plane: &mut [f64],
    n: usize,
    ws: &mut PfaPackWorkspace,
) -> Option<f64> {
    // Shared-factor probes gain 1.26/1.48/1.49x at n=128/256/512; n=64 is
    // only 1.09x on the shared host. Retain the small-matrix reference path.
    if n < REAL_COLMAT_MIN {
        return None;
    }
    real_provider(&mut ws.faer_real, n)
        .rebuild_upper::<NEGATIVE_INVERSE>(
            plane,
            &mut ws.buf_m_real[..n * n],
            &mut ws.m_work_real[..n * n],
            |_| true,
        )
        .ok()
}

#[cfg(feature = "faer-pfaffian")]
fn faer_rebuild_complex(
    plane: &mut [Complex64],
    n: usize,
    ws: &mut PfaPackWorkspace,
) -> Option<Complex64> {
    // Complex full rebuilds first improve at n=64 in the matched probe.
    if n < COMPLEX_COLMAT_MIN {
        return None;
    }
    complex_provider(&mut ws.faer_complex, n)
        .rebuild_upper::<true>(
            plane,
            &mut ws.buf_m_complex[..n * n],
            &mut ws.m_work_complex[..n * n],
            Complex64::is_finite,
        )
        .ok()
}

fn ensure_workspace_real(ws: &mut PfaPackWorkspace, n_size: usize) {
    if ws.buf_m_real.len() < n_size * n_size {
        ws.buf_m_real.resize(n_size * n_size, 0.0);
        ws.m_work_real.resize(n_size * n_size, 0.0);
        ws.v_t_real.resize(n_size - 1, 0.0);
    }
    if ws.pivots.len() < n_size {
        ws.pivots.resize(n_size, pfapack::PivotIndex1Based(0));
    }
    // mode might be RealOnly so n_size grew but ComplexOnly already 0.
    debug_assert!(ws.buf_m_real.len() >= n_size * n_size);
    debug_assert!(ws.m_work_real.len() >= n_size * n_size);
    debug_assert!(ws.v_t_real.len() >= n_size - 1);
    debug_assert!(ws.pivots.len() >= n_size);
    let _ = PfaPackMode::Both; // keep import in scope
}

fn ensure_workspace_complex(ws: &mut PfaPackWorkspace, n_size: usize) {
    if ws.buf_m_complex.len() < n_size * n_size {
        ws.buf_m_complex
            .resize(n_size * n_size, Complex64::new(0.0, 0.0));
        ws.m_work_complex
            .resize(n_size * n_size, Complex64::new(0.0, 0.0));
        ws.v_t_complex.resize(n_size - 1, Complex64::new(0.0, 0.0));
    }
    if ws.pivots.len() < n_size {
        ws.pivots.resize(n_size, pfapack::PivotIndex1Based(0));
    }
    debug_assert!(ws.buf_m_complex.len() >= n_size * n_size);
    debug_assert!(ws.m_work_complex.len() >= n_size * n_size);
    debug_assert!(ws.v_t_complex.len() >= n_size - 1);
    debug_assert!(ws.pivots.len() >= n_size);
}

#[cfg(test)]
mod isolated_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_complex_platform_pivot_preserves_the_singular_boundary() {
        // The GNU ZSKTF2 probe in c_toolbox/pfaffian_zskr2 cancels
        // both numerators exactly. With twice the pivot, the
        // squared-modulus reciprocal leaves -i*2^-54.
        for scale in [1., 2.] {
            check_complex_boundary(Complex64::new(5., 19.), scale, 2_f64.powi(-24).into());
        }
    }

    #[test]
    fn normal_complex_exact_unit_ratio_keeps_tiny_imaginary_pivots() {
        // Here even the GNU quotient leaves a spurious imaginary pivot.
        // The same error can erase a true pivot of the opposite sign.
        let tiny = Complex64::new(0., 2_f64.powi(-56));
        for p in [Complex64::new(1., 12.), Complex64::new(1., 15.)] {
            for scale in [1., 2.] {
                check_complex_boundary(p, scale, tiny * scale);
                check_complex_boundary(Complex64::new(p.im, p.re), scale, -tiny * scale);
            }
        }
    }

    fn check_complex_boundary(p: Complex64, scale: f64, perturbation: Complex64) {
        for n in [4, 64, 128] {
            let ne = n / 2;
            let sites: Vec<_> = (0..n).map(|i| (i % ne) as i64).collect();
            let pool = ThreadedPfaPackWorkspace::new(n, 1);
            let mut slater = SlaterElmFlat::zeros(1, ne);
            let mut inv = InvMColMajor::zeros(1, ne);
            for delta in [Complex64::ZERO, perturbation, -perturbation] {
                for (i, j, value) in [
                    (0, 1, delta - scale),
                    (0, 3, Complex64::ONE),
                    (1, 2, p * scale),
                    (2, 3, p),
                ]
                .into_iter()
                .chain((4..n).step_by(2).map(|i| (i, i + 1, Complex64::ONE)))
                {
                    slater.set(0, i, j, value);
                    slater.set(0, j, i, -value);
                }
                let mut pf = [p];
                let status = calc_m_all_complex_production(
                    &sites, &slater, &mut inv, &mut pf, 0, 1, ne, ne, &pool,
                );
                if delta == Complex64::ZERO {
                    // With padding, the first zero is a block separator.
                    let info = if n == 4 { 1 } else { n - 2 };
                    assert_eq!(
                        status,
                        Err(CalcMAllError::ZeroPivot { qp: 0, info }),
                        "n={n}, p={p}, scale={scale}"
                    );
                    assert_eq!(pf, [p]);
                } else {
                    status.unwrap_or_else(|e| panic!("n={n}, p={p}, delta={delta}: {e:?}"));
                    // Pf = delta*p, (-A^-1)[0,1] = 1/delta. Allow eight
                    // roundings after the exact first cancellation.
                    let expected = p * delta;
                    let tol = 8. * f64::EPSILON;
                    // The negative real neighbor makes |A01| > 1. The
                    // lower panel then eliminates this pair first. For
                    // h = -delta/scale the rounded 1/(1+h) is 1-h+h²,
                    // so the small difference 1-1/(1+h) inherits h²
                    // relative error after rescaling. See #1475.
                    #[cfg(feature = "faer-pfaffian")]
                    let panel_error = if n >= COMPLEX_COLMAT_MIN && delta.re < 0. {
                        (delta.re / scale).powi(2)
                    } else {
                        0.
                    };
                    #[cfg(not(feature = "faer-pfaffian"))]
                    let panel_error = 0.;
                    assert!(
                        (pf[0] - expected).norm() <= (tol + panel_error) * expected.norm(),
                        "n={n}, p={p}, delta={delta}: {pf:?}"
                    );
                    let b01 = inv.get(0, 0, 1);
                    assert!((b01 * delta - 1.).norm() <= tol + panel_error, "n={n}");
                    // The cofactor does not depend on delta or pivot order.
                    assert!((pf[0] * b01 - p).norm() <= tol * p.norm(), "n={n}");
                }
            }
        }
    }

    #[test]
    fn subnormal_reciprocal_boundary_in_normal_and_fsz_rebuilds() {
        // Julia-mVMC#153. Padding with unit pairs also exercises the
        // colmat numerical-failure fallback in builds with faer-pfaffian.
        let x = f64::MIN_POSITIVE / 4.;
        let edge = x * 2_f64.powi(-27);
        for n in [2, 4, 64, 130] {
            let ne = n / 2;
            let sites: Vec<_> = (0..n).map(|i| (i % ne) as i64).collect();
            let spins: Vec<_> = (0..n).map(|i| (i / ne) as i64).collect();
            let pool = ThreadedPfaPackWorkspace::new(n, 1);
            let mut slater = SlaterElmFlat::zeros(1, ne);
            for i in 1..n - 1 {
                let v = Complex64::from(if i % 2 == 0 { 1. } else { 0.5 });
                slater.set(0, i, i + 1, v);
                slater.set(0, i + 1, i, -v);
            }
            // Also check the pair for which colmat can round a true
            // overflow down to MAX. The exact test uses subnormal units.
            let a = f64::from_bits(1_110_136_026_483_235);
            let b = f64::from_bits(132_287_760_220_397);
            let mut cases = vec![
                (Complex64::new(-edge.next_up(), x), None, true, 1.),
                (Complex64::new(-edge, x), None, false, 1.),
                (Complex64::new(b, -a), None, false, 1.),
                (Complex64::new(b.next_up(), -a), None, true, 1.),
            ];
            if n == 4 {
                // Upper entries z,p,1 give invM[0,3] = p/z. Both signs
                // of the small imaginary part round differently at MAX.
                let z = Complex64::new(x, edge.next_up());
                let d = 2_f64.powi(-29);
                cases.extend([
                    (z, Some(Complex64::I), true, 1.),
                    (z, Some(-Complex64::I), true, 1.),
                    (z, Some(Complex64::new(1., -d)), true, 1.),
                    (z, Some(Complex64::new(1., d)), false, 1.),
                ]);
                // The opposite sweep forms (1/z)*p. A rounded reciprocal
                // would also reject the first of these adjacent numerators.
                let z = Complex64::new(
                    f64::from_bits(0x000d_1425_b80e_b980),
                    f64::from_bits(0x0000_0f9b_ef77_2450),
                );
                let a = f64::from_bits(0x400a_284b_701d_7300);
                let b = f64::from_bits(0x3f8f_37de_ee48_4854);
                cases.extend([
                    (z, Some(Complex64::new(a, b)), true, 1.),
                    (z, Some(Complex64::new(a, b.next_up())), false, 1.),
                ]);
            }
            if n >= 4 {
                // The same overflow boundary with a normal pivot (#1514).
                // With upper entries z,p*t,t the desired ratio stays p/z.
                let x = f64::MIN_POSITIVE;
                let y = x * 2_f64.powi(-27);
                let p = Some(Complex64::from(4.));
                for t in [0.25, 1., 2.] {
                    cases.extend([
                        (Complex64::new(x, y.next_up()), p, true, t),
                        (Complex64::new(x, y), p, false, t),
                    ]);
                }
                // Re(p / w) = (17/4)/(17/16)/x = 2^1024. The panel
                // provider can instead return MAX without an error.
                let w = Complex64::new(x, x / 4.);
                let p = Complex64::new(4.25 - 2_f64.powi(-28), 2_f64.powi(-26));
                cases.extend([
                    (w, Some(p), false, 1.),
                    (w, Some(Complex64::new(p.re.next_down(), p.im)), true, 1.),
                ]);
            }
            for (z, p, ok, t) in cases {
                let numerator = p.unwrap_or(Complex64::ONE);
                assert_eq!(fsz_divide(numerator, z).is_finite(), ok);
                slater.set(0, 0, 1, z);
                slater.set(0, 1, 0, -z);
                if let Some(p) = p {
                    slater.set(0, 1, 2, p * t);
                    slater.set(0, 2, 1, -p * t);
                    slater.set(0, 2, 3, Complex64::from(t));
                    slater.set(0, 3, 2, Complex64::from(-t));
                }
                for fsz in [false, true] {
                    let mut inv = InvMColMajor::zeros(1, ne);
                    let mut pf = [Complex64::ZERO];
                    if fsz {
                        let result = calc_m_all_fsz_complex(
                            &sites, &spins, &slater, &mut inv, &mut pf, 0, 1, ne, ne, &pool,
                        );
                        let error = CalcMAllError::NonFinitePfaffian { qp: 0 };
                        assert_eq!(result, if ok { Ok(()) } else { Err(error) }, "n={n}");
                    } else {
                        let info = calc_m_all_complex_native_info(
                            &sites, &slater, &mut inv, &mut pf, 0, 1, ne, ne, &pool,
                        )
                        .unwrap();
                        assert_eq!(info, i32::from(!ok), "n={n}");
                    }
                    if ok {
                        assert!((pf[0] - z * t).norm() <= f64::from_bits(1));
                        // invM stores -A^-1. Test both signs at unit scale.
                        for r in [inv.get(0, 0, 1), -inv.get(0, 1, 0)] {
                            assert!((z * r - Complex64::ONE).norm() <= 8. * f64::EPSILON);
                        }
                        if let Some(p) = p {
                            for r in [inv.get(0, 0, 3), -inv.get(0, 3, 0)] {
                                assert!((z * r - p).norm() <= 8. * f64::EPSILON);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bounded_pivot_checks_the_inverse_even_with_zero_info() {
        // In both cases the full factorization has INFO=0. When p is
        // paired, Pf=2^-31 but |inv[2,3]|=2^1031 cannot fit in f64.
        // As a separator it needs the same bounded division, with Pf=1
        // and a finite inverse. Check both signs and publication rules.
        let p = f64::MIN_POSITIVE / 256.;
        let large = 2_f64.powi(1000);
        let mut ws = PfaPackWorkspace::new(4, PfaPackMode::Both);
        for paired in [false, true] {
            let mut input = [0.; 16];
            let entries = if paired {
                [(0, 1, large), (0, 2, large), (1, 3, p / 2.), (2, 3, p)]
            } else {
                [(0, 1, 1.), (0, 2, p), (1, 2, p / 2.), (2, 3, 1.)]
            };
            for (i, j, value) in entries {
                input[i + j * 4] = value;
                input[j + i * 4] = -value;
            }
            let expected = if paired {
                Err(CalcMAllError::NonFinitePfaffian { qp: 3 })
            } else {
                Ok(())
            };
            let published = if paired { -42. } else { 1. };
            let mut real = input;
            let mut pf = -42.;
            assert_eq!(
                invert_real::<false>(3, &mut real, 4, &mut pf, &mut ws),
                expected
            );
            assert!((pf - published).abs() <= 4. * f64::EPSILON);
            for fsz in [false, true] {
                let mut z = input.map(Complex64::from);
                let mut pf = Complex64::from(-42.);
                let status = if fsz {
                    invert_complex::<false, true>(3, &mut z, 4, &mut pf, &mut ws)
                } else {
                    invert_complex::<true, false>(3, &mut z, 4, &mut pf, &mut ws)
                };
                assert_eq!(status, expected);
                assert!((pf - published).norm() <= 4. * f64::EPSILON);
            }
            let batch = crate::batched_pfaffian::pfaffian_inverse_in_place(&mut input, 4, 1);
            use crate::batched_pfaffian::PlaneOutcome;
            if paired {
                assert_eq!(batch.outcome, [PlaneOutcome::NonFinite]);
                let value = 2_f64.powi(-31);
                assert!((batch.pf[0] - value).abs() <= 4. * f64::EPSILON * value);
                assert!(input.iter().all(|&x| x == 0.));
            } else {
                assert_eq!(batch.outcome, [PlaneOutcome::Ok]);
                assert!((input[4] + 1.).abs() <= 4. * f64::EPSILON);
                assert!((real[4] - 1.).abs() <= 4. * f64::EPSILON);
            }
        }
    }

    #[test]
    fn full_skew_checks_every_paired_pivot_after_a_zero_separator() {
        // C v1.5.0 test/full_skew_recovery_unit.c. The separator between
        // blocks 2 and 3 gives the same first INFO=4 in all three cases.
        let mut ws = PfaPackWorkspace::new(6, PfaPackMode::Both);
        for first in [1.5, 0.0, 1.0e-310] {
            let mut real = [0.0; 36];
            for (i, x) in [(0, first), (2, 2.5), (4, 3.5)] {
                real[i + 6 * (i + 1)] = x;
                real[i + 1 + 6 * i] = -x;
            }
            let input = real;
            let mut pf = -42.0;
            let result = invert_real::<false>(0, &mut real, 6, &mut pf, &mut ws);
            let expected = if first == 0.0 {
                Err(CalcMAllError::ZeroPivot { qp: 0, info: 4 })
            } else if first < 1.0 {
                Err(CalcMAllError::NonFinitePfaffian { qp: 0 })
            } else {
                Ok(())
            };
            assert_eq!(result, expected);
            let expected_pf = if result.is_ok() {
                1.5 * 2.5 * 3.5
            } else {
                -42.0
            };
            assert!((pf - expected_pf).abs() < 1e-14);
            for fsz in [false, true] {
                let mut z = input.map(Complex64::from);
                let mut zpf = Complex64::from(-42.0);
                let status = if fsz {
                    invert_complex::<false, true>(0, &mut z, 6, &mut zpf, &mut ws)
                } else {
                    invert_complex::<true, false>(0, &mut z, 6, &mut zpf, &mut ws)
                };
                assert_eq!(status, expected);
                assert!((zpf - expected_pf).norm() < 1e-14);
                if result.is_ok() {
                    for j in 0..6 {
                        for i in 0..6 {
                            let k = i ^ 1;
                            let identity = f64::from(i == j);
                            assert!((input[i + k * 6] * real[k + j * 6] + identity).abs() < 1e-14);
                            assert!((input[i + k * 6] * z[k + j * 6] + identity).norm() < 1e-14);
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "faer-pfaffian")]
    #[test]
    fn direct_slater_gather_preserves_upper_pairs_and_c_failure_input() {
        // An odd pair count with a spin boundary inside a pair. Every
        // ignored diagonal/lower entry of M disagrees with skew symmetry.
        let n = 130;
        let ne = n / 2;
        let sites: Vec<_> = (0..n).map(|i| ((17 * i) % n) as i64).collect();
        let site = |i: usize| sites[i] as usize + n * (i / ne);
        let mut real = SlaterElmFlat::zeros(1, n);
        let mut complex = SlaterElmFlat::zeros(1, n);
        let edge = Complex64::new(1., 0.25);
        for j in 0..n {
            for i in 0..=j {
                real.set(0, site(i), site(j), 11.);
                complex.set(0, site(i), site(j), Complex64::new(11., -3.));
            }
            if j % 2 == 1 {
                real.set(0, site(j), site(j - 1), 1.);
                complex.set(0, site(j), site(j - 1), edge);
            }
        }
        let mut ws = PfaPackWorkspace::new(n, PfaPackMode::Both);
        let mut plane = vec![0.; n * n];
        let mut z = vec![Complex64::ZERO; n * n];
        let mut pf = 0.;
        let mut zpf = Complex64::ZERO;
        calc_m_all_plane_real::<false>(0, &sites, &real, &mut plane, &mut pf, n, ne, &mut ws)
            .unwrap();
        calc_m_all_plane_complex::<true, false>(
            0, &sites, &complex, &mut z, &mut zpf, n, ne, &mut ws,
        )
        .unwrap();
        assert!(ws.faer_real.is_some() && ws.faer_complex.is_some());
        // 65 independent block products, no cancellation.
        assert!((pf + 1.).abs() < 1e-13);
        let expected = (-edge).powu(ne as u32);
        assert!((zpf - expected).norm() < 1e-13 * expected.norm());
        for j in (1..n).step_by(2) {
            assert!((plane[j - 1 + j * n] + 1.).abs() < 1e-13);
            assert!((z[j - 1 + j * n] * edge + Complex64::ONE).norm() < 1e-13);
        }
        // Missing first pivot. C must see the complete assembled M,
        // including the ignored half, even after a failed colmat call.
        real.set(0, site(1), site(0), 0.);
        let result =
            calc_m_all_plane_real::<false>(0, &sites, &real, &mut plane, &mut pf, n, ne, &mut ws);
        assert!(matches!(
            result,
            Err(CalcMAllError::ZeroPivot { qp: 0, .. })
        ));
        for j in 0..n {
            // DSKR2 clears updated diagonal entries and leaves the strict lower half.
            for i in j + 1..n {
                assert_eq!(plane[i + j * n], -11.);
            }
        }
    }

    // Expanding along row zero leaves Pf = (1*4 - 1*z - 2*2) = -z.
    // Independent unit pairs take the matrix across both provider cutovers.
    // See c_toolbox/pfaffian_condition for the independent C check.
    fn cancelling_pairs<T: From<f64>>(n: usize, z: T) -> impl Iterator<Item = (usize, usize, T)> {
        [
            (0, 3, 1.0.into()),
            (1, 2, 1.0.into()),
            (1, 4, 1.0.into()),
            (1, 5, (-2.0).into()),
            (2, 4, 2.0.into()),
            (2, 5, z),
            (4, 5, 4.0.into()),
        ]
        .into_iter()
        .chain((6..n).step_by(2).map(|i| (i, i + 1, 1.0.into())))
    }

    #[test]
    fn real_rebuild_recovers_a_finite_inaccurate_pivot_before_publication() {
        // Lower panel order rounds (2 + z/2) - 2 up by one third.
        let z = 6.0 * f64::EPSILON;
        for n in [6, 128, 130] {
            let mut ws = PfaPackWorkspace::new(n, PfaPackMode::Both);
            let mut plane = vec![0.; n * n];
            for (i, j, x) in cancelling_pairs(n, z) {
                plane[i + j * n] = x;
                plane[j + i * n] = -x;
            }
            #[cfg(feature = "faer-pfaffian")]
            if n >= REAL_COLMAT_MIN {
                let input = plane.clone();
                assert!(faer_rebuild_real::<true>(&mut plane, n, &mut ws).is_none());
                assert_eq!(plane, input);
            }
            let Ok(pf) = rebuild_real::<true>(&mut plane, n, &mut ws) else {
                panic!("real rebuild rejected an invertible {n} by {n} matrix");
            };
            // The upper update cancels exactly. The inverse needs one division.
            let tol = 8.0 * f64::EPSILON;
            assert!((pf + z).abs() <= tol * z);
            assert!((plane[1 + 2 * n] * z + 4.0).abs() <= tol * 4.0);
        }
    }

    #[test]
    fn normal_and_fsz_recover_finite_but_inaccurate_combined_pfaffians() {
        // Lower panel order loses Re(z) in (2 + z/2) - 2.
        let z = Complex64::new(f64::EPSILON, 0.5 * f64::EPSILON);
        for n in [6, 64, 66, 128] {
            let ne = n / 2;
            let sites: Vec<_> = (0..n).map(|i| (i % ne) as i64).collect();
            let spins: Vec<_> = (0..n).map(|i| (i / ne) as i64).collect();
            let mut slater = SlaterElmFlat::zeros(1, ne);
            for (i, j, edge) in cancelling_pairs(n, z) {
                slater.set(0, i, j, edge);
                slater.set(0, j, i, -edge);
            }
            for fsz in [false, true] {
                let pool = ThreadedPfaPackWorkspace::new(n, 1);
                let mut inv = InvMColMajor::zeros(1, ne);
                let mut pf = [Complex64::ZERO];
                if fsz {
                    calc_m_all_fsz_complex(
                        &sites, &spins, &slater, &mut inv, &mut pf, 0, 1, ne, ne, &pool,
                    )
                    .unwrap();
                } else {
                    let info = calc_m_all_complex_native_info(
                        &sites, &slater, &mut inv, &mut pf, 0, 1, ne, ne, &pool,
                    )
                    .unwrap();
                    assert_eq!(info, 0);
                }
                // The first pivot update cancels exactly in upper order.
                // Scale each inverse check by z to avoid a large absolute bound.
                let tol = 8.0 * f64::EPSILON;
                assert!(
                    (pf[0] + z).norm() <= tol * z.norm(),
                    "n={n}, fsz={fsz}, pf={pf:?}"
                );
                assert!((inv.get(0, 1, 2) * z + 4.0).norm() <= tol * 4.0);
                assert!((inv.get(0, 2, 1) * z - 4.0).norm() <= tol * 4.0);
                assert!((inv.get(0, 0, 3) - 1.0).norm() <= tol);
            }
        }
    }

    #[test]
    fn normal_and_fsz_accept_finite_pfaffians_with_overflowing_component_sum() {
        // Independent skew pairs give Pf = (1 + i) * 2^1023, either in one
        // pair or as the product of (1 + i) and 31 real factors of 2^33.
        let scale = 2.0_f64.powi(1023);
        for n in [2, 64] {
            let ne = n / 2;
            let sites: Vec<_> = (0..n).map(|i| (i % ne) as i64).collect();
            let spins: Vec<_> = (0..n).map(|i| (i / ne) as i64).collect();
            let first = if n == 2 { scale } else { 1.0 };
            let mut slater = SlaterElmFlat::zeros(1, ne);
            for i in (0..n).step_by(2) {
                let edge = if i == 0 {
                    Complex64::new(first, first)
                } else {
                    Complex64::from(2.0_f64.powi(33))
                };
                slater.set(0, i, i + 1, edge);
                slater.set(0, i + 1, i, -edge);
            }
            for fsz in [false, true] {
                let pool = ThreadedPfaPackWorkspace::new(n, 1);
                let mut inv = InvMColMajor::zeros(1, ne);
                let mut pf = [Complex64::ZERO];
                if fsz {
                    calc_m_all_fsz_complex(
                        &sites, &spins, &slater, &mut inv, &mut pf, 0, 1, ne, ne, &pool,
                    )
                    .unwrap();
                } else {
                    let info = calc_m_all_complex_native_info(
                        &sites, &slater, &mut inv, &mut pf, 0, 1, ne, ne, &pool,
                    )
                    .unwrap();
                    assert_eq!(info, 0, "n={n}");
                }
                assert!(pf[0].norm().is_finite() && (pf[0].re + pf[0].im).is_infinite());
                // Powers of two are exact. Check the sampler sign by multiplying
                // the inverse back by each pair, including the subnormal 1/Pf.
                let tol = 4. * f64::EPSILON;
                assert!((pf[0].re / scale - 1.).abs() <= tol);
                assert!((pf[0].im / scale - 1.).abs() <= tol);
                for i in 0..n {
                    let k = i ^ 1;
                    for j in 0..n {
                        let product = slater.get(0, i, k) * inv.get(0, k, j);
                        assert!(
                            (product + f64::from(i == j)).norm() <= tol,
                            "n={n}, fsz={fsz}, ({i},{j})"
                        );
                    }
                }
                #[cfg(feature = "faer-pfaffian")]
                if n >= COMPLEX_COLMAT_MIN {
                    let ws = pool.take();
                    // The scalar fallback writes one-based pivots.
                    assert!(ws.faer_complex.is_some() && ws.pivots.iter().all(|p| p.0 == 0));
                    pool.release(ws);
                }
            }
        }
    }

    #[test]
    fn nonfinite_complex_product_preserves_native_info_and_fsz_publication() {
        // The C reproducer in tmisawa/Julia-mVMC#145 has no zero separator.
        // Its Pfaffian is the product of the odd superdiagonal edges, here
        // (1-i) * 2^1023, (1+i) * 2^1023 and 2^1024. Only the last fails.
        let mut slater = SlaterElmFlat::zeros(4, 3);
        let s = 2.0_f64.powi(341);
        for (qp, re, im) in [(1, 1., -1.), (2, 1., 1.), (3, 2., 0.)] {
            for i in 0..5 {
                let value = if i == 4 {
                    Complex64::new(re * s, im * s)
                } else {
                    Complex64::from(s)
                };
                slater.set(qp, i, i + 1, value);
                slater.set(qp, i + 1, i, -value);
            }
        }
        let pool = ThreadedPfaPackWorkspace::new(6, 1);
        let sites = [0, 1, 2, 0, 1, 2];
        let spins = [0, 0, 0, 1, 1, 1];
        let mut inv = InvMColMajor::zeros(4, 3);
        let mut pf = [Complex64::from(-42.); 4];
        let before = pf;
        assert_eq!(
            calc_m_all_fsz_complex(&sites, &spins, &slater, &mut inv, &mut pf, 1, 4, 3, 3, &pool),
            Err(CalcMAllError::NonFinitePfaffian { qp: 3 })
        );
        assert_eq!(pf, before);
        assert!(inv.as_slice().iter().all(|&x| x == Complex64::ZERO));
        assert_eq!(
            calc_m_all_complex_native_info(&sites, &slater, &mut inv, &mut pf, 1, 4, 3, 3, &pool),
            Ok(3)
        );
        assert_eq!(pf[0], before[0]);
        assert_eq!(pf[3], before[3]);
        for (qp, im) in [(1, -1.), (2, 1.)] {
            let scaled = pf[qp] / 2.0_f64.powi(1023);
            assert!((scaled - Complex64::new(1., im)).norm() <= 4. * f64::EPSILON);
        }
    }

    #[cfg(feature = "faer-pfaffian")]
    #[test]
    fn faer_rebuild_preserves_original_on_nonfinite_complex_product() {
        // Even the modulus of (1+i) * 1.5 * 2^1023 overflows, but the
        // components are finite. Increasing the real factor to 2 overflows it.
        let n = 64;
        let mut input = vec![Complex64::ZERO; n * n];
        for j in 0..n {
            for i in j..n {
                input[i + j * n] = Complex64::new(11., 2.);
            }
            if j % 2 == 1 {
                input[j - 1 + j * n] = if j == 1 {
                    Complex64::new(1.5, 1.5)
                } else {
                    Complex64::new(2f64.powi(33), 0.)
                };
            }
        }
        let mut ws = PfaPackWorkspace::new(n, PfaPackMode::Both);
        let mut plane = input.clone();
        let pf = faer_rebuild_complex(&mut plane, n, &mut ws).unwrap();
        assert!(pf.is_finite() && pf.norm().is_infinite() && (pf.re + pf.im).is_infinite());
        let scaled = pf / 2.0_f64.powi(1023);
        assert!((scaled - Complex64::new(1.5, 1.5)).norm() <= 4. * f64::EPSILON);
        input[n].re = 2.;
        plane.copy_from_slice(&input);
        assert!(faer_rebuild_complex(&mut plane, n, &mut ws).is_none());
        assert_eq!(plane, input);
    }

    #[cfg(feature = "faer-pfaffian")]
    #[test]
    fn faer_rebuild_preserves_upper_authority_and_sampler_sign() {
        for n in [64, 66, 128, 130] {
            // Upper tridiagonal edges alternate 2,1. Pf=2^(n/2), and
            // (-A^-1)[i,j]=2^(-(j-i+1)/2) for even i < odd j.
            // C ignores the diagonal and lower triangle, so poison both.
            let mut input = vec![0.0; n * n];
            for j in 0..n {
                for i in j..n {
                    input[i + j * n] = 13.0 + (i + j) as f64;
                }
                if j > 0 {
                    input[j - 1 + j * n] = if j % 2 == 1 { 2.0 } else { 1.0 };
                }
            }
            let mut ws = PfaPackWorkspace::new(n, PfaPackMode::Both);
            let expected_pf = 2.0f64.powi((n / 2) as i32);
            let expected_entry = |i: usize, j: usize| {
                if i < j && i.is_multiple_of(2) && !j.is_multiple_of(2) {
                    2.0f64.powi(-((j - i).div_ceil(2) as i32))
                } else if j < i && j.is_multiple_of(2) && !i.is_multiple_of(2) {
                    -2.0f64.powi(-((i - j).div_ceil(2) as i32))
                } else {
                    0.0
                }
            };
            let mut real = input.clone();
            if n >= 128 {
                let pf = faer_rebuild_real::<true>(&mut real, n, &mut ws).unwrap();
                assert!((pf - expected_pf).abs() <= 1e-13 * expected_pf);
                for j in 0..n {
                    for i in 0..n {
                        assert!(
                            (real[i + j * n] - expected_entry(i, j)).abs() <= 1e-13,
                            "real n={n} ({i},{j})"
                        );
                    }
                }
            } else {
                assert!(faer_rebuild_real::<true>(&mut real, n, &mut ws).is_none());
                assert_eq!(real, input, "small reference input must remain untouched");
            }
            let edge = Complex64::new(2.0, 0.5);
            let mut complex: Vec<_> = input
                .iter()
                .enumerate()
                .map(|(index, &x)| {
                    let i = index % n;
                    let j = index / n;
                    let imaginary = if i >= j {
                        17.0
                    } else if i + 1 == j && j % 2 == 1 {
                        0.5
                    } else {
                        0.0
                    };
                    Complex64::new(x, imaginary)
                })
                .collect();
            let pf = faer_rebuild_complex(&mut complex, n, &mut ws).unwrap();
            let expected_complex_pf = edge.powu((n / 2) as u32);
            assert!((pf - expected_complex_pf).norm() <= 1e-13 * expected_complex_pf.norm());
            for j in 0..n {
                for i in 0..n {
                    let expected = if i < j && i.is_multiple_of(2) && !j.is_multiple_of(2) {
                        Complex64::new(1.0, 0.0) / edge.powu((j - i).div_ceil(2) as u32)
                    } else if j < i && j.is_multiple_of(2) && !i.is_multiple_of(2) {
                        -Complex64::new(1.0, 0.0) / edge.powu((i - j).div_ceil(2) as u32)
                    } else {
                        Complex64::new(0.0, 0.0)
                    };
                    assert!(
                        (complex[i + j * n] - expected).norm() <= 1e-13,
                        "complex n={n} ({i},{j})"
                    );
                }
            }
        }
    }

    #[cfg(feature = "faer-pfaffian")]
    #[test]
    fn faer_rebuild_uses_negative_inverse_and_restores_failed_input() {
        let n = 256;
        let mut input = vec![0.0; n * n];
        for i in (0..n).step_by(2) {
            input[i + (i + 1) * n] = 2.0;
            input[i + 1 + i * n] = -2.0;
        }
        let mut plane = input.clone();
        let mut ws = PfaPackWorkspace::new(n, PfaPackMode::Both);
        let value = faer_rebuild_real::<true>(&mut plane, n, &mut ws).unwrap();
        let expected = 2.0f64.powi((n / 2) as i32);
        assert!((value - expected).abs() <= 1e-14 * expected);
        assert!(
            ws.faer_real.is_some(),
            "must exercise the provider, not fallback"
        );
        for j in 0..n {
            for i in 0..n {
                // The input has exactly one nonzero per row.
                let k = i ^ 1;
                let residual = input[i + k * n] * plane[k + j * n] + f64::from(i == j);
                assert!(residual.abs() <= 1e-14, "({i},{j}) {residual}");
            }
        }
        let mut singular = vec![0.0; n * n];
        assert!(faer_rebuild_real::<true>(&mut singular, n, &mut ws).is_none());
        assert!(
            singular.iter().all(|&x| x == 0.0),
            "fallback receives the original input"
        );
        let mut complex: Vec<_> = input.iter().map(|&x| Complex64::new(x, 0.0)).collect();
        let pf = faer_rebuild_complex(&mut complex, n, &mut ws).unwrap();
        assert!((pf - Complex64::new(expected, 0.0)).norm() <= 1e-14 * expected);
        assert!(ws.faer_complex.is_some());
        for (actual, real) in complex.iter().zip(plane) {
            assert!((actual - Complex64::new(real, 0.0)).norm() <= 1e-14);
        }
    }
    use approx::assert_relative_eq;

    #[test]
    fn native_normal_preflight_rejects_unsupported_dimensions_without_allocation() {
        assert!(matches!(
            native_normal_preflight(4, 2, 1, 4, 1, 1, 0, 1, 1, 2, 4,),
            Err(CalcMAllError::InputShape {
                reason: "normal Ne exceeds Nsite"
            })
        ));
        let huge = i32::MAX as usize;
        let ne = huge / 2 + 1;
        let size = 2 * ne;
        assert!(matches!(
            native_normal_preflight(size, size, 1, size, 1, 1, 0, 0, ne, ne, size),
            Err(CalcMAllError::InputShape {
                reason: "native INFO dimension domain"
            })
        ));
        assert!(matches!(
            native_normal_preflight(0, 2, huge, 0, huge, huge, 0, 0, 1, 0, 0,),
            Err(CalcMAllError::InputShape {
                reason: "native INFO dimension domain"
            })
        ));
        assert!(matches!(
            native_normal_preflight(0, 2, 1, 0, 1, 1, 0, 0, 1, usize::MAX, 0,),
            Err(CalcMAllError::InputShape {
                reason: "Nsize overflow"
            })
        ));
    }

    #[test]
    fn native_zero_electron_status_preserves_real_and_complex_storage() {
        let pool = ThreadedPfaPackWorkspace::new(0, 1);
        let real_slater = SlaterElmFlat::<f64>::zeros(2, 1);
        let complex_slater = SlaterElmFlat::<Complex64>::zeros(2, 1);
        let mut real_inv = InvMColMajor::<f64>::zeros(2, 0);
        let mut complex_inv = InvMColMajor::<Complex64>::zeros(2, 0);
        real_inv.as_mut_slice().fill(17.0);
        complex_inv.as_mut_slice().fill(Complex64::new(17.0, -9.0));
        let real_before = real_inv.as_slice().to_vec();
        let complex_before = complex_inv.as_slice().to_vec();
        let mut real_pf = [3.0, 5.0];
        let mut complex_pf = [Complex64::new(3.0, 4.0), Complex64::new(5.0, 6.0)];
        let complex_pf_before = complex_pf;
        for (start, end, expected) in [(0, 2, -5), (1, 1, 0), (2, 2, 0)] {
            assert_eq!(
                calc_m_all_real_native_info(
                    &[],
                    &real_slater,
                    &mut real_inv,
                    &mut real_pf,
                    start,
                    end,
                    1,
                    0,
                    &pool,
                ),
                Ok(expected)
            );
            assert_eq!(
                calc_m_all_complex_native_info(
                    &[],
                    &complex_slater,
                    &mut complex_inv,
                    &mut complex_pf,
                    start,
                    end,
                    1,
                    0,
                    &pool,
                ),
                Ok(expected)
            );
            assert_eq!(real_pf, [3.0, 5.0]);
            assert_eq!(complex_pf, complex_pf_before);
            assert_eq!(real_inv.as_slice(), real_before);
            assert_eq!(complex_inv.as_slice(), complex_before);
        }
        for (start, end) in [(2, 1), (0, 3), (3, 3)] {
            assert!(matches!(
                calc_m_all_real_native_info(
                    &[],
                    &real_slater,
                    &mut real_inv,
                    &mut real_pf,
                    start,
                    end,
                    1,
                    0,
                    &pool,
                ),
                Err(CalcMAllError::InputShape { .. })
            ));
            assert!(matches!(
                calc_m_all_complex_native_info(
                    &[],
                    &complex_slater,
                    &mut complex_inv,
                    &mut complex_pf,
                    start,
                    end,
                    1,
                    0,
                    &pool,
                ),
                Err(CalcMAllError::InputShape { .. })
            ));
        }
        assert!(matches!(
            calc_m_all_real_native_info(
                &[],
                &real_slater,
                &mut real_inv,
                &mut [],
                0,
                1,
                1,
                0,
                &pool,
            ),
            Err(CalcMAllError::InputShape { .. })
        ));
        assert!(matches!(
            calc_m_all_complex_native_info(
                &[],
                &complex_slater,
                &mut complex_inv,
                &mut [],
                0,
                1,
                1,
                0,
                &pool,
            ),
            Err(CalcMAllError::InputShape { .. })
        ));
        // A malformed electron buffer must not turn into the zero-range OK.
        assert!(matches!(
            calc_m_all_real_native_info(
                &[0],
                &real_slater,
                &mut real_inv,
                &mut real_pf,
                0,
                0,
                1,
                0,
                &pool,
            ),
            Err(CalcMAllError::InputShape { .. })
        ));
        assert!(matches!(
            calc_m_all_complex_native_info(
                &[0],
                &complex_slater,
                &mut complex_inv,
                &mut complex_pf,
                0,
                0,
                1,
                0,
                &pool,
            ),
            Err(CalcMAllError::InputShape { .. })
        ));
        assert_eq!(real_pf, [3.0, 5.0]);
        assert_eq!(complex_pf, complex_pf_before);
        assert_eq!(real_inv.as_slice(), real_before);
        assert_eq!(complex_inv.as_slice(), complex_before);
    }

    /// A 2-site, 2-electron, 1-QP example crafted so the assembled
    /// `inv_m` is the simple skew block `[[0, a], [-a, 0]]`. Tests the
    /// end-to-end pipeline + sign-flip convention.
    #[test]
    fn real_assembly_fast_path_matches_indexed_reference_bitwise() {
        // Same-implementation exact check: the hoisted-index assembly and its fused
        // all-zero maximum equal the per-entry indexed reference for several sizes
        // and QPs; an out-of-range site is still reported by the incremental path.
        let mut seed = 0x9e3779b97f4a7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for (n_site, ne) in [(4usize, 2usize), (6, 3), (8, 4), (12, 7), (16, 8)] {
            let n_qp = 3;
            let n_size = 2 * ne;
            let n_site2 = 2 * n_site;
            let mut slater = SlaterElmFlat::<f64>::zeros(n_qp, n_site);
            for qp in 0..n_qp {
                for r in 0..n_site2 {
                    for c in 0..n_site2 {
                        slater.set(qp, r, c, next());
                    }
                }
            }
            let ele_idx: Vec<i64> = (0..n_size)
                .map(|i| ((i * 5 + 1) % ne.max(1)) as i64)
                .collect();
            let mut inv = InvMColMajor::<f64>::zeros(n_qp, ne);
            for qp in 0..n_qp {
                let got = assemble_inv_m_real(
                    qp, &ele_idx, &slater, &mut inv, n_site, ne, n_size, n_site2,
                )
                .unwrap();
                let mut max_abs2 = 0.0_f64;
                for msi in 0..n_size {
                    let rsi = ele_idx[msi] + ((msi / ne) * n_site) as i64;
                    for msj in 0..n_size {
                        let rsj = ele_idx[msj] + ((msj / ne) * n_site) as i64;
                        let want = -slater.get(qp, rsi as usize, rsj as usize);
                        let have = inv.qp_matrix_slice(qp)[msj + msi * n_size];
                        assert_eq!(have.to_bits(), want.to_bits());
                        max_abs2 = max_abs2.max(want * want);
                    }
                }
                assert_eq!(got.unwrap().to_bits(), max_abs2.to_bits());
                assert_eq!(
                    got.unwrap().to_bits(),
                    frobenius_norm_sqr_real(&inv, qp).to_bits()
                );
            }
            let mut bad = ele_idx.clone();
            bad[n_size - 1] = n_site as i64;
            let err = assemble_inv_m_real(0, &bad, &slater, &mut inv, n_site, ne, n_size, n_site2);
            assert!(matches!(err, Err(CalcMAllError::SiteOutOfRange { .. })));
        }
    }

    #[test]
    fn calc_m_all_real_minimal_block() {
        // 2-site Hubbard, 1 electron per spin -> n_size = 2.
        let n_site = 2;
        let n_elec = 1; // per spin
        let n_qp_full = 1;
        let mut slater = SlaterElmFlat::<f64>::zeros(n_qp_full, n_site);
        // Place a single non-zero pair in slater_elm so the assembled
        // matrix is the 2x2 skew block [[0, a], [-a, 0]].
        // ele_idx[0]=0 (up electron on site 0) -> rsi=0,
        // ele_idx[1]=0 (down electron on site 0) -> rsi=0+1*n_site=2.
        // So we want slater_elm[0, 2] = a (for msi=0, msj=1).
        let ele_idx = vec![0_i64, 0_i64];
        let a = 1.5;
        slater.set(0, 0, 2, a);
        slater.set(0, 2, 0, -a);

        let mut inv_m = InvMColMajor::<f64>::zeros(n_qp_full, n_elec);
        let mut pf = vec![0.0; n_qp_full];
        let pool = ThreadedPfaPackWorkspace::new(2 * n_elec, 1);
        calc_m_all_real(
            &ele_idx, &slater, &mut inv_m, &mut pf, 0, n_qp_full, n_site, n_elec, &pool,
        )
        .expect("real kernel succeeds on the 2x2 skew block");
        // M[0, 1] = -slater_elm[2, 0] = a. Hence Pf(M) = a and
        // M^{-1} = [[0, -1], [1, 0]] / a. InvMColMajor holds -M^{-1}.
        assert_relative_eq!(pf[0], a, max_relative = 1e-15);
        assert_relative_eq!(inv_m.get(0, 0, 0), 0.0, epsilon = 1e-15);
        assert_relative_eq!(inv_m.get(0, 0, 1), 1.0 / a, max_relative = 1e-15);
        assert_relative_eq!(inv_m.get(0, 1, 0), -1.0 / a, max_relative = 1e-15);
        assert_relative_eq!(inv_m.get(0, 1, 1), 0.0, epsilon = 1e-15);
    }

    #[test]
    fn calc_m_all_real_all_zero_returns_err() {
        let n_site = 2;
        let n_elec = 1; // per spin -> n_size = 2
        let n_qp_full = 1;
        let slater = SlaterElmFlat::<f64>::zeros(n_qp_full, n_site);
        let mut inv_m = InvMColMajor::<f64>::zeros(n_qp_full, n_elec);
        let mut pf = vec![0.0; n_qp_full];
        let pool = ThreadedPfaPackWorkspace::new(2 * n_elec, 1);
        let result = calc_m_all_real(
            &[0_i64, 0_i64],
            &slater,
            &mut inv_m,
            &mut pf,
            0,
            n_qp_full,
            n_site,
            n_elec,
            &pool,
        );
        assert!(matches!(result, Err(CalcMAllError::AllZero { qp: 0 })));
    }

    #[test]
    fn calc_m_all_complex_matches_real_on_real_input() {
        let n_site = 3;
        let n_elec = 2; // per spin -> n_size = 4
        let n_qp_full = 2;
        let n_size = 2 * n_elec;
        let n_site2 = 2 * n_site;

        // Deterministic LCG so the test is reproducible without `rand`.
        let mut s: u64 = 0xdead_beef_dead_beef;
        let mut next_f64 = || -> f64 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 32) as u32) as f64 / u32::MAX as f64) * 2.0 - 1.0
        };

        // Build a skew-symmetric Slater table per QP plane.
        let mut slater_r = SlaterElmFlat::<f64>::zeros(n_qp_full, n_site);
        let mut slater_c = SlaterElmFlat::<Complex64>::zeros(n_qp_full, n_site);
        for qp in 0..n_qp_full {
            for i in 0..n_site2 {
                for j in (i + 1)..n_site2 {
                    let v = next_f64();
                    slater_r.set(qp, i, j, v);
                    slater_r.set(qp, j, i, -v);
                    slater_c.set(qp, i, j, Complex64::new(v, 0.0));
                    slater_c.set(qp, j, i, Complex64::new(-v, 0.0));
                }
            }
        }
        // Choose ele_idx as the leading n_elec sites; spin layout is
        // automatic via the msi/ne split inside the kernel.
        // ele_idx[mi + si * n_elec] = ri (0-based site, < n_site).
        // Pick the first n_elec sites for spin-up and the same for spin-down.
        let ele_idx: Vec<i64> = (0..n_elec as i64).chain(0..n_elec as i64).collect();

        let mut inv_m_r = InvMColMajor::<f64>::zeros(n_qp_full, n_elec);
        let mut inv_m_c = InvMColMajor::<Complex64>::zeros(n_qp_full, n_elec);
        let mut pf_r = vec![0.0; n_qp_full];
        let mut pf_c = vec![Complex64::new(0.0, 0.0); n_qp_full];
        let pool = ThreadedPfaPackWorkspace::new(n_size, 1);

        calc_m_all_real(
            &ele_idx,
            &slater_r,
            &mut inv_m_r,
            &mut pf_r,
            0,
            n_qp_full,
            n_site,
            n_elec,
            &pool,
        )
        .unwrap();
        calc_m_all_complex(
            &ele_idx,
            &slater_c,
            &mut inv_m_c,
            &mut pf_c,
            0,
            n_qp_full,
            n_site,
            n_elec,
            &pool,
        )
        .unwrap();

        for qp in 0..n_qp_full {
            assert_relative_eq!(pf_r[qp], pf_c[qp].re, max_relative = 1e-12);
            assert!(pf_c[qp].im.abs() < 1e-12);
            for i in 0..n_size {
                for j in 0..n_size {
                    let r = inv_m_r.get(qp, i, j);
                    let c = inv_m_c.get(qp, i, j);
                    assert_relative_eq!(r, c.re, max_relative = 1e-12, epsilon = 1e-14);
                    assert!(c.im.abs() < 1e-12);
                }
            }
        }
    }
}
