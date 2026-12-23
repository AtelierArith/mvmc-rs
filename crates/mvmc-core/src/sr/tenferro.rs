//! The Stochastic Reconfiguration (SR) tensor work on tenferro (issues #421, #775; design:
//! `docs/design/gpu-readiness.md`, sections 5.2 and 5.3).
//!
//! The SR step has four stages:
//!
//! 1. the Gram product `OO = O O^H` of the saved-sample store (`finalize_oo_store*`),
//! 2. the S matrix / force `g` assembly (`sr.rs`),
//! 3. the Cholesky solve of `S x = g` (`sr.rs`),
//! 4. the sampled CG matrix-vector product (`sr/cg.rs`).
//!
//! [`TenferroSr`] uses tenferro contractions, Cholesky factorization and triangular
//! solves for stages 1, 3 and 4. The process shares a CPU engine and reuses the
//! constant CG operands across calls. In stage 2, [`assemble_s_g`] gathers the
//! active block in C order with one product and one subtraction per entry.
//!
//! The former C-order implementation (BLAS `dgemm`/`dgemv`, LAPACK `dpotrf`/`dpotrs`, the
//! sequential complex Gram sum) is a test reference only
//! (`crates/mvmc-core/tests/support/c_order_sr.rs`). Results are compared with the C 1.4.0
//! fixtures with the tolerances of `docs/NUMERICAL_COMPARISONS.md`; bit identity with C is not
//! a production requirement (`docs/PROJECT_DECISIONS.md`).
//!
//! The serial CPU engine uses tenferro's contraction and linear algebra kernels.
//!
//! # Gram summation order
//!
//! `dot_general` (blocked GEMM) may reassociate the sample sum of each Gram entry and change
//! both the rounding and the sign of exact zeros relative to C's sequential order. The
//! difference is bounded by `samples * eps * sum_s |O_is| |O_js|` per entry; the reference
//! tests use that bound with a safety factor.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use num_complex::Complex64;
use tenferro_cpu::{DotLayout, PreparedDot};
use tenferro_linalg::{LinalgOps, MatOp, TriangularSolveOptions};
use tenferro_tensor::{
    AsView, ContractionScalar::F64, DotGeneralAccumulation, DotGeneralConfig, Engine,
    StridedSliceSpec, TensorRead, TensorView, TensorViewMut, TensorWrite, TypedTensor,
    TypedTensorView, TypedTensorViewMut,
};

use crate::tenferro_engine::{contract_axis, SerialEngine, StageError};

/// A strided view of real values: a real array or the real parts of a complex array.
#[derive(Clone, Copy)]
pub enum RealView<'a> {
    /// `f64` values.
    Real(&'a [f64]),
    /// Real parts of complex values.
    ReOfComplex(&'a [Complex64]),
}

impl RealView<'_> {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Real(v) => v.len(),
            Self::ReOfComplex(v) => v.len(),
        }
    }

    /// Optional access when a moment can be absent during active-set selection.
    pub(super) fn get(self, index: usize) -> Option<f64> {
        match self {
            Self::Real(v) => v.get(index).copied(),
            Self::ReOfComplex(v) => v.get(index).map(|z| z.re),
        }
    }

    /// Element `index` (real part for complex data).
    #[inline]
    pub fn at(&self, index: usize) -> f64 {
        match self {
            Self::Real(v) => v[index],
            Self::ReOfComplex(v) => v[index].re,
        }
    }
}

/// Inputs of the S matrix and force assembly (`stcopt.c:69`, `sr.rs`).
///
/// Component `p` of the active set sits at `oo[(p + offset) * ld + (q + offset)]` for the pair
/// `(p, q)`, at `oo[p + offset]` for the mean and at `ho[p + offset]` for the energy
/// derivative; `ho[0]` and `oo[0]` hold the energy-like constant.
pub struct SrAssembleInput<'a> {
    /// `OO` matrix (leading dimension `ld`).
    pub oo: RealView<'a>,
    /// `HO` vector.
    pub ho: RealView<'a>,
    /// Active components in S order.
    pub map: &'a [usize],
    /// Leading dimension of `oo` (`sr_opt_size` real, `2 * sr_opt_size` complex).
    pub ld: usize,
    /// Index offset of the first parameter (1 real, 2 complex).
    pub offset: usize,
    /// Diagonal regularization `DSROptStaDel`.
    pub sta_del: f64,
    /// Step size `DSROptStepDt`.
    pub step_dt: f64,
}

/// Saved-sample matrices of one CG solve, `[component, sample]` column-major.
pub struct CgSamples<'a> {
    /// Real parts.
    pub real: &'a [f64],
    /// Imaginary parts (empty for a real layout).
    pub imag: &'a [f64],
    /// Active components.
    pub components: usize,
    /// Samples.
    pub samples: usize,
    /// Operand version: equal versions mean identical sample data (constant-operand cache key).
    pub version: u64,
}

// ---------------------------------------------------------------------------------------
// S matrix assembly
// ---------------------------------------------------------------------------------------

/// S matrix and force assembly in C order (`stcopt.c:69`): one pass over the active block,
/// `S[si, sj] = OO[pi, pj] - <O_pi> <O_pj>` times `1 + sta_del` on the diagonal and
/// `g = -2 dt (HO - HO_0 <O>)`. The stage is a gather of the active block with one product
/// and one subtraction per entry, so there is no bulk linear algebra to hand to tenferro, and
/// separate tensor kernels only added full-size passes (issue #753).
pub fn assemble_s_g(input: &SrAssembleInput<'_>, s: &mut [f64], g: &mut [f64]) {
    let n_smat = input.map.len();
    let ratio_diag = 1.0 + input.sta_del;
    // C stcopt.c:69 `omp parallel for` over the S entries; every entry has one
    // producer, so the columns are filled independently (column `sj` of S).
    crate::threading::for_each_chunk_mut(s, n_smat, 3 * n_smat, |sj, column| {
        let pj = input.map[sj];
        for (si, &pi) in input.map.iter().enumerate() {
            let tmp = input.oo.at(pi + input.offset);
            let oo_idx = (pi + input.offset) * input.ld + (pj + input.offset);
            column[si] = input.oo.at(oo_idx) - tmp * input.oo.at(pj + input.offset);
            if si == sj {
                column[si] *= ratio_diag;
            }
        }
    });
    let ho_0 = input.ho.at(0);
    crate::threading::for_each_mut(g, 3, |si, value| {
        let pi = input.map[si];
        let v = input.ho.at(pi + input.offset) - ho_0 * input.oo.at(pi + input.offset);
        *value = -2.0 * input.step_dt * v;
    });
}

// ---------------------------------------------------------------------------------------
// tenferro implementation
// ---------------------------------------------------------------------------------------

/// Cached constant CG operand (`[components, samples (+ samples)]`), keyed by version.
struct CgOperand {
    version: u64,
    components: usize,
    samples: usize,
    complex: bool,
    tensor: TypedTensor<f64>,
    /// One entry per sample column, overwritten by xᵀ O on each iteration.
    projection: TypedTensor<f64>,
}

/// Counters for profiling and tests (calls per stage, uploads of cached operands).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TenferroStats {
    /// `cg_local_product` calls.
    pub cg_products: u64,
    /// Constant CG operand uploads (cache misses).
    pub cg_uploads: u64,
}

/// Column-major SR product on a derivative store shaped [components, sample columns].
/// The resident complex solver stacks its real and imaginary sample columns before
/// constructing this plan. The CPU complex solver conjugates the right operand.
pub struct SrProduct {
    /// Derivative matrix.
    pub lhs: [usize; 2],
    /// Derivatives for the Gram matrix or a column of local energies.
    pub rhs: [usize; 2],
    /// tenferro contraction shared by CPU tensor views and resident CUDA execution.
    pub dot: DotGeneralConfig,
}

impl SrProduct {
    /// Contract the sample axes to form O O^T (or O O^H with conjugation).
    pub fn gram(components: usize, columns: usize) -> Self {
        let shape = [components, columns];
        Self {
            lhs: shape,
            rhs: shape,
            dot: contract_axis(1, 1),
        }
    }

    /// Contract the same sample columns with the energy vector.
    pub fn energy(components: usize, columns: usize) -> Self {
        Self {
            lhs: [components, columns],
            rhs: [columns, 1],
            dot: contract_axis(1, 0),
        }
    }
}

// A run has one sample width. A few plans also avoid rebuilding at every
// update when independent runs alternate on the same process-wide engine.
// Each plan retains about 4 KiB on Linux x86_64 (#1417).
const MAX_SAMPLE_PLANS: usize = 8;

// Keep the complex outer product bounded by 256 KiB or a single column.
// For smaller samples the view setup costs more than a local loop (#1417).
const COMPLEX_TILE: usize = 16 * 1024;
const COMPLEX_AXPBY_MIN: usize = 4 * 1024;
const COMPLEX_SCALE_MIN: usize = 256;

/// SR stages on tenferro's direct (non-AD) API (issue #753). Every stage borrows the engine
/// once and runs on borrowed views of the caller's host buffers; only results are copied out of
/// their tensors.
pub struct TenferroSr {
    engine: SerialEngine,
    sample_plans: Vec<([usize; 2], PreparedDot<f64>)>,
    cg: Option<CgOperand>,
    stats: TenferroStats,
}

/// The process-wide SR stages share an engine, sample plans and a CG operand.
pub(crate) fn shared() -> MutexGuard<'static, TenferroSr> {
    static SHARED: OnceLock<Mutex<TenferroSr>> = OnceLock::new();
    SHARED
        .get_or_init(|| Mutex::new(TenferroSr::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Share w*O between the first moments and the complex outer product.
/// Scaling real lanes avoids mixing an infinite component into its neighbor.
pub(crate) fn weight_complex_sample(
    w: f64,
    input: &[Complex64],
    out: &mut [Complex64],
) -> Result<(), StageError> {
    assert_eq!(input.len(), out.len());
    if input.len() < COMPLEX_SCALE_MIN {
        for (dst, &z) in out.iter_mut().zip(input) {
            *dst = z * w;
        }
        return Ok(());
    }
    with_real_lanes(input, out, |engine, x, y| {
        engine.scale_read_into(F64(w), x, y)
    })
}

/// Add a PhysCal sample with a real weight, independently in each lane.
pub(crate) fn add_weighted_row(
    w: f64,
    input: &[Complex64],
    out: &mut [Complex64],
) -> Result<(), StageError> {
    with_real_lanes(input, out, |engine, x, y| {
        engine.axpby_read_into_accum(F64(w), x, F64(1.), y)
    })
}

fn with_real_lanes(
    input: &[Complex64],
    out: &mut [Complex64],
    update: impl FnOnce(&mut dyn Engine, TensorRead<'_>, TensorWrite<'_>) -> tenferro_tensor::Result<()>,
) -> Result<(), StageError> {
    shared().engine.exec(|engine| {
        let x = TypedTensorView::from_slice([input.len()], [1], 0, input)?;
        let mut y = TypedTensorViewMut::from_slice([out.len()], [1], 0, out)?;
        update(
            engine,
            TensorRead::from_view(TensorView::F64(x.as_real_view()?)),
            TensorWrite::from_view(TensorViewMut::F64(y.as_real_view_mut()?)),
        )
    })
}

// The solve benchmark (#1402) shows that validating views for 3–4 kernels
// per iteration can double the cost at n=8 and still costs over 10% at n=96.
// Keep short updates in one loop each, with the same coefficients and order.
pub(super) const CG_TENSOR_MIN: usize = 128;

// The CG vectors are contiguous. Supply the unit stride and erase the view
// directly to avoid rebuilding the same layout on each update.
fn vector_read(x: &[f64]) -> tenferro_tensor::Result<TensorRead<'_>> {
    let view = TypedTensorView::from_slice([x.len()], [1], 0, x)?;
    Ok(TensorRead::from_view(TensorView::F64(view)))
}

fn vector_write(y: &mut [f64]) -> tenferro_tensor::Result<TensorWrite<'_>> {
    let view = TypedTensorViewMut::from_slice([y.len()], [1], 0, y)?;
    Ok(TensorWrite::from_view(TensorViewMut::F64(view)))
}

/// One borrowed CG update. Release the shared engine before any product
/// callbacks, observer calls or collective waits.
pub(super) fn cg_axpby(alpha: f64, x: &[f64], beta: f64, y: &mut [f64]) -> Result<(), String> {
    if y.len() < CG_TENSOR_MIN {
        assert_eq!(x.len(), y.len());
        for (y, &x) in y.iter_mut().zip(x) {
            *y = alpha * x + beta * *y;
        }
        return Ok(());
    }
    shared()
        .engine
        .exec(|engine| {
            engine.axpby_read_into_accum(F64(alpha), vector_read(x)?, F64(beta), vector_write(y)?)
        })
        .map_err(|e| e.to_string())
}

/// DiagScale uses direct IEEE division, including near overflow.
pub(super) fn cg_divide(r: &[f64], divisor: &[f64], out: &mut [f64]) -> Result<(), String> {
    if out.len() < CG_TENSOR_MIN {
        assert_eq!(out.len(), r.len());
        assert_eq!(out.len(), divisor.len());
        for ((y, &x), &d) in out.iter_mut().zip(r).zip(divisor) {
            *y = x / d;
        }
        return Ok(());
    }
    shared()
        .engine
        .exec(|engine| {
            engine.div_read_into(vector_read(r)?, vector_read(divisor)?, vector_write(out)?)
        })
        .map_err(|e| e.to_string())
}

/// Fresh version for the constant-operand cache ([`CgSamples::version`]).
pub(crate) fn next_operand_version() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn mirror_upper(s: &mut [f64], n: usize) {
    for j in 0..n {
        for i in j + 1..n {
            s[i + j * n] = s[j + i * n];
        }
    }
}

impl Default for TenferroSr {
    fn default() -> Self {
        Self::new()
    }
}

impl TenferroSr {
    /// SR stages on a new serial CPU engine.
    pub fn new() -> Self {
        Self {
            engine: SerialEngine::new(),
            sample_plans: Vec::new(),
            cg: None,
            stats: TenferroStats::default(),
        }
    }

    /// Profiling counters.
    pub fn stats(&self) -> TenferroStats {
        self.stats
    }

    /// LAPACK `dpotrf` INFO for a failed factorization: the order of the smallest leading
    /// principal minor of `s` that is not positive definite (C's DPOSV stops there). tenferro's
    /// Cholesky reports the failure without the index, so the leading blocks are factored
    /// again, by bisection, on the same engine. A block fails when its factorization fails or
    /// gives a nonfinite factor. Only the failure path pays for this.
    fn first_failing_minor(&mut self, a: &TypedTensorView<'_, f64>) -> i32 {
        let n = a.shape()[0];
        let mut fails = |k: usize| -> bool {
            let factored = self.engine.exec(|engine| {
                let leading = StridedSliceSpec::new(0, Some(k as isize), 1);
                let l = a.slice_view(&[leading; 2])?.cholesky(engine)?;
                Ok(l.host_data()?.iter().all(|v| v.is_finite()))
            });
            !matches!(factored, Ok(true))
        };
        // Smallest failing k in 1..=n; n when no smaller block fails.
        let (mut lo, mut hi) = (1, n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if fails(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        i32::try_from(lo).unwrap_or(i32::MAX)
    }

    /// Add a weighted outer product to the non-store Gram matrix.
    pub(crate) fn add_real_sample(
        &mut self,
        left: &[f64],
        right: &[f64],
        out: &mut [f64],
    ) -> Result<(), StageError> {
        self.engine.exec_cpu(|engine| {
            engine.with_exec(|exec| {
                let shape = [left.len(), right.len()];
                if let Some((_, plan)) = self.sample_plans.iter().find(|(dims, _)| *dims == shape) {
                    return plan.execute_in(exec, 1., left, right, 1., out);
                }
                let plan = PreparedDot::new(
                    exec,
                    DotLayout::col_major(&[left.len(), 1]),
                    DotLayout::col_major(&[right.len(), 1]),
                    DotLayout::col_major(&shape),
                    &contract_axis(1, 1),
                )?;
                plan.execute_in(exec, 1., left, right, 1., out)?;
                if self.sample_plans.len() == MAX_SAMPLE_PLANS {
                    self.sample_plans.remove(0);
                }
                self.sample_plans.push((shape, plan));
                Ok(())
            })?
        })
    }

    /// Complex dot kernels can fuse a multiply and a subtraction, leaving a
    /// spurious imaginary component after exact cancellation (#917). Broadcast
    /// products separately and bound the temporary to about 256 KiB or one column.
    pub(crate) fn add_complex_sample(
        &mut self,
        left: &[Complex64],
        right: &[Complex64],
        out: &mut [Complex64],
    ) -> Result<(), StageError> {
        self.engine.exec(|engine| {
            let n = left.len();
            let columns = (COMPLEX_TILE / n).max(1);
            for (dst, chunk) in out.chunks_mut(columns * n).zip(right.chunks(columns)) {
                // Zero strides broadcast each operand over the other axis.
                let shape = [n, chunk.len()];
                let lhs = TypedTensorView::from_slice(shape, [1, 0], 0, left)?;
                let rhs = TypedTensorView::from_slice(shape, [0, 1], 0, chunk)?;
                let product = engine.mul_read(
                    TensorRead::from_view(TensorView::C64(lhs)),
                    TensorRead::from_view(TensorView::C64(rhs)),
                )?;
                if dst.len() < COMPLEX_AXPBY_MIN {
                    for (z, &term) in dst.iter_mut().zip(product.as_slice::<Complex64>()?) {
                        *z += term;
                    }
                    continue;
                }
                // Real lanes keep NaN or infinity in one component from
                // affecting the other through complex multiplication by 1.
                let mut out = TypedTensorViewMut::from_col_major(product.shape(), dst)?;
                engine.axpby_read_into_accum(
                    F64(1.),
                    TensorRead::from_view(product.as_real_view()?),
                    F64(1.),
                    TensorWrite::from_view(TensorViewMut::F64(out.as_real_view_mut()?)),
                )?;
            }
            Ok(())
        })
    }

    /// Real Gram `out = O O^T` for the `[n, samples]` store; `out` is the full symmetric
    /// `n x n` column-major matrix.
    pub fn gram_real(
        &mut self,
        store: &[f64],
        n: usize,
        samples: usize,
        out: &mut [f64],
    ) -> Result<(), StageError> {
        let product = SrProduct::gram(n, samples);
        self.engine.exec(|engine| {
            // OO[i,j] = sum_s O[i,s] O[j,s]: contract the sample axis of both operands.
            let o = TypedTensorView::from_col_major(&product.lhs, &store[..n * samples])?;
            let out = TypedTensorViewMut::from_col_major(&[n, n], &mut out[..n * n])?;
            engine.dot_general_read_into(
                o.as_read(),
                o.as_read(),
                &product.dot,
                TensorWrite::from_view(TensorViewMut::F64(out)),
            )
        })?;
        // GEMM does not guarantee exact symmetry; C copies one triangle of the product.
        // Symmetrize the same way so downstream S is exactly symmetric.
        mirror_upper(out, n);
        Ok(())
    }

    /// Complex Gram `G[i + j n] = sum_s O[i,s] conj(O[j,s])`, column-major `n x n`.
    pub fn gram_complex(
        &mut self,
        store: &[Complex64],
        n: usize,
        samples: usize,
        out: &mut [Complex64],
    ) -> Result<(), StageError> {
        let product = SrProduct::gram(n, samples);
        self.engine.exec(|engine| {
            // G[i,j] = sum_s O[i,s] conj(O[j,s]).
            let o = TypedTensorView::from_col_major(&product.lhs, &store[..n * samples])?;
            let out = TypedTensorViewMut::from_col_major(&[n, n], &mut out[..n * n])?;
            let overwrite = DotGeneralAccumulation {
                rhs_conj: true,
                ..DotGeneralAccumulation::overwrite(o.as_read().dtype())?
            };
            engine.dot_general_read_into_accum(
                o.as_read(),
                o.as_read(),
                &product.dot,
                overwrite,
                TensorWrite::from_view(TensorViewMut::C64(out)),
            )
        })
    }

    /// Solve `S x = rhs` from the upper triangle of the column-major `n × n`
    /// positive-definite matrix `S`, as in C's `DPOSV('U')`.
    ///
    /// The upper triangle, including the diagonal, is preserved. The strict
    /// lower triangle is workspace and may be overwritten even on failure.
    /// Success replaces `rhs[..n]` with the solution. A failed factorization
    /// or nonfinite result returns `Err(())` and leaves `rhs` unchanged.
    #[allow(clippy::result_unit_err)] // same contract as LAPACK `info != 0`
    pub fn cholesky_solve(&mut self, s: &mut [f64], rhs: &mut [f64], n: usize) -> Result<(), ()> {
        if n == 0 {
            return Ok(());
        }
        // tenferro reads the lower triangle for either output factor.
        // Mirror in place to keep its Cholesky input contiguous (#1429).
        mirror_upper(s, n);
        let a = TypedTensorView::from_col_major(&[n, n], &s[..n * n]).map_err(|_| ())?;
        let solved = self.engine.exec(|engine| {
            let b = TypedTensorView::from_col_major(&[n, 1], &rhs[..n])?;
            // S = L L^T with lower L; solve L y = b, then L^T x = y.
            let l = a.cholesky(engine)?;
            let y = l.triangular_solve(&b, engine)?;
            let transposed = TriangularSolveOptions::default().op(MatOp::Transpose);
            l.triangular_solve_with(&y, &transposed, engine)
        });
        match solved {
            Ok(x) => {
                // LAPACK `dpotrf`/`dpotrs` report INFO 0 on success; C's DPOSV reaches the
                // substitution only then.
                crate::sr::observer::lapack_status(true, 0);
                crate::sr::observer::lapack_status(false, 0);
                // Borrow the tenferro result instead of allocating an intermediate Vec.
                // A nonfinite solution must leave the caller's RHS unchanged.
                let x = x.host_data().map_err(|_| ())?;
                if x.iter().all(|v| v.is_finite()) {
                    rhs[..n].copy_from_slice(x);
                    Ok(())
                } else {
                    Err(())
                }
            }
            Err(e) => {
                tracing::debug!("{e}");
                let info = self.first_failing_minor(&a);
                crate::sr::observer::lapack_status(true, info);
                Err(())
            }
        }
    }

    /// Local sampled CG product `z = O_r O_r^T x + O_i O_i^T x` (no mean/diagonal/MPI terms).
    pub fn cg_local_product(
        &mut self,
        m: &CgSamples<'_>,
        x: &[f64],
        z: &mut [f64],
    ) -> Result<(), StageError> {
        self.stats.cg_products += 1;
        if m.samples == 0 || m.components == 0 {
            z.fill(0.0);
            return Ok(());
        }
        let complex = !m.imag.is_empty();
        let stale = self.cg.as_ref().is_none_or(|c| {
            c.version != m.version
                || c.components != m.components
                || c.samples != m.samples
                || c.complex != complex
        });
        if stale {
            // Constant operand: [real | imag] side by side, so one pair of products gives
            // O_r O_r^T x + O_i O_i^T x. Built once per solve (version counter).
            let mut data = m.real.to_vec();
            data.extend_from_slice(m.imag);
            let cols = if complex { 2 * m.samples } else { m.samples };
            let tensor = TypedTensor::from_vec_col_major(vec![m.components, cols], data)?;
            self.cg = Some(CgOperand {
                version: m.version,
                components: m.components,
                samples: m.samples,
                complex,
                tensor,
                projection: TypedTensor::zeros([cols])?,
            });
            self.stats.cg_uploads += 1;
        }
        let vector = [m.components];
        let cached = self.cg.as_mut().expect("operand just cached");
        let op = &cached.tensor;
        let y = &mut cached.projection;
        self.engine.exec(|engine| {
            let xt = TypedTensorView::from_col_major(&vector, &x[..m.components])?;
            // y = x^T O -> [cols]; z = O y -> [components]: one engine borrow per product.
            // tenferro 0.13 runs `O^T x` (contracting the leading axis of the matrix operand)
            // 2-3x slower than the same product with the vector first (issue #753).
            // Both products overwrite borrowed storage. Reuse the projection
            // while the local sample block and its column count are unchanged.
            engine.dot_general_read_into(
                xt.into_tensor_read()?,
                op.as_read(),
                &contract_axis(0, 0),
                TensorWrite::from_view(TensorViewMut::F64(y.as_view_mut())),
            )?;
            let out = TypedTensorViewMut::from_col_major(&vector, z)?;
            engine.dot_general_read_into(
                op.as_read(),
                y.as_read(),
                &contract_axis(1, 0),
                TensorWrite::from_view(TensorViewMut::F64(out)),
            )
        })
    }
}
