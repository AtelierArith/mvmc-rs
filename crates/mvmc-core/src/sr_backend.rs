//! Stage-level backend for the Stochastic Reconfiguration (SR) tensor work (issue #421,
//! design: `docs/design/gpu-readiness.md`, sections 5.2 and 5.3).
//!
//! The SR step has four tensor-shaped stages, all dispatched through [`SrStages`]:
//!
//! 1. the Gram product `OO = O O^H` of the saved-sample store (`finalize_oo_store*`),
//! 2. the S matrix / force `g` assembly (`sr.rs`),
//! 3. the Cholesky solve of `S x = g` (`sr.rs`),
//! 4. the sampled CG matrix-vector product (`sr_cg.rs`).
//!
//! Two implementations exist:
//!
//! * [`COrderSr`] is the default and the parity oracle. It is the former code moved behind
//!   the trait without changing a single operation (LAPACK `dpotrf`/`dpotrs`, BLAS `dsyrk` and
//!   `dgemv`, the sequential complex Gram sum), so default outputs stay byte-identical.
//! * [`TenferroSr`] routes the same stages through tenferro eager ops (`dot_general`,
//!   `cholesky`, `triangular_solve`, elementwise `sub`/`mul`) on one process-wide runtime,
//!   built once and reused (eager op calls cost 26-126 us each, so the runtime and the
//!   constant operands are never rebuilt per call). It is opt-in
//!   (`MVMC_RS_SR_BACKEND=tenferro`) and is validated against [`COrderSr`] with explicit
//!   tolerances (`crates/mvmc-core/tests/sr_backend_421.rs`, `docs/NUMERICAL_COMPARISONS.md`).
//!
//! The CPU engine uses tenferro's `native` provider. The `blas` provider is not selected
//! or validated by this workspace.
//!
//! # Complex Gram sample order
//!
//! The complex store Gram in the C-order path is a plain sequential sum over samples for
//! every entry (`observables.rs`, `sr_backend::c_order_gram_complex`). A general GEMM may reassociate the
//! sample sum and change both the rounding and the sign of exact zeros, which changes the
//! direct SR input even for an identical RNG trajectory; the default path therefore pins the
//! order. The tenferro path uses `dot_general` (blocked GEMM) and is allowed to differ by the
//! reassociation error, bounded by `samples * eps * sum_s |O_is| |O_js|` per entry; the
//! equivalence test uses exactly that bound with a safety factor. The decision is: C order
//! stays authoritative and default, the accelerated order is opt-in and tolerance-validated.

use std::sync::Arc;

use num_complex::Complex64;
use tenferro_ad::{EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, MatOp, TriangularSolveOptions};
use tenferro_runtime::CoreOps;
use tenferro_tensor::{
    Conj, DotGeneralConfig, DotGeneralOptions, Engine, Tensor, TensorScalar, TypedTensor,
    TypedTensorView,
};

use crate::stage_backend::{centered, SrSg, StageError};

fn err(e: impl std::fmt::Display) -> StageError {
    StageError::Failed(e.to_string())
}

/// A strided view of real values: a real array or the real parts of a complex array.
#[derive(Clone, Copy)]
pub enum RealView<'a> {
    /// `f64` values.
    Real(&'a [f64]),
    /// Real parts of complex values.
    ReOfComplex(&'a [Complex64]),
}

impl RealView<'_> {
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

/// Inputs of one direct SR step on a `[n, samples]` store (real parameters).
pub struct DirectStepInput<'a> {
    /// Store `[n, samples]`, column-major (`O[i + s * n]`).
    pub store: &'a [f64],
    /// Rows of the store (`1 + NPara`).
    pub n: usize,
    /// Samples.
    pub samples: usize,
    /// `HO` vector (length `n`).
    pub ho: &'a [f64],
    /// Active components in S order.
    pub map: &'a [usize],
    /// Index offset of the first parameter (1 for real parameters).
    pub offset: usize,
    /// Diagonal regularization `DSROptStaDel`.
    pub sta_del: f64,
    /// Step size `DSROptStepDt`.
    pub step_dt: f64,
}

/// Inputs of one CG SR solve (single process).
pub struct CgStepInput<'a> {
    /// Real sample matrix `[components, samples]`.
    pub real: &'a [f64],
    /// Imaginary sample matrix (`None` for real parameters).
    pub imag: Option<&'a [f64]>,
    /// Active components.
    pub components: usize,
    /// Samples.
    pub samples: usize,
    /// Gradient (right-hand side).
    pub gradient: &'a [f64],
    /// Component means.
    pub mean: &'a [f64],
    /// Component variances (`diagonal` of the operator).
    pub diagonal: &'a [f64],
    /// `1 / weight`.
    pub inv_weight: f64,
    /// Diagonal shift `DSROptStaDel`.
    pub shift: f64,
    /// CG tolerance.
    pub tolerance: f64,
    /// Iteration cap.
    pub max_iterations: usize,
}

/// Result of a CG SR solve.
#[derive(Debug, Clone)]
pub struct CgStepResult {
    /// Solution increment.
    pub solution: Vec<f64>,
    /// Iteration count (`CgSolution::iterations` convention).
    pub iterations: usize,
}

/// The CG step of the C-order loop (`SampledSrOperator`) over the given stage implementation.
pub fn cg_step_with(
    stages: &mut dyn SrStages,
    input: &CgStepInput<'_>,
) -> Result<CgStepResult, StageError> {
    let mut op =
        crate::sr_cg::SampledSrOperator::new(input.components, input.samples, input.imag.is_some());
    op.mean.copy_from_slice(input.mean);
    op.diagonal.copy_from_slice(input.diagonal);
    op.real_samples.copy_from_slice(input.real);
    if let Some(im) = input.imag {
        op.imag_samples.copy_from_slice(im);
    }
    let r = op
        .solve_with_stages(
            stages,
            input.gradient,
            input.inv_weight,
            input.shift,
            input.tolerance,
            input.max_iterations,
            &crate::reducer::SingleProcessReducer,
        )
        .map_err(StageError::Failed)?;
    Ok(CgStepResult {
        solution: r.solution,
        iterations: r.iterations,
    })
}

/// Stage-level SR backend.
pub trait SrStages: Send {
    /// Human-readable label for logs and result files.
    fn label(&self) -> String;

    /// Provider description recorded in the benchmark metadata.
    fn provider(&self) -> String;

    /// Profiling counters of backends that keep them (`None` otherwise).
    fn stats(&self) -> Option<TenferroStats> {
        None
    }

    /// `S = sum_s w_s dO_s dO_s^T` and `g = sum_s w_s dO_s dE_s` with `dO = O - <O>` and
    /// `dE = E - <E>` (`<.>` weighted by `w`, `sum w = 1`); `o` is column-major
    /// `nsample x npara`. This is the validation harness's composite SR stage.
    fn sr_s_g(
        &mut self,
        o: &[f64],
        nsample: usize,
        npara: usize,
        e: &[f64],
        w: &[f64],
    ) -> Result<SrSg, StageError>;

    /// Real Gram `out = O O^T` for the `[n, samples]` store; `out` is the full symmetric
    /// `n x n` column-major matrix.
    fn gram_real(
        &mut self,
        store: &[f64],
        n: usize,
        samples: usize,
        out: &mut [f64],
    ) -> Result<(), StageError>;

    /// Complex Gram `G[i + j n] = sum_s O[i,s] conj(O[j,s])`, column-major `n x n`.
    fn gram_complex(
        &mut self,
        store: &[Complex64],
        n: usize,
        samples: usize,
    ) -> Result<Vec<Complex64>, StageError>;

    /// S matrix (column-major) and force `g`.
    fn assemble_s_g(
        &mut self,
        input: &SrAssembleInput<'_>,
        s: &mut [f64],
        g: &mut [f64],
    ) -> Result<(), StageError>;

    /// Solve the symmetric positive-definite system `S x = rhs` in place (`rhs` becomes `x`).
    ///
    /// `Err(())` mirrors C's `info != 0` or a nonfinite solution; `s` may be overwritten.
    #[allow(clippy::result_unit_err)] // same contract as the C-order `info != 0` result
    fn cholesky_solve(&mut self, s: &mut [f64], rhs: &mut [f64], n: usize) -> Result<(), ()>;

    /// Local sampled CG product `z = O_r O_r^T x + O_i O_i^T x` (no mean/diagonal/MPI terms).
    fn cg_local_product(
        &mut self,
        samples: &CgSamples<'_>,
        x: &[f64],
        z: &mut [f64],
    ) -> Result<(), StageError>;

    /// Fused direct SR step: Gram `O O^T`, S/g assembly with the active map and the diagonal
    /// shift, Cholesky solve; returns `x`. Composed from this backend's own stages by default
    /// (for [`COrderSr`] that is the production sequence and the parity oracle).
    fn direct_step(&mut self, input: &DirectStepInput<'_>) -> Result<Vec<f64>, StageError> {
        let (n, nm) = (input.n, input.map.len());
        let mut gram = vec![0.0; n * n];
        self.gram_real(input.store, n, input.samples, &mut gram)?;
        let mut s = vec![0.0; nm * nm];
        let mut g = vec![0.0; nm];
        self.assemble_s_g(
            &SrAssembleInput {
                oo: RealView::Real(&gram),
                ho: RealView::Real(input.ho),
                map: input.map,
                ld: n,
                offset: input.offset,
                sta_del: input.sta_del,
                step_dt: input.step_dt,
            },
            &mut s,
            &mut g,
        )?;
        self.cholesky_solve(&mut s, &mut g, nm).map_err(|()| {
            StageError::Failed("Cholesky solve failed (info != 0 or nonfinite)".into())
        })?;
        Ok(g)
    }

    /// CG SR solve on the sampled operator (single process). Implemented by [`cg_step_with`] for
    /// the host backends.
    fn cg_step(&mut self, _input: &CgStepInput<'_>) -> Result<CgStepResult, StageError> {
        Err(StageError::Unsupported(
            "this SR backend provides no CG step".to_string(),
        ))
    }
}

// ---------------------------------------------------------------------------------------
// C-order implementation (default, parity oracle)
// ---------------------------------------------------------------------------------------

/// The C-order SR implementation: the former inline code behind the trait, operation for
/// operation. Holds only the reusable CG intermediate vectors.
#[derive(Debug, Default)]
pub struct COrderSr {
    y_real: Vec<f64>,
    y_imag: Vec<f64>,
}

/// Real store Gram `O O^T` as C `calculateOO_Store_real` computes it: one `DGEMM('N', 'T')`
/// of the `[n, samples]` store with itself (`vmccal.c:714-718`), full matrix, for every size.
///
/// Julia selected SYRK for `max(n, samples) >= 4` and a generic `muladd` loop below; neither is
/// C's call (issue #449). The summation inside DGEMM is the BLAS provider's; the sampled sum per
/// entry runs over the samples in order.
pub(crate) fn c_order_gram_real(store: &[f64], n: usize, sample_size: usize, out: &mut [f64]) {
    let dim = i32::try_from(n).expect("SR Gram dimension must fit BLAS LP64");
    let samples = i32::try_from(sample_size).expect("sample count must fit BLAS LP64");
    // SAFETY: O is [n, samples] with leading dimension n; the output has n*n entries.
    unsafe {
        blas::dgemm(
            b'N',
            b'T',
            dim,
            dim,
            samples,
            1.0,
            store,
            dim,
            store,
            dim,
            0.0,
            &mut out[..n * n],
            dim,
        );
    }
}

/// Accumulate `block` (`cols` consecutive output columns starting at `j0`) over all samples.
///
/// Every entry `(i, j)` is the sample-ordered sum `0 + p_0 + p_1 + ...` of the separately
/// rounded products `p_s = raw[i, s] * conj(raw[j, s])` (`(a.re c.re - a.im c.im, a.re c.im +
/// a.im c.re)` with `c = conj(raw[j, s])`, the `num_complex` product), exactly as the plain
/// per-entry loop computes it; only the loop nest differs. Plain IEEE multiplies and additions
/// only (Rust never fuses `a * b + c`), so every compiled instance, scalar, SSE2 or AVX2, gives
/// bit-identical results. The inner loop works on four rows at a time in arrays of plain `f64`
/// so that the compiler can vectorize across the rows.
#[inline(always)]
#[allow(clippy::chunks_exact_to_as_chunks)]
fn gram_block(
    raw: &[Complex64],
    n: usize,
    samples: usize,
    j0: usize,
    cols: usize,
    block: &mut [Complex64],
) {
    block.fill(Complex64::new(0.0, 0.0));
    for sample in 0..samples {
        let o = &raw[sample * n..(sample + 1) * n];
        for k in 0..cols {
            let conj_j = o[j0 + k].conj();
            let (cr, ci) = (conj_j.re, conj_j.im);
            let column = &mut block[k * n..(k + 1) * n];
            let mut acc_chunks = column.chunks_exact_mut(4);
            let mut o_chunks = o.chunks_exact(4);
            for (acc, os) in (&mut acc_chunks).zip(&mut o_chunks) {
                let mut pr = [0.0_f64; 4];
                let mut pi = [0.0_f64; 4];
                for t in 0..4 {
                    pr[t] = os[t].re * cr - os[t].im * ci;
                    pi[t] = os[t].re * ci + os[t].im * cr;
                }
                for t in 0..4 {
                    acc[t].re += pr[t];
                    acc[t].im += pi[t];
                }
            }
            for (acc, &oi) in acc_chunks
                .into_remainder()
                .iter_mut()
                .zip(o_chunks.remainder())
            {
                *acc += oi * conj_j;
            }
        }
    }
}

/// Complex store Gram with the authoritative sequential sample sum per entry.
pub(crate) fn c_order_gram_complex(
    store: &[Complex64],
    n: usize,
    samples: usize,
) -> Vec<Complex64> {
    let raw = store;
    let mut gram = vec![Complex64::new(0.0, 0.0); n * n];
    // One column is `n * samples` complex multiply-adds (about 3 ns each).
    let parallel = crate::threading::inner_parallel_work(n, 3 * n * samples);
    let observed =
        crate::threading::observe_kernel(crate::threading::ObservedWork::Entry, parallel);
    let _scope = crate::threading::profile_scope(parallel, n);
    // Four output columns are accumulated side by side while the stored samples are streamed
    // once: every entry `(i, j)` still receives `raw[i, s] * conj(raw[j, s])` for `s = 0, 1, ...`
    // in order, one separately rounded product and one addition each, so the result is
    // bit-identical to the plain per-entry loop over the samples (issue #448; that loop walked
    // the store with stride `n` and was 16x slower than C's ZGEMM on the FSZ benchmark).
    const BLOCK: usize = 4;
    let update = |block_index: usize, block: &mut [Complex64]| {
        let j0 = block_index * BLOCK;
        let cols = block.len() / n;
        for _ in 0..cols {
            let _entry = observed.enter_item();
        }
        gram_block(raw, n, samples, j0, cols, block);
    };
    if parallel {
        crate::threading::par_chunks_mut(&mut gram, BLOCK * n, update);
    } else if n > 0 {
        gram.chunks_mut(BLOCK * n)
            .enumerate()
            .for_each(|(b, block)| update(b, block));
    }
    gram
}

impl SrStages for COrderSr {
    fn cg_step(&mut self, input: &CgStepInput<'_>) -> Result<CgStepResult, StageError> {
        cg_step_with(self, input)
    }

    fn label(&self) -> String {
        "c-order-cpu".to_string()
    }

    fn provider(&self) -> String {
        "BLAS/LAPACK (dsyrk, dgemv, dpotrf/dpotrs) + scalar loops".to_string()
    }

    fn sr_s_g(
        &mut self,
        o: &[f64],
        ns: usize,
        np: usize,
        e: &[f64],
        w: &[f64],
    ) -> Result<SrSg, StageError> {
        let (d, de) = centered(o, ns, np, e, w);
        let mut s = vec![0.0; np * np];
        let mut g = vec![0.0; np];
        for q in 0..np {
            for p in 0..np {
                let mut acc = 0.0;
                for k in 0..ns {
                    acc += w[k] * d[k + p * ns] * d[k + q * ns];
                }
                s[p + q * np] = acc;
            }
            let mut acc = 0.0;
            for k in 0..ns {
                acc += w[k] * d[k + q * ns] * de[k];
            }
            g[q] = acc;
        }
        Ok(SrSg { s, g })
    }

    fn gram_real(
        &mut self,
        store: &[f64],
        n: usize,
        samples: usize,
        out: &mut [f64],
    ) -> Result<(), StageError> {
        c_order_gram_real(store, n, samples, out);
        Ok(())
    }

    fn gram_complex(
        &mut self,
        store: &[Complex64],
        n: usize,
        samples: usize,
    ) -> Result<Vec<Complex64>, StageError> {
        Ok(c_order_gram_complex(store, n, samples))
    }

    fn assemble_s_g(
        &mut self,
        input: &SrAssembleInput<'_>,
        s: &mut [f64],
        g: &mut [f64],
    ) -> Result<(), StageError> {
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
        Ok(())
    }

    fn cholesky_solve(&mut self, s: &mut [f64], rhs: &mut [f64], n: usize) -> Result<(), ()> {
        crate::sr::cholesky_solve(s, rhs, n)
    }

    fn cg_local_product(
        &mut self,
        m: &CgSamples<'_>,
        x: &[f64],
        z: &mut [f64],
    ) -> Result<(), StageError> {
        let complex = !m.imag.is_empty();
        if m.samples == 0 {
            z.fill(0.0);
            return Ok(());
        }
        self.y_real.resize(m.samples, 0.0);
        if complex {
            self.y_imag.resize(m.samples, 0.0);
        }
        crate::serial_blas::initialize();
        let rows = i32::try_from(m.components).expect("CG component count must fit BLAS LP64");
        let cols = i32::try_from(m.samples).expect("CG sample count must fit BLAS LP64");
        // SAFETY: matrix buffers have exactly rows*cols entries, leading
        // dimensions are rows, and every input/output vector has the
        // required length. Mutable outputs never alias matrix/input views.
        unsafe {
            blas::dgemv(
                b'T',
                rows,
                cols,
                1.0,
                m.real,
                rows,
                x,
                1,
                0.0,
                &mut self.y_real,
                1,
            );
            if complex {
                blas::dgemv(
                    b'T',
                    rows,
                    cols,
                    1.0,
                    m.imag,
                    rows,
                    x,
                    1,
                    0.0,
                    &mut self.y_imag,
                    1,
                );
            }
            blas::dgemv(
                b'N',
                rows,
                cols,
                1.0,
                m.real,
                rows,
                &self.y_real,
                1,
                0.0,
                z,
                1,
            );
            if complex {
                blas::dgemv(
                    b'N',
                    rows,
                    cols,
                    1.0,
                    m.imag,
                    rows,
                    &self.y_imag,
                    1,
                    1.0,
                    z,
                    1,
                );
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// tenferro implementation (opt-in)
// ---------------------------------------------------------------------------------------

/// Cached constant CG operand (`[components, samples (+ samples)]`), keyed by version.
struct CgOperand {
    version: u64,
    components: usize,
    samples: usize,
    complex: bool,
    tensor: TypedTensor<f64>,
}

/// Counters for profiling and tests (calls per stage, uploads of cached operands).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TenferroStats {
    /// `cg_local_product` calls.
    pub cg_products: u64,
    /// Constant CG operand uploads (cache misses).
    pub cg_uploads: u64,
}

/// Host tensor access for one tenferro CPU eager runtime (issue #421; shared with the
/// measurement stage of issue #518). The runtime's tensors are host memory, so tensors are
/// created and read directly.
pub(crate) struct EagerTransfer {
    pub(crate) ctx: Arc<EagerRuntime>,
    pub(crate) engine: Arc<std::sync::Mutex<crate::engine_resource::EngineResource>>,
}

/// Select a per-engine budget independently from the Rayon pool when requested.
fn cpu_thread_count(
    tenferro: Option<&str>,
    rayon: Option<&str>,
    available: usize,
) -> Result<usize, StageError> {
    let selected = tenferro
        .map(|value| ("MVMC_RS_TENFERRO_THREADS", value))
        .or_else(|| rayon.map(|value| ("RAYON_NUM_THREADS", value)));
    match selected {
        Some((name, value)) => value
            .parse::<std::num::NonZeroUsize>()
            .map(std::num::NonZeroUsize::get)
            .map_err(|_| err(format!("{name} must be a positive integer"))),
        None => Ok(available),
    }
}

fn cpu_spin_polls(value: Option<&str>) -> Result<Option<u32>, StageError> {
    value
        .map(|value| {
            value
                .parse::<u32>()
                .map_err(|_| err("MVMC_RS_TENFERRO_SPIN_POLLS must be a nonnegative integer"))
        })
        .transpose()
}

#[cfg(test)]
mod cpu_thread_count_tests {
    use super::cpu_thread_count;

    #[test]
    fn explicit_tenferro_budget_takes_precedence_over_rayon() {
        assert_eq!(cpu_thread_count(Some("1"), Some("4"), 8).unwrap(), 1);
        assert_eq!(cpu_thread_count(Some("3"), Some("invalid"), 8).unwrap(), 3);
        assert_eq!(cpu_thread_count(None, Some("4"), 8).unwrap(), 4);
        assert_eq!(cpu_thread_count(None, None, 8).unwrap(), 8);
    }

    #[test]
    fn selected_budget_must_be_a_positive_integer() {
        for value in ["0", "", "-1", "invalid"] {
            assert!(cpu_thread_count(Some(value), Some("4"), 8).is_err());
            assert!(cpu_thread_count(None, Some(value), 8).is_err());
        }
    }

    #[test]
    fn spin_budget_accepts_zero_and_rejects_invalid_values() {
        use super::cpu_spin_polls;

        assert_eq!(cpu_spin_polls(None).unwrap(), None);
        assert_eq!(cpu_spin_polls(Some("0")).unwrap(), Some(0));
        assert_eq!(cpu_spin_polls(Some("4096")).unwrap(), Some(4096));
        for value in ["", "-1", "invalid", "4294967296"] {
            assert!(cpu_spin_polls(Some(value)).is_err());
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CpuEngineSettings {
    threads: usize,
    spin: Option<u32>,
    worker_budget: Option<usize>,
}

pub(crate) fn cpu_engine_settings() -> Result<CpuEngineSettings, StageError> {
    let read = |name| match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(err(error)),
    };
    let tenferro = read("MVMC_RS_TENFERRO_THREADS")?;
    // A valid explicit tenferro budget does not depend on the Rayon setting.
    let rayon = if tenferro.is_none() {
        read("RAYON_NUM_THREADS")?
    } else {
        None
    };
    let available = if tenferro.is_none() && rayon.is_none() {
        std::thread::available_parallelism().map_err(err)?.get()
    } else {
        1
    };
    let threads = cpu_thread_count(tenferro.as_deref(), rayon.as_deref(), available)?;
    let spin = read("MVMC_RS_TENFERRO_SPIN_POLLS")?;
    let spin = cpu_spin_polls(spin.as_deref())?;
    let worker_budget = read("MVMC_RS_TENFERRO_WORKER_BUDGET")?
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|_| err("MVMC_RS_TENFERRO_WORKER_BUDGET must be a nonnegative integer"))
        })
        .transpose()?;
    Ok(CpuEngineSettings {
        threads,
        spin,
        worker_budget,
    })
}

pub(crate) fn cpu_engine_with_settings(
    CpuEngineSettings {
        threads,
        spin,
        worker_budget,
    }: CpuEngineSettings,
) -> Result<Arc<std::sync::Mutex<crate::engine_resource::EngineResource>>, StageError> {
    use crate::cpu_worker_budget::CpuWorkerBudget;
    static BUDGET: std::sync::OnceLock<Option<(usize, Arc<CpuWorkerBudget>)>> =
        std::sync::OnceLock::new();
    let current = BUDGET.get_or_init(|| worker_budget.map(|n| (n, CpuWorkerBudget::new(n))));
    let budget = match (current, worker_budget) {
        (Some((capacity, budget)), Some(requested)) if *capacity == requested => {
            Some(budget.clone())
        }
        (None, None) => None,
        _ => {
            return Err(err(
                "CPU worker budget cannot change after Engine initialization",
            ))
        }
    };
    let reservation = budget.as_ref().and_then(|b| b.try_reserve(threads - 1));
    let threads = if budget.is_some() && reservation.is_none() {
        1
    } else {
        threads
    };
    let engine = if threads == 1 {
        CpuEngine::serial()
    } else {
        let mut builder = tenferro_cpu::Pool::builder().threads(threads);
        if let Some(polls) = spin {
            builder = builder.spin_polls(polls);
        }
        CpuEngine::new(builder.build().map_err(err)?)
    };
    let resource = match reservation {
        Some(reservation) => {
            crate::engine_resource::EngineResource::reserved(Box::new(engine), reservation)
        }
        None => crate::engine_resource::EngineResource::new(Box::new(engine)),
    };
    Ok(Arc::new(std::sync::Mutex::new(resource)))
}

/// Share one caller-owned CPU engine between stages using the configured thread budget.
pub(crate) fn cpu_engine(
) -> Result<Arc<std::sync::Mutex<crate::engine_resource::EngineResource>>, StageError> {
    cpu_engine_with_settings(cpu_engine_settings()?)
}

impl EagerTransfer {
    pub(crate) fn new(
        ctx: Arc<EagerRuntime>,
        engine: Arc<std::sync::Mutex<crate::engine_resource::EngineResource>>,
    ) -> Self {
        Self { ctx, engine }
    }

    pub(crate) fn run<T>(
        &self,
        f: impl FnOnce(&mut tenferro_ad::EagerSession<'_>) -> tenferro_ad::Result<T>,
    ) -> Result<T, StageError> {
        let mut engine = self.engine.lock().map_err(err)?;
        self.ctx.with_eager_session(&mut ***engine, f).map_err(err)
    }

    pub(crate) fn upload(&self, host: Tensor) -> Result<EagerTensor, StageError> {
        let mut engine = self.engine.lock().map_err(err)?;
        self.ctx
            .with_eager_session(&mut ***engine, |session| session.constant_from(host))
            .map_err(err)
    }

    pub(crate) fn upload_real(
        &self,
        shape: Vec<usize>,
        data: Vec<f64>,
    ) -> Result<EagerTensor, StageError> {
        // Column-major on purpose: every buffer in this module is column-major.
        self.upload(Tensor::from_vec_col_major(shape, data).map_err(err)?)
    }

    /// Copy a host-resident result out of the eager runtime (one copy, read through the
    /// retained value; the CPU engine produces compact host results).
    pub(crate) fn download_vec<T: TensorScalar>(
        &self,
        t: &EagerTensor,
    ) -> Result<Vec<T>, StageError> {
        let value = t.value().map_err(err)?;
        Ok(value.as_slice::<T>().map_err(err)?.to_vec())
    }

    pub(crate) fn download_f64(&self, t: &EagerTensor) -> Result<Vec<f64>, StageError> {
        self.download_vec::<f64>(t)
    }
}

/// SR stages on tenferro's direct (non-AD) API (issue #753). Every stage locks the held
/// engine once and runs on borrowed views of the caller's host buffers (no copy into a tensor,
/// no eager runtime, no upload or download); only results are copied out of their tensors.
pub struct TenferroSr {
    engine: Arc<std::sync::Mutex<crate::engine_resource::EngineResource>>,
    label: String,
    cg: Option<CgOperand>,
    stats: TenferroStats,
}

impl std::fmt::Debug for TenferroSr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TenferroSr")
            .field("label", &self.label)
            .field("stats", &self.stats)
            .finish()
    }
}

impl TenferroSr {
    /// SR stages on a new CPU engine with the configured thread budget.
    pub fn new_cpu() -> Result<Self, StageError> {
        Ok(Self::with_engine(cpu_engine()?, "tenferro cpu".to_string()))
    }

    /// SR stages on a shared engine.
    pub fn with_engine(
        engine: Arc<std::sync::Mutex<crate::engine_resource::EngineResource>>,
        label: String,
    ) -> Self {
        Self {
            engine,
            label,
            cg: None,
            stats: TenferroStats::default(),
        }
    }

    /// Profiling counters.
    pub fn stats(&self) -> TenferroStats {
        self.stats
    }

    /// Run `f` with the engine borrowed once for the whole stage.
    fn exec<T>(
        &self,
        f: impl FnOnce(&mut dyn Engine) -> tenferro_tensor::Result<T>,
    ) -> Result<T, StageError> {
        let mut engine = self.engine.lock().map_err(err)?;
        f(&mut ***engine).map_err(err)
    }
}

fn dot(contract_l: usize, contract_r: usize) -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [contract_l].into_iter().collect(),
        rhs_contracting_dims: [contract_r].into_iter().collect(),
        lhs_batch_dims: [].into_iter().collect(),
        rhs_batch_dims: [].into_iter().collect(),
    }
}

impl SrStages for TenferroSr {
    fn cg_step(&mut self, input: &CgStepInput<'_>) -> Result<CgStepResult, StageError> {
        cg_step_with(self, input)
    }

    fn label(&self) -> String {
        self.label.clone()
    }

    fn provider(&self) -> String {
        "tenferro direct API (CoreOps/LinalgOps) + CpuEngine".to_string()
    }

    fn stats(&self) -> Option<TenferroStats> {
        Some(self.stats)
    }

    fn sr_s_g(
        &mut self,
        o: &[f64],
        ns: usize,
        np: usize,
        e: &[f64],
        w: &[f64],
    ) -> Result<SrSg, StageError> {
        let (d, de) = centered(o, ns, np, e, w);
        let mut dw = d.clone();
        for p in 0..np {
            for k in 0..ns {
                dw[k + p * ns] *= w[k];
            }
        }
        let (matrix, vector) = ([ns, np], [ns]);
        self.exec(|engine| {
            let dt = TypedTensorView::from_col_major(&matrix, &d)?;
            let dwt = TypedTensorView::from_col_major(&matrix, &dw)?;
            let det = TypedTensorView::from_col_major(&vector, &de)?;
            let st = dwt.dot_general(&dt, dot(0, 0), engine)?;
            let gt = dwt.dot_general(&det, dot(0, 0), engine)?;
            Ok(SrSg {
                s: st.host_data()?.to_vec(),
                g: gt.host_data()?.to_vec(),
            })
        })
    }

    fn gram_real(
        &mut self,
        store: &[f64],
        n: usize,
        samples: usize,
        out: &mut [f64],
    ) -> Result<(), StageError> {
        let shape = [n, samples];
        self.exec(|engine| {
            // OO[i,j] = sum_s O[i,s] O[j,s]: contract the sample axis of both operands.
            let o = TypedTensorView::from_col_major(&shape, &store[..n * samples])?;
            let gram = o.dot_general(&o, dot(1, 1), engine)?;
            out[..n * n].copy_from_slice(gram.host_data()?);
            Ok(())
        })?;
        // GEMM does not guarantee exact symmetry; the C-order SYRK copies one triangle.
        // Symmetrize the same way so downstream S is exactly symmetric.
        for j in 0..n {
            for i in j + 1..n {
                out[i + j * n] = out[j + i * n];
            }
        }
        Ok(())
    }

    fn gram_complex(
        &mut self,
        store: &[Complex64],
        n: usize,
        samples: usize,
    ) -> Result<Vec<Complex64>, StageError> {
        let shape = [n, samples];
        self.exec(|engine| {
            // G[i,j] = sum_s O[i,s] conj(O[j,s]).
            let o = TypedTensorView::from_col_major(&shape, &store[..n * samples])?;
            let conj_rhs = DotGeneralOptions::default().rhs(Conj::Yes);
            let gram = o.dot_general_with(&o, dot(1, 1), &conj_rhs, engine)?;
            Ok(gram.host_data()?.to_vec())
        })
    }

    fn assemble_s_g(
        &mut self,
        input: &SrAssembleInput<'_>,
        s: &mut [f64],
        g: &mut [f64],
    ) -> Result<(), StageError> {
        let n = input.map.len();
        // Gather the active block, the means and the energy derivatives (index tables are
        // small host data; the gather is the only non-tensor step).
        let mut oo_sub = vec![0.0; n * n];
        let mut mean = vec![0.0; n];
        let mut ho_sub = vec![0.0; n];
        for (sj, &pj) in input.map.iter().enumerate() {
            for (si, &pi) in input.map.iter().enumerate() {
                oo_sub[si + sj * n] = input
                    .oo
                    .at((pi + input.offset) * input.ld + pj + input.offset);
            }
            mean[sj] = input.oo.at(pj + input.offset);
            ho_sub[sj] = input.ho.at(pj + input.offset);
        }
        // Scalars enter as constant vectors: tenferro never broadcasts a host scalar implicitly.
        let ho0 = vec![input.ho.at(0); n];
        let coef = vec![-2.0 * input.step_dt; n];
        let (square, column, row, vector) = ([n, n], [n, 1], [1, n], [n]);
        self.exec(|engine| {
            let oo = TypedTensorView::from_col_major(&square, &oo_sub)?;
            // m m^T as [n,1] x [1,n] contracting the unit axis: one exact product per entry.
            let m_col = TypedTensorView::from_col_major(&column, &mean)?;
            let m_row = TypedTensorView::from_col_major(&row, &mean)?;
            let outer = m_col.dot_general(&m_row, dot(1, 0), engine)?;
            let s_t = oo.sub(&outer, engine)?;
            // g = -2 dt (ho - ho_0 m); each elementwise step is one correctly rounded IEEE
            // operation in the same order as the C expression.
            let m = TypedTensorView::from_col_major(&vector, &mean)?;
            let ho = TypedTensorView::from_col_major(&vector, &ho_sub)?;
            let product = m.mul(&TypedTensorView::from_col_major(&vector, &ho0)?, engine)?;
            let diff = ho.sub(&product, engine)?;
            let g_t = diff.mul(&TypedTensorView::from_col_major(&vector, &coef)?, engine)?;
            s[..n * n].copy_from_slice(s_t.host_data()?);
            g[..n].copy_from_slice(g_t.host_data()?);
            Ok(())
        })?;
        // Diagonal regularization as in C: the diagonal of `oo - m m^T` times `1.0 + sta_del`.
        // The off-diagonal factor is exactly 1, so only the diagonal is multiplied; this is the
        // same single IEEE product per diagonal entry as the former weight-matrix `mul`.
        let diag_weight = 1.0 + input.sta_del;
        for i in 0..n {
            s[i + i * n] *= diag_weight;
        }
        Ok(())
    }

    fn cholesky_solve(&mut self, s: &mut [f64], rhs: &mut [f64], n: usize) -> Result<(), ()> {
        if n == 0 {
            return Ok(());
        }
        let (square, column) = ([n, n], [n, 1]);
        let solved = self.exec(|engine| {
            let a = TypedTensorView::from_col_major(&square, &s[..n * n])?;
            let b = TypedTensorView::from_col_major(&column, &rhs[..n])?;
            // S = L L^T with lower L; solve L y = b, then L^T x = y.
            let l = a.cholesky(engine)?;
            let y = l.triangular_solve(&b, engine)?;
            let transposed = TriangularSolveOptions::default().op(MatOp::Transpose);
            let x = l.triangular_solve_with(&y, &transposed, engine)?;
            Ok(x.host_data()?.to_vec())
        });
        match solved {
            Ok(x) if x.iter().all(|v| v.is_finite()) => {
                rhs[..n].copy_from_slice(&x);
                Ok(())
            }
            Ok(_) => Err(()),
            Err(e) => {
                tracing::debug!("{e}");
                Err(())
            }
        }
    }

    fn cg_local_product(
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
            let tensor =
                TypedTensor::from_vec_col_major(vec![m.components, cols], data).map_err(err)?;
            self.cg = Some(CgOperand {
                version: m.version,
                components: m.components,
                samples: m.samples,
                complex,
                tensor,
            });
            self.stats.cg_uploads += 1;
        }
        let column = [m.components, 1];
        let op = &self.cg.as_ref().expect("operand just cached").tensor;
        let mut engine = self.engine.lock().map_err(err)?;
        let engine: &mut dyn Engine = &mut ***engine;
        let product = (|| {
            let xt = TypedTensorView::from_col_major(&column, &x[..m.components])?;
            // y = O^T x -> [cols, 1]; z = O y -> [components, 1]: one engine borrow per product.
            let y = op.dot_general(&xt, dot(0, 0), engine)?;
            let zt = op.dot_general(&y, dot(1, 0), engine)?;
            z.copy_from_slice(zt.host_data()?);
            Ok::<_, tenferro_tensor::Error>(())
        })();
        product.map_err(err)
    }
}

#[cfg(test)]
mod complex_gram_tests {
    use super::*;

    /// The plain per-entry loop the blocked kernel replaced (issue #448).
    pub(super) fn plain_for_timing(
        store: &[Complex64],
        n: usize,
        samples: usize,
    ) -> Vec<Complex64> {
        plain(store, n, samples)
    }

    fn plain(store: &[Complex64], n: usize, samples: usize) -> Vec<Complex64> {
        let mut gram = vec![Complex64::new(0.0, 0.0); n * n];
        for j in 0..n {
            for i in 0..n {
                let mut sum = Complex64::new(0.0, 0.0);
                for sample in 0..samples {
                    sum += store[i + sample * n] * store[j + sample * n].conj();
                }
                gram[i + j * n] = sum;
            }
        }
        gram
    }

    #[test]
    fn blocked_complex_gram_is_bit_identical_to_the_plain_loop() {
        let mut state = 12345_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        for n in [1usize, 2, 3, 4, 5, 7, 8, 11, 16, 17] {
            for samples in [1usize, 2, 7, 33] {
                let store: Vec<Complex64> = (0..n * samples)
                    .map(|_| Complex64::new(next(), next()))
                    .collect();
                let expected = plain(&store, n, samples);
                let actual = c_order_gram_complex(&store, n, samples);
                for (k, (a, e)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(a.re.to_bits(), e.re.to_bits(), "n={n} s={samples} re {k}");
                    assert_eq!(a.im.to_bits(), e.im.to_bits(), "n={n} s={samples} im {k}");
                }
            }
        }
    }

    /// Timing aid for issue #448 (`cargo nextest run --run-ignored only gram_kernel_timing`).
    #[test]
    #[ignore = "timing aid"]
    fn gram_kernel_timing() {
        let (n, samples) = (160usize, 1000usize);
        let raw: Vec<Complex64> = (0..n * samples)
            .map(|i| Complex64::new((i % 17) as f64 * 0.1, (i % 13) as f64 * 0.07))
            .collect();
        let time = |label: &str, f: &mut dyn FnMut()| {
            f();
            let start = std::time::Instant::now();
            for _ in 0..5 {
                f();
            }
            eprintln!("{label}: {:.1} ms", start.elapsed().as_secs_f64() * 200.0);
        };
        time("plain per-entry (old)", &mut || {
            std::hint::black_box(super::complex_gram_tests::plain_for_timing(
                &raw, n, samples,
            ));
        });
        time("blocked (production kernel)", &mut || {
            let mut out = vec![Complex64::new(0.0, 0.0); n * n];
            for (b, block) in out.chunks_mut(4 * n).enumerate() {
                gram_block(&raw, n, samples, b * 4, block.len() / n, block);
            }
            std::hint::black_box(out);
        });
    }
}

#[cfg(test)]
mod worker_budget_tests {
    use super::*;

    #[test]
    fn engine_budget_is_shared_until_last_owner_drops() {
        const CHILD: &str = "MVMC_TEST_ENGINE_BUDGET_CHILD";
        if std::env::var_os(CHILD).is_none() {
            for budget in ["0", "3"] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "sr_backend::worker_budget_tests::engine_budget_is_shared_until_last_owner_drops", "--nocapture"])
                    .env(CHILD, "1")
                    .env("MVMC_RS_TENFERRO_THREADS", "4")
                    .env("MVMC_RS_TENFERRO_WORKER_BUDGET", budget)
                    .output().unwrap();
                assert!(
                    output.status.success(),
                    "budget {budget}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            return;
        }
        let count = |engine: &Arc<std::sync::Mutex<crate::engine_resource::EngineResource>>| {
            let mut locked = engine.lock().unwrap();
            tenferro_cpu::with_cpu_engine(&mut ***locked, |cpu| cpu.num_threads()).unwrap()
        };
        let expected = if std::env::var("MVMC_RS_TENFERRO_WORKER_BUDGET").unwrap() == "0" {
            1
        } else {
            4
        };
        let first = cpu_engine().unwrap();
        assert_eq!(count(&first), expected);
        let second = cpu_engine().unwrap();
        assert_eq!(count(&second), 1);
        let retained = first.clone();
        drop(first);
        assert_eq!(count(&cpu_engine().unwrap()), 1);
        drop(retained);
        assert_eq!(count(&cpu_engine().unwrap()), expected);
        std::env::remove_var("MVMC_RS_TENFERRO_WORKER_BUDGET");
        assert!(
            cpu_engine().is_err(),
            "changing a captured budget must fail"
        );
    }
}
