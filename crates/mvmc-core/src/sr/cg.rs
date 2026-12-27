//! Sampled SR-CG: the C 1.4.0 `StochasticOptCG` step and its CG solvers.

use super::tenferro::{cg_axpby, cg_divide, CG_TENSOR_MIN};
use super::{record_solution, select_components, SrMode, SrStorage};
use crate::output_files::RunFiles;
use crate::run::collective_result;
use crate::{reducer::Reducer, ExpertModeData, VmcOptimizationState};
use std::io;
use std::{cell::RefCell, rc::Rc};

/// Actual sampled-product boundary within the production CG operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CgProductPhase {
    /// Root search vector after its in-place broadcast, before local BLAS.
    RootSearch,
    /// Local sampled Gram product before the global reduction.
    Local,
    /// Global raw product, before weight/mean/diagonal corrections.
    Global,
    /// Corrected covariance product used by the solver.
    Corrected,
}

/// Borrowed actual CG iteration state; observers cannot mutate solver buffers.
pub struct CgIterationView<'a> {
    /// Zero for initialization, otherwise the actual iteration number.
    pub iteration: usize,
    /// Actual accumulated solution.
    pub solution: &'a [f64],
    /// Actual residual after initialization or the iteration update.
    pub residual: &'a [f64],
    /// Actual search direction.
    pub direction: &'a [f64],
    /// Sequential residual dot product used by the solver.
    pub delta: f64,
    /// Actual step length, absent at initialization.
    pub alpha: Option<f64>,
}

/// Read-only diagnostics at actual production CG calculation boundaries.
pub trait CgObserver {
    /// Observe actual active mapping, saved samples, means, variances and gradient.
    fn prepared(&self, _mapping: &[usize], _operator: &SampledSrOperator, _gradient: &[f64]) {}
    /// Observe actual search vector and product at the named operator boundary.
    fn product(&self, _phase: CgProductPhase, _search: &[f64], _product: &[f64]) {}
    /// Observe actual initialization or completed iteration state.
    fn iteration(&self, _state: CgIterationView<'_>) {}
    /// Observe the actual returned solution, residual, direction and iteration count.
    fn finished(&self, _result: &CgSolution) {}
}

thread_local! {
    static CG_OBSERVER: RefCell<Option<Rc<dyn CgObserver>>> = const { RefCell::new(None) };
}

/// Clears its thread-local observer on drop, including panic unwinding.
pub struct CgObserverGuard(Rc<dyn CgObserver>);

impl Drop for CgObserverGuard {
    fn drop(&mut self) {
        CG_OBSERVER.with(|slot| {
            let mut active = slot.borrow_mut();
            if active
                .as_ref()
                .is_some_and(|observer| Rc::ptr_eq(observer, &self.0))
            {
                *active = None;
            }
        });
    }
}

/// Install read-only diagnostics on the calling runner thread only.
pub fn install_cg_observer(observer: Rc<dyn CgObserver>) -> Result<CgObserverGuard, String> {
    CG_OBSERVER.with(|slot| {
        let mut active = slot.borrow_mut();
        if active.is_some() {
            return Err("CG observer already installed on this thread".into());
        }
        *active = Some(observer.clone());
        Ok(CgObserverGuard(observer))
    })
}

fn observe(f: impl FnOnce(&dyn CgObserver)) {
    CG_OBSERVER.with(|slot| {
        if let Some(observer) = slot.borrow().clone() {
            f(observer.as_ref());
        }
    });
}

/// Apply the C 1.4.0 sampled SR-CG step (`StochasticOptCG`), writing the
/// `SRinfo.dat` row before the update. Empty active sets use C 1.5.0's
/// successful no-update diagnostics.
///
/// Returns 0 after a finite update and 1 when the increment is not finite with
/// `NSRCGAbortOnFail = 0` (the update is skipped, as in C). A failed CG solve
/// is an error when `NSRCGAbortOnFail` is set (C calls `MPI_Abort`), and so is
/// a non-finite increment.
pub fn stochastic_opt_cg(
    data: &mut ExpertModeData,
    state: &VmcOptimizationState,
    files: Option<&mut RunFiles>,
) -> io::Result<i32> {
    stochastic_opt_cg_with_reducer(data, state, files, &crate::reducer::SingleProcessReducer)
}

/// Which C 1.4.0 CG solver runs (`useDiagScale`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CgVariant {
    /// `StochasticOptCG_Main`: unpreconditioned CG.
    Plain,
    /// `StochasticOptPreconCG_DiagScale_Main`: Jacobi (DiagScale) preconditioned CG.
    DiagScale,
}

impl CgVariant {
    fn name(self) -> &'static str {
        match self {
            Self::Plain => "CG",
            Self::DiagScale => "CG-diag",
        }
    }

    fn other(self) -> Self {
        match self {
            Self::Plain => Self::DiagScale,
            Self::DiagScale => Self::Plain,
        }
    }
}

/// C `get_absmax` (stcopt_cg.c:36-46): the largest `|p[i]|` in `start..end`,
/// keeping the earlier value when a comparison fails (NaN).
fn get_absmax(start: usize, end: usize, p: &[f64]) -> f64 {
    if end <= start {
        return 0.0;
    }
    let mut max = p[start].abs();
    for value in &p[start + 1..end] {
        if max < value.abs() {
            max = value.abs();
        }
    }
    max
}

/// Slater-block factors of C `Rescale4SRCG` (stcopt_cg_impl.c:772-875).
struct SlaterRescale {
    /// `OFFSET*sltStart .. OFFSET*sltEnd`: the rescaled O components.
    components: std::ops::Range<usize>,
    /// `rescaleOO_SlaterRatio`.
    oo_ratio: f64,
    /// `rescaleO_SlaterRatio = sqrt(rescaleOO_SlaterRatio)`.
    o_ratio: f64,
}

/// `None` where C `Rescale4SRCG` returns without rescaling.
fn slater_rescale(
    data: &ExpertModeData,
    variance: &[f64],
    offset: usize,
    n_para: usize,
) -> Option<SlaterRescale> {
    let n_proj = data.projection_layout().n_proj;
    let n_slater = mvmc_expert_parsers::utils::parameter_init::n_slater(data);
    // Para = Proj | RBM | ProjBF | Slater | OptTrans.
    let slt_start = data.slater_offset();
    let slt_end = slt_start + n_slater;
    if n_proj == 0 || n_proj >= n_para || n_slater == 0 {
        return None;
    }
    let proj_max = get_absmax(0, offset * n_proj, variance);
    let mut slater_max = get_absmax(offset * slt_start, offset * slt_end, variance);
    if proj_max < 1e-10 {
        return None;
    }
    if slater_max < 1e-10 {
        slater_max = 1e-10;
    }
    let oo_ratio = proj_max / slater_max;
    Some(SlaterRescale {
        components: offset * slt_start..offset * slt_end,
        oo_ratio,
        o_ratio: oo_ratio.sqrt(),
    })
}

/// C's `"error"`/`"warning"` prefix and action of a failed SR-CG solve.
fn failure_words(abort: bool, continued: &'static str) -> (&'static str, &'static str) {
    if abort {
        ("error", "Abort")
    } else {
        ("warning", continued)
    }
}

/// Apply sampled SR-CG with the global accumulator communicator.
pub fn stochastic_opt_cg_with_reducer<R: Reducer + ?Sized>(
    data: &mut ExpertModeData,
    state: &VmcOptimizationState,
    files: Option<&mut RunFiles>,
    reducer: &R,
) -> io::Result<i32> {
    stochastic_opt_cg_step(data, state, files, reducer, &mut false)
}

pub(crate) fn stochastic_opt_cg_step<R: Reducer + ?Sized>(
    data: &mut ExpertModeData,
    state: &VmcOptimizationState,
    files: Option<&mut RunFiles>,
    reducer: &R,
    warned_no_active: &mut bool,
) -> io::Result<i32> {
    let n_para = data.count_variational_parameters();
    let complex = crate::run::get_all_complex_flag(data).map_err(io::Error::other)?;
    let mode = if complex {
        SrMode::Complex
    } else {
        SrMode::Real
    };
    let offset = mode.width();
    let full = offset * n_para;
    if full == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "SR-CG requires a nonempty parameter variance array",
        ));
    }
    data.ensure_optimization_flags(n_para);
    let root = reducer.rank() == 0;
    let size = offset * state.sr_opt.sr_opt_size;
    // CG needs only the leading means and second moments, even when OO has
    // enough space for the full direct solver matrix.
    let (oo, ho) = mode.moments(&state.sr_opt);
    // A caller-supplied second column can be short. Preserve zero fill
    // when recomputing the Slater variance after rescaling.
    let moments = |pi: usize| {
        let idx = pi + offset;
        (
            oo.get(idx).unwrap_or(0.0),
            oo.get(size + idx).unwrap_or(0.0),
        )
    };
    let mut variance: Vec<f64> = (0..full)
        .map(moments)
        .map(|(mean, second)| second - mean.powi(2))
        .collect();
    // stcopt_cg.c:58-65 rescales the moments, derivatives, stored samples
    // and Slater parameters. Keep the averaged inputs borrowed and unmodified.
    let rescale = if data.modpara.rescale_smat {
        slater_rescale(data, &variance, offset, n_para)
    } else {
        None
    };
    if let Some(r) = &rescale {
        for pi in r.components.clone() {
            let (mean, second) = moments(pi);
            // Rescale before subtracting the squared mean, as in C.
            variance[pi] = second * r.oo_ratio - (mean * r.o_ratio).powi(2);
        }
        for value in &mut data.slater_params {
            *value /= r.o_ratio;
        }
    }
    let (mapping, mut sr_info) = select_components(data, mode, SrStorage::Sampled, &variance);
    // C 1.5.0 skips the collective solver when every component is fixed or cut.
    if mapping.is_empty() {
        if root && !*warned_no_active {
            let (opt_cut, diag_cut) = (sr_info.opt_num, sr_info.cut_num);
            eprintln!(
                "warning: SR-CG has no active variational parameter ({opt_cut} of {full} \
                 parameter slots fixed by OptFlag, {diag_cut} removed by DSROptRedCut); \
                 the parameter update is skipped."
            );
            *warned_no_active = true;
        }
        if let Some(files) = files {
            files.write_sr_info(&sr_info)?;
        }
        return Ok(0);
    }
    let samples = data.modpara.nvmc_sample.max(0) as usize;
    let mut operator = SampledSrOperator::new(mapping.len(), samples, complex);
    let mut gradient = vec![0.0; mapping.len()];
    let dt = 2.0 * data.modpara.dsr_opt_step_dt;
    let factor = |pi: usize| match &rescale {
        Some(r) if r.components.contains(&pi) => Some(r.o_ratio),
        _ => None,
    };
    // stcopt_cg_impl.c:733-744 `omp parallel for` over the active components `si`.
    crate::threading::for_each_mut(&mut operator.mean, 2, |si, value| {
        let pi = mapping[si];
        let mean = oo.at(pi + offset);
        *value = factor(pi).map_or(mean, |f| mean * f);
    });
    crate::threading::for_each_mut(&mut operator.diagonal, 2, |si, value| {
        *value = variance[mapping[si]]
    });
    crate::threading::for_each_mut(&mut gradient, 4, |si, value| {
        let pi = mapping[si];
        let derivative = ho.at(pi + offset);
        let derivative = factor(pi).map_or(derivative, |f| derivative * f);
        *value = -dt * (derivative - ho.at(0) * operator.mean[si]);
    });
    let n_active = mapping.len();
    if samples > 0 {
        // RescaleSmat multiplies the stored Slater components in place
        // (stcopt_cg_impl.c:856-862); the factor is applied while copying.
        // Sample `s` owns the contiguous window `s * n_active ..` of the sample matrices.
        let fill = |s: usize, real: &mut [f64], imag: &mut [f64]| {
            for (si, &pi) in mapping.iter().enumerate() {
                let src = s * size + pi + offset;
                let scale = factor(pi);
                if complex {
                    if let Some(&o) = state.sr_opt.sr_opt_o_store.get(src) {
                        let o = scale.map_or(o, |f| o * f);
                        real[si] = o.re;
                        imag[si] = o.im;
                    }
                } else if let Some(&o) = state.sr_opt.sr_opt_o_store_real.get(src) {
                    real[si] = scale.map_or(o, |f| o * f);
                }
            }
        };
        let (real, imag) = operator.stacked.split_at_mut(n_active * samples);
        if complex {
            crate::threading::for_each_chunk_pair_mut(
                real,
                n_active,
                imag,
                n_active,
                6 * n_active,
                fill,
            );
        } else {
            crate::threading::for_each_chunk_mut(real, n_active, 3 * n_active, |s, real| {
                fill(s, real, &mut [])
            });
        }
    }
    let max_iterations = if data.modpara.nsr_opt_cg_max_iter > 0 {
        data.modpara.nsr_opt_cg_max_iter as usize
    } else {
        mapping.len()
    };
    observe(|observer| observer.prepared(&mapping, &operator, &gradient));
    let variant = if data.modpara.use_diag_scale {
        CgVariant::DiagScale
    } else {
        CgVariant::Plain
    };
    let inv_weight = 1.0 / state.energy.wc.re;
    let (sta_del, tolerance) = (data.modpara.dsr_opt_sta_del, data.modpara.dsr_opt_cg_tol);
    let abort = data.modpara.nsrcg_abort_on_fail;
    let solve = |operator: &mut SampledSrOperator, variant| {
        operator
            .solve_variant_with_reducer(
                variant,
                &gradient,
                inv_weight,
                sta_del,
                tolerance,
                max_iterations,
                reducer,
            )
            .map_err(io::Error::other)
    };
    let mut result = solve(&mut operator, variant)?;
    let mut info = result.status;
    // stcopt_cg_impl.c:203-269: failure report, optional fallback and abort.
    if result.status < 0 {
        let fallback_iter = (-result.status - 1).max(0) as usize;
        let reason = |iter: usize| {
            if iter >= max_iterations {
                "did not converge"
            } else {
                "became numerically unstable"
            }
        };
        if root {
            eprintln!(
                "warning: SR-{} {} at iter={fallback_iter} (max_iter={max_iterations}).",
                variant.name(),
                reason(fallback_iter)
            );
        }
        if data.modpara.nsrcg_fallback {
            let alternative = variant.other();
            if root {
                if !FALLBACK_INFO_PRINTED.with(|printed| printed.replace(true)) {
                    eprintln!(
                        "remark: in zqp_SRinfo.dat, negative info means SR-CG fallback at \
                         iteration (info=-(iter+1))."
                    );
                }
                eprintln!(
                    "warning: fallback from SR-{} to SR-{}.",
                    variant.name(),
                    alternative.name()
                );
            }
            // C reinitializes VecCG (x = 0) before the alternative solve.
            result = solve(&mut operator, alternative)?;
            if root && result.status >= 0 {
                eprintln!(
                    "remark: SR-{} after fallback converged at iter={}.",
                    alternative.name(),
                    result.status
                );
            }
            info = -(fallback_iter as i64 + 1);
            if result.status < 0 {
                let alt_iter = (-result.status - 1).max(0) as usize;
                let (level, action) =
                    failure_words(abort, "Continue with the approximate solution");
                let message = format!(
                    "{level}: fallback SR-{} {} at iter={alt_iter} (max_iter={max_iterations}). \
                     {action}.",
                    alternative.name(),
                    reason(alt_iter)
                );
                if abort {
                    return Err(io::Error::other(message));
                }
                if root {
                    eprintln!("{message}");
                }
            }
        } else {
            let (level, action) = failure_words(abort, "Continue with the approximate solution");
            let message = format!("{level}: SR-CG fallback is disabled. {action}.");
            if abort {
                return Err(io::Error::other(message));
            }
            if root {
                eprintln!("{message}");
            }
            info = -(fallback_iter as i64 + 1);
        }
    }
    if let Some(files) = files {
        sr_info.cg_info = Some(info);
        record_solution(&mut sr_info, mode, &mapping, &result.solution);
        files.write_sr_info(&sr_info)?;
    }
    // stcopt_cg_impl.c:291-310: a non-finite increment skips the update and
    // returns 1 (the run then stops), or aborts with NSRCGAbortOnFail.
    if result.solution.iter().any(|x| !x.is_finite()) {
        let (level, action) = failure_words(abort, "Skip this parameter update");
        let message = format!("{level}: SR-CG produced non-finite parameter updates. {action}.");
        if abort {
            return Err(io::Error::other(message));
        }
        if root {
            eprintln!("{message}");
        }
        return Ok(1);
    }
    mode.apply_update(data, &mapping, &result.solution);
    Ok(0)
}

thread_local! {
    /// C's function-static `fallback_info_printed` (stcopt_cg_impl.c:119).
    static FALLBACK_INFO_PRINTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Dot product with Julia/C's explicit sequential accumulation order.
pub fn sequential_dot(p: &[f64], q: &[f64]) -> f64 {
    assert_eq!(p.len(), q.len());
    let mut sum = 0.0;
    for i in 0..p.len() {
        sum += p[i] * q[i];
    }
    sum
}

/// Result of one C 1.4.0 CG solve (`StochasticOptCG_Main` or
/// `StochasticOptPreconCG_DiagScale_Main`).
#[derive(Debug)]
pub struct CgSolution {
    /// Solution increment `x`, initialized to zero for every solve. After a
    /// failure it holds the iterate at the point where C returned.
    pub solution: Vec<f64>,
    /// C return value: the iteration count `iter` on convergence, or
    /// `-(iter+1)` when iteration `iter` broke down (non-finite or tiny
    /// `delta`, `d.q`, `alpha` or `beta`) and `-(max_iter+1)` when the
    /// iteration limit was reached without convergence.
    pub status: i64,
    /// C loop index `iter` where the solve stopped: `status` on success, the
    /// failing iteration otherwise (`max_iter` for non-convergence).
    pub iterations: usize,
    /// Final residual, including the periodic explicit recomputation.
    pub residual: Vec<f64>,
    /// Final search direction, retained for deterministic solver diagnostics.
    pub direction: Vec<f64>,
}

impl CgSolution {
    /// `true` when C reports convergence (`status >= 0`).
    pub fn converged(&self) -> bool {
        self.status >= 0
    }
}

/// The sampled product `(samples, x, z)` of one CG solve, see
/// [`TenferroSr::cg_local_product`](crate::sr::tenferro::TenferroSr::cg_local_product).
pub type LocalCgProduct<'a> = dyn FnMut(
        &crate::sr::tenferro::CgSamples<'_>,
        &[f64],
        &mut [f64],
    ) -> Result<(), crate::tenferro_engine::StageError>
    + 'a;

/// Apply the covariance matrix from saved samples without materializing S.
/// Sample matrices have shape [active component, sample] in column-major order.
#[derive(Clone)]
pub struct SampledSrOperator {
    /// Real part of the normalized component means.
    pub mean: Vec<f64>,
    /// Normalized component variances before diagonal regularization.
    pub diagonal: Vec<f64>,
    // Column-major [components, samples] real block and optional imaginary block.
    stacked: Vec<f64>,
    components: usize,
    samples: usize,
}

/// C 1.4.0 breakdown guard for `d.q` and the old `delta` (stcopt_cg_impl.c:540,567).
const CG_TINY: f64 = 1.0e-20;
/// C `precon_diag_eps` of the DiagScale preconditioner (stcopt_cg_impl.c:363).
const PRECON_DIAG_EPS: f64 = 1.0e-12;

#[cfg(test)]
mod vector_tests;

/// C stcopt_cg_impl.c:383-389,450-456. The shifted diagonal is constant
/// throughout one solve. Clamp after scaling, preserving C's `dq < 0` test.
fn prepare_diagonal(diagonal: &[f64], shift: f64) -> Vec<f64> {
    let factor = 1.0 + shift;
    diagonal
        .iter()
        .map(|&v| {
            let dq = factor * v;
            if dq.is_finite() && dq.abs() >= PRECON_DIAG_EPS {
                dq
            } else if dq < 0.0 {
                -PRECON_DIAG_EPS
            } else {
                PRECON_DIAG_EPS
            }
        })
        .collect()
}

/// Agree once per group of fallible vector operations, before the next
/// broadcast or stop decision. The short slice loops cannot return an error.
fn vector_result<T, R: Reducer + ?Sized>(
    n: usize,
    result: Result<T, String>,
    reducer: &R,
) -> Result<T, String> {
    if n >= CG_TENSOR_MIN && reducer.reduction_size() > 1 {
        collective_result(result, reducer, "SR-CG vector update")
    } else {
        result
    }
}

/// Update d and return the next delta. A numerical breakdown (None) keeps
/// the C solver status, distinct from a local execution error.
fn update_direction(
    preconditioner: Option<&[f64]>,
    residual: &[f64],
    product: &mut [f64],
    direction: &mut [f64],
    delta: f64,
) -> Result<Option<f64>, String> {
    let update = if let Some(diagonal) = preconditioner {
        // q is reused for M^-1 r.
        cg_divide(residual, diagonal, product)?;
        &*product
    } else {
        residual
    };
    let delta_new = sequential_dot(residual, update);
    if !delta_new.is_finite() || delta.abs() < CG_TINY {
        return Ok(None);
    }
    let beta = delta_new / delta;
    if !beta.is_finite() {
        return Ok(None);
    }
    // C:575 keeps beta*delta to preserve the rounding of later
    // alpha and stop decisions in plain CG.
    let next = if preconditioner.is_some() {
        delta_new
    } else {
        delta * beta
    };
    cg_axpby(1.0, update, beta, direction)?;
    Ok(Some(next))
}

impl SampledSrOperator {
    /// Solve with C 1.4.0 `StochasticOptCG_Main`: residual-norm stop test,
    /// 20-iteration residual refresh and the breakdown/non-convergence status.
    pub fn solve(
        &mut self,
        gradient: &[f64],
        inv_weight: f64,
        shift: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> CgSolution {
        self.solve_variant(
            CgVariant::Plain,
            gradient,
            inv_weight,
            shift,
            tolerance,
            max_iterations,
        )
    }

    /// Serial solve with the selected C 1.4.0 CG variant.
    pub fn solve_variant(
        &mut self,
        variant: CgVariant,
        gradient: &[f64],
        inv_weight: f64,
        shift: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> CgSolution {
        self.solve_variant_with_reducer(
            variant,
            gradient,
            inv_weight,
            shift,
            tolerance,
            max_iterations,
            &crate::reducer::SingleProcessReducer,
        )
        .expect("serial CG communication cannot fail")
    }

    /// Solve using global sampled products, including periodic residual refresh.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_variant_with_reducer<R: Reducer + ?Sized>(
        &mut self,
        variant: CgVariant,
        gradient: &[f64],
        inv_weight: f64,
        shift: f64,
        tolerance: f64,
        max_iterations: usize,
        reducer: &R,
    ) -> Result<CgSolution, String> {
        // The shared tenferro stage is acquired for each product, never held
        // across the solve, so a collective wait cannot block other walkers from it.
        self.solve_with_product(
            variant,
            &mut |samples, x, z| crate::sr::tenferro::shared().cg_local_product(samples, x, z),
            gradient,
            inv_weight,
            shift,
            tolerance,
            max_iterations,
            reducer,
        )
    }

    /// C `StochasticOptCG_Main` (stcopt_cg_impl.c:484-591) and
    /// `StochasticOptPreconCG_DiagScale_Main` (:352-480), in C operation order.
    /// `x` starts at zero; DiagScale forms `r = g - S x` with an operator call. Production
    /// uses the tenferro product; the test reference passes the C-order one.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_product<R: Reducer + ?Sized>(
        &mut self,
        variant: CgVariant,
        local_product: &mut LocalCgProduct<'_>,
        gradient: &[f64],
        inv_weight: f64,
        shift: f64,
        tolerance: f64,
        max_iterations: usize,
        reducer: &R,
    ) -> Result<CgSolution, String> {
        let n = self.components;
        assert_eq!(gradient.len(), n);
        // stcopt_cg_impl.c:492 evaluates these four factors left to right.
        let threshold = tolerance * tolerance * n as f64 * n as f64;
        let preconditioner =
            (variant == CgVariant::DiagScale).then(|| prepare_diagonal(&self.diagonal, shift));
        let mut apply = |z: &mut [f64], x: &mut [f64]| {
            self.apply_with_product(local_product, z, x, inv_weight, shift, reducer)
        };
        let mut solution = vec![0.0; n];
        let mut product = vec![0.0; n];
        let (mut residual, mut direction) = if let Some(diagonal) = &preconditioner {
            // r = g - S x, d = M^-1 r. C applies S even for the initial x = 0.
            let mut r = vec![0.0; n];
            let mut d = vec![0.0; n];
            apply(&mut r, &mut solution)?;
            let initial = cg_axpby(1.0, gradient, -1.0, &mut r)
                .and_then(|()| cg_divide(&r, diagonal, &mut d));
            vector_result(n, initial, reducer)?;
            (r, d)
        } else {
            (gradient.to_vec(), gradient.to_vec())
        };
        let mut delta = sequential_dot(&residual, &direction);
        observe(|observer| {
            observer.iteration(CgIterationView {
                iteration: 0,
                solution: &solution,
                residual: &residual,
                direction: &direction,
                delta,
                alpha: None,
            })
        });
        let finish = |solution, status: i64, iterations, residual, direction| {
            let result = CgSolution {
                solution,
                status,
                iterations,
                residual,
                direction,
            };
            observe(|observer| observer.finished(&result));
            Ok(result)
        };
        if !delta.is_finite() {
            return finish(solution, -1, 0, residual, direction);
        }
        let mut iter = 0;
        while iter < max_iterations {
            let failed = -(iter as i64 + 1);
            if !delta.is_finite() {
                return finish(solution, failed, iter, residual, direction);
            }
            if delta.abs() < threshold {
                break;
            }
            // q = S d.
            apply(&mut product, &mut direction)?;
            let dq = sequential_dot(&direction, &product);
            if !dq.is_finite() || dq.abs() < CG_TINY {
                return finish(solution, failed, iter, residual, direction);
            }
            let alpha = delta / dq;
            if !alpha.is_finite() {
                return finish(solution, failed, iter, residual, direction);
            }
            let solution_update = cg_axpby(alpha, &direction, 1.0, &mut solution);
            let residual_update = if (iter + 1) % 20 == 0 {
                vector_result(n, solution_update, reducer)?;
                apply(&mut residual, &mut solution)?;
                cg_axpby(1.0, gradient, -1.0, &mut residual)
            } else {
                solution_update.and_then(|()| cg_axpby(-alpha, &product, 1.0, &mut residual))
            };
            let next = residual_update.and_then(|()| {
                update_direction(
                    preconditioner.as_deref(),
                    &residual,
                    &mut product,
                    &mut direction,
                    delta,
                )
            });
            let Some(next_delta) = vector_result(n, next, reducer)? else {
                return finish(solution, failed, iter, residual, direction);
            };
            delta = next_delta;
            iter += 1;
            observe(|observer| {
                observer.iteration(CgIterationView {
                    iteration: iter,
                    solution: &solution,
                    residual: &residual,
                    direction: &direction,
                    delta,
                    alpha: Some(alpha),
                })
            });
        }
        // :583 (and :469): the limit was reached without meeting the threshold.
        if iter == max_iterations && delta.abs() >= threshold {
            let status = -(max_iterations as i64 + 1);
            return finish(solution, status, max_iterations, residual, direction);
        }
        finish(solution, iter as i64, iter, residual, direction)
    }

    /// Allocate the sampled operator and its reusable intermediate vectors.
    pub fn new(components: usize, samples: usize, complex: bool) -> Self {
        Self {
            mean: vec![0.0; components],
            diagonal: vec![0.0; components],
            stacked: vec![0.0; components * samples * if complex { 2 } else { 1 }],
            components,
            samples,
        }
    }

    /// Real sample columns in component-major storage within each sample.
    pub fn real_samples(&self) -> &[f64] {
        &self.stacked[..self.components * self.samples]
    }
    /// Imaginary sample columns, empty for a real solve.
    pub fn imag_samples(&self) -> &[f64] {
        &self.stacked[self.components * self.samples..]
    }
    /// Fill real sample columns before solving.
    pub fn real_samples_mut(&mut self) -> &mut [f64] {
        &mut self.stacked[..self.components * self.samples]
    }
    /// Fill imaginary sample columns before solving.
    pub fn imag_samples_mut(&mut self) -> &mut [f64] {
        &mut self.stacked[self.components * self.samples..]
    }

    /// Compute z = inv_weight*Re(O Oᴴ)*x - mean*(meanᵀx) + shift*diag*x.
    /// The sampled products use Julia's GEMV order; corrections use its
    /// sequential dot product. MPI reduction belongs before the corrections.
    pub fn apply(&mut self, z: &mut [f64], x: &[f64], inv_weight: f64, shift: f64) {
        let mut search = x.to_vec();
        self.apply_with_reducer(
            z,
            &mut search,
            inv_weight,
            shift,
            &crate::reducer::SingleProcessReducer,
        )
        .expect("serial CG communication cannot fail");
    }

    /// Broadcast the root search vector and sum local sampled products before
    /// applying global weight, mean and diagonal corrections (C operate_by_S).
    pub fn apply_with_reducer<R: Reducer + ?Sized>(
        &mut self,
        z: &mut [f64],
        x: &mut [f64],
        inv_weight: f64,
        shift: f64,
        reducer: &R,
    ) -> Result<(), String> {
        self.apply_with_product(
            &mut |samples, x, z| crate::sr::tenferro::shared().cg_local_product(samples, x, z),
            z,
            x,
            inv_weight,
            shift,
            reducer,
        )
    }

    /// [`Self::apply_with_reducer`] with an explicit local product.
    #[allow(clippy::too_many_arguments)]
    fn apply_with_product<R: Reducer + ?Sized>(
        &mut self,
        product: &mut LocalCgProduct<'_>,
        z: &mut [f64],
        x: &mut [f64],
        inv_weight: f64,
        shift: f64,
        reducer: &R,
    ) -> Result<(), String> {
        let n = self.components;
        assert_eq!(z.len(), n);
        assert_eq!(x.len(), n);
        assert_eq!(self.mean.len(), n);
        assert_eq!(self.diagonal.len(), n);
        if n == 0 {
            return Ok(());
        }
        reducer.broadcast_f64(0, x)?;
        observe(|observer| observer.product(CgProductPhase::RootSearch, x, &[]));
        let local = if self.samples == 0 {
            z.fill(0.0);
            Ok(())
        } else {
            product(
                &crate::sr::tenferro::CgSamples {
                    stacked: &self.stacked,
                    components: n,
                    samples: self.samples,
                },
                x,
                z,
            )
            .map_err(|e| e.to_string())
        };
        if local.is_ok() {
            observe(|observer| observer.product(CgProductPhase::Local, x, z));
        }
        // The global status reduction also supplies the synchronization
        // before C's raw product sum. Ranks with no samples participate too.
        if reducer.reduction_size() > 1 {
            collective_result(local, reducer, "SR-CG sampled product")?;
        } else {
            local?;
        }
        reducer.allreduce_sum_f64(z);
        observe(|observer| observer.product(CgProductPhase::Global, x, z));
        let coef = sequential_dot(&self.mean, x);
        let (mean, diagonal) = (&self.mean, &self.diagonal);
        let x = &*x;
        crate::threading::for_each_mut(z, 4, |i, value| {
            *value = inv_weight * *value - coef * mean[i] + shift * diagonal[i] * x[i]
        });
        observe(|observer| observer.product(CgProductPhase::Corrected, x, z));
        Ok(())
    }
}

#[cfg(test)]
mod collective_tests {
    use super::*;
    use std::cell::RefCell;

    struct UnimplementedMultiRank;

    #[test]
    fn wide_vector_failure_stops_peers_before_the_next_broadcast() {
        use std::cell::Cell;

        struct PeerFailure {
            fail_at: usize,
            broadcasts: Cell<usize>,
            agreements: Cell<usize>,
        }
        impl Reducer for PeerFailure {
            fn world_size(&self) -> usize {
                2
            }
            fn broadcast_f64(&self, _: usize, _: &mut [f64]) -> Result<(), String> {
                self.broadcasts.set(self.broadcasts.get() + 1);
                Ok(())
            }
            fn allreduce_sum_i64(&self, status: &mut [i64]) {
                assert_eq!(status, [0]);
                self.agreements.set(self.agreements.get() + 1);
                status[0] = i64::from(self.agreements.get() == self.fail_at);
            }
            fn allreduce_sum_f64(&self, _: &mut [f64]) {}
            fn allreduce_sum_c64(&self, _: &mut [num_complex::Complex64]) {
                panic!("unexpected complex reduction");
            }
        }
        // Each regular iteration has one product and one vector agreement.
        // Iteration 20 requires another product to refresh the residual.
        for (variant, fail_at, broadcasts) in [
            (CgVariant::DiagScale, 2, 1),
            (CgVariant::Plain, 2, 1),
            (CgVariant::Plain, 40, 20),
            (CgVariant::Plain, 42, 21),
        ] {
            let reducer = PeerFailure {
                fail_at,
                broadcasts: Cell::new(0),
                agreements: Cell::new(0),
            };
            let mut op = SampledSrOperator::new(CG_TENSOR_MIN, 0, false);
            for (i, value) in op.diagonal.iter_mut().enumerate() {
                *value = (i + 1) as f64;
            }
            let result = op.solve_variant_with_reducer(
                variant,
                &[1.; CG_TENSOR_MIN],
                1.,
                1.,
                0.,
                25,
                &reducer,
            );
            assert_eq!(
                result.err().as_deref(),
                Some("SR-CG vector update failed on another MPI rank")
            );
            assert_eq!(reducer.agreements.get(), fail_at);
            assert_eq!(reducer.broadcasts.get(), broadcasts);
        }
    }

    impl Reducer for UnimplementedMultiRank {
        fn world_size(&self) -> usize {
            2
        }
        fn allreduce_sum_f64(&self, _: &mut [f64]) {
            panic!("failed broadcast must not enter product reduction");
        }
        fn allreduce_sum_c64(&self, _: &mut [num_complex::Complex64]) {
            panic!("unexpected complex reduction");
        }
        fn allreduce_sum_i64(&self, _: &mut [i64]) {
            panic!("unexpected counter reduction");
        }
    }

    #[test]
    fn missing_multi_rank_broadcast_fails_before_search_product_or_sample_mutation() {
        let mut operator = SampledSrOperator::new(2, 2, false);
        operator
            .real_samples_mut()
            .copy_from_slice(&[1.0, 3.0, 2.0, 4.0]);
        let samples = operator.real_samples().to_vec();
        let mut search = [0.5, -1.0];
        let mut product = [123.0, 456.0];
        let error = operator
            .apply_with_reducer(
                &mut product,
                &mut search,
                0.25,
                0.1,
                &UnimplementedMultiRank,
            )
            .unwrap_err();
        assert!(error.contains("real vector broadcast"));
        assert_eq!(search, [0.5, -1.0]);
        assert_eq!(product, [123.0, 456.0]);
        assert_eq!(operator.real_samples(), samples);
    }

    #[derive(Default)]
    struct ActualObserver {
        products: RefCell<Vec<(CgProductPhase, Vec<f64>)>>,
        iterations: RefCell<Vec<usize>>,
    }

    impl CgObserver for ActualObserver {
        fn product(&self, phase: CgProductPhase, _: &[f64], product: &[f64]) {
            self.products.borrow_mut().push((phase, product.to_vec()));
        }
        fn iteration(&self, state: CgIterationView<'_>) {
            assert_eq!(state.delta, sequential_dot(state.residual, state.residual));
            self.iterations.borrow_mut().push(state.iteration);
        }
    }

    #[test]
    fn actual_cg_observer_records_boundaries_without_changing_the_solve() {
        let mut operator = SampledSrOperator::new(2, 2, false);
        operator
            .real_samples_mut()
            .copy_from_slice(&[2.0, 1.0, 0.0, 1.0]);
        let baseline = operator.solve(&[6.0, 4.0], 1.0, 0.0, 1e-14, 10);
        let observer = Rc::new(ActualObserver::default());
        let guard = install_cg_observer(observer.clone()).unwrap();
        let observed = operator.solve(&[6.0, 4.0], 1.0, 0.0, 1e-14, 10);
        drop(guard);
        assert_eq!(observed.solution, baseline.solution);
        assert_eq!(observed.residual, baseline.residual);
        assert_eq!(observed.direction, baseline.direction);
        assert_eq!(observed.iterations, baseline.iterations);
        assert_eq!(*observer.iterations.borrow(), [0, 1, 2]);
        let products = observer.products.borrow();
        assert_eq!(products[1], (CgProductPhase::Local, vec![32.0, 20.0]));
        assert_eq!(products.len() % 4, 0);
        for chunk in products.as_chunks::<4>().0 {
            assert_eq!(
                chunk.iter().map(|entry| entry.0).collect::<Vec<_>>(),
                [
                    CgProductPhase::RootSearch,
                    CgProductPhase::Local,
                    CgProductPhase::Global,
                    CgProductPhase::Corrected
                ]
            );
        }
    }

    #[test]
    fn nested_observer_is_rejected_without_replacing_outer_and_threads_are_isolated() {
        let outer = Rc::new(ActualObserver::default());
        let guard = install_cg_observer(outer.clone()).unwrap();
        assert!(install_cg_observer(Rc::new(ActualObserver::default()))
            .err()
            .unwrap()
            .contains("already installed"));
        std::thread::spawn(|| {
            let inner = install_cg_observer(Rc::new(ActualObserver::default())).unwrap();
            drop(inner);
            assert!(CG_OBSERVER.with(|slot| slot.borrow().is_none()));
        })
        .join()
        .unwrap();
        let mut operator = SampledSrOperator::new(1, 1, false);
        operator.real_samples_mut()[0] = 2.0;
        operator.solve(&[4.0], 1.0, 0.0, 1e-14, 2);
        assert_eq!(*outer.iterations.borrow(), [0, 1]);
        drop(guard);
        assert!(CG_OBSERVER.with(|slot| slot.borrow().is_none()));
    }

    #[test]
    fn observer_guard_cleans_up_during_panic_unwind() {
        let panic = std::panic::catch_unwind(|| {
            let _guard = install_cg_observer(Rc::new(ActualObserver::default())).unwrap();
            panic!("observer client panicked");
        });
        assert!(panic.is_err());
        assert!(CG_OBSERVER.with(|slot| slot.borrow().is_none()));
        let guard = install_cg_observer(Rc::new(ActualObserver::default())).unwrap();
        drop(guard);
    }

    struct RemoteSamples {
        events: RefCell<Vec<&'static str>>,
        expected_local: Vec<f64>,
        remote: Vec<f64>,
    }

    impl Reducer for RemoteSamples {
        fn world_size(&self) -> usize {
            2
        }

        fn broadcast_f64(&self, root: usize, values: &mut [f64]) -> Result<(), String> {
            assert_eq!(root, 0);
            self.events.borrow_mut().push("root search vector");
            for (value, root_value) in values.iter_mut().zip([0.5, -1.0]) {
                *value = root_value;
            }
            Ok(())
        }

        fn allreduce_sum_f64(&self, values: &mut [f64]) {
            self.events.borrow_mut().push("raw sampled product");
            assert_eq!(values, self.expected_local);
            for (value, remote) in values.iter_mut().zip(&self.remote) {
                *value += remote;
            }
        }

        fn allreduce_sum_c64(&self, _: &mut [num_complex::Complex64]) {
            panic!("CG sampled product is real");
        }

        fn allreduce_sum_i64(&self, values: &mut [i64]) {
            assert_eq!(values, [0]);
            self.events.borrow_mut().push("global product status");
        }
    }

    #[test]
    fn sampled_product_is_globally_summed_before_weight_mean_and_shift() {
        let mut operator = SampledSrOperator::new(2, 2, false);
        operator
            .real_samples_mut()
            .copy_from_slice(&[1.0, 3.0, 2.0, 4.0]);
        operator.mean.copy_from_slice(&[0.25, -0.5]);
        operator.diagonal.copy_from_slice(&[2.0, 3.0]);
        let reducer = RemoteSamples {
            events: RefCell::new(Vec::new()),
            expected_local: vec![-8.5, -19.5],
            // Independent other-rank sample [3,-1] has dot(x,O)=2.5.
            remote: vec![7.5, -2.5],
        };
        let mut product = [0.0; 2];
        let mut search = [99.0, 99.0];
        operator
            .apply_with_reducer(&mut product, &mut search, 0.25, 0.1, &reducer)
            .unwrap();
        assert_eq!(search, [0.5, -1.0]);
        for (actual, expected) in product.into_iter().zip([-0.30625, -5.4875]) {
            assert!((actual - expected).abs() < 1e-14);
        }
        assert_eq!(
            *reducer.events.borrow(),
            [
                "root search vector",
                "global product status",
                "raw sampled product"
            ]
        );
    }

    #[test]
    fn empty_local_sample_partition_still_contributes_to_global_operator() {
        let mut operator = SampledSrOperator::new(2, 0, true);
        let reducer = RemoteSamples {
            events: RefCell::new(Vec::new()),
            expected_local: vec![0.0, 0.0],
            remote: vec![7.5, -2.5],
        };
        let mut product = [0.0; 2];
        operator
            .apply_with_reducer(&mut product, &mut [99.0, 99.0], 0.25, 0.0, &reducer)
            .unwrap();
        assert_eq!(product, [1.875, -0.625]);
        assert_eq!(reducer.events.borrow().len(), 3);
    }
}
