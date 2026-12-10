//! One layered backend abstraction for the accelerated stages (issue #437, design
//! `docs/design/gpu-readiness.md` section 5.2 and the section "Unified stage backend").
//!
//! # Layering
//!
//! A *stage trait* describes one family of tensor-shaped work with host-slice inputs and
//! outputs:
//!
//! * [`SrStages`](crate::sr_backend::SrStages): Gram product, S/g assembly, Cholesky solve, CG
//!   matrix-vector product and the composite `sr_s_g` stage (issues #421, #424);
//! * [`PfaffianStages`]: batched Pfaffian and inverse of skew-symmetric planes (issue #423);
//! * [`MeasurementStages`]: local energy and Slater-parameter derivative of one real, non-FSZ
//!   measurement sample (issue #519).
//!
//! A [`StageBackend`] is the single object that composes one implementation of every stage
//! trait. It is what production code acquires ([`acquire`]), what the validation harness of
//! `accel_validation` drives, so *validated means deployed*: the harness exercises the very
//! objects (`TenferroSr`, the batched Pfaffian engines) that production selects.
//! A future stage is added as one more stage trait and one more slot of [`StageBackend`]; existing implementations answer [`StageError::Unsupported`] until they
//! provide it, never a silent CPU result.
//!
//! # Selection
//!
//! Production SR always runs on the tenferro CPU backend ([`acquire`], issue #775); the former
//! C-order SR is a test reference (`crates/mvmc-core/tests/support/c_order_sr.rs`). The legacy
//! CUDA stage backend was removed (#643); GPU work uses the device-resident runners of the
//! standalone `gpu/mvmc-gpu-cuda` workspace.
//!
//! There is one production backend, the shared tenferro CPU backend ([`acquire`]). Its
//! Pfaffian stage ([`crate::tenferro_pfaffian::TenferroPfaffian`]) runs the PfaPack kernel
//! [`crate::tenferro_pfaffian::pfapack_pfaffian_in_place`]; the measurement routes stage A (Pfaffian/inverse tables)
//! through it and stage B (local energy and Slater derivative) through [`MeasurementStages`]
//! when the corresponding selector asks for it (issues #422, #519). The C-order measurement
//! oracle lives in [`crate::accel_validation`] (issue #775).

use std::sync::{Mutex, MutexGuard};

use mvmc_expert_parsers::ExpertModeData;
use num_complex::Complex64;

use crate::c_timer::{CTimer, TimerEnv, CTIMER_N};
use crate::measurement_backend::TenferroMeasurement;
use crate::sr_backend::{SrStages, TenferroSr, TenferroStats};
use crate::state::VmcOptimizationState;

/// Why a stage produced no result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageError {
    /// The backend does not implement this stage or dtype (typed capability failure; no CPU
    /// fallback).
    Unsupported(String),
    /// The backend failed while executing the stage.
    Failed(String),
}

impl std::fmt::Display for StageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(s) => write!(f, "unsupported: {s}"),
            Self::Failed(s) => write!(f, "failed: {s}"),
        }
    }
}

impl std::error::Error for StageError {}

/// Pfaffian and inverse of one skew-symmetric matrix (column-major, `n x n`).
#[derive(Debug, Clone, PartialEq)]
pub struct PfInv {
    /// Pfaffian.
    pub pf: f64,
    /// Inverse `X^-1` (`X * inv = I`), column-major `n x n`. mVMC's `invM` is `-inv`
    /// (`calc_m_all_child_real` applies the sign flip); `pf` is unchanged.
    pub inv: Vec<f64>,
}

/// SR matrix and force.
#[derive(Debug, Clone, PartialEq)]
pub struct SrSg {
    /// `S`, column-major `npara x npara`.
    pub s: Vec<f64>,
    /// `g`, length `npara`.
    pub g: Vec<f64>,
}

/// Per-plane outcome of the batched Pfaffian stage (pfapack semantics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneOutcome {
    /// Factorization succeeded and the Pfaffian is finite.
    Ok,
    /// `dsktf2` found an exactly zero pivot column (1-based row of pfapack's `INFO`).
    ZeroPivot {
        /// 1-based row.
        row: usize,
    },
    /// The Pfaffian is not finite.
    NonFinite,
}

/// Result of [`PfaffianStages::pfaffian_inverse_batch`], planes in order `p = 0..planes`.
#[derive(Debug, Clone, PartialEq)]
pub struct PfInvBatch {
    /// Pfaffian per plane.
    pub pf: Vec<f64>,
    /// Inverses, `[n, n, planes]` column-major (`inv[p*n*n..]` is plane `p`).
    pub inv: Vec<f64>,
    /// Outcome per plane.
    pub outcome: Vec<PlaneOutcome>,
}

/// Per-plane results when inverses overwrite caller-owned matrix storage.
#[derive(Debug, Clone, PartialEq)]
pub struct PfBatch {
    /// Pfaffian per plane, in input order.
    pub pf: Vec<f64>,
    /// Numerical outcome per plane, in input order.
    pub outcome: Vec<PlaneOutcome>,
}

/// Batched Pfaffian and inverse of real skew-symmetric planes.
pub trait PfaffianStages: Send {
    /// Short label, for example `c-order-cpu`.
    fn label(&self) -> String;
    /// Provider description recorded in the benchmark metadata.
    fn provider(&self) -> String;

    /// Pfaffian and inverse of `planes` column-major `n x n` matrices stored back to back
    /// (`x.len() == n * n * planes`). Numerical failures of a plane are reported in
    /// [`PfInvBatch::outcome`]; a backend that cannot run the stage returns
    /// [`StageError::Unsupported`].
    fn pfaffian_inverse_batch(
        &mut self,
        x: &[f64],
        n: usize,
        planes: usize,
    ) -> Result<PfInvBatch, StageError>;

    /// Optionally replace each input plane by its inverse, avoiding a full
    /// batch allocation/copy. `None` must leave `x` unchanged; the caller then
    /// uses this same provider's ordinary batch method, never another backend.
    fn pfaffian_inverse_batch_in_place(
        &mut self,
        _x: &mut [f64],
        _n: usize,
        _planes: usize,
    ) -> Result<Option<PfBatch>, StageError> {
        Ok(None)
    }

    /// One plane; a numerical failure is a [`StageError::Failed`].
    fn pfaffian_inverse(&mut self, x: &[f64], n: usize) -> Result<PfInv, StageError> {
        let out = self.pfaffian_inverse_batch(x, n, 1)?;
        match out.outcome[0] {
            PlaneOutcome::Ok => Ok(PfInv {
                pf: out.pf[0],
                inv: out.inv,
            }),
            PlaneOutcome::ZeroPivot { row } => {
                Err(StageError::Failed(format!("zero pivot at {row}")))
            }
            PlaneOutcome::NonFinite => Err(StageError::Failed("non-finite Pfaffian".into())),
        }
    }
}

/// Weighted centering used by every backend (a definition of the SR stage, in C order).
pub fn centered(o: &[f64], ns: usize, np: usize, e: &[f64], w: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut d = o.to_vec();
    for p in 0..np {
        let mut mean = 0.0;
        for k in 0..ns {
            mean += w[k] * o[k + p * ns];
        }
        for k in 0..ns {
            d[k + p * ns] -= mean;
        }
    }
    let mut emean = 0.0;
    for k in 0..ns {
        emean += w[k] * e[k];
    }
    let de = e.iter().map(|v| v - emean).collect();
    (d, de)
}

/// A Pfaffian stage that always reports [`StageError::Unsupported`] with the stated reason.
#[derive(Debug, Clone)]
pub struct UnsupportedPfaffian {
    label: String,
    reason: String,
}

impl UnsupportedPfaffian {
    /// Stage named `label` that is unsupported because of `reason`.
    pub fn new(label: &str, reason: &str) -> Self {
        Self {
            label: label.to_string(),
            reason: reason.to_string(),
        }
    }
}

impl PfaffianStages for UnsupportedPfaffian {
    fn label(&self) -> String {
        self.label.clone()
    }

    fn provider(&self) -> String {
        "unsupported".to_string()
    }

    fn pfaffian_inverse_batch(
        &mut self,
        _x: &[f64],
        _n: usize,
        _planes: usize,
    ) -> Result<PfInvBatch, StageError> {
        Err(StageError::Unsupported(self.reason.clone()))
    }
}

// ---------------------------------------------------------------------------------------
// Measurement stage B (issue #519): local energy and Slater derivative
// ---------------------------------------------------------------------------------------

/// Timing sink of the routed measurement stage. The runner passes its own [`CTimer`] and the
/// C-order stage records the same section IDs by running the kernels against a fresh internal
/// timer and merging its elapsed counters here, so routing does not change the timing report.
pub trait MeasurementTiming {
    /// Whether the runner's timer records elapsed sections.
    fn enabled(&self) -> bool;
    /// The runner's diagnostic switches (they select the numerical path of the kernels).
    fn diagnostics(&self) -> TimerEnv;
    /// Add a worker timer's elapsed counters into this timer.
    fn merge_elapsed(&mut self, elapsed_ns: &[u64; CTIMER_N]);
}

impl<const ENABLED: bool> MeasurementTiming for CTimer<ENABLED> {
    fn enabled(&self) -> bool {
        ENABLED
    }

    fn diagnostics(&self) -> TimerEnv {
        self.diagnostics
    }

    fn merge_elapsed(&mut self, elapsed_ns: &[u64; CTIMER_N]) {
        if ENABLED {
            for (slot, worker) in self.elapsed_ns.iter_mut().zip(elapsed_ns) {
                *slot = slot.wrapping_add(*worker);
            }
        }
    }
}

/// Inputs of one real, non-FSZ saved-sample measurement. The runner's working Slater tables
/// (already swapped in) hold the sample.
///
/// This is the host contract of milestone 1 (issue #519): the runner passes its
/// `ExpertModeData`/`VmcOptimizationState`, so a device backend that cannot reconstruct them
/// answers [`StageError::Unsupported`]. A flat device-facing layout is a later milestone.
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
}

/// Result of [`MeasurementStages::measure_sample`].
#[derive(Debug, Clone, PartialEq)]
pub struct MeasurementOutput {
    /// Local energy `<phi|H|Psi>/<phi|Psi>`.
    pub local_energy: Complex64,
    /// Slater-parameter derivative block (`2 * n_slater` real/imaginary pairs); empty when the
    /// runner did not request it.
    pub slater_diff: Vec<Complex64>,
}

/// Local energy and Slater-parameter derivative of one real, non-FSZ sample (issue #519).
///
/// A backend that cannot run the stage returns [`StageError::Unsupported`]; the runner reports
/// that as a hard error and never falls back to the inline C-order calls.
pub trait MeasurementStages: Send {
    /// Short label, for example `c-order-cpu`.
    fn label(&self) -> String;
    /// Provider description recorded in the benchmark metadata.
    fn provider(&self) -> String;

    /// Compute the local energy and (when `slater_diff_len > 0`) the Slater-parameter
    /// derivative of one sample. `slater_diff_len` is the number of complex slots the runner
    /// reserves for the derivative (the truncated length of the `SROptO` Slater block).
    fn measure_sample(
        &mut self,
        _input: &mut MeasurementInput<'_>,
        _slater_diff_len: usize,
        _timing: &mut dyn MeasurementTiming,
    ) -> Result<MeasurementOutput, StageError> {
        Err(StageError::Unsupported(format!(
            "{} does not provide the measurement stage",
            self.label()
        )))
    }
}

/// A measurement stage that always reports [`StageError::Unsupported`] with the stated reason
/// (a backend without a device or host measurement implementation).
#[derive(Debug, Clone)]
pub struct UnsupportedMeasurement {
    label: String,
    reason: String,
}

impl UnsupportedMeasurement {
    /// Stage named `label` that is unsupported because of `reason`.
    pub fn new(label: &str, reason: &str) -> Self {
        Self {
            label: label.to_string(),
            reason: reason.to_string(),
        }
    }
}

impl MeasurementStages for UnsupportedMeasurement {
    fn label(&self) -> String {
        self.label.clone()
    }

    fn provider(&self) -> String {
        "unsupported".to_string()
    }

    fn measure_sample(
        &mut self,
        _input: &mut MeasurementInput<'_>,
        _slater_diff_len: usize,
        _timing: &mut dyn MeasurementTiming,
    ) -> Result<MeasurementOutput, StageError> {
        Err(StageError::Unsupported(self.reason.clone()))
    }
}

/// The single backend object: one implementation of every stage trait.
pub struct StageBackend<'a> {
    label: String,
    sr: Box<dyn SrStages + 'a>,
    pfaffian: Box<dyn PfaffianStages + 'a>,
    measurement: Box<dyn MeasurementStages + 'a>,
}

impl<'a> StageBackend<'a> {
    /// Compose a backend labelled `label` from one implementation per stage trait. The
    /// measurement slot defaults to [`UnsupportedMeasurement`]; add it with
    /// [`StageBackend::with_measurement`].
    pub fn new(
        label: &str,
        sr: Box<dyn SrStages + 'a>,
        pfaffian: Box<dyn PfaffianStages + 'a>,
    ) -> Self {
        Self {
            label: label.to_string(),
            sr,
            pfaffian,
            measurement: Box::new(UnsupportedMeasurement::new(
                label,
                "this backend provides no measurement stage",
            )),
        }
    }

    /// tenferro CPU (`native`): SR stages through eager ops, the real, non-FSZ
    /// measurement stage (local energy + Slater derivative) through tensor contractions, and
    /// the Pfaffian stage through a prepared tenferro program of the PfaPack extension
    /// operation ([`crate::tenferro_pfaffian`], issue #613).
    pub fn tenferro_cpu() -> Result<StageBackend<'static>, StageError> {
        let engine = crate::sr_backend::cpu_engine();
        Ok(StageBackend::new(
            "tenferro-cpu",
            Box::new(TenferroSr::with_engine(
                engine.clone(),
                "tenferro cpu".to_string(),
            )),
            Box::new(crate::tenferro_pfaffian::TenferroPfaffian::default()),
        )
        .with_measurement(Box::new(TenferroMeasurement::with_engine(
            engine,
            "tenferro-measurement cpu".to_string(),
        ))))
    }

    /// Replace the Pfaffian stage (for example by a batched engine), relabelled.
    pub fn with_pfaffian(mut self, label: &str, pfaffian: Box<dyn PfaffianStages + 'a>) -> Self {
        self.label = label.to_string();
        self.pfaffian = pfaffian;
        self
    }

    /// Replace the measurement stage (for example by a device stage).
    pub fn with_measurement(mut self, measurement: Box<dyn MeasurementStages + 'a>) -> Self {
        self.measurement = measurement;
        self
    }

    /// Backend label.
    pub fn label(&self) -> String {
        self.label.clone()
    }

    /// Provider description: one entry per stage trait.
    pub fn provider(&self) -> String {
        format!(
            "sr: {}; pfaffian: {}; measurement: {}",
            self.sr.provider(),
            self.pfaffian.provider(),
            self.measurement.provider()
        )
    }

    /// SR stages.
    pub fn sr(&mut self) -> &mut dyn SrStages {
        &mut *self.sr
    }

    /// Batched Pfaffian and inverse stage.
    pub fn pfaffian(&mut self) -> &mut dyn PfaffianStages {
        &mut *self.pfaffian
    }

    /// Local-energy and Slater-derivative measurement stage.
    pub fn measurement(&mut self) -> &mut dyn MeasurementStages {
        &mut *self.measurement
    }
}

impl std::fmt::Debug for StageBackend<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StageBackend")
            .field("label", &self.label)
            .field("provider", &self.provider())
            .finish()
    }
}

// ---------------------------------------------------------------------------------------
// Selection
// ---------------------------------------------------------------------------------------

/// Name used in SR backend errors (SR has no selector: it always runs on tenferro).
pub const SR_BACKEND_NAME: &str = "tenferro SR backend";

/// Startup preflight of the SR backend: open (and cache) the tenferro CPU backend, so that an
/// unavailable backend or an invalid `MVMC_RS_TENFERRO_*` setting is reported as an error
/// before any IO instead of a panic in the first SR step.
///
/// # Errors
///
/// A message that names [`SR_BACKEND_NAME`].
pub fn validate_sr_backend() -> Result<(), String> {
    preflight_stage_backend(SR_BACKEND_NAME)
}

/// Open (and cache) the shared tenferro CPU backend for a selector or setting named `variable`,
/// reporting every failure, including a provider panic, as an error message that names it.
///
/// # Errors
///
/// A message that names `variable`.
pub fn preflight_stage_backend(variable: &str) -> Result<(), String> {
    // Report a panic while opening the backend as an error too, with the panic message and
    // without the default hook's output.
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let opened = std::panic::catch_unwind(|| shared().map(|_| ()));
    std::panic::set_hook(previous);
    match opened {
        Ok(result) => result.map_err(|e| format!("{variable}: {e}")),
        Err(payload) => {
            let text = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_else(|| "backend initialization panicked".to_string());
            Err(format!("{variable}: backend unavailable: {text}"))
        }
    }
}

type Shared = &'static Mutex<StageBackend<'static>>;

/// The tenferro backend is built once per process and shared (a CPU Engine is expensive;
/// eager calls cost tens of microseconds).
static SHARED: Mutex<Option<Shared>> = Mutex::new(None);
fn shared() -> Result<Shared, StageError> {
    let mut registry = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(backend) = *registry {
        return Ok(backend);
    }
    let instance = StageBackend::tenferro_cpu()?;
    let backend: Shared = Box::leak(Box::new(Mutex::new(instance)));
    *registry = Some(backend);
    Ok(backend)
}

/// Handle to the selected backend for one SR solve or one stage call.
pub struct StageHandle {
    backend: MutexGuard<'static, StageBackend<'static>>,
}

impl StageHandle {
    /// The backend object.
    pub fn backend(&mut self) -> &mut StageBackend<'static> {
        &mut self.backend
    }

    /// Shorthand for `backend().sr()`.
    pub fn sr(&mut self) -> &mut dyn SrStages {
        self.backend().sr()
    }
}

/// Acquire the shared production backend (tenferro CPU). An unavailable backend is a hard
/// error.
pub fn acquire() -> StageHandle {
    let backend = shared()
        .unwrap_or_else(|e| panic!("stage backend: {e}"))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    StageHandle { backend }
}

/// Fresh operand version for the constant-operand cache.
pub fn next_operand_version() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Counters of the shared tenferro CPU backend, `None` if it was never built.
pub fn tenferro_stats() -> Option<TenferroStats> {
    let registry = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    let backend = (*registry)?;
    let stats = backend
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .sr()
        .stats();
    stats
}
