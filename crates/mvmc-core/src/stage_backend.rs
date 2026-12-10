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

type CpuEngineHandle = std::sync::Arc<Mutex<crate::engine_resource::EngineResource>>;

// Count stage handles and solve leases separately from the stage mutex. A solve lease may
// span MPI collectives, but it never carries the stage mutex across those collectives.
// Concurrent walkers share the team until the last lease ends.
struct ScopedCpuTeam {
    engine: CpuEngineHandle,
    leases: Mutex<usize>,
    settings: crate::sr_backend::CpuEngineSettings,
}

impl ScopedCpuTeam {
    fn acquire(&self) -> Result<(), StageError> {
        let mut leases = self.leases.lock().unwrap_or_else(|e| e.into_inner());
        if *leases == 0 {
            let fresh = crate::sr_backend::cpu_engine_with_settings(self.settings)?;
            let replacement = std::mem::replace(
                &mut *fresh.lock().unwrap_or_else(|e| e.into_inner()),
                crate::engine_resource::EngineResource::new(Box::new(
                    tenferro_cpu::CpuEngine::serial(),
                )),
            );
            let old = std::mem::replace(
                &mut *self.engine.lock().unwrap_or_else(|e| e.into_inner()),
                replacement,
            );
            drop(old);
        }
        *leases += 1;
        Ok(())
    }

    fn release(&self) {
        let mut leases = self.leases.lock().unwrap_or_else(|e| e.into_inner());
        *leases -= 1;
        if *leases == 0 {
            let old = std::mem::replace(
                &mut *self.engine.lock().unwrap_or_else(|e| e.into_inner()),
                crate::engine_resource::EngineResource::new(Box::new(
                    tenferro_cpu::CpuEngine::serial(),
                )),
            );
            drop(old);
        }
    }
}

pub(crate) struct CpuTeamLease(std::sync::Arc<ScopedCpuTeam>);

impl Drop for CpuTeamLease {
    fn drop(&mut self) {
        self.0.release();
    }
}

/// The single backend object: one implementation of every stage trait.
pub struct StageBackend<'a> {
    label: String,
    sr: Box<dyn SrStages + 'a>,
    pfaffian: Box<dyn PfaffianStages + 'a>,
    measurement: Box<dyn MeasurementStages + 'a>,
    transient_cpu: Option<std::sync::Arc<ScopedCpuTeam>>,
    probe_cpu: Option<CpuEngineHandle>,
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
            transient_cpu: None,
            probe_cpu: None,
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
        Self::tenferro_cpu_with_transient(false)
    }

    fn tenferro_cpu_with_transient(transient: bool) -> Result<StageBackend<'static>, StageError> {
        let settings = crate::sr_backend::cpu_engine_settings()?;
        let engine = crate::sr_backend::cpu_engine_with_settings(settings)?;
        let mut backend = StageBackend::new(
            "tenferro-cpu",
            Box::new(TenferroSr::with_engine(
                engine.clone(),
                "tenferro cpu".to_string(),
            )),
            Box::new(crate::tenferro_pfaffian::TenferroPfaffian::new_cpu()?),
        )
        .with_measurement(Box::new(TenferroMeasurement::with_engine(
            engine.clone(),
            "tenferro-measurement cpu".to_string(),
        )));
        if !transient {
            backend.probe_cpu = Some(engine.clone());
        }
        if transient {
            let old = std::mem::replace(
                &mut *engine.lock().unwrap_or_else(|e| e.into_inner()),
                crate::engine_resource::EngineResource::new(Box::new(
                    tenferro_cpu::CpuEngine::serial(),
                )),
            );
            drop(old);
            backend.transient_cpu = Some(std::sync::Arc::new(ScopedCpuTeam {
                engine,
                leases: Mutex::new(0),
                settings,
            }));
        }
        Ok(backend)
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
static PROBE_CPU_ENGINE: std::sync::OnceLock<CpuEngineHandle> = std::sync::OnceLock::new();
#[cfg(test)]
static PROBE_CPU_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PROBE_ATTEMPTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PROBE_SUCCESSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PROBE_BUSY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PROBE_UNAVAILABLE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PROBE_PARTICIPANTS: std::sync::OnceLock<
    Mutex<std::collections::HashSet<std::thread::ThreadId>>,
> = std::sync::OnceLock::new();

fn probe_profile() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("MVMC_EXPERIMENT_SHARED_CPU_TEAM_PROFILE").as_deref() == Ok("1")
    })
}

#[doc(hidden)]
pub fn probe_cpu_snapshot() -> (usize, usize, usize, usize, usize) {
    use std::sync::atomic::Ordering;
    let participants = PROBE_PARTICIPANTS
        .get()
        .map_or(0, |ids| ids.lock().unwrap().len());
    (
        PROBE_ATTEMPTS.load(Ordering::Relaxed),
        PROBE_SUCCESSES.load(Ordering::Relaxed),
        PROBE_BUSY.load(Ordering::Relaxed),
        PROBE_UNAVAILABLE.load(Ordering::Relaxed),
        participants,
    )
}

#[derive(Clone, Copy)]
pub(crate) enum ProbeCpuDispatch {
    Complete,
    Unavailable,
    Busy,
}

fn probe_outcome(outcome: ProbeCpuDispatch, profile: bool) -> ProbeCpuDispatch {
    if profile {
        let counter = match outcome {
            ProbeCpuDispatch::Complete => &PROBE_SUCCESSES,
            ProbeCpuDispatch::Busy => &PROBE_BUSY,
            ProbeCpuDispatch::Unavailable => &PROBE_UNAVAILABLE,
        };
        counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    outcome
}

pub(crate) fn try_probe_cpu_blocks(blocks: usize, body: impl Fn(usize) + Sync) -> ProbeCpuDispatch {
    let profile = probe_profile();
    if profile {
        PROBE_ATTEMPTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let Some(engine) = PROBE_CPU_ENGINE.get() else {
        return probe_outcome(ProbeCpuDispatch::Unavailable, profile);
    };
    let mut engine = match engine.try_lock() {
        Ok(engine) => engine,
        Err(std::sync::TryLockError::WouldBlock | std::sync::TryLockError::Poisoned(_)) => {
            return probe_outcome(ProbeCpuDispatch::Busy, profile);
        }
    };
    let outcome = tenferro_cpu::with_cpu_engine(&mut ***engine, |cpu| {
        if !cpu.has_team() {
            return ProbeCpuDispatch::Unavailable;
        }
        // `with_exec` runs the blocks as an Engine operation: a panic marks the
        // Engine broken, and a broken Engine refuses the call without running it.
        let dispatched = cpu.with_exec(|exec| {
            exec.token()
                .for_ranges(blocks, std::num::NonZeroUsize::MIN, |range| {
                    if profile {
                        PROBE_PARTICIPANTS
                            .get_or_init(|| Mutex::new(std::collections::HashSet::new()))
                            .lock()
                            .unwrap()
                            .insert(std::thread::current().id());
                    }
                    for block in range {
                        body(block);
                    }
                });
        });
        if dispatched.is_err() {
            return ProbeCpuDispatch::Busy;
        }
        #[cfg(test)]
        PROBE_CPU_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ProbeCpuDispatch::Complete
    })
    .unwrap_or(ProbeCpuDispatch::Unavailable);
    probe_outcome(outcome, profile)
}

fn scoped_cpu_team() -> Result<bool, StageError> {
    const VARIABLE: &str = "MVMC_RS_TENFERRO_TEAM_LIFETIME";
    match std::env::var(VARIABLE) {
        Ok(value) if value == "held" => Ok(false),
        Ok(value) if value == "stage" => Ok(true),
        Ok(_) => Err(StageError::Failed(format!(
            "{VARIABLE} must be held or stage"
        ))),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(error) => Err(StageError::Failed(format!("{VARIABLE}: {error}"))),
    }
}

fn shared() -> Result<Shared, StageError> {
    let mut registry = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(backend) = *registry {
        return Ok(backend);
    }
    let instance = StageBackend::tenferro_cpu_with_transient(scoped_cpu_team()?)?;
    if let Some(engine) = &instance.probe_cpu {
        let _ = PROBE_CPU_ENGINE.set(engine.clone());
    }
    let backend: Shared = Box::leak(Box::new(Mutex::new(instance)));
    *registry = Some(backend);
    Ok(backend)
}

/// Handle to the selected backend for one SR solve or one stage call.
pub struct StageHandle {
    backend: MutexGuard<'static, StageBackend<'static>>,
    // Keep the acquired team independent of later replacement of the stage object.
    _team: Option<CpuTeamLease>,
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
    let team = backend.transient_cpu.as_ref().map(|team| {
        team.acquire()
            .unwrap_or_else(|e| panic!("stage backend: {e}"));
        CpuTeamLease(team.clone())
    });
    StageHandle {
        backend,
        _team: team,
    }
}

// The returned guard owns only a team lease, not a stage mutex guard.
pub(crate) fn retain_cpu_team() -> Result<Option<CpuTeamLease>, StageError> {
    let stage = shared()?;
    let stage = stage.lock().unwrap_or_else(|e| e.into_inner());
    let Some(team) = &stage.transient_cpu else {
        return Ok(None);
    };
    team.acquire()?;
    Ok(Some(CpuTeamLease(team.clone())))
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

#[cfg(test)]
mod transient_probe_tests {
    use super::*;

    #[test]
    fn shared_cpu_team_probe_dispatches_fixed_blocks_and_falls_back_when_busy() {
        if std::env::var("MVMC_SHARED_TEAM_TEST_CHILD").as_deref() != Ok("1") {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "stage_backend::transient_probe_tests::shared_cpu_team_probe_dispatches_fixed_blocks_and_falls_back_when_busy",
                ])
                .env("MVMC_SHARED_TEAM_TEST_CHILD", "1")
                .env("MVMC_EXPERIMENT_SHARED_CPU_TEAM", "1")
                .env("MVMC_EXPERIMENT_SHARED_CPU_TEAM_PROFILE", "1")
                .env("MVMC_RS_TENFERRO_TEAM_LIFETIME", "held")
                .env("MVMC_RS_TENFERRO_THREADS", "4")
                .env("MVMC_RS_INNER_THREADS", "4")
                .env("MVMC_RS_INNER_THRESHOLD", "1")
                .spawn()
                .unwrap();
            let start = std::time::Instant::now();
            loop {
                if let Some(status) = child.try_wait().unwrap() {
                    assert!(status.success());
                    return;
                }
                if start.elapsed() >= std::time::Duration::from_secs(30) {
                    child.kill().unwrap();
                    child.wait().unwrap();
                    panic!("shared team probe did not complete");
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
        assert!(matches!(
            try_probe_cpu_blocks(4, |_| panic!("unavailable team cannot execute")),
            ProbeCpuDispatch::Unavailable
        ));
        let mut initial = [0usize; 32];
        let rayon_entries = std::sync::atomic::AtomicUsize::new(0);
        crate::threading::for_each_mut(&mut initial, 1, |i, value| {
            if rayon::current_thread_index().is_some() {
                rayon_entries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            *value = i + 1;
        });
        assert!(rayon_entries.load(std::sync::atomic::Ordering::Relaxed) > 0);
        assert!(initial.iter().enumerate().all(|(i, value)| *value == i + 1));
        shared().unwrap();
        let mut values = [0usize; 64];
        let before = PROBE_CPU_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        crate::threading::for_each_mut(&mut values, 1, |i, value| *value = i + 1);
        assert_eq!(
            PROBE_CPU_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            before + 1
        );
        assert!(values.iter().enumerate().all(|(i, value)| *value == i + 1));
        let participants = Mutex::new(std::collections::HashSet::new());
        assert!(matches!(
            try_probe_cpu_blocks(4, |_| {
                participants
                    .lock()
                    .unwrap()
                    .insert(std::thread::current().id());
                std::thread::sleep(std::time::Duration::from_millis(2));
            }),
            ProbeCpuDispatch::Complete
        ));
        assert!(participants.lock().unwrap().len() >= 2);
        let before_nested = PROBE_CPU_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        crate::threading::for_each_mut(&mut values, 1, |i, value| {
            let mut nested = [0usize; 4];
            crate::threading::for_each_mut(&mut nested, 1, |j, entry| *entry = i + j);
            assert_eq!(nested, [i, i + 1, i + 2, i + 3]);
            *value = i;
        });
        assert_eq!(
            PROBE_CPU_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            before_nested + 1
        );
        let before_bounded = PROBE_CPU_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        crate::threading::install(|| {
            crate::threading::with_qp_region_team(2, usize::MAX, || {
                assert_eq!(spindle::max_num_threads(), 2);
                crate::threading::for_each_mut(&mut values, 1, |i, value| *value = i + 3);
            });
        });
        assert_eq!(
            PROBE_CPU_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            before_bounded,
            "a bounded saved-sample team must not enter the separate CPU Engine team"
        );
        assert!(values.iter().enumerate().all(|(i, value)| *value == i + 3));
        let engine = PROBE_CPU_ENGINE.get().unwrap();
        let _busy = engine.lock().unwrap();
        assert!(matches!(
            try_probe_cpu_blocks(4, |_| panic!("busy engine must fall back")),
            ProbeCpuDispatch::Busy
        ));
        let before_busy = PROBE_CPU_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let caller = std::thread::current().id();
        crate::threading::for_each_mut(&mut values, 1, |i, value| {
            assert_eq!(std::thread::current().id(), caller);
            *value = i * 2;
        });
        assert_eq!(
            PROBE_CPU_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            before_busy
        );
        assert!(values.iter().enumerate().all(|(i, value)| *value == i * 2));
        let (attempts, successes, busy, unavailable, participants) = probe_cpu_snapshot();
        assert_eq!(attempts, successes + busy + unavailable);
        assert!(successes > 0 && busy >= 2 && unavailable >= 1 && participants >= 2);
    }

    #[test]
    fn invalid_team_lifetime_is_rejected() {
        if std::env::var("MVMC_TEAM_INVALID_CHILD").as_deref() != Ok("1") {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "stage_backend::transient_probe_tests::invalid_team_lifetime_is_rejected",
                ])
                .env("MVMC_TEAM_INVALID_CHILD", "1")
                .env("MVMC_RS_TENFERRO_TEAM_LIFETIME", "invalid")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let error = match shared() {
            Ok(_) => panic!("invalid team lifetime accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("MVMC_RS_TENFERRO_TEAM_LIFETIME"));
    }

    fn threads(backend: &mut StageBackend<'_>) -> usize {
        let mut engine = backend
            .transient_cpu
            .as_ref()
            .unwrap()
            .engine
            .lock()
            .unwrap();
        tenferro_cpu::with_cpu_engine(&mut ***engine, |cpu| cpu.num_threads()).unwrap()
    }

    #[test]
    fn transient_stage_releases_and_reacquires_team() {
        if std::env::var("MVMC_TRANSIENT_TEST_CHILD").as_deref() != Ok("1") {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "stage_backend::transient_probe_tests::transient_stage_releases_and_reacquires_team",
                ])
                .env("MVMC_TRANSIENT_TEST_CHILD", "1")
                .env("MVMC_RS_TENFERRO_TEAM_LIFETIME", "stage")
                .env("MVMC_RS_TENFERRO_THREADS", "2")
                .spawn()
                .unwrap();
            let start = std::time::Instant::now();
            loop {
                if let Some(status) = child.try_wait().unwrap() {
                    assert!(status.success());
                    break;
                }
                if start.elapsed() >= std::time::Duration::from_secs(30) {
                    child.kill().unwrap();
                    child.wait().unwrap();
                    panic!("concurrent team leases did not complete");
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            return;
        }
        assert_eq!(
            std::env::var("MVMC_RS_TENFERRO_TEAM_LIFETIME").as_deref(),
            Ok("stage")
        );
        assert_eq!(
            std::env::var("MVMC_RS_TENFERRO_THREADS").as_deref(),
            Ok("2")
        );
        assert!(StageBackend::tenferro_cpu()
            .unwrap()
            .transient_cpu
            .is_none());
        let registered = shared().unwrap();
        assert_eq!(threads(&mut registered.lock().unwrap()), 1);
        // Reacquisition uses the validated startup settings, not later environment changes.
        std::env::set_var("MVMC_RS_TENFERRO_THREADS", "1");
        let lease = retain_cpu_team().unwrap().unwrap();
        let second_lease = retain_cpu_team().unwrap().unwrap();
        assert_eq!(threads(&mut registered.lock().unwrap()), 2);
        {
            let mut handle = acquire();
            assert_eq!(threads(handle.backend()), 2);
        }
        assert_eq!(threads(&mut registered.lock().unwrap()), 2);
        drop(lease);
        assert_eq!(threads(&mut registered.lock().unwrap()), 2);
        drop(second_lease);
        assert_eq!(threads(&mut registered.lock().unwrap()), 1);
        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..8 {
                        let lease = retain_cpu_team().unwrap().unwrap();
                        barrier.wait();
                        let mut handle = acquire();
                        assert_eq!(threads(handle.backend()), 2);
                        drop(handle);
                        barrier.wait();
                        drop(lease);
                    }
                });
            }
        });
        assert_eq!(threads(&mut registered.lock().unwrap()), 1);
        for _ in 0..2 {
            let mut handle = acquire();
            assert_eq!(threads(handle.backend()), 2);
            drop(handle);
            assert_eq!(threads(&mut registered.lock().unwrap()), 1);
        }
        let samples = crate::sr_backend::CgSamples {
            real: &[1.0, 2.0, 3.0, 4.0],
            imag: &[],
            components: 2,
            samples: 2,
            version: 42,
        };
        for _ in 0..3 {
            let mut handle = acquire();
            let mut z = [0.0; 2];
            handle
                .sr()
                .cg_local_product(&samples, &[5.0, 6.0], &mut z)
                .unwrap();
            assert!((z[0] - 134.0).abs() < 1e-12);
            assert!((z[1] - 190.0).abs() < 1e-12);
        }
        let stats = tenferro_stats().unwrap();
        assert_eq!(stats.cg_products, 3);
        assert_eq!(stats.cg_uploads, 1);
        let panic = std::panic::catch_unwind(|| {
            let _handle = acquire();
            panic!("exercise cleanup");
        });
        assert!(panic.is_err());
        assert_eq!(
            threads(&mut registered.lock().unwrap_or_else(|e| e.into_inner())),
            1
        );
        let mut handle = acquire();
        assert_eq!(threads(handle.backend()), 2);
        let mut original = std::mem::replace(
            handle.backend(),
            StageBackend::new(
                "placeholder",
                Box::new(crate::sr_backend::UnsupportedSr),
                Box::new(UnsupportedPfaffian::new("placeholder", "test")),
            ),
        );
        drop(handle);
        assert_eq!(threads(&mut original), 1);
    }
}
