//! Top-level entry points.
//!
//! Port targets:
//! * `vmc_para_opt.jl` -> `vmc_para_opt`
//! * `vmc_phys_cal.jl` -> `vmc_phys_cal`
//! * `run_para_opt_from_namelist.jl` -> `run_para_opt_from_namelist`
//! * `initial_params.jl` -> `read_initial_def`
//!
//! Preserve the deterministic initialization phase order documented in
//! `run_para_opt_from_namelist.jl:65-100`:
//!     init_gen_rand -> InitParameter -> ReadInitParameter
//!         -> ReadInputParameters -> SyncModifiedParameter -> InitQPWeight.

#[cfg(test)]
use std::fs;
use std::path::{Path, PathBuf};

#[cfg(test)]
use mvmc_expert_parsers::parse_expert_mode_files;
use mvmc_expert_parsers::utils::parameter_init::{init_parameter, n_slater};
use mvmc_expert_parsers::utils::qp_weight::init_qp_weight;
use mvmc_expert_parsers::utils::read_input_parameters::apply_input_parameters;
#[cfg(test)]
use mvmc_expert_parsers::utils::read_input_parameters::read_input_parameters;
use mvmc_expert_parsers::ExpertModeData;
use num_complex::Complex64;
use sfmt19937::Sfmt19937Rng;

use crate::average::{weight_average_sr_opt, weight_average_sr_opt_real, weight_average_we};
use crate::c_timer::{CTimer, TimerEnv};
use crate::counter::reduce_counter;
use crate::initial_params::{read_initial_def, read_opt_para_file};
use crate::io::{output_data, output_opt_data, store_opt_data};
use crate::measurement_batch::SlotStatus;
use crate::observables::clear_phys_quantity;
use crate::reducer::{Reducer, ReducerAsDyn, SingleProcessReducer};
use crate::slater_update::{update_slater_elm, update_slater_elm_fsz};
use crate::state::{SROptData, SrStorage, ThreadedPfaPackWorkspace, VmcOptimizationState};
use crate::sync::sync_modified_parameter as sync_modified;
use crate::sync::sync_modified_parameter_local as sync_modified_parameter;

mod lanczos_accounting;
mod optimization_callback;

/// The production real, non-FSZ normal-mode sampler of one chain (`VMCMakeSample`): the C-order
/// driver [`vmc_make_sample_real_repair_timed`](crate::sampling::driver::vmc_make_sample_real_repair_timed),
/// inside the QP region team when the reducer is thread-safe. `repair` is the PhysCal run's
/// sampler repair (#743), and off for optimization.
fn sample_real_c_order<const TIMED: bool>(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    rng: &mut Sfmt19937Rng,
    timer: &mut CTimer<TIMED>,
    reducer: &dyn Reducer,
    repair: &mut crate::sampling::repair::SamplerRepair,
) -> Result<crate::sampling::SampleStats, String> {
    use crate::sampling::driver::vmc_make_sample_real_repair_timed;
    let result = if let Some(shared) = reducer.host_thread_safe() {
        let width = state.slater_matrix.pf_m_real.len();
        let cost = crate::pfaffian::pfaffian_qp_cost_ns(state.slater_matrix.inv_m_real.n_size());
        crate::threading::with_qp_region_team(width, cost, || {
            vmc_make_sample_real_repair_timed(data, state, rng, timer, shared, repair)
        })
    } else {
        vmc_make_sample_real_repair_timed(data, state, rng, timer, reducer, repair)
    };
    result.map_err(|error| format!("failed: {error}"))
}

#[cfg(all(test, feature = "mpi"))]
mod mpi_runtime_tests;

// Every rank must reach this boundary even when its local operation failed.
pub(crate) fn collective_result<T, R: Reducer + ?Sized>(
    result: Result<T, String>,
    reducer: &R,
    operation: &str,
) -> Result<T, String> {
    let failed = reducer.any_failure(result.is_err());
    agreed_result(result, failed, operation)
}

fn agreed_result<T>(result: Result<T, String>, failed: bool, operation: &str) -> Result<T, String> {
    if failed {
        return Err(result
            .err()
            .unwrap_or_else(|| format!("{operation} failed on another MPI rank")));
    }
    result
}

/// Agree on loop control in the same reduction as local validation. A rank
/// leaving the loop early would enter the output agreement during sampling.
fn agree_optimization_schedule<R: Reducer + ?Sized>(
    validation: Result<bool, String>,
    skip_sr: bool,
    nsteps: i64,
    reducer: &R,
) -> Result<bool, String> {
    let mut status = [0_i64; 3 + 2 * 4];
    status[0] = i64::from(validation.is_err());
    status[1] = i64::from(skip_sr);
    status[2] = i64::from(!skip_sr);
    // Split the count into four 16-bit pieces. Even the sum of squares
    // fits i64 for i32::MAX MPI ranks. Keep the same shape on local error.
    for (index, pair) in status[3..].as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let part = (nsteps >> (16 * index)) & 0xffff;
        *pair = [part, part * part];
    }
    reducer.allreduce_sum_i64(&mut status);
    let [failed, skip, run, ..] = status;
    let all_complex = agreed_result(validation, failed != 0, "optimization validation")?;
    if skip != 0 && run != 0 {
        return Err("skip_sr must be the same on every optimization rank".into());
    }
    // Each piece has zero variance iff all ranks supplied the same value.
    // Comparing each local value with the mean could let one rank proceed.
    let ranks = i128::from(skip + run);
    for &[sum, sum_squares] in status[3..].as_chunks::<2>().0 {
        if i128::from(sum).pow(2) != ranks * i128::from(sum_squares) {
            return Err("nsteps must be the same on every optimization rank".into());
        }
    }
    Ok(all_complex)
}

/// C-compatible parser default when `RndSeed` is omitted. Zero is a
/// valid seed, and negative ModPara seeds request the current Unix time.
pub const FALLBACK_SEED: i64 = 11272;

/// Actual optimization walker immediately before its SR contribution is added.
/// Values are local, unaveraged and borrowed; this is not a sampler replay.
pub struct OptimizationMeasurementView<'a> {
    /// Current parameters and ordered input descriptors.
    pub data: &'a ExpertModeData,
    /// Actual walker matrix scratch and derivative vector before accumulation.
    pub state: &'a VmcOptimizationState,
    /// Zero-based saved configuration index within the current frame.
    pub sample: usize,
    /// Actual projected Pfaffian overlap.
    pub overlap: Complex64,
    /// Actual Hamiltonian evaluation used in the following accumulation.
    pub local_energy: Complex64,
    /// Actual unaveraged walker weight.
    pub weight: f64,
}

/// Read-only observation of overlap, energy, Pfaffians and `state.sr_opt.sr_opt_o`.
pub trait OptimizationMeasurementObserver {
    /// Borrow the production values without changing state or consuming RNG.
    fn measured(&self, view: OptimizationMeasurementView<'_>);
}

thread_local! {
    static OPTIMIZATION_MEASUREMENT_OBSERVER: std::cell::RefCell<Option<std::rc::Rc<dyn OptimizationMeasurementObserver>>> = const { std::cell::RefCell::new(None) };
}

/// Calling-thread scope; nested installations fail without replacing the owner.
pub struct OptimizationMeasurementObserverGuard {
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

/// Install on the calling thread; disabled observation allocates no buffers.
pub fn install_optimization_measurement_observer(
    observer: std::rc::Rc<dyn OptimizationMeasurementObserver>,
) -> Result<OptimizationMeasurementObserverGuard, &'static str> {
    OPTIMIZATION_MEASUREMENT_OBSERVER.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_some() {
            return Err("Optimization measurement observer already active on this thread");
        }
        *slot = Some(observer);
        Ok(OptimizationMeasurementObserverGuard {
            _thread_bound: std::marker::PhantomData,
        })
    })
}

impl Drop for OptimizationMeasurementObserverGuard {
    fn drop(&mut self) {
        OPTIMIZATION_MEASUREMENT_OBSERVER.with(|slot| *slot.borrow_mut() = None);
    }
}

fn observe_optimization_measurement(view: OptimizationMeasurementView<'_>) {
    if view.data.modpara.vmc_calc_mode != 0 {
        return;
    }
    OPTIMIZATION_MEASUREMENT_OBSERVER.with(|slot| {
        // No allocation/copy when disabled. Release TLS borrow before callback.
        let observer = slot.borrow().clone();
        if let Some(observer) = observer {
            observer.measured(view);
        }
    });
}

/// Borrowed local PhysCal accumulation immediately before Green normalization.
/// This is not a globally reduced mean; MPI callers observe each rank separately.
pub struct PhysCalGreenView<'a> {
    /// Actual fixed-parameter input, including the ordered Green descriptors.
    pub data: &'a ExpertModeData,
    /// Zero-based completed measurement-frame index.
    pub sample: usize,
    /// Whether the General/FSZ measurement path was used.
    pub use_fsz: bool,
    /// Actual local accumulated correlation-sampling weight before averaging.
    pub weight: Complex64,
    /// Raw ordered one-body sums, before division by the weight.
    pub one_body: &'a [Complex64],
    /// Raw factored two-body sums, in descriptor order.
    pub factored_two_body: &'a [Complex64],
    /// Raw direct two-body sums, in descriptor order.
    pub direct_two_body: &'a [Complex64],
}

/// Read-only diagnostic observation of the actual production accumulation.
pub trait PhysCalGreenObserver {
    /// Actual initialization boundary; diagnostic only, with a borrowed RNG.
    /// Fixed-loaded/overlaid/synchronized precede seeding; initialized-clone
    /// describes the real initialization scratch copy, not the fixed parameters.
    fn lifecycle(
        &self,
        _stage: &'static str,
        _data: &ExpertModeData,
        _rng: Option<&Sfmt19937Rng>,
        _n_para_consumed: Option<usize>,
    ) {
    }
    /// Actual saved chain and nonconsuming RNG immediately after sampling,
    /// before measurement changes matrix/configuration scratch. No replay.
    fn sample_completed(
        &self,
        _data: &ExpertModeData,
        _sample: usize,
        _state: &VmcOptimizationState,
        _rng: &Sfmt19937Rng,
    ) {
    }
    /// Observe the borrowed actual buffers without mutating runner state or RNG.
    fn accumulated(&self, view: PhysCalGreenView<'_>);
}

thread_local! {
    static PHYSCAL_GREEN_OBSERVER: std::cell::RefCell<Option<std::rc::Rc<dyn PhysCalGreenObserver>>> = const { std::cell::RefCell::new(None) };
    static PHYSCAL_GREEN_SAMPLE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Thread-bound scope; dropping it also clears observation during unwinding.
pub struct PhysCalGreenObserverGuard {
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

/// Install an observer on the calling thread. Nested scopes are rejected.
/// Disabled observation does not allocate or copy numerical buffers.
pub fn install_physcal_green_observer(
    observer: std::rc::Rc<dyn PhysCalGreenObserver>,
) -> Result<PhysCalGreenObserverGuard, &'static str> {
    PHYSCAL_GREEN_OBSERVER.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_some() {
            return Err("PhysCal Green observer already active on this thread");
        }
        *slot = Some(observer);
        Ok(PhysCalGreenObserverGuard {
            _thread_bound: std::marker::PhantomData,
        })
    })
}

impl Drop for PhysCalGreenObserverGuard {
    fn drop(&mut self) {
        PHYSCAL_GREEN_OBSERVER.with(|slot| *slot.borrow_mut() = None);
    }
}

fn with_physcal_green_sample<T>(sample: usize, operation: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PHYSCAL_GREEN_SAMPLE.with(|slot| slot.set(self.0));
        }
    }
    let _restore = Restore(PHYSCAL_GREEN_SAMPLE.with(|slot| slot.replace(Some(sample))));
    operation()
}

fn observe_physcal_lifecycle(
    stage: &'static str,
    data: &ExpertModeData,
    rng: Option<&Sfmt19937Rng>,
    n_para_consumed: Option<usize>,
) {
    PHYSCAL_GREEN_OBSERVER.with(|slot| {
        let observer = slot.borrow().clone();
        if let Some(observer) = observer {
            observer.lifecycle(stage, data, rng, n_para_consumed);
        }
    });
}

fn scale_physcal_lanczos(value: &mut Complex64, inverse_weight: Complex64, all_complex: bool) {
    if all_complex {
        *value *= inverse_weight;
    } else {
        // C uses a double array; the complex shadow has no imaginary observable.
        *value = Complex64::new(value.re * inverse_weight.re, 0.0);
    }
}

fn warn_twist_lattice_dimensions(data: &ExpertModeData, reducer: &(impl Reducer + ?Sized)) {
    if reducer.rank() == 0 {
        if let Some(warning) = data.twist_lattice_warning() {
            eprintln!("{warning}");
        }
    }
}

fn normalize_physcal_green(state: &mut VmcOptimizationState, use_fsz: bool, all_complex: bool) {
    if state.energy.wc.re != 0.0 {
        let inverse = crate::c_complex::divide(Complex64::new(1.0, 0.0), state.energy.wc);
        if let Some(phys) = state.phys_quantities.as_mut() {
            for values in [
                &mut phys.phys_lanczos_qqqq,
                &mut phys.phys_lanczos_qcisajsq,
                &mut phys.phys_lanczos_qcisajscktaltq,
                &mut phys.phys_lanczos_qcisajscktaltq_dc,
            ] {
                for value in values {
                    scale_physcal_lanczos(value, inverse, all_complex);
                }
            }
            if !use_fsz {
                for values in [
                    &mut phys.phys_cis_ajs,
                    &mut phys.phys_cis_ajs_ckt_alt,
                    &mut phys.phys_cis_ajs_ckt_alt_dc,
                    &mut phys.phys_n_body_g,
                    &mut phys.phys_twist,
                ] {
                    for value in values {
                        *value *= inverse;
                    }
                }
            }
        }
    }
    if use_fsz {
        crate::observables::weight_average_green_func_fsz(state);
    }
}

#[cfg(test)]
mod backflow_tests;
#[cfg(test)]
mod reweight_tests;
#[cfg(test)]
mod support_audit_tests;

#[cfg(test)]
mod physcal_normalization_literal_tests;

fn observe_physcal_green(data: &ExpertModeData, state: &VmcOptimizationState, use_fsz: bool) {
    if data.modpara.vmc_calc_mode != 1 {
        return;
    }
    let Some(sample) = PHYSCAL_GREEN_SAMPLE.with(std::cell::Cell::get) else {
        return;
    };
    PHYSCAL_GREEN_OBSERVER.with(|slot| {
        // Clone only the observer handle, never the numerical data. Release the
        // TLS borrow before invoking user diagnostics so nested installs reject cleanly.
        let observer = slot.borrow().clone();
        if let (Some(observer), Some(phys)) = (observer, state.phys_quantities.as_ref()) {
            observer.accumulated(PhysCalGreenView {
                data,
                sample,
                use_fsz,
                weight: state.energy.wc,
                one_body: &phys.phys_cis_ajs,
                factored_two_body: &phys.phys_cis_ajs_ckt_alt,
                direct_two_body: &phys.phys_cis_ajs_ckt_alt_dc,
            });
        }
    });
}

/// Per-step callback; errors propagate to the caller like Julia exceptions.
/// Arguments are zero-based step, post-sync parameters, measured energy and status.
/// On distributed runs, apply identical coefficient updates to all ranks
/// sampling the same chain. The runner does not broadcast callback edits.
/// Changes to sampling and SR controls, optimization flags or component
/// layout are reported to every rank before the next step.
pub type StepCallback<'a> =
    dyn FnMut(usize, &mut ExpertModeData, Complex64, i32) -> Result<(), String> + 'a;

/// Per-sample PhysCal callback.
///
/// The callback receives the zero-based sample index, the fixed parameter data,
/// the post-average total energy, and a zero status. PhysCal invokes it on
/// every rank after that sample's reductions and output have completed. The
/// data is shared read-only so observation cannot change the fixed parameters,
/// QP weights, RNG trajectory, or subsequent output.
pub type PhysCalCallback<'a> =
    dyn FnMut(usize, &ExpertModeData, Complex64, i32) -> Result<(), String> + 'a;

/// Fixed-parameter PhysCal preparation, before the sampling loop owns the
/// internal initialization and QP-weight setup.
#[derive(Debug)]
pub struct PhysCalPreparation {
    /// Parsed and overlaid Expert data.
    pub data: ExpertModeData,
    /// RNG positioned immediately before PhysCal's internal initialization.
    pub rng: Sfmt19937Rng,
    /// Number of fixed parameter slots consumed by the record.
    pub n_para_consumed: usize,
    /// Optional per-rank directory for sampler logs in MultiDef runs.
    pub drift_dir: Option<std::path::PathBuf>,
    /// C `-b` (`FlagBinary`): write `_varbin_` files instead of `_var_` text files.
    pub binary_output: bool,
    /// True when the C `InitParameter` draw block was already consumed by
    /// preparation (the no-parameter-file path), so the driver must not draw again.
    pub initialization_consumed: bool,
}

/// Result of a serial PhysCal core run.
#[derive(Debug)]
pub struct PhysCalResult {
    /// Fixed parameters after the measurement loop; unchanged from loading.
    pub data: ExpertModeData,
    /// Sampling and observable state.
    pub state: VmcOptimizationState,
    /// Actual rank-local RNG after initialization and every completed sample.
    /// Observing this owned state does not advance the runner's sampling stream.
    pub final_rng: Sfmt19937Rng,
    /// Number of measurement iterations completed.
    pub iterations: usize,
}

/// Parsed Expert definitions shared by CLI validation, communicator selection and execution.
pub struct ExpertInput {
    data: ExpertModeData,
    namelist_path: std::path::PathBuf,
    enable_opt_trans: bool,
    parse_ns: u64,
}

impl ExpertInput {
    /// Read the definitions with OptTrans enabled when the namelist declares it.
    pub fn parse_namelist(path: impl AsRef<Path>) -> Result<Self, String> {
        Self::parse_selection(path.as_ref(), None)
    }

    /// Read the definitions once, retaining the base path for later parameter loads.
    pub fn parse(path: impl AsRef<Path>, enable_opt_trans: bool) -> Result<Self, String> {
        Self::parse_selection(path.as_ref(), Some(enable_opt_trans))
    }

    // The namelist-only API reads OptTrans when declared. An explicit -o
    // also selects it in the absence of an OptTrans file.
    fn parse_selection(path: &Path, selection: Option<bool>) -> Result<Self, String> {
        let namelist_path = path.to_owned();
        let start = TimerEnv::from_env().enabled().then(std::time::Instant::now);
        let data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
            &namelist_path,
            selection.unwrap_or(true),
        )
        .map_err(|error| error.to_string())?;
        let enable_opt_trans = selection.unwrap_or_else(|| data.count_opt_trans_parameters() > 0);
        // C checks FlagOptTrans independently of the number of parameter
        // rows. An explicit -o must not bypass these guards via a missing file.
        if enable_opt_trans {
            if data.modpara.grand_canonical {
                return Err("NGrandCanonical=1 excludes OptTrans (-o)".into());
            }
            if data.backflow.is_some() && data.i_flg_orbital_general == 0 {
                return Err("normal BackFlow excludes OptTrans (-o)".into());
            }
            if data.i_flg_orbital_general != 0 && data.modpara.lanczos_mode != 0 {
                return Err("FSZ Lanczos excludes OptTrans (-o)".into());
            }
        }
        let parse_ns = start.map_or(0, |time| time.elapsed().as_nanos() as u64);
        Ok(Self {
            data,
            namelist_path,
            enable_opt_trans,
            parse_ns,
        })
    }

    /// Select the C BackFlow diagnostic path and report its effective selection.
    pub fn configure_backflow_path(&mut self, force: bool) -> Option<String> {
        let bf = self.data.backflow.as_mut()?;
        if self.data.i_flg_orbital_general != 0 {
            return None;
        }
        bf.force_canonical_nonfsz = force;
        let (mode, reason) = crate::backflow::path_selection(&self.data);
        let path = if mode == crate::backflow::Evaluation::Skew {
            "canonical"
        } else {
            "legacy"
        };
        Some(format!(
            "BackFlow non-FSZ path: {path} (reason={reason}, force_canonical={}, APFlag={})",
            i32::from(force),
            i32::from(self.data.modpara.nmp_trans < 0)
        ))
    }

    /// Hand the parsed data and its source path to a resident backend for initialization.
    pub fn into_parts(self) -> (ExpertModeData, std::path::PathBuf) {
        (self.data, self.namelist_path)
    }

    /// Set the base seed before a resident backend consumes the parsed input.
    #[must_use]
    pub fn with_seed(mut self, seed: u32) -> Self {
        self.data.modpara.rnd_seed = i64::from(seed);
        self
    }

    /// Inspect the same definitions that the runner will consume.
    pub fn data(&self) -> &ExpertModeData {
        &self.data
    }

    /// Include parsing in All, Initialization and ReadDefFile, excluding CLI dispatch time.
    pub fn start_timer<const TIMED: bool>(&self, timer: &mut CTimer<TIMED>) {
        if TIMED {
            for section in [0, 1, 11] {
                timer.elapsed_ns[section] = self.parse_ns;
            }
            timer.start(0);
            timer.start(1);
        }
    }

    /// Prepare PhysCal using fixed parameters or C initialization draws.
    pub fn prepare_phys_cal<R: Reducer + ?Sized>(
        self,
        fixed: Option<&Path>,
        seed: Option<i64>,
        reducer: &R,
    ) -> Result<PhysCalPreparation, String> {
        prepare_phys_cal_input(Ok(self), fixed, seed, reducer)
    }

    /// Load and validate a fixed PhysCal record before choosing a sampling backend.
    ///
    /// Returns the overlaid input and number of parameter slots consumed.
    /// A backend that uses MPI collectives must also validate its reducer.
    /// Use [Self::prepare_phys_cal] for CPU sampling with the SFMT stream.
    pub fn load_fixed_phys_cal(
        self,
        opt_para_path: &Path,
    ) -> Result<(ExpertModeData, usize), String> {
        self.load_fixed_phys_cal_with_model(opt_para_path)
            .map(|(data, consumed, _)| (data, consumed))
    }

    /// Like [Self::load_fixed_phys_cal], retaining the prepared classic Lanczos
    /// Hamiltonian for device backends. The original input rows remain intact.
    pub fn load_fixed_phys_cal_with_model(
        self,
        opt_para_path: &Path,
    ) -> Result<
        (
            ExpertModeData,
            usize,
            Option<crate::lanczos::ClassicHamiltonian>,
        ),
        String,
    > {
        let ExpertInput {
            mut data,
            namelist_path,
            ..
        } = self;
        let n_para_consumed = read_opt_para_file(&mut data, opt_para_path)?;
        observe_physcal_lifecycle("fixed-loaded", &data, None, Some(n_para_consumed));
        apply_input_parameters(&mut data, &namelist_path)?;
        observe_physcal_lifecycle("overlaid", &data, None, Some(n_para_consumed));
        sync_modified_parameter(&mut data, false);
        observe_physcal_lifecycle("synchronized", &data, None, Some(n_para_consumed));
        let model = crate::validation::prepare_phys_cal(&data)?;
        Ok((data, n_para_consumed, model))
    }

    /// Optimize the inspected definitions with the chosen communicator.
    pub fn run_para_opt<R: Reducer + ReducerAsDyn + ?Sized>(
        self,
        config: RunConfig,
        reducer: &R,
    ) -> Result<RunSummary, String> {
        self.run_para_opt_with_preflight(config, reducer, None)
    }

    /// Optionally agree on input preparation across independent MPI runs before sampling.
    /// Parameter initialization and sampling still use the calculation's own reducer.
    pub fn run_para_opt_with_preflight<R: Reducer + ReducerAsDyn + ?Sized>(
        self,
        config: RunConfig,
        reducer: &R,
        preflight: Option<&dyn Reducer>,
    ) -> Result<RunSummary, String> {
        run_para_opt_input(|_| Ok(self), config, reducer, preflight)
    }
}

/// Prepare a fixed-parameter PhysCal run using Julia's phase order.
///
/// The function deliberately does not call `init_parameter` or
/// `init_qp_weight`; the PhysCal sampling driver must own those calls so the
/// fixed values are restored after the single C-compatible initialization RNG
/// consumption.
pub fn prepare_phys_cal_from_namelist(
    namelist_path: impl AsRef<Path>,
    opt_para_path: impl AsRef<Path>,
    mode: &str,
    seed: Option<i64>,
) -> Result<PhysCalPreparation, String> {
    prepare_phys_cal_from_namelist_with_reducer(
        namelist_path,
        opt_para_path,
        mode,
        seed,
        &SingleProcessReducer,
    )
}

/// Prepare PhysCal with an explicit MPI group seed offset.
///
/// Julia adds the group index before initializing each independent sampling
/// chain. The ordinary serial entry point uses offset zero; MPI callers should
/// pass [`Reducer::seed_offset`] so ranks do not replay the same SFMT stream.
pub fn prepare_phys_cal_from_namelist_with_reducer<R: Reducer + ?Sized>(
    namelist_path: impl AsRef<Path>,
    opt_para_path: impl AsRef<Path>,
    mode: &str,
    seed: Option<i64>,
    reducer: &R,
) -> Result<PhysCalPreparation, String> {
    prepare_selected_phys_cal(
        namelist_path.as_ref(),
        Some(opt_para_path.as_ref()),
        mode,
        seed,
        reducer,
        None,
    )
}

/// Prepare fixed-file or initialization-only PhysCal with explicit OptTrans selection.
pub fn prepare_phys_cal<R: Reducer + ?Sized>(
    namelist_path: impl AsRef<Path>,
    opt_para_path: Option<&Path>,
    mode: &str,
    seed: Option<i64>,
    reducer: &R,
    enable_opt_trans: bool,
) -> Result<PhysCalPreparation, String> {
    prepare_selected_phys_cal(
        namelist_path.as_ref(),
        opt_para_path,
        mode,
        seed,
        reducer,
        Some(enable_opt_trans),
    )
}

fn prepare_selected_phys_cal<R: Reducer + ?Sized>(
    namelist_path: &Path,
    opt_para_path: Option<&Path>,
    mode: &str,
    seed: Option<i64>,
    reducer: &R,
    selection: Option<bool>,
) -> Result<PhysCalPreparation, String> {
    let input = if matches!(mode, "real" | "cmp" | "fsz") {
        ExpertInput::parse_selection(namelist_path, selection)
    } else {
        Err(format!("mode must be :real, :cmp, or :fsz; got :{mode}"))
    };
    prepare_phys_cal_input(input, opt_para_path, seed, reducer)
}

fn prepare_phys_cal_input<R: Reducer + ?Sized>(
    input: Result<ExpertInput, String>,
    opt_para_path: Option<&Path>,
    seed: Option<i64>,
    reducer: &R,
) -> Result<PhysCalPreparation, String> {
    let Some(opt_para_path) = opt_para_path else {
        // Without a fixed file, consume InitParameter before overlays on the actual RNG.
        let ExpertInput {
            mut data,
            namelist_path,
            ..
        } = collective_result(input, reducer, "PhysCal parse")?;
        let mut rng = phys_cal_rng(&mut data, seed, reducer)?;
        let loaded = (|| {
            init_parameter(&mut data, &mut rng).map_err(str::to_string)?;
            apply_input_parameters(&mut data, &namelist_path)?;
            sync_modified_parameter(&mut data, false);
            crate::validation::validate_phys_cal(&data)?;
            crate::validation::validate_reducer_rank(&data, reducer)
        })();
        collective_result(loaded, reducer, "PhysCal initialization/load/validation")?;
        return Ok(PhysCalPreparation {
            data,
            rng,
            n_para_consumed: 0,
            drift_dir: None,
            binary_output: false,
            initialization_consumed: true,
        });
    };
    let loaded = (|| {
        let (data, n_para_consumed) = input?.load_fixed_phys_cal(opt_para_path)?;
        crate::validation::validate_reducer_rank(&data, reducer)?;
        Ok((data, n_para_consumed))
    })();
    let (mut data, n_para_consumed) =
        collective_result(loaded, reducer, "PhysCal parse/load/validation")?;
    let rng = phys_cal_rng(&mut data, seed, reducer)?;
    observe_physcal_lifecycle("seeded", &data, Some(&rng), Some(n_para_consumed));
    Ok(PhysCalPreparation {
        data,
        rng,
        n_para_consumed,
        drift_dir: None,
        binary_output: false,
        initialization_consumed: false,
    })
}

/// Run the serial PhysCal sampling and main-calculation loop.
///
/// Parameter optimization and SR are intentionally absent. The preparation's
/// cloned data consumes the one C-compatible initialization draw block, while
/// the returned `data` remains the fixed loaded parameter set.
pub fn vmc_phys_cal(preparation: PhysCalPreparation) -> Result<PhysCalResult, String> {
    vmc_phys_cal_with_reducer(preparation, None, &SingleProcessReducer)
}

/// Run PhysCal and write indexed Green files under `output_dir`.
pub fn vmc_phys_cal_to_dir(
    preparation: PhysCalPreparation,
    output_dir: impl AsRef<Path>,
) -> Result<PhysCalResult, String> {
    let output_dir = output_dir.as_ref();
    vmc_phys_cal_with_reducer(preparation, Some(output_dir), &SingleProcessReducer)
}

/// Run PhysCal with a caller-provided reducer.
///
/// Each rank performs the same number of independent samples. Accumulators
/// are reduced before Julia's weight-average boundary, and only the reducer's
/// output root writes indexed Green files. This keeps the serial API unchanged
/// while making MPI PhysCal use the same comm0/group reduction contract as
/// parameter optimization.
pub fn vmc_phys_cal_with_reducer<R: Reducer + ReducerAsDyn + ?Sized>(
    preparation: PhysCalPreparation,
    output_dir: Option<&Path>,
    reducer: &R,
) -> Result<PhysCalResult, String> {
    vmc_phys_cal_with_reducer_and_callback(preparation, output_dir, reducer, None)
}

/// Run PhysCal with a caller-provided reducer and per-sample callback.
///
/// The callback runs on every rank, after reductions and rank-root output for
/// the sample. Every rank participates in the callback-failure agreement,
/// including ranks whose callback succeeded, so a rank-local error is returned
/// consistently without leaving MPI peers in different loop states.
pub fn vmc_phys_cal_with_reducer_and_callback<R: Reducer + ReducerAsDyn + ?Sized>(
    preparation: PhysCalPreparation,
    output_dir: Option<&Path>,
    reducer: &R,
    callback: Option<&mut PhysCalCallback<'_>>,
) -> Result<PhysCalResult, String> {
    vmc_phys_cal_with_reducer_and_callback_timed::<false, R>(
        preparation,
        output_dir,
        reducer,
        callback,
        &mut CTimer::<false>::new(),
    )
}

/// Run PhysCal with caller-provided reducer, callback and section timer.
///
/// Behaves like [`vmc_phys_cal_with_reducer_and_callback`] and additionally
/// records the `NVMCCalMode=1` sections into `timer`.
pub fn vmc_phys_cal_with_reducer_and_callback_timed<
    const TIMED: bool,
    R: Reducer + ReducerAsDyn + ?Sized,
>(
    mut preparation: PhysCalPreparation,
    output_dir: Option<&Path>,
    reducer: &R,
    callback: Option<&mut PhysCalCallback<'_>>,
    timer: &mut CTimer<TIMED>,
) -> Result<PhysCalResult, String> {
    // The in-place core allocates the correctly sized state after validation
    // and QP setup. Avoid allocating a second full saved chain here.
    let mut state = VmcOptimizationState::zeros(0, 0, 0, 0, 0, 0, false, false);
    let iterations = vmc_phys_cal_in_place_timed::<TIMED, R>(
        &mut preparation.data,
        &mut state,
        &mut preparation.rng,
        output_dir,
        reducer,
        callback,
        timer,
        PhysCalRunOptions {
            drift_dir: preparation.drift_dir.as_deref(),
            binary_output: preparation.binary_output,
            initialization_consumed: preparation.initialization_consumed,
        },
    )?;
    Ok(PhysCalResult {
        data: preparation.data,
        state,
        final_rng: preparation.rng,
        iterations,
    })
}

/// PhysCal's `NMPTrans` normalization. A negative value is C's `APFlag`
/// (antiperiodic translation signs), so it is kept: `translated_site` applies
/// `QPTransSgn` only while `NMPTrans < 0`, and every plane count reads
/// `unsigned_abs()`. Replacing it with its magnitude dropped the signs from the
/// Slater tables of PhysCal (the resident GPU path had the same defect, #735).
/// Zero, rejected by validation, still maps to the identity sector.
fn normalize_physcal_nmp_trans(data: &mut ExpertModeData) {
    if data.modpara.nmp_trans == 0 {
        data.modpara.nmp_trans = 1;
    }
}

/// Run fixed-parameter PhysCal using caller-owned data, state and RNG.
///
/// Like Julia's vmc_phys_cal!, this consumes the initialization draw block
/// without replacing fixed coefficients, initializes state, then measures.
/// State is initialized only after validation/output setup; on any later error
/// the caller retains the actual sampled state and RNG at that error boundary.
/// Callback errors return before any subsequent sampling or RNG draw.
/// Existing state contents are replaced at initialization, not continued.
pub fn vmc_phys_cal_in_place<R: Reducer + ReducerAsDyn + ?Sized>(
    data: &mut ExpertModeData,
    state: &mut VmcOptimizationState,
    rng: &mut Sfmt19937Rng,
    output_dir: Option<&Path>,
    reducer: &R,
    callback: Option<&mut PhysCalCallback<'_>>,
) -> Result<usize, String> {
    vmc_phys_cal_in_place_timed::<false, R>(
        data,
        state,
        rng,
        output_dir,
        reducer,
        callback,
        &mut CTimer::<false>::new(),
        PhysCalRunOptions::default(),
    )
}

/// Output and initialization controls for the PhysCal driver.
#[derive(Debug, Clone, Copy, Default)]
pub struct PhysCalRunOptions<'a> {
    /// Override the default log location beside the output directory.
    pub drift_dir: Option<&'a Path>,
    /// C `-b`: write `_varbin_` files instead of `_var_` text files.
    pub binary_output: bool,
    /// The C `InitParameter` draw block was already consumed by the caller.
    pub initialization_consumed: bool,
}

/// Run PhysCal in place with explicit initialization, output and section timing controls.
#[allow(clippy::too_many_arguments)]
pub fn vmc_phys_cal_in_place_timed<const TIMED: bool, R: Reducer + ReducerAsDyn + ?Sized>(
    data: &mut ExpertModeData,
    state: &mut VmcOptimizationState,
    rng: &mut Sfmt19937Rng,
    output_dir: Option<&Path>,
    reducer: &R,
    mut callback: Option<&mut PhysCalCallback<'_>>,
    timer: &mut CTimer<TIMED>,
    options: PhysCalRunOptions<'_>,
) -> Result<usize, String> {
    let (all_complex, mut classic) = collective_result(
        crate::validation::prepare_phys_cal(data).and_then(|model| {
            crate::validation::validate_reducer_rank(data, reducer)?;
            Ok((get_all_complex_flag(data)?, model))
        }),
        reducer,
        "PhysCal validation",
    )?;
    warn_twist_lattice_dimensions(data, reducer);
    // C InitFile (NVMCCalMode==1) creates only the `_time_` file on rank 0; its
    // failure joins the directory-setup agreement so no extra collective is added.
    let mut run_files = None;
    let mut io_error: Option<String> = None;
    let output_setup = if reducer.is_output_root() {
        output_dir.map_or(Ok(()), |path| {
            std::fs::create_dir_all(path).map_err(|error| error.to_string())?;
            crate::output_files::RunFiles::init(
                data,
                path,
                crate::output_files::RunKind::PhysCal,
                None,
            )
            .map(|files| run_files = Some(files))
            .map_err(|error| error.to_string())
        })
    } else {
        Ok(())
    };
    collective_result(output_setup, reducer, "PhysCal output directory")?;
    if !options.initialization_consumed {
        let mut init_data = data.clone();
        collective_result(
            init_parameter(&mut init_data, rng).map_err(str::to_string),
            reducer,
            "PhysCal complex declaration/initialization",
        )?;
        observe_physcal_lifecycle("initialized-clone", &init_data, Some(rng), None);
    }
    normalize_physcal_nmp_trans(data);
    data.modpara.vmc_calc_mode = 1;
    init_qp_weight(data);
    let use_fsz = data.i_flg_orbital_general != 0;
    *state = collective_result(state_from_data(data), reducer, "PhysCal state construction")?;
    timer.start(20);
    if use_fsz {
        update_slater_elm_fsz(data, state);
    } else {
        update_slater_elm(data, state);
    }
    timer.stop(20);
    // C `SamplerRepairInit(comm_parent)` (#743): every rank of the definition group
    // resolves group rank 0's switches; a settings error is returned on every rank.
    let mut repair = crate::sampling::repair::init_sampler_repair(
        crate::sampling::repair::RepairPath::physcal(data, all_complex),
        state.slater_matrix.slater_elm.n_qp_full(),
        reducer,
        |name| std::env::var_os(name),
    )?;
    let iterations = data.modpara.n_data_qty_smp.max(0) as usize;
    // SamplerRepairInit opens the per-rank log before any sampling. Every
    // rank resolves the same logging switch, even when only one path fails.
    let logging = repair.logging();
    let mut drift = if logging {
        collective_result(
            output_dir
                .map(|dir| {
                    let logs = options
                        .drift_dir
                        .unwrap_or_else(|| dir.parent().unwrap_or(dir));
                    SamplerDrift::open(logs, reducer.world_rank(), data.backflow.is_some())
                })
                .transpose(),
            reducer,
            "open sampler drift summary",
        )?
    } else {
        None
    };
    let mut notify =
        |sample: usize, data: &ExpertModeData, energy: Complex64| -> Result<(), String> {
            let callback_error = callback
                .as_deref_mut()
                .and_then(|callback| callback(sample, data, energy, 0).err());
            let any_callback_error = reducer.any_failure(callback_error.is_some());
            if any_callback_error {
                return Err(callback_error
                    .unwrap_or_else(|| "PhysCal callback failed on another rank".into()));
            }
            Ok(())
        };
    let bins = (|| -> Result<(), String> {
        for sample in 0..iterations {
            // C `SamplerRepairSetBin(ismp)`.
            repair.set_bin(sample as i64);
            // C: OutputTime(ismp); FlushFile(0) (always a flush) before sampling.
            if let Some(files) = run_files.as_mut() {
                if let Err(error) = files
                    .output_time(sample as i64, &state.electron_config.counter)
                    .and_then(|()| files.flush_file(0))
                {
                    io_error.get_or_insert(error.to_string());
                }
            }
            if data.modpara.lanczos_mode == 1 && data.modpara.lanczos_estimator_mode == 1 {
                collective_result(
                    io_error.take().map_or(Ok(()), Err),
                    reducer,
                    "Lanczos time file",
                )?;
                if let Some(h) = &mut classic {
                    h.swap_terms(data);
                }
                let result =
                    crate::lanczos::stabilized::run(data, state, sample, output_dir, reducer);
                if let Some(h) = &mut classic {
                    h.swap_terms(data);
                }
                let moments = result?;
                state.energy.etot = moments.energy;
                state.energy.etot2 = moments.second;
                state.energy.wc = moments.weight.into();
                if let Some(number) = moments.number {
                    state.gc.number = number;
                }
                notify(sample, data, state.energy.etot)?;
                continue;
            }
            timer.start(3);
            let sample_result = if data.modpara.grand_canonical {
                crate::gc::sample(data, state, rng).map(|_| ())
            } else if use_fsz && data.backflow.is_some() {
                crate::sampling::backflow::sample(data, state, rng, reducer).map(|_| ())
            } else if use_fsz {
                if all_complex {
                    crate::sampling::driver::vmc_make_sample_fsz_with_reducer_timed(
                        data, state, rng, timer, reducer,
                    );
                    Ok(())
                } else {
                    crate::sampling::driver::vmc_make_sample_fsz_real_with_reducer(
                        data, state, rng, reducer,
                    )
                    .map(|_| ())
                    .map_err(|error| error.to_string())
                }
            } else if all_complex {
                crate::sampling::driver::vmc_make_sample_with_reducer_timed(
                    data, state, rng, timer, reducer,
                )
                .map(|_| ())
                .map_err(|error| error.to_string())
            } else {
                sample_real_c_order(data, state, rng, timer, reducer.reducer_dyn(), &mut repair)
                    .map(|_| ())
            };
            timer.stop(3);
            // Keep exceptional events and any recovery-failure flush even
            // when the sampler stops before the measurement loop.
            let logged = drift
                .as_mut()
                .map_or(Ok(()), |file| file.write_records(&repair.take_records()));
            collective_result(
                logged.and(sample_result),
                reducer,
                &format!("sample {sample}"),
            )?;
            if use_fsz && !all_complex {
                sync_real_fsz_shadow(state);
            }
            PHYSCAL_GREEN_OBSERVER.with(|slot| {
                let observer = slot.borrow().clone();
                if let Some(observer) = observer {
                    observer.sample_completed(data, sample, state, rng);
                }
            });
            clear_phys_quantity(state);
            timer.start(4);
            if data.modpara.grand_canonical {
                collective_result(
                    crate::gc::measure(data, state, reducer),
                    reducer,
                    "GC measurement",
                )?;
            } else {
                with_physcal_green_sample(sample, || {
                    accumulate_observables(
                        data,
                        state,
                        all_complex,
                        use_fsz,
                        timer,
                        reducer,
                        &mut repair,
                    );
                });
            }
            timer.stop(4);
            timer.start(21);
            if logging {
                // C 1.5.0 vmccal.c and backflow_vmc.c both close the bin
                // before the rejection, support and alpha checks.
                repair.set_bin(-1);
                let records = repair.take_records();
                collective_result(
                    drift
                        .as_mut()
                        .map_or(Ok(()), |file| file.write_records(&records)),
                    reducer,
                    "write sampler drift summary",
                )?;
            }
            let checked_lanczos =
                (use_fsz || data.backflow.is_some()) && data.modpara.lanczos_mode == 1;
            if checked_lanczos {
                state
                    .phys_quantities
                    .as_mut()
                    .expect("PhysCal state")
                    .lanczos_accounting
                    .finish(reducer, !use_fsz)?;
            }
            reduce_accumulators(state, reducer, all_complex, SrStorage::Direct);
            weight_average_we(state);
            if data.modpara.lanczos_guide_eps > 0.0
                || checked_lanczos
                || (data.modpara.reweight == 1 && !data.modpara.grand_canonical)
            {
                // Reweighting, guides and Lanczos rejections can leave ranks with unequal
                // weights. C average.c divides the reduced sums by global Wc.
                normalize_physcal_green(state, use_fsz, all_complex);
            } else if !data.modpara.grand_canonical {
                average_physcal_rank_contributions(state, reducer);
            }
            reduce_counter(state, reducer);
            timer.stop(21);
            // C `CheckPowerLanczosSupport(comm_parent)`, the last step of
            // `WeightAverageWorkSpace` (develop average.c:420), before the bin's output (#743).
            if data.modpara.lanczos_mode > 0 {
                check_lanczos_support(
                    data,
                    state,
                    sample,
                    output_dir,
                    options.binary_output,
                    reducer,
                )?;
            }
            if let Some(guide) = state
                .phys_quantities
                .as_mut()
                .and_then(|phys| phys.guide.as_mut())
            {
                guide.reduce(reducer)?;
            }
            timer.start(22);
            let output_error = if reducer.is_output_root() {
                if let Some(output_dir) = output_dir {
                    crate::io::output_phys_data(
                        data,
                        state,
                        sample,
                        Some(output_dir),
                        options.binary_output,
                    )
                    .err()
                    .map(|error| error.to_string())
                } else if data.modpara.lanczos_mode > 0 && data.modpara.lanczos_step == 2 {
                    let phys = state
                        .phys_quantities
                        .as_ref()
                        .expect("audited PhysCal state");
                    crate::lanczos::second::validate_solution(
                        &phys.lanczos2_moment,
                        state.energy.etot.re,
                        !state.all_complex,
                    )
                    .err()
                } else if data.modpara.lanczos_mode > 0 && data.modpara.lanczos_step == 1 {
                    // Output-free library runs must reject the same invalid
                    // first-step solutions as the C output wrappers.
                    let phys = state
                        .phys_quantities
                        .as_ref()
                        .expect("audited PhysCal state");
                    crate::lanczos::lanczos_energy(
                        &phys.phys_lanczos_qqqq,
                        phys.lanczos_sample_count,
                    )
                    .err()
                    .map(|_| crate::io::LANCZOS_ALPHA_FAILURE.to_owned())
                } else {
                    None
                }
            } else {
                None
            };
            let output_error = output_error.or_else(|| io_error.take());
            timer.stop(22);
            if reducer.any_failure(output_error.is_some()) {
                return Err(output_error.unwrap_or_else(|| {
                    format!("output sample {sample} failed on another MPI rank")
                }));
            }

            notify(sample, data, state.energy.etot)?;
        }
        Ok(())
    })();
    bins?;
    if logging {
        // Only a successful run has the final F row.
        collective_result(
            drift
                .as_mut()
                .map_or(Ok(()), |file| file.write_records(&repair.finalize())),
            reducer,
            "finalize sampler drift summary",
        )?;
    }
    if let Some(mut files) = run_files.take() {
        files
            .output_time(iterations as i64, &state.electron_config.counter)
            .and_then(|()| files.close())
            .map_err(|error| error.to_string())?;
    }
    Ok(iterations)
}

/// MultiDef keeps world-rank names even on non-leaders.
struct SamplerDrift {
    path: std::path::PathBuf,
    writer: std::io::BufWriter<std::fs::File>,
}

impl SamplerDrift {
    fn open(dir: &Path, world_rank: usize, backflow: bool) -> Result<Self, String> {
        use std::io::Write;
        let path = dir.join(crate::sampling::repair::drift_file_name(world_rank));
        let file = std::fs::File::create(&path).map_err(|error| {
            format!(
                "Error: sampler repair: cannot open drift summary {}: {error}",
                path.display()
            )
        })?;
        let mut writer = std::io::BufWriter::new(file);
        writer
            .write_all(crate::sampling::repair::DRIFT_FILE_HEADER.as_bytes())
            .map_err(|error| error.to_string())?;
        if backflow {
            writeln!(
                writer,
                "# B bin lanczosRejectRebuild lanczosRejectNonfinite"
            )
            .map_err(|error| error.to_string())?;
        }
        Ok(Self { path, writer })
    }

    fn write_records(
        &mut self,
        records: &[crate::sampling::repair::DriftRecord],
    ) -> Result<(), String> {
        use std::io::Write;
        if records.is_empty() {
            return Ok(());
        }
        let failure = |error| {
            format!(
                "Error: sampler repair: cannot write drift summary {}: {error}",
                self.path.display()
            )
        };
        for record in records {
            let text = crate::sampling::repair::format_drift_record(record);
            self.writer.write_all(text.as_bytes()).map_err(failure)?;
        }
        self.writer.flush().map_err(failure)
    }
}

/// C's INFO for a failed measurement refactor (`CalculateMAll_real`): the zero pivot row,
/// `qp + 1` for a non-finite Pfaffian (C `M_DSKPFA` leaves INFO 0 and the caller reports
/// the plane), 2 for Rust's all-zero check (upstream `return 2`), -1 otherwise.
fn calc_m_all_c_info(error: &crate::pfaffian::CalcMAllError) -> i32 {
    use crate::pfaffian::CalcMAllError;
    match *error {
        CalcMAllError::ZeroPivot { info, .. } => i32::try_from(info).unwrap_or(i32::MAX),
        CalcMAllError::NonFinitePfaffian { qp } => i32::try_from(qp + 1).unwrap_or(i32::MAX),
        CalcMAllError::AllZero { .. } => 2,
        CalcMAllError::InputShape { .. } | CalcMAllError::SiteOutOfRange { .. } => -1,
    }
}

/// C `CheckPowerLanczosSupport` (develop average.c:41-130) for PhysCal bin `bin` (#743).
///
/// A sample whose row could not be recorded stops every rank, as C's `MPI_Abort` at that
/// sample does. As in C, only the root of the definition group gathers the rows (in rank
/// order), analyzes them and writes `zvo_ls_support_NNN.dat`, and it broadcasts the status;
/// a failed write makes the result invalid. In strict mode (`NLanczosSupportMode=0`) any
/// result other than pass stops every rank, with C's message on the root; in experimental
/// mode the root prints it as a warning.
fn check_lanczos_support<R: Reducer + ?Sized>(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    bin: usize,
    output_dir: Option<&std::path::Path>,
    binary: bool,
    reducer: &R,
) -> Result<(), String> {
    use crate::lanczos::support::{format_support_diagnostic, SupportMode};
    let mode = SupportMode::from_modpara(data.modpara.lanczos_support_mode).ok_or_else(|| {
        format!(
            "NLanczosSupportMode must be 0 or 1; got {}",
            data.modpara.lanczos_support_mode
        )
    })?;
    let Some(phys) = state.phys_quantities.as_mut() else {
        return Err("the Lanczos support audit needs the PhysCal accumulators".into());
    };
    // develop vmccal.c:108-114.
    let sample_error = phys.lanczos_support_error.take().map(|(sample, error)| {
        format!(
            "Error: power-Lanczos support sample failure on rank {}, sample {sample}: {error}.",
            reducer.rank()
        )
    });
    if reducer.any_failure(sample_error.is_some()) {
        return Err(sample_error
            .unwrap_or_else(|| "power-Lanczos support sample failure on another rank".into()));
    }
    let third_anchor = data.modpara.lanczos_step == 2;
    if third_anchor {
        // Every rank has the same reduced Etot and Wc. Only now can the
        // sample powers be shifted, before reducing the 4x4 moment matrix.
        let local = crate::lanczos::second::moments(
            &phys.lanczos2_samples,
            state.energy.etot.re,
            !state.all_complex,
        );
        let mut moment = collective_result(local, reducer, "Lanczos2 shifted moments")?;
        reducer.allreduce_sum_c64(&mut moment);
        let wc = state.energy.wc.re;
        if !wc.is_finite() || wc <= 0.0 {
            return Err("Lanczos2 requires a positive total weight".into());
        }
        let inverse = 1.0 / wc;
        phys.lanczos2_moment = moment.map(|z| z * inverse);
    }
    audit_support_rows(
        &phys.lanczos_support,
        third_anchor,
        mode,
        reducer,
        |diagnostic| {
            // C average.c CheckPowerLanczosSupport returns this count on
            // rank zero only. Weights and skipped rows can differ by rank.
            phys.lanczos_sample_count = diagnostic.sample_count;
            match output_dir {
                Some(dir) if reducer.is_output_root() => {
                    if mode == SupportMode::Strict
                        && diagnostic.status != crate::lanczos::support::SupportStatus::Pass
                    {
                        crate::io::output_lanczos_support_stop(data, bin, dir, binary)
                            .map_err(|e| e.to_string())?;
                    }
                    crate::io::output_lanczos_support(
                        data,
                        bin,
                        dir,
                        &format_support_diagnostic(data.modpara.lanczos_step, mode, diagnostic),
                    )
                    .map_err(|error| error.to_string())
                }
                _ => Ok(()),
            }
        },
    )
}

/// The collective part of [`check_lanczos_support`]: the root of the definition group
/// gathers the ranks' rows in rank order, analyzes them, calls `write` and broadcasts the
/// status. The other ranks hold their own rows only.
fn audit_support_rows<R: Reducer + ?Sized>(
    local: &[crate::lanczos::support::SupportSample],
    third_anchor: bool,
    mode: crate::lanczos::support::SupportMode,
    reducer: &R,
    write: impl FnOnce(&crate::lanczos::support::SupportDiagnostic) -> Result<(), String>,
) -> Result<(), String> {
    use crate::lanczos::support::{
        analyze_support, support_failure_message, SupportDiagnostic, SupportMode, SupportSample,
        SupportStatus, SUPPORT_SAMPLE_WIDTH,
    };
    let diagnostic: Option<SupportDiagnostic> =
        if reducer.world_size() == 1 && reducer.reduction_size() == 1 {
            // C analyzes the recorded rows in place on one rank.
            Some(analyze_support(local, third_anchor))
        } else {
            reducer
                .gather_f64_to_root(local.as_flattened())?
                .map(|values| {
                    // Index slicing rather than `as_chunks` (Rust 1.88), for the 1.82 MSRV.
                    let rows = (0..values.len() / SUPPORT_SAMPLE_WIDTH).map(|row| {
                        let start = row * SUPPORT_SAMPLE_WIDTH;
                        <&SupportSample>::try_from(&values[start..start + SUPPORT_SAMPLE_WIDTH])
                            .expect("row width")
                    });
                    analyze_support(rows, third_anchor)
                })
        };
    let mut status = SupportStatus::Invalid;
    if let Some(diagnostic) = &diagnostic {
        status = match write(diagnostic) {
            Ok(()) => diagnostic.status,
            Err(error) => {
                eprintln!("Error: power-Lanczos support diagnostic output failed: {error}.");
                SupportStatus::Invalid
            }
        };
    }
    let mut code = [i64::from(status.c_code())];
    reducer.broadcast_i64(0, &mut code)?;
    let status = SupportStatus::from_c_code(code[0])
        .ok_or_else(|| format!("invalid power-Lanczos support status {}", code[0]))?;
    if status == SupportStatus::Pass {
        return Ok(());
    }
    let message = diagnostic.map(|diagnostic| {
        support_failure_message(
            mode,
            &SupportDiagnostic {
                status,
                ..diagnostic
            },
        )
    });
    match (mode, message) {
        (SupportMode::Strict, Some(message)) => Err(message),
        // The values of C's message are on the root only.
        (SupportMode::Strict, None) => Err(format!(
            "Error: power-Lanczos support {} on the root rank.",
            status.name()
        )),
        (SupportMode::Experimental, message) => {
            if let Some(message) = message {
                eprintln!("{message}");
            }
            Ok(())
        }
    }
}

fn average_physcal_rank_contributions<R: Reducer + ?Sized>(
    state: &mut VmcOptimizationState,
    reducer: &R,
) {
    let Some(phys) = state.phys_quantities.as_mut() else {
        return;
    };
    let count = reducer.reduction_size();
    if count <= 1 {
        return;
    }
    let inv = 1.0 / count as f64;
    for values in [
        &mut phys.phys_cis_ajs,
        &mut phys.phys_cis_ajs_ckt_alt,
        &mut phys.phys_cis_ajs_ckt_alt_dc,
        &mut phys.phys_n_body_g,
        &mut phys.phys_twist,
        &mut phys.phys_lanczos_qqqq,
        &mut phys.phys_lanczos_qcisajsq,
        &mut phys.phys_lanczos_qcisajscktaltq,
        &mut phys.phys_lanczos_qcisajscktaltq_dc,
    ] {
        for value in values.iter_mut() {
            *value *= inv;
        }
    }
}

/// The output rank can fail to write or flush a row after a successful
/// solve. Agree before any rank publishes the update.
fn agree_sr_update<R: Reducer + ?Sized>(
    data: &mut ExpertModeData,
    before_sr: Option<Vec<Complex64>>,
    step: usize,
    result: Result<i32, String>,
    output: std::io::Result<()>,
    reducer: &R,
) -> Result<i32, String> {
    let result = result.and_then(|info| {
        output
            .map(|()| info)
            .map_err(|error| format!("SR information write at step {step} failed: {error}"))
    });
    let mut failure = [i64::from(!matches!(result, Ok(0)))];
    reducer.allreduce_sum_i64(&mut failure);
    if failure[0] == 0 {
        return result;
    }
    if let Some(previous) = before_sr {
        crate::sync::unpack_variational_parameters(data, &previous);
        // The SR update may already have refreshed OptTrans weights.
        crate::qp::update_qp_weight_for(data);
    }
    let info = result?;
    let method = if data.modpara.nsrcg != 0 {
        "CG"
    } else {
        "direct"
    };
    Err(format!(
        "vmc_para_opt: {method} SR failed at step {step} (local status {info}); parameters were not updated"
    ))
}

/// Close even after an earlier output error and keep the first diagnostic.
/// Peers own no files but must agree before proceeding to the run summary.
fn finish_para_opt_output<R: Reducer + ?Sized>(
    output: Result<(), String>,
    files: Option<crate::output_files::RunFiles>,
    reducer: &R,
) -> Result<(), String> {
    let close = files.map_or(Ok(()), |files| {
        files.close().map_err(|error| error.to_string())
    });
    collective_result(output.and(close), reducer, "final output")
}

/// Optional controls for the direct optimization loop.
#[derive(Default)]
pub struct OptimizationOptions<'a> {
    /// Called after successful SR and synchronization, or after sampling-only output.
    pub callback: Option<&'a mut StepCallback<'a>>,
    /// Stop after the first sample/output step, before SR, sync and final output.
    /// Every rank of an optimization run must choose the same value.
    pub skip_sr: bool,
    /// C `NFileFlushInterval` (`-F`, default 1): flush the `_time_` and
    /// `_SRinfo` files when `step % interval == 0`. Values below 1 are rejected.
    pub file_flush_interval: Option<i64>,
    /// C `-b` (`FlagBinary`): write `_varbin_` files instead of `_var` text files.
    pub binary_output: bool,
}

/// Run `nsteps` SR steps starting from `data` and the seeded `rng`.
///
/// All ranks in the optimization communicator must agree on `NSROptItrStep`
/// and `skip_sr`, including ranks in different sampling groups.
///
/// Real and complex sz-conserved models and complex AP/P FSZ models use
/// their corresponding drivers. Runtime validation rejects unported
/// features before sampling; a failed SR step returns an error before
/// parameter synchronization or any subsequent iteration.
pub fn vmc_para_opt<R: Reducer + ReducerAsDyn + ?Sized>(
    data: &mut ExpertModeData,
    state: &mut VmcOptimizationState,
    rng: &mut Sfmt19937Rng,
    output_dir: Option<&Path>,
    reducer: &R,
    options: OptimizationOptions<'_>,
) -> Result<(), String> {
    vmc_para_opt_timed(
        data,
        state,
        rng,
        output_dir,
        reducer,
        options,
        &mut CTimer::<false>::new(),
    )
}

/// Run the same numerical loop with a caller-owned, optionally enabled timer.
/// Disabled instantiations compile clock reads and slot operations out of kernels.
pub fn vmc_para_opt_timed<const TIMED: bool, R: Reducer + ReducerAsDyn + ?Sized>(
    data: &mut ExpertModeData,
    state: &mut VmcOptimizationState,
    rng: &mut Sfmt19937Rng,
    output_dir: Option<&Path>,
    reducer: &R,
    mut options: OptimizationOptions<'_>,
    timer: &mut CTimer<TIMED>,
) -> Result<(), String> {
    let all_complex = agree_optimization_schedule(
        crate::validation::validate_sr_controls(&data.modpara)
            .and_then(|()| crate::validation::validate_reducer_rank(data, reducer))
            .and_then(|()| crate::validation::validate_para_opt(data))
            .and_then(|()| {
                validate_optimization_window(
                    data.modpara.nsr_opt_itr_step,
                    data.modpara.nsr_opt_itr_smp,
                )
            })
            .and_then(|()| state.validate_declared_mode(data))
            .and_then(|()| {
                // A rank rejecting its interval must not leave peers entering the sampler.
                crate::output_files::checked_flush_interval(options.file_flush_interval)
                    .map_err(|error| error.to_string())?;
                get_all_complex_flag(data)
            }),
        options.skip_sr,
        data.modpara.nsr_opt_itr_step,
        reducer,
    )?;
    warn_twist_lattice_dimensions(data, reducer);
    let mut run_files: Option<crate::output_files::RunFiles> = None;
    let n_steps = data.modpara.nsr_opt_itr_step.max(0) as usize;
    // Validation excludes C's unwritten leading rows for oversized windows.
    // Freeze the explicitly selected supported window before callbacks run.
    let window_len = data.modpara.nsr_opt_itr_smp as usize;
    let window_start = n_steps - window_len;
    state.opt_data.clear();
    let n_para = data.count_variational_parameters();
    data.ensure_optimization_flags(n_para);
    // Only ranks running user code need a snapshot. Every rank still joins
    // the same agreement, including the sampling-only path.
    let distributed_callback =
        options.callback.is_some() && (reducer.world_size() > 1 || reducer.reduction_size() > 1);
    let mut check_changes = None;
    let mut finish_step =
        |step, data: &mut ExpertModeData, state: &VmcOptimizationState, status| {
            let result = options.callback.as_mut().map_or(Ok(()), |callback| {
                if distributed_callback && check_changes.is_none() {
                    check_changes = Some(optimization_callback::guard(data));
                }
                callback(step, data, state.energy.etot, status)?;
                if let Some(check) = &check_changes {
                    check(data)?;
                }
                Ok(())
            });
            collective_result(
                result.and_then(|()| state.validate_declared_mode(data)),
                reducer,
                "optimization callback/declaration",
            )
        };
    let i_flg_general = data.i_flg_orbital_general;
    let use_fsz = i_flg_general != 0;
    // C VMCMakeSample(comm_child1) generates NVMCSample saved configurations
    // on every chain. Only VMCMainCal partitions those saved configurations
    // within comm_child1; partitioning this count changes the RNG trajectory.
    // C InitFile: rank 0 creates the `_time_`/`_SRinfo` files before the loop.
    // A creation failure is reported through the first output agreement.
    let mut io_error: Option<String> = None;
    if reducer.is_output_root() {
        if let Some(dir) = output_dir {
            match crate::output_files::RunFiles::init(
                data,
                dir,
                crate::output_files::RunKind::ParaOpt,
                options.file_flush_interval,
            ) {
                Ok(files) => run_files = Some(files),
                Err(error) => io_error = Some(error.to_string()),
            }
        }
    }
    timer.start(2);
    let mut warned_no_active_cg = false;
    for step in 0..n_steps {
        // C OutputTime(step) precedes the sample; Counter still holds the
        // previous step's reduced statistics (step 0 prints the title row).
        if let Some(files) = run_files.as_mut() {
            if let Err(error) = files.output_time(step as i64, &state.electron_config.counter) {
                io_error.get_or_insert(error.to_string());
            }
        }
        timer.start(20);
        // 1. Slater table refresh.
        if use_fsz {
            update_slater_elm_fsz(data, state);
        } else {
            update_slater_elm(data, state);
        }
        crate::qp::update_qp_weight_for(data);
        timer.stop(20);
        timer.start(3);
        // 2. Sampler.
        let sample_result: Result<crate::sampling::SampleStats, String> =
            if data.modpara.grand_canonical {
                crate::gc::sample(data, state, rng)
            } else if use_fsz && data.backflow.is_some() {
                crate::sampling::backflow::sample(data, state, rng, reducer)
            } else if use_fsz {
                if all_complex {
                    Ok(
                        crate::sampling::driver::vmc_make_sample_fsz_with_reducer_timed(
                            data, state, rng, timer, reducer,
                        ),
                    )
                } else {
                    crate::sampling::driver::vmc_make_sample_fsz_real_with_reducer(
                        data, state, rng, reducer,
                    )
                    .map_err(|error| error.to_string())
                }
            } else if !all_complex {
                // C never initializes the sampler repair outside VMCPhysCal.
                sample_real_c_order(
                    data,
                    state,
                    rng,
                    timer,
                    reducer.reducer_dyn(),
                    &mut crate::sampling::repair::SamplerRepair::disabled(),
                )
            } else {
                crate::sampling::driver::vmc_make_sample_with_reducer_timed(
                    data, state, rng, timer, reducer,
                )
                .map_err(|error| error.to_string())
            };
        let sample_error = sample_result.as_ref().err().cloned();
        if reducer.any_failure(sample_error.is_some()) {
            return Err(sample_error
                .unwrap_or_else(|| format!("sample step {step} failed on another MPI rank")));
        }
        let _sample_stats = sample_result?;
        if use_fsz && !all_complex {
            sync_real_fsz_shadow(state);
        }
        timer.stop(3);

        // Julia proceeds after a void sampler early return, retaining the saved
        // configurations. Any nonfinite SR result then stops before mutation.
        // 3. Main accumulator.
        timer.start(4);
        timer.start(24);
        clear_phys_quantity(state);
        timer.stop(24);
        if data.modpara.grand_canonical {
            collective_result(
                crate::gc::measure(data, state, reducer),
                reducer,
                "GC measurement",
            )?;
        } else {
            // Optimization: C initializes the sampler repair only in VMCPhysCal.
            accumulate_observables(
                data,
                state,
                all_complex,
                use_fsz,
                timer,
                reducer,
                &mut crate::sampling::repair::SamplerRepair::disabled(),
            );
        }

        timer.stop(4);
        timer.start(21);
        reduce_accumulators(state, reducer, all_complex, SrStorage::for_run(data));
        timer.start_diag(960, timer.diagnostics.weightavg);
        // 4. Weighted averages + counter reduction.
        timer.start_diag(962, timer.diagnostics.weightavg);
        weight_average_we(state);
        timer.stop_diag(962, timer.diagnostics.weightavg);
        timer.start(25);
        timer.start_diag(965, timer.diagnostics.weightavg);
        if all_complex {
            weight_average_sr_opt(state);
        } else {
            weight_average_sr_opt_real(state, data.modpara.nsrcg != 0);
        }
        timer.stop_diag(965, timer.diagnostics.weightavg);
        timer.stop(25);
        timer.start_diag(966, timer.diagnostics.weightavg);
        reduce_counter(state, reducer);
        timer.stop_diag(966, timer.diagnostics.weightavg);
        timer.stop_diag(960, timer.diagnostics.weightavg);
        timer.stop(21);

        crate::sr::observer::normalized(step, state, all_complex);
        // 5. Output.
        timer.start(22);
        if reducer.is_output_root() {
            if let Err(error) = output_data(data, state, step, output_dir, options.binary_output) {
                io_error.get_or_insert_with(|| error.to_string());
            }
            // A sampling-only run returns before the normal CloseFile. The
            // time record and SR header can still be buffered at this point.
            if options.skip_sr {
                if let Err(error) = run_files.take().map_or(Ok(()), |files| files.close()) {
                    io_error.get_or_insert_with(|| {
                        format!("closing sampling output at step {step} failed: {error}")
                    });
                }
            }
        }
        if reducer.any_failure(io_error.is_some()) {
            return Err(io_error
                .unwrap_or_else(|| format!("output step {step} failed on another MPI rank")));
        }
        timer.stop(22);

        if options.skip_sr {
            timer.stop(2);
            return finish_step(step, data, state, 0);
        }

        // 6. SR update.
        timer.start(5);
        // SR applies its update locally. Even a single writer needs a
        // rollback point. A packed parameter vector covers the SR changes.
        let before_sr = (run_files.is_some() || reducer.reduction_size() > 1)
            .then(|| crate::sync::pack_variational_parameters(data));
        let mut direct_sr_info = None;
        let sr_result = if data.modpara.nsrcg != 0 {
            crate::sr::cg::stochastic_opt_cg_step(
                data,
                state,
                run_files.as_mut(),
                reducer,
                &mut warned_no_active_cg,
            )
            .map_err(|e| e.to_string())
        } else if all_complex {
            Ok(crate::sr::stochastic_opt_complex_with_sr_info_timed(
                data,
                state,
                timer,
                &mut direct_sr_info,
            ))
        } else {
            Ok(crate::sr::stochastic_opt_real_with_sr_info_timed(
                data,
                state,
                timer,
                &mut direct_sr_info,
            ))
        };
        let sr_output = match (run_files.as_mut(), direct_sr_info.as_ref()) {
            (Some(files), Some(row)) => files.write_sr_info(row),
            _ => Ok(()),
        };
        timer.stop(5);
        // CG writes its own row. In either mode a buffered write may first
        // fail at C's scheduled FlushFile(step), including step zero.
        let sr_output = match (run_files.as_mut(), &sr_result, sr_output) {
            (Some(files), Ok(0), Ok(())) => files.flush_file(step as i64),
            (_, _, output) => output,
        };
        let info = agree_sr_update(data, before_sr, step, sr_result, sr_output, reducer)
            .inspect_err(|_| timer.stop(2))?;

        // 7. Sync modified parameters.
        timer.start(23);
        sync_modified(data, reducer);
        timer.stop(23);
        if step >= window_start {
            store_opt_data(data, state, step - window_start);
        }
        finish_step(step, data, state, info)?;
    }

    if let Some(files) = run_files.as_mut() {
        if let Err(error) = files.output_time(n_steps as i64, &state.electron_config.counter) {
            io_error.get_or_insert(error.to_string());
        }
    }
    let output = if reducer.is_output_root() {
        io_error
            .map_or(Ok(()), Err)
            .and(output_opt_data(data, state, output_dir).map_err(|error| error.to_string()))
    } else {
        Ok(())
    };
    finish_para_opt_output(output, run_files, reducer)?;
    timer.stop(2);
    Ok(())
}

/// Initial parameter overlay policy, matching Julia's `:auto`, `:none` and path.
#[derive(Debug, Clone, Default)]
pub enum InitialDef {
    /// Load a neighboring initial.def if present; malformed records fail.
    #[default]
    Auto,
    /// Skip initial.def even when present.
    None,
    /// Require this file, resolved relative to the current working directory.
    Path(std::path::PathBuf),
}

impl InitialDef {
    /// Load initial parameters after the initialization draws and before In* overrides.
    pub fn load(&self, data: &mut ExpertModeData, namelist_path: &Path) -> Result<(), String> {
        let (initial_path, auto) = match self {
            InitialDef::Auto => {
                let path = namelist_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("initial.def");
                (path.is_file().then_some(path), true)
            }
            InitialDef::None => (None, false),
            InitialDef::Path(path) => (Some(path.clone()), false),
        };
        if let Some(path) = initial_path {
            if !read_initial_def(data, &path).map_err(|error| error.to_string())? {
                return Err(if auto {
                    format!("read_initial_def! failed on auto-detected initial.def at {}; pass initial_def=None to skip explicitly", path.display())
                } else {
                    format!(
                        "read_initial_def! failed for explicitly requested path: {}",
                        path.display()
                    )
                });
            }
        }
        Ok(())
    }
}

/// Configuration for the namelist runner. Actual numerical mode comes from inputs.
#[derive(Debug, Clone)]
pub struct RunConfig {
    /// Positive number of optimization steps, identical across optimization ranks.
    pub nsteps: i64,
    /// Sanity label: `real`, `cmp` or `fsz`; does not override input mode.
    pub mode: String,
    /// Final averaging window; None preserves NSROptItrSmp from modpara.def.
    pub nsmp: Option<i64>,
    /// Explicit paths may be rank-local. A rank that leaves this unset uses the
    /// output root's directory. If unset there, the root creates a fresh temporary
    /// directory. Only the output root reads output files.
    pub output_dir: Option<std::path::PathBuf>,
    /// Explicit seed override.
    pub seed: Option<i64>,
    /// Initial parameter file selection.
    pub initial_def: InitialDef,
    /// C-style OptTrans activation, disabled unless explicitly requested.
    pub enable_opt_trans: bool,
    /// C `-F` / `NFileFlushInterval`; `None` is C's default of 1.
    pub file_flush_interval: Option<i64>,
    /// C `-b` (`FlagBinary`): write `_varbin_` files instead of `_var` text files.
    pub binary_output: bool,
}

impl RunConfig {
    /// Construct the default optimization configuration for the given run length and mode.
    pub fn new(nsteps: i64, mode: impl Into<String>) -> Self {
        Self {
            nsteps,
            mode: mode.into(),
            nsmp: None,
            output_dir: None,
            seed: None,
            initial_def: InitialDef::Auto,
            enable_opt_trans: false,
            file_flush_interval: None,
            binary_output: false,
        }
    }
}

/// Run optimization with Julia's configuration, phase order and summary contract.
pub fn run_para_opt_from_namelist(
    namelist_path: impl AsRef<Path>,
    config: RunConfig,
) -> Result<RunSummary, String> {
    run_para_opt_from_namelist_with_reducer(namelist_path, config, &SingleProcessReducer)
}

/// Run optimization with a caller-provided all-reduce backend.
///
/// With the `mpi` feature, the application initializes `mpi::MpiContext` and
/// passes it as the [`Reducer`]. The application retains MPI ownership.
/// Serial callers can use [`run_para_opt_from_namelist`] without linking MPI.
pub fn run_para_opt_from_namelist_with_reducer<R: Reducer + ReducerAsDyn + ?Sized>(
    namelist_path: impl AsRef<Path>,
    config: RunConfig,
    reducer: &R,
) -> Result<RunSummary, String> {
    let parse = |enable_opt_trans| ExpertInput::parse(namelist_path, enable_opt_trans);
    run_para_opt_input(parse, config, reducer, None)
}

fn run_para_opt_input<R: Reducer + ReducerAsDyn + ?Sized>(
    load: impl FnOnce(bool) -> Result<ExpertInput, String>,
    config: RunConfig,
    reducer: &R,
    preflight: Option<&dyn Reducer>,
) -> Result<RunSummary, String> {
    let flags = TimerEnv::from_env();
    if flags.enabled() {
        run_para_opt_timed(
            load,
            config,
            reducer,
            preflight,
            &mut CTimer::<true>::new(),
            flags,
        )
    } else {
        run_para_opt_timed(
            load,
            config,
            reducer,
            preflight,
            &mut CTimer::<false>::new(),
            flags,
        )
    }
    .map(|(summary, _, _)| summary)
}

/// Run the production optimization entry point and also return this rank's final
/// sampler state and RNG, for rank-wise verification (#179). The numerical run
/// is identical to [`run_para_opt_from_namelist_with_reducer`].
pub fn run_para_opt_from_namelist_observed<R: Reducer + ReducerAsDyn + ?Sized>(
    namelist_path: impl AsRef<Path>,
    config: RunConfig,
    reducer: &R,
) -> Result<(RunSummary, VmcOptimizationState, Sfmt19937Rng), String> {
    run_para_opt_timed(
        |enable_opt_trans| ExpertInput::parse(namelist_path, enable_opt_trans),
        config,
        reducer,
        None,
        &mut CTimer::<false>::new(),
        TimerEnv::from_env(),
    )
}

fn validate_run_options(config: &RunConfig) -> Result<(), String> {
    if !matches!(config.mode.as_str(), "real" | "cmp" | "fsz") {
        return Err(format!(
            "mode must be :real, :cmp, or :fsz; got {}",
            config.mode
        ));
    }
    if config.nsteps <= 0 {
        return Err(format!("nsteps must be positive; got {}", config.nsteps));
    }
    if config.nsmp.is_some_and(|value| value <= 0) {
        return Err(format!(
            "nsmp must be positive when provided; got {}",
            config.nsmp.unwrap()
        ));
    }
    if config.file_flush_interval.is_some_and(|value| value < 1) {
        return Err(format!(
            "file_flush_interval must be a natural number when provided; got {}",
            config.file_flush_interval.unwrap()
        ));
    }
    Ok(())
}

fn validate_optimization_window(nsteps: i64, nsmp: i64) -> Result<(), String> {
    if nsmp <= 0 {
        return Err(format!("effective nsmp must be positive; got {nsmp}"));
    }
    if nsteps < nsmp {
        return Err(format!("nsteps ({nsteps}) must be >= nsmp ({nsmp})"));
    }
    Ok(())
}

fn prepare_para_opt<const TIMED: bool, R: Reducer + ?Sized>(
    input: Result<ExpertInput, String>,
    config: &RunConfig,
    reducer: &R,
    timer: &mut CTimer<TIMED>,
) -> Result<(ExpertModeData, i64, Sfmt19937Rng), String> {
    let parsed = (|| {
        let input = input?;
        if input.enable_opt_trans != config.enable_opt_trans {
            return Err("OptTrans configuration differs from parsed input".into());
        }
        input.start_timer(timer);
        let ExpertInput {
            data,
            namelist_path,
            ..
        } = input;
        crate::validation::validate_para_opt(&data)?;
        crate::validation::validate_reducer_rank(&data, reducer)?;
        let effective_nsmp = config.nsmp.unwrap_or(data.modpara.nsr_opt_itr_smp);
        if effective_nsmp <= 0 {
            return Err(format!(
                "effective nsmp must be positive; got {effective_nsmp}"
            ));
        }
        validate_optimization_window(config.nsteps, effective_nsmp)?;
        Ok((data, effective_nsmp, namelist_path))
    })();
    let (mut data, effective_nsmp, namelist_path) =
        collective_result(parsed, reducer, "optimization parse/validation")?;

    // Preserve Julia's init -> initial.def -> In*.def -> sync -> QP phase order.
    let actual_seed = resolve_rnd_seed(
        data.modpara.rnd_seed,
        config.seed,
        reducer.seed_offset(),
        reducer,
    )?;
    let mut rng = seeded_rng_with_reducer(actual_seed, reducer)?;
    timer.start(13);
    collective_result(
        init_parameter(&mut data, &mut rng).map_err(str::to_string),
        reducer,
        "optimization complex declaration/initialization",
    )?;
    let loaded = (|| {
        config.initial_def.load(&mut data, &namelist_path)?;
        apply_input_parameters(&mut data, &namelist_path)?;
        Ok(())
    })();
    collective_result(loaded, reducer, "optimization parameter load")?;
    Ok((data, effective_nsmp, rng))
}

fn run_para_opt_timed<const TIMED: bool, R: Reducer + ReducerAsDyn + ?Sized>(
    load: impl FnOnce(bool) -> Result<ExpertInput, String>,
    config: RunConfig,
    reducer: &R,
    preflight: Option<&dyn Reducer>,
    timer: &mut CTimer<TIMED>,
    flags: TimerEnv,
) -> Result<(RunSummary, VmcOptimizationState, Sfmt19937Rng), String> {
    timer.reset();
    timer.diagnostics = flags;
    // A group that rejected the options skips the parse agreement but must
    // still report its failure to other MultiDef groups at the job boundary.
    let prepared = collective_result(
        validate_run_options(&config),
        reducer,
        "optimization configuration",
    )
    .and_then(|()| prepare_para_opt(load(config.enable_opt_trans), &config, reducer, timer));
    let (mut data, effective_nsmp, mut rng) = match preflight {
        Some(world) => collective_result(prepared, world, "MultiDef parameter preparation"),
        None => prepared,
    }?;
    // C SyncModifiedParameter(comm0): publish root parameters before local gauge fixing.
    sync_modified(&mut data, reducer);
    timer.stop(13);
    init_qp_weight(&mut data);
    timer.stop(1);
    data.modpara.nsr_opt_itr_step = config.nsteps;
    data.modpara.nsr_opt_itr_smp = effective_nsmp;
    let mut state = collective_result(
        state_from_data(&data),
        reducer,
        "optimization state construction",
    )?;
    let output_dir = optimization_output_directory(config.output_dir, reducer)?;
    vmc_para_opt_timed(
        &mut data,
        &mut state,
        &mut rng,
        Some(&output_dir),
        reducer,
        OptimizationOptions {
            file_flush_interval: config.file_flush_interval,
            binary_output: config.binary_output,
            ..OptimizationOptions::default()
        },
        timer,
    )?;
    timer.stop(0);
    let final_result = (|| {
        if TIMED && reducer.is_output_root() {
            timer
                .write_para_opt(&output_dir, "zvo")
                .map_err(|error| error.to_string())?;
            if flags.any_diag() {
                timer
                    .write_diag(&output_dir, "zvo")
                    .map_err(|error| error.to_string())?;
            }
        }
        if reducer.is_output_root() {
            read_run_summary(&data, &output_dir)
        } else {
            // Julia's non-output ranks return metadata without file readback.
            Ok(RunSummary {
                status: 0,
                output_dir,
                zvo_first_n: Vec::new(),
                ctest_values: Vec::new(),
                final_energy_per_site: f64::NAN,
                effective_nsteps: data.modpara.nsr_opt_itr_step as usize,
                effective_nsmp: data.modpara.nsr_opt_itr_smp as usize,
            })
        }
    })();
    let summary = collective_result(final_result, reducer, "optimization final output/summary")?;
    Ok((summary, state, rng))
}

fn optimization_output_directory<R: Reducer + ?Sized>(
    path: Option<PathBuf>,
    reducer: &R,
) -> Result<PathBuf, String> {
    let root = reducer.is_output_root();
    let needs_path = !root && path.is_none();
    // Resolve each directory on the rank that owns it. A peer using the
    // root's path may have a different working directory or filesystem.
    let local = (|| {
        let path = match path {
            Some(path) => {
                std::fs::create_dir_all(&path).map_err(|error| error.to_string())?;
                path
            }
            None if root => fresh_output_directory()?,
            None => return Ok(None),
        };
        std::fs::canonicalize(path)
            .map(Some)
            .map_err(|error| error.to_string())
    })();
    let mut status = [i64::from(local.is_err()), i64::from(needs_path)];
    reducer.allreduce_sum_i64(&mut status);
    let [failed, requests] = status;
    let local = agreed_result(local, failed != 0, "optimization output directory")?;
    if requests == 0 {
        return local.ok_or_else(|| "missing local output directory".into());
    }

    // A single request requires the whole communicator to join both broadcasts.
    // Explicit paths stay local, even when other ranks use the root's path.
    let mut bytes = Vec::new();
    if let Some(path) = local.as_ref().filter(|_| root) {
        bytes.extend(
            path.as_os_str()
                .as_encoded_bytes()
                .iter()
                .copied()
                .map(i64::from),
        );
    }
    let mut length = [bytes.len() as i64];
    collective_result(
        reducer.broadcast_i64(0, &mut length),
        reducer,
        "output path length broadcast",
    )?;
    bytes.resize(length[0] as usize, 0);
    collective_result(
        reducer.broadcast_i64(0, &mut bytes),
        reducer,
        "output path broadcast",
    )?;
    let bytes = bytes.into_iter().map(|value| value as u8).collect();
    #[cfg(unix)]
    let shared = {
        use std::os::unix::ffi::OsStringExt;
        PathBuf::from(std::ffi::OsString::from_vec(bytes))
    };
    #[cfg(not(unix))]
    let shared = collective_result(
        String::from_utf8(bytes)
            .map(PathBuf::from)
            .map_err(|error| error.to_string()),
        reducer,
        "output path decode",
    )?;
    Ok(local.unwrap_or(shared))
}

fn fresh_output_directory() -> Result<std::path::PathBuf, String> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    loop {
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("mvmc-run-{}-{id}", std::process::id()));
        match std::fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.to_string()),
        }
    }
}

/// Sum the per-rank sample accumulators before normalization and SR.
///
/// Sampling buffers remain rank-local; only quantities that feed the global
/// weighted averages are reduced.  This mirrors Julia's `WeightAverage!`
/// boundary and keeps rank-local configurations available for diagnostics.
fn reduce_accumulators<R: Reducer + ?Sized>(
    state: &mut VmcOptimizationState,
    reducer: &R,
    all_complex: bool,
    storage: SrStorage,
) {
    let mut energy = [
        state.energy.wc,
        state.energy.etot,
        state.energy.etot2,
        state.energy.sztot,
        state.energy.sztot2,
    ];
    reducer.allreduce_sum_c64(&mut energy);
    if !state.gc.samples.is_empty() {
        crate::gc::reduce(state, reducer, energy[0].re);
    }
    [
        &mut state.energy.wc,
        &mut state.energy.etot,
        &mut state.energy.etot2,
        &mut state.energy.sztot,
        &mut state.energy.sztot2,
    ]
    .into_iter()
    .zip(energy)
    .for_each(|(dst, value)| *dst = value);

    // vmcmain.c selects exactly one WeightAverageSROpt branch by AllComplexFlag.
    // Allocated inactive shadow buffers must not introduce extra collectives.
    let sr = &mut state.sr_opt;
    if all_complex {
        let count = storage.oo_len(2 * sr.sr_opt_size);
        reducer.allreduce_sum_c64(&mut sr.sr_opt_oo[..count]);
        reducer.allreduce_sum_c64(&mut sr.sr_opt_ho);
    } else {
        let count = storage.oo_len(sr.sr_opt_size);
        reducer.allreduce_sum_f64(&mut sr.sr_opt_oo_real[..count]);
        reducer.allreduce_sum_f64(&mut sr.sr_opt_ho_real);
    }
    if let Some(phys) = state.phys_quantities.as_mut() {
        reducer.allreduce_sum_c64(&mut phys.phys_cis_ajs);
        reducer.allreduce_sum_c64(&mut phys.phys_cis_ajs_ckt_alt);
        reducer.allreduce_sum_c64(&mut phys.phys_cis_ajs_ckt_alt_dc);
        if !phys.phys_n_body_g.is_empty() {
            reducer.allreduce_sum_c64(&mut phys.phys_n_body_g);
        }
        if !phys.phys_twist.is_empty() {
            reducer.allreduce_sum_c64(&mut phys.phys_twist);
        }
        reducer.allreduce_sum_c64(&mut phys.phys_lanczos_qqqq);
        reducer.allreduce_sum_c64(&mut phys.phys_lanczos_qcisajsq);
        reducer.allreduce_sum_c64(&mut phys.phys_lanczos_qcisajscktaltq);
        reducer.allreduce_sum_c64(&mut phys.phys_lanczos_qcisajscktaltq_dc);
    }
}

#[cfg(test)]
mod mpi_tests;

#[cfg(test)]
mod sr_output_tests;

fn read_run_summary(data: &ExpertModeData, output_dir: &Path) -> Result<RunSummary, String> {
    let nsteps = data.modpara.nsr_opt_itr_step as usize;
    let nsmp = data.modpara.nsr_opt_itr_smp as usize;
    let path = output_dir.join(crate::io::opt_filename(data, "out"));
    let text = std::fs::read_to_string(&path).map_err(|error| error.to_string())?;
    let lines: Vec<_> = text.lines().map(|line| line.trim().to_owned()).collect();
    if lines.len() < nsteps {
        return Err(format!(
            "expected at least {nsteps} output rows, found {} at {}",
            lines.len(),
            path.display()
        ));
    }
    let zvo_first_n = lines[..nsteps].to_vec();
    let rows: Vec<Vec<f64>> = zvo_first_n
        .iter()
        .map(|line| {
            line.split_whitespace()
                .map(|token| token.parse::<f64>().map_err(|error| error.to_string()))
                .collect()
        })
        .collect::<Result<_, _>>()?;
    if rows.iter().any(|row| row.len() < 2) {
        return Err(format!(
            "output must contain at least two columns for C ctest comparison: {}",
            path.display()
        ));
    }
    if data.modpara.nsite <= 0 {
        return Err("modpara.nsite must be positive to compute energy per site".into());
    }
    let window = &rows[nsteps - nsmp..nsteps];
    let ctest_values = (0..2)
        .map(|column| window.iter().map(|row| row[column]).sum::<f64>() / nsmp as f64)
        .collect();
    Ok(RunSummary {
        status: 0,
        output_dir: output_dir.to_path_buf(),
        zvo_first_n,
        ctest_values,
        final_energy_per_site: rows[nsteps - 1][0] / data.modpara.nsite as f64,
        effective_nsteps: nsteps,
        effective_nsmp: nsmp,
    })
}

/// Select the execution mode from definition-level flags.
///
/// C does not infer complex mode from loaded imaginary coefficients. Both
/// initialization and execution must honor the model's declarations.
pub fn get_all_complex_flag(data: &ExpertModeData) -> Result<bool, String> {
    let declared = mvmc_expert_parsers::utils::parameter_init::all_complex_flag(data)
        .map_err(str::to_string)?;
    if !data.complex_flags.is_empty() {
        return Ok(data.complex_flags.iter().any(|&flag| flag != 0));
    }
    Ok(declared)
}

/// Resolve the seed integer before the runner's separate SFMT UInt32 conversion.
///
/// An explicit override takes precedence, including negative overrides. Without
/// an override, nonnegative input is used directly (zero remains zero); negative
/// input uses one output-root Unix clock value broadcast through the reducer.
/// The caller-supplied group offset is then added with existing wrapping i64
/// arithmetic. Passing the parser's default11272 preserves that default.
///
/// This retains Julia's public resolution lifecycle and C's base-plus-group
/// seeding order without initializing or drawing from an RNG. A returned value
/// is not necessarily a valid SFMT seed: runners subsequently check UInt32
/// conversion. No absolute-value conversion or reseeding repair is performed.
///
/// Group-offset conversion, root-clock and broadcast errors propagate
/// collectively through the existing reducer contract. Every participating rank
/// must enter this function with consistent override/input policy. The clock is
/// not queried for explicit overrides or nonnegative input.
pub fn resolve_rnd_seed<R: Reducer + ?Sized>(
    rnd_seed: i64,
    seed_override: Option<i64>,
    group1: usize,
    reducer: &R,
) -> Result<i64, String> {
    Ok(resolve_seed_with_reducer(rnd_seed, seed_override, group1, reducer, unix_seconds)?.local)
}

#[derive(Debug)]
struct ResolvedSeed {
    base: i64,
    local: i64,
}

fn phys_cal_rng<R: Reducer + ?Sized>(
    data: &mut ExpertModeData,
    seed: Option<i64>,
    reducer: &R,
) -> Result<Sfmt19937Rng, String> {
    let p = &mut data.modpara;
    let resolved = resolve_seed_with_reducer(
        p.rnd_seed,
        seed,
        reducer.seed_offset(),
        reducer,
        unix_seconds,
    )?;
    let rng = seeded_rng_with_reducer(resolved.local, reducer)?;
    if p.lanczos_mode == 1 && p.lanczos_estimator_mode == 1 {
        // Stabilized streams mix the group index separately from the base
        // seed. Only the SFMT initialization above adds the group offset.
        p.rnd_seed = resolved.base;
    }
    Ok(rng)
}

fn unix_seconds() -> Result<i64, String> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|error| format!("cannot resolve time-based RndSeed: {error}"))
        .and_then(|duration| {
            i64::try_from(duration.as_secs())
                .map_err(|error| format!("cannot convert time-based RndSeed: {error}"))
        })
}

fn resolve_seed_with_reducer<R: Reducer + ?Sized>(
    rnd_seed: i64,
    seed_override: Option<i64>,
    group1: usize,
    reducer: &R,
    unix_seconds: impl FnOnce() -> Result<i64, String>,
) -> Result<ResolvedSeed, String> {
    let group1_result = i64::try_from(group1)
        .map_err(|_| format!("MPI seed offset {group1} does not fit in the seed offset"));
    if reducer.any_failure(group1_result.is_err()) {
        return Err(group1_result
            .err()
            .unwrap_or_else(|| "MPI seed offset conversion failed collectively".into()));
    }
    let group1 = group1_result.expect("seed offset conversion succeeded collectively");
    let base = if let Some(seed) = seed_override {
        seed
    } else if rnd_seed < 0 {
        // Keep every rank in the collective even when the root clock fails.
        // [status, base], with status 0 for success and 1 for a clock error.
        let mut payload = if reducer.is_output_root() {
            match unix_seconds() {
                Ok(seed) => [0, seed],
                Err(_) => [1, 0],
            }
        } else {
            [0, 0]
        };
        collective_result(
            reducer.broadcast_i64(0, &mut payload),
            reducer,
            "seed broadcast",
        )?;
        if payload[0] != 0 {
            return Err("cannot resolve time-based RndSeed collectively".into());
        }
        payload[1]
    } else {
        rnd_seed
    };
    Ok(ResolvedSeed {
        base,
        local: base.wrapping_add(group1),
    })
}

fn seeded_rng(seed: i64) -> Result<Sfmt19937Rng, String> {
    let seed = u32::try_from(seed)
        .map_err(|_| format!("resolved SFMT seed {seed} is outside the UInt32 range"))?;
    Ok(Sfmt19937Rng::new(seed))
}

fn seeded_rng_with_reducer<R: Reducer + ?Sized>(
    seed: i64,
    reducer: &R,
) -> Result<Sfmt19937Rng, String> {
    let result = seeded_rng(seed);
    if reducer.any_failure(result.is_err()) {
        return Err(result
            .err()
            .unwrap_or_else(|| "resolved SFMT seed conversion failed collectively".into()));
    }
    result
}

#[cfg(test)]
mod seed_tests;

pub(crate) fn state_from_data(data: &ExpertModeData) -> Result<VmcOptimizationState, String> {
    let n_site = data.modpara.nsite.max(0) as usize;
    let n_elec = data.modpara.nelec.max(0) as usize;
    let n_proj = data.projection_layout().n_proj;
    let n_para = data.count_variational_parameters();
    let n_sp = data.modpara.nsp_gauss_leg.max(1) as usize;
    let n_mp = data.modpara.nmp_trans.unsigned_abs() as usize;
    let n_opt = data.n_qp_opt_trans.max(1) as usize;
    let n_qp_full = n_sp * n_mp * n_opt;
    let n_vmc_sample = data.modpara.nvmc_sample.max(0) as usize;
    let all_complex = get_all_complex_flag(data)?;
    let sr_opt = SROptData::with_storage(
        n_para + 1,
        n_vmc_sample,
        all_complex,
        SrStorage::for_run(data),
    );
    let mut state = VmcOptimizationState::with_sr_data(
        n_site,
        n_elec,
        n_proj,
        sr_opt,
        n_qp_full,
        n_vmc_sample,
        all_complex,
        data.i_flg_orbital_general != 0,
    );
    if data.modpara.vmc_calc_mode != 0 {
        let mut phys = crate::state::PhysicalQuantities::zeros(
            data.green_one_terms.len(),
            data.green_two_ex_terms.len(),
            data.green_two_terms.len(),
        );
        phys.phys_n_body_g
            .resize(data.n_body_g.len(), Complex64::ZERO);
        phys.phys_twist.resize(data.twist.len(), Complex64::ZERO);
        state.phys_quantities = Some(phys);
    }
    Ok(state)
}

/// Make real-FSZ sampling results visible to the shared observable kernels.
fn sync_real_fsz_shadow(state: &mut VmcOptimizationState) {
    crate::threading::copy_real_to_complex(
        state.slater_matrix.slater_elm.as_mut_slice(),
        state.slater_matrix.slater_elm_real.as_slice(),
    );
    crate::threading::copy_real_to_complex(
        state.slater_matrix.inv_m.as_mut_slice(),
        state.slater_matrix.inv_m_real.as_slice(),
    );
    crate::threading::copy_real_to_complex(
        &mut state.slater_matrix.pf_m,
        &state.slater_matrix.pf_m_real,
    );
}

#[cfg(test)]
mod mode_tests;

/// Summary returned by [`run_para_opt_from_namelist`].
///
/// Mirrors the `NamedTuple` returned by Julia's `run_para_opt_from_namelist`.
/// Non-output ranks return empty rows/means and NaN energy, without file readback.
/// Root readback errors still propagate collectively to every rank.
#[derive(Debug, Clone)]
pub struct RunSummary {
    /// Successful optimizer status (failures return an error).
    pub status: i32,
    /// Absolute output directory.
    pub output_dir: std::path::PathBuf,
    /// First effective_nsteps output rows, trimmed as in Julia.
    pub zvo_first_n: Vec<String>,
    /// Means of the first two columns over the final effective_nsmp rows.
    pub ctest_values: Vec<f64>,
    /// Last step's total energy divided by Nsite.
    pub final_energy_per_site: f64,
    /// NSROptItrStep used for this run.
    pub effective_nsteps: usize,
    /// NSROptItrSmp used for this run.
    pub effective_nsmp: usize,
}

fn accumulate_observables<const TIMED: bool, R: Reducer + ?Sized>(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    all_complex: bool,
    use_fsz: bool,
    timer: &mut CTimer<TIMED>,
    reducer: &R,
    repair: &mut crate::sampling::repair::SamplerRepair,
) {
    // Both runner lifecycles clear aggregates/scratch before entering this
    // scope. Samples are processed in their original order into the uniquely
    // owned rank-local buffers, just as in C VMCMainCal. A second cache would
    // duplicate the clear and copy the completed aggregates back into zeros.
    accumulate_observables_local(data, state, all_complex, use_fsz, timer, reducer, repair);
    crate::sr::accumulator::publish_measurement_in_place(&mut state.sr_opt);
}

/// `repair` receives C's measurement drift records (develop vmccal.c:420-535, #743); pass
/// [`crate::sampling::repair::SamplerRepair::disabled`] outside PhysCal.
#[allow(clippy::too_many_arguments)]
fn accumulate_observables_local<const TIMED: bool, R: Reducer + ?Sized>(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    all_complex: bool,
    use_fsz: bool,
    timer: &mut CTimer<TIMED>,
    reducer: &R,
    repair: &mut crate::sampling::repair::SamplerRepair,
) {
    let diag = timer.diagnostics.maincal && !use_fsz;
    timer.start_diag(940, diag);
    timer.start_diag(941, diag);
    let n_site = data.modpara.nsite.max(0) as usize;
    let n_elec = data.modpara.nelec.max(0) as usize;
    let n_size = 2 * n_elec;
    let n_qp_full = state.slater_matrix.pf_m.len();
    let n_vmc_sample = data.modpara.nvmc_sample.max(0) as usize;
    let n_proj = data.projection_layout().n_proj;
    let sr_opt_size = state.sr_opt.sr_opt_size;
    let eps = data.modpara.lanczos_guide_eps;
    let mut guide = (eps > 0.0).then(crate::lanczos::guide::GuideStats::default);
    // vmccal.c evaluates the higher powers only in the PhysCal branch.
    let measure_lanczos = data.modpara.vmc_calc_mode == 1 && data.modpara.lanczos_mode > 0;
    let checked_lanczos =
        measure_lanczos && (use_fsz || data.backflow.is_some()) && data.modpara.lanczos_mode == 1;
    let fsz_lanczos = use_fsz && checked_lanczos;
    let mut accounting = crate::state::LanczosAccounting::default();
    let rank = reducer.rank();
    // C 1.5.0 setmemory.c:607–609. The parser normalizes file NSRCG=2 to
    // sampled CG with diagonal scaling before the runner allocates its state.
    let sampled_cg = SrStorage::for_run(data) == SrStorage::Sampled;
    let use_store = data.modpara.nstore_o != 0 || sampled_cg;
    if !sampled_cg && data.modpara.vmc_calc_mode == 0 {
        state.sr_opt.ensure_direct_moments();
    }
    // develop vmccal.c:1008-1014 clears the support rows of the bin (#743).
    if let Some(phys) = state.phys_quantities.as_mut() {
        phys.lanczos_support.clear();
        phys.lanczos_sample_count = 0;
        phys.lanczos2_samples.clear();
        if measure_lanczos {
            phys.lanczos_support.resize(
                n_vmc_sample,
                [0.0; crate::lanczos::support::SUPPORT_SAMPLE_WIDTH],
            );
        }
        phys.lanczos_support_error = None;
    }
    state.sr_opt.sr_opt_o_store.fill(Complex64::new(0.0, 0.0));
    state.sr_opt.sr_opt_o_store_real.fill(0.0);
    let n_rbm = data.count_rbm_parameters();
    let rbm_diff = (!use_fsz && n_rbm > 0 && data.modpara.vmc_calc_mode == 0).then(|| {
        let cfg = crate::sampling::rbm::RbmConfig::from(data);
        let plan = crate::sampling::rbm::RbmDiffPlan::new(&cfg);
        (cfg, plan)
    });
    let n_orb_total = n_slater(data);
    let pool = crate::state::ThreadedPfaPackWorkspace::new(n_size, 1);

    timer.stop_diag(941, diag);
    timer.stop_diag(940, diag);
    // C VMCMainCal(comm_child1), vmccal.c:103–114. The saved chain and its
    // allocation remain full length even for ranks with no measurement work.
    let measurement_range = if reducer.supports_grouped_sampling() {
        crate::parallel::partition_range(n_vmc_sample, reducer.world_size(), reducer.rank())
    } else {
        // NSplitSize=1 makes comm_child1 MPI_COMM_SELF, not comm0/world.
        // Every independent chain measures all its own saved configurations.
        0..n_vmc_sample
    };
    // Issue #422: stage A (Pfaffian/inverse tables) runs for a batch of samples, stage B
    // (the unchanged per-sample consumers) then runs in sample order, so every accumulation
    // keeps the C order. Batch size 1 is the former serial loop. See `measurement_batch`.
    let mut batch = std::mem::take(&mut state.measurement_batch);
    let samples: Vec<usize> = measurement_range.collect();
    // Stage A (issues #422, #785): real, non-FSZ samples build their tables in one batched call
    // per chunk (byte-identical to `calc_m_all_real`, #613); complex and FSZ samples call the
    // C-order `calc_m_all_*` per sample.
    let pfaffian_batched = !all_complex && !use_fsz && data.backflow.is_none();
    // Stage B (issues #519, #778): the tenferro measurement stage is the only consumer. Each
    // measurement owns one, so concurrent walkers never serialize on a shared engine.
    let mut measurement = crate::tenferro_measurement::TenferroMeasurement::new();
    let batch_size = crate::measurement_batch::resolve_batch_size(samples.len(), n_qp_full);
    batch.configure(n_size, n_qp_full, batch_size, all_complex);
    let slater_offset_stage_b = 2 * (1 + n_proj + if use_fsz { 0 } else { n_rbm });
    let slater_len_stage_b = if data.backflow.is_none()
        && data.modpara.vmc_calc_mode == 0
        && n_orb_total > 0
        && slater_offset_stage_b < state.sr_opt.sr_opt_o.len()
    {
        (2 * n_orb_total).min(state.sr_opt.sr_opt_o.len() - slater_offset_stage_b)
    } else {
        0
    };
    // One pair can legitimately occupy site zero with both spins. Only
    // multiple pairs at that site would violate the Pauli principle.
    let skip_zero_placeholder = n_elec != 1 && data.backflow.is_none();
    let measure_rbm = !use_fsz && data.has_rbm_terms();
    let mut calculate_samples = || {
        // C INFO of a failed measurement refactor, per slot of the chunk (-1 when the batched
        // stage reports the failure).
        let mut factor_info = vec![-1_i32; batch_size];
        for chunk in samples.chunks(batch_size) {
            factor_info.fill(-1);
            if pfaffian_batched {
                // ---- stage A: one batched call per chunk ---------------------------------------
                let mut active = Vec::with_capacity(chunk.len());
                for (slot, &sample) in chunk.iter().enumerate() {
                    timer.start_diag(940, diag);
                    timer.start_diag(942, diag);
                    let ele_idx = state.electron_config.ele_idx_slice(sample);
                    if (skip_zero_placeholder && ele_idx.iter().all(|&v| v == 0))
                        || ele_idx.iter().all(|&v| v < 0)
                    {
                        batch.status[slot] = SlotStatus::Skipped;
                    } else {
                        batch.ele_idx[slot * n_size..(slot + 1) * n_size].copy_from_slice(ele_idx);
                        batch.status[slot] = SlotStatus::Ready;
                        active.push(slot);
                    }
                    timer.stop_diag(942, diag);
                    timer.stop_diag(940, diag);
                }
                timer.start(40);
                crate::measurement_batch::stage_a_pfaffian(
                    &state.slater_matrix.slater_elm_real,
                    &mut batch,
                    &active,
                    n_site,
                    n_elec,
                    n_qp_full,
                );
                timer.stop(40);
            } else {
                // ---- stage A: tables for every sample of the batch -------------------------------
                for (slot, &sample) in chunk.iter().enumerate() {
                    timer.start_diag(940, diag);
                    timer.start_diag(942, diag);
                    let ele_idx = state.electron_config.ele_idx_slice(sample);
                    if (skip_zero_placeholder && ele_idx.iter().all(|&v| v == 0))
                        || ele_idx.iter().all(|&v| v < 0)
                    {
                        batch.status[slot] = SlotStatus::Skipped;
                        timer.stop_diag(942, diag);
                        timer.stop_diag(940, diag);
                        continue;
                    }
                    batch.ele_idx[slot * n_size..(slot + 1) * n_size].copy_from_slice(ele_idx);
                    timer.stop_diag(942, diag);
                    timer.stop_diag(940, diag);
                    // The batch slot's tables become the working tables while the sample is built
                    // (pointer swap, no copy) and are swapped back afterwards.
                    swap_batch_tables(
                        state,
                        &mut batch.real,
                        &mut batch.complex,
                        slot,
                        all_complex,
                    );
                    timer.start(40);
                    // Refresh Pfaffian for the saved walker.
                    let ele_idx = &batch.ele_idx[slot * n_size..(slot + 1) * n_size];
                    let info = if data.backflow.is_some() && use_fsz {
                        crate::backflow::fsz::evaluate(
                            data,
                            ele_idx,
                            state.electron_config.ele_num_slice(sample),
                            state.electron_config.ele_spn_slice(sample),
                            true,
                            Some(&mut state.slater_matrix),
                        )
                        .err()
                    } else if data.backflow.is_some() {
                        crate::backflow::refresh(
                            data,
                            ele_idx,
                            state.electron_config.ele_num_slice(sample),
                            &mut state.slater_matrix,
                        )
                        .err()
                    } else if use_fsz {
                        let ele_spn = state.electron_config.ele_spn_slice(sample).to_vec();
                        refresh_fsz_observation_matrix(
                            data,
                            state,
                            all_complex,
                            ele_idx,
                            &ele_spn,
                            &pool,
                        )
                        .err()
                    } else if all_complex {
                        // C `CalculateMAll` operation order (#449), as the other measurement paths.
                        crate::pfaffian::calc_m_all_complex_production(
                            ele_idx,
                            &state.slater_matrix.slater_elm,
                            &mut state.slater_matrix.inv_m,
                            &mut state.slater_matrix.pf_m,
                            0,
                            n_qp_full,
                            n_site,
                            n_elec,
                            &pool,
                        )
                        .err()
                    } else {
                        crate::pfaffian::calc_m_all_real(
                            ele_idx,
                            &state.slater_matrix.slater_elm_real,
                            &mut state.slater_matrix.inv_m_real,
                            &mut state.slater_matrix.pf_m_real,
                            0,
                            n_qp_full,
                            n_site,
                            n_elec,
                            &pool,
                        )
                        .err()
                    };
                    timer.stop(40);
                    swap_batch_tables(
                        state,
                        &mut batch.real,
                        &mut batch.complex,
                        slot,
                        all_complex,
                    );
                    if let Some(error) = &info {
                        factor_info[slot] = calc_m_all_c_info(error);
                        batch.status[slot] = SlotStatus::Failed;
                        continue;
                    }
                    batch.status[slot] = SlotStatus::Ready;
                }
            }
            // ---- stage B: per-sample consumers, in sample order -------------------------------
            for (slot, &sample) in chunk.iter().enumerate() {
                if let Some(stats) = &mut guide {
                    stats.samples += 1.0;
                    if batch.status[slot] != SlotStatus::Ready {
                        stats.skipped += 1.0;
                    }
                }
                if batch.status[slot] != SlotStatus::Ready {
                    // develop vmccal.c:428-432: a failed refactor skips the sample.
                    if batch.status[slot] == SlotStatus::Failed {
                        repair.measure_factor_failure(sample, factor_info[slot]);
                    }
                    continue;
                }
                timer.start_diag(940, diag);
                timer.start_diag(942, diag);
                let ele_idx = &batch.ele_idx[slot * n_size..(slot + 1) * n_size];
                let ele_cfg = state.electron_config.ele_cfg_slice(sample).to_vec();
                let ele_num = state.electron_config.ele_num_slice(sample).to_vec();
                if measure_rbm {
                    state.electron_config.rbm_sample = Some(sample);
                }
                let ele_spn = if use_fsz {
                    state.electron_config.ele_spn_slice(sample).to_vec()
                } else {
                    Vec::new()
                };
                let ele_proj_cnt = if n_proj > 0 {
                    state.electron_config.ele_proj_cnt_slice(sample).to_vec()
                } else {
                    Vec::new()
                };
                timer.stop_diag(942, diag);
                timer.stop_diag(940, diag);
                timer.start_diag(940, diag);
                timer.start_diag(943, diag);
                swap_batch_tables(
                    state,
                    &mut batch.real,
                    &mut batch.complex,
                    slot,
                    all_complex,
                );
                if !all_complex {
                    // The real Slater derivative reads the real inverse; refresh the complex
                    // inverse planes only for consumers that still need them.
                    // Normal PhysCal without SR or Lanczos only reads the real tables.
                    // FSZ Green functions read the complex inverse, which must track
                    // this slot even when the batch was filled with real tables.
                    let physcal_without_sr = !use_fsz
                        && data.modpara.vmc_calc_mode != 0
                        && data.modpara.lanczos_mode == 0;
                    if !physcal_without_sr
                        && (use_fsz
                            || data.modpara.vmc_calc_mode != 0
                            || !crate::slater_derivative::real_slater_derivative_available(
                                data, n_qp_full,
                            ))
                    {
                        for qp in 0..n_qp_full {
                            let real_plane = state.slater_matrix.inv_m_real.qp_matrix_slice(qp);
                            // Copy only the matrix, leaving the per-QP inverse pad untouched.
                            crate::threading::copy_real_to_complex(
                                &mut state.slater_matrix.inv_m.qp_matrix_slice_mut(qp)
                                    [..n_size * n_size],
                                &real_plane[..n_size * n_size],
                            );
                        }
                    }
                    crate::threading::copy_real_to_complex(
                        &mut state.slater_matrix.pf_m[..n_qp_full],
                        &state.slater_matrix.pf_m_real[..n_qp_full],
                    );
                }
                timer.stop_diag(943, diag);
                timer.stop_diag(940, diag);
                timer.start_diag(940, diag);
                timer.start_diag(944, diag);
                let ip = if all_complex || (use_fsz && data.backflow.is_some()) {
                    crate::observables::calculate_ip_complex(
                        &state.slater_matrix.pf_m,
                        0,
                        n_qp_full,
                        data,
                    )
                } else {
                    Complex64::new(
                        crate::observables::calculate_ip_real(
                            &state.slater_matrix.pf_m_real,
                            0,
                            n_qp_full,
                            data,
                        ),
                        0.0,
                    )
                };
                timer.stop_diag(944, diag);
                timer.stop_diag(940, diag);
                if fsz_lanczos && data.backflow.is_some() && !ip.is_finite() {
                    // VMC_BF_MainCal_fsz skips this before even the energy check.
                    continue;
                }
                // develop vmccal.c:445-447: the drift of the saved weight.
                if repair.logging() {
                    let x = crate::sampling::projection::log_proj_val(&ele_proj_cnt, data);
                    let log_abs_ip = mvmc_expert_parsers::utils::c_math::log(ip.norm());
                    let stored = if data.backflow.is_some() || data.modpara.reweight == 1 {
                        state.electron_config.sampled_log_weight[sample]
                    } else {
                        repair.stored_log_weight(sample)
                    };
                    repair.measure(log_abs_ip, x, stored);
                }
                timer.start_diag(940, diag);
                timer.start_diag(945, diag);
                if !fsz_lanczos
                    && guide.is_none()
                    && data.backflow.is_none()
                    && data.modpara.reweight != 1
                    && ip.norm() < 1.0e-100
                {
                    // Rust's (Julia's) skip of a vanishing amplitude has no C branch; C goes on
                    // to the energy. It is recorded as C's energy skip (outcome 2).
                    repair.measure_finish(
                        sample,
                        1.0,
                        f64::NAN,
                        crate::sampling::repair::MeasureOutcome::SkipEnergy,
                    );
                    timer.stop_diag(945, diag);
                    timer.stop_diag(940, diag);
                    continue;
                }
                let w = if let Some(stats) = &mut guide {
                    let sums = crate::lanczos::guide::sums(
                        data,
                        &state.slater_matrix.pf_m_real,
                        0..n_qp_full,
                    );
                    let x = crate::sampling::projection::log_proj_val(&ele_proj_cnt, data);
                    stats
                        .weight(
                            sums,
                            eps,
                            x,
                            state.electron_config.sampled_log_weight[sample],
                        )
                        .unwrap_or(0.0)
                } else if data.modpara.reweight == 1 {
                    let x = crate::sampling::projection::log_proj_val(&ele_proj_cnt, data);
                    let mut log_weight =
                        2.0 * (mvmc_expert_parsers::utils::c_math::log(ip.norm()) + x);
                    if !use_fsz && data.has_rbm_terms() {
                        log_weight += state.electron_config.sampled_rbm_log_weight[sample];
                    }
                    mvmc_expert_parsers::utils::c_math::exp(
                        log_weight - state.electron_config.sampled_log_weight[sample],
                    )
                } else {
                    1.0
                };
                timer.stop_diag(945, diag);
                timer.stop_diag(940, diag);
                if !w.is_finite() || (guide.is_some() && w == 0.0) {
                    if guide.is_none() {
                        repair.measure_finish(
                            sample,
                            w,
                            f64::NAN,
                            crate::sampling::repair::MeasureOutcome::SkipWeight,
                        );
                    }
                    continue;
                }
                timer.start(41);
                let mut slater_diff_buf: Option<Vec<Complex64>> = None;
                // The Slater derivative is computed here with the local energy and its
                // block is stored below, at the same point in the sample order.
                let e = {
                    let mut input = crate::tenferro_measurement::MeasurementInput {
                        data,
                        state,
                        ip,
                        ele_idx,
                        ele_cfg: &ele_cfg,
                        ele_num: &ele_num,
                        ele_proj_cnt: &ele_proj_cnt,
                        ele_spn: &ele_spn,
                    };
                    let out = measurement
                        .measure_sample(&mut input, slater_len_stage_b, timer)
                        .unwrap_or_else(|error| panic!("measurement stage failed: {error}"));
                    if !out.slater_diff.is_empty() {
                        slater_diff_buf = Some(out.slater_diff);
                    }
                    out.local_energy
                };
                timer.stop(41);
                // backflow_vmc.c checks the parts independently. Overflow of
                // their sum must not remove a trial from the Lanczos denominator.
                let finite_energy = if !use_fsz && data.backflow.is_some() {
                    e.is_finite()
                } else {
                    (e.re + e.im).is_finite()
                };
                if !finite_energy {
                    if let Some(stats) = &mut guide {
                        stats.skipped += 1.0;
                    }
                    repair.measure_finish(
                        sample,
                        w,
                        e.re,
                        crate::sampling::repair::MeasureOutcome::SkipEnergy,
                    );
                    continue;
                }
                // The Lanczos path evaluates H on each moved configuration.
                let second_moment = if fsz_lanczos {
                    // Check the entire local vector before committing even the
                    // ordinary energy, weight, Green functions or support row.
                    let context = crate::observables::NodalContext {
                        data,
                        state,
                        ele_idx,
                        ele_cfg: &ele_cfg,
                        ele_num: &ele_num,
                        ele_proj_cnt: &ele_proj_cnt,
                        ip,
                    };
                    let mode = match (all_complex, data.backflow.is_some()) {
                        (true, false) => lanczos_accounting::Mode::Complex,
                        (true, true) => lanczos_accounting::Mode::BackflowComplex,
                        (false, false) => lanczos_accounting::Mode::Real,
                        (false, true) => lanczos_accounting::Mode::BackflowReal,
                    };
                    let h2 =
                        accounting.check(sample, rank, mode, ip, e, || context.fsz_h2(e, &ele_spn));
                    match h2 {
                        Some(value) => Some(value),
                        None if accounting.fatal.is_some() => return,
                        None => continue,
                    }
                } else if measure_lanczos && !use_fsz {
                    let candidate = crate::observables::calculate_lanczos_h2_transfer(
                        e,
                        ip,
                        data,
                        state,
                        ele_idx,
                        &ele_cfg,
                        &ele_num,
                        &ele_proj_cnt,
                        all_complex,
                    );
                    let h2 = candidate.unwrap_or(Complex64::new(f64::NAN, 0.0));
                    if checked_lanczos && !accounting.check_normal_backflow(sample, rank, h2) {
                        repair.measure_lanczos_reject(sample, w, e.re, candidate.is_none());
                        continue;
                    }
                    // C vmccal.c checks the guided LSLQ after measuring
                    // the ordinary energy and Green functions. Only omit
                    // this sample's QQQQ and support row on failure.
                    if let Some(stats) = guide.as_mut().filter(|_| !h2.re.is_finite()) {
                        stats.skipped += 1.0;
                        None
                    } else {
                        Some(h2)
                    }
                } else {
                    None
                };
                repair.measure_finish(
                    sample,
                    w,
                    e.re,
                    crate::sampling::repair::MeasureOutcome::Accumulate,
                );
                timer.start_diag(940, diag);
                timer.start_diag(946, diag);
                let sz = crate::observables::calculate_sz(&ele_num, n_site);

                state.energy.wc += Complex64::new(w, 0.0);
                state.energy.etot += Complex64::new(w, 0.0) * e;
                state.energy.etot2 += Complex64::new(w, 0.0) * e.conj() * e;
                state.energy.sztot += Complex64::new(w * sz, 0.0);
                state.energy.sztot2 += Complex64::new(w * sz * sz, 0.0);

                if let Some(h2) = second_moment {
                    let step2 = data.modpara.lanczos_step == 2;
                    let mut power = [Complex64::ONE, e, h2, Complex64::ZERO];
                    if step2 {
                        power[3] = crate::observables::NodalContext {
                            data,
                            state,
                            ele_idx,
                            ele_cfg: &ele_cfg,
                            ele_num: &ele_num,
                            ele_proj_cnt: &ele_proj_cnt,
                            ip,
                        }
                        .third_power(e, h2);
                    }
                    if let Some(phys) = state.phys_quantities.as_mut() {
                        let width = if step2 { 4 } else { 3 };
                        let row = if all_complex {
                            crate::lanczos::support::record_support_sample_complex(
                                &power[..width],
                                w,
                            )
                        } else {
                            crate::lanczos::support::record_support_sample_real(
                                &power.map(|z| z.re)[..width],
                                w,
                            )
                        };
                        match row {
                            Ok(row) => phys.lanczos_support[sample] = row,
                            Err(error) => {
                                phys.lanczos_support_error.get_or_insert((sample, error));
                            }
                        }
                        if step2 {
                            phys.lanczos2_samples.push((power, w));
                        } else {
                            let _ = crate::lanczos::accumulate_lanczos_qqqq(
                                &mut phys.phys_lanczos_qqqq,
                                w,
                                if fsz_lanczos && !all_complex {
                                    Complex64::from(e.re)
                                } else {
                                    e
                                },
                                h2,
                                all_complex,
                            );
                        }
                    }
                }

                if state.phys_quantities.is_some() && use_fsz {
                    crate::observables::calculate_green_func_fsz_timed(
                        data,
                        state,
                        w,
                        ip,
                        ele_idx,
                        &ele_cfg,
                        &ele_num,
                        &ele_proj_cnt,
                        &ele_spn,
                        timer,
                    );
                } else if state.phys_quantities.is_some() {
                    let (one_body, direct) = crate::observables::ordinary_green_values(
                        data,
                        state,
                        ip,
                        ele_idx,
                        &ele_cfg,
                        &ele_num,
                        &ele_proj_cnt,
                    );
                    let lanczos_green = if measure_lanczos && data.modpara.lanczos_mode > 1 {
                        Some(crate::observables::calculate_lanczos_green(
                            e,
                            ip,
                            data,
                            state,
                            ele_idx,
                            &ele_cfg,
                            &ele_num,
                            &ele_proj_cnt,
                            &one_body,
                            &direct,
                            all_complex,
                        ))
                    } else {
                        None
                    };
                    let context = crate::observables::NodalContext {
                        data,
                        state,
                        ele_idx,
                        ele_cfg: &ele_cfg,
                        ele_num: &ele_num,
                        ele_proj_cnt: &ele_proj_cnt,
                        ip,
                    };
                    let n_body: Vec<_> = data
                        .n_body_g
                        .iter()
                        .map(|factors| context.n_body(factors, None))
                        .collect();
                    let phys = state.phys_quantities.as_mut().expect("checked above");
                    timer.start(54);
                    crate::observables::accumulate_twist(&mut phys.phys_twist, data, &ele_num, w);
                    timer.stop(54);
                    for (dst, src) in phys.phys_n_body_g.iter_mut().zip(n_body) {
                        *dst += w * src;
                    }
                    for (index, value) in one_body.iter().copied().enumerate() {
                        phys.local_cis_ajs[index] = value;
                        phys.phys_cis_ajs[index] += w * value;
                    }
                    crate::observables::accumulate_two_body_gex_sample(
                        &mut phys.phys_cis_ajs_ckt_alt,
                        &one_body,
                        &data.green_two_ex_indices,
                        Complex64::new(w, 0.0),
                    );
                    for (index, value) in direct.into_iter().enumerate() {
                        phys.local_cis_ajs_ckt_alt_dc[index] = value;
                        phys.phys_cis_ajs_ckt_alt_dc[index] += w * value;
                    }
                    if let Some(values) = lanczos_green {
                        for (dst, src) in phys.phys_lanczos_qcisajsq.iter_mut().zip(values.one_body)
                        {
                            *dst += src;
                        }
                        for (dst, src) in phys
                            .phys_lanczos_qcisajscktaltq
                            .iter_mut()
                            .zip(values.factored_two_body)
                        {
                            *dst += src;
                        }
                        for (dst, src) in phys
                            .phys_lanczos_qcisajscktaltq_dc
                            .iter_mut()
                            .zip(values.direct_two_body)
                        {
                            *dst += src;
                        }
                    }
                }

                timer.stop_diag(946, diag);
                timer.stop_diag(940, diag);
                // C `VMCMainCal` builds the SR `O` vector, `SlaterElmDiff` and the
                // OO/HO accumulators only for NVMCCalMode==0 (`vmccal.c:204`). PhysCal
                // (NVMCCalMode=1) computes the Green functions only, so skip this
                // wasted per-sample work.
                if data.modpara.vmc_calc_mode == 0 {
                    timer.start_diag(940, diag);
                    timer.start_diag(948, diag);
                    // SR `O` vector — projection diff fills the leading block.
                    for slot in state.sr_opt.sr_opt_o.iter_mut() {
                        *slot = Complex64::new(0.0, 0.0);
                    }
                    crate::observables::set_projection_diff(
                        &mut state.sr_opt.sr_opt_o,
                        &ele_proj_cnt,
                        n_proj,
                    );
                    // Normal Julia main-calculation reserves all RBM derivative slots.
                    // Its FSZ main-calculation places Slater immediately after projection.
                    if let Some((cfg, plan)) = &rbm_diff {
                        let cnt = state.electron_config.rbm_fields(&ele_num, cfg);
                        let offset = 2 * (1 + n_proj);
                        plan.write(
                            &mut state.sr_opt.sr_opt_o[offset..offset + 2 * n_rbm],
                            &cnt,
                            &ele_num,
                        );
                    }
                    let slater_offset =
                        slater_offset_stage_b + 2 * data.count_backflow_parameters();
                    timer.stop_diag(948, diag);
                    timer.stop_diag(940, diag);
                    if data.backflow.is_some() {
                        let (before, orbitals) = state.sr_opt.sr_opt_o.split_at_mut(slater_offset);
                        crate::backflow::derivatives(
                            data,
                            ele_idx,
                            use_fsz.then_some(ele_spn.as_slice()),
                            &ele_num,
                            &state.slater_matrix,
                            ip,
                            &mut orbitals[..2 * n_orb_total],
                            &mut before[slater_offset_stage_b..],
                        );
                    } else if n_orb_total > 0 && slater_offset < state.sr_opt.sr_opt_o.len() {
                        timer.start(42);
                        let n_copy =
                            (2 * n_orb_total).min(state.sr_opt.sr_opt_o.len() - slater_offset);
                        let slater_o =
                            &mut state.sr_opt.sr_opt_o[slater_offset..slater_offset + n_copy];
                        // Computed by the measurement stage with the local energy.
                        let buffer = slater_diff_buf
                            .take()
                            .expect("the measurement stage returns the Slater derivative block");
                        slater_o.copy_from_slice(&buffer);
                        timer.stop(42);
                    }
                    let n_opt = data.count_opt_trans_parameters();
                    let opt_offset = slater_offset + 2 * n_orb_total;
                    let opt_end = opt_offset + 2 * n_opt;
                    if n_opt > 0 && opt_end <= state.sr_opt.sr_opt_o.len() {
                        let diag = !use_fsz && timer.diagnostics.maincal;
                        timer.start_diag(940, diag);
                        timer.start_diag(949, diag);
                        crate::observables::opt_trans_diff(
                            &mut state.sr_opt.sr_opt_o[opt_offset..opt_end],
                            ip,
                            data,
                            &state.slater_matrix.pf_m,
                        );
                        timer.stop_diag(949, diag);
                        timer.stop_diag(940, diag);
                    }
                    observe_optimization_measurement(OptimizationMeasurementView {
                        data,
                        state,
                        sample,
                        overlap: ip,
                        local_energy: e,
                        weight: w,
                    });
                    timer.start(43);
                    if all_complex && use_store {
                        crate::observables::calculate_oo_store(
                            &mut state.sr_opt.sr_opt_ho,
                            &mut state.sr_opt.sr_opt_o_store,
                            &state.sr_opt.sr_opt_o,
                            w,
                            e,
                            sample,
                            sr_opt_size,
                        );
                    } else if all_complex {
                        crate::observables::calculate_oo(
                            &mut state.sr_opt.sr_opt_oo,
                            &mut state.sr_opt.sr_opt_ho,
                            &state.sr_opt.sr_opt_o,
                            w,
                            e,
                            sr_opt_size,
                        );
                    } else {
                        for i in 0..sr_opt_size {
                            state.sr_opt.sr_opt_o_real[i] = state.sr_opt.sr_opt_o[2 * i].re;
                        }
                        if use_store {
                            crate::observables::calculate_oo_store_real(
                                &mut state.sr_opt.sr_opt_ho_real,
                                &mut state.sr_opt.sr_opt_o_store_real,
                                &state.sr_opt.sr_opt_o_real,
                                w,
                                e.re,
                                sample,
                                sr_opt_size,
                            );
                        } else {
                            crate::observables::calculate_oo_real(
                                &mut state.sr_opt.sr_opt_oo_real,
                                &mut state.sr_opt.sr_opt_ho_real,
                                &state.sr_opt.sr_opt_o_real,
                                w,
                                e.re,
                                sr_opt_size,
                            );
                        }
                    }
                    timer.stop(43);
                }
            }
        }
    };
    if !all_complex && !use_fsz {
        // Batched stage A owns sample/QP planes, not just a single sample's
        // QP width. Retain its workers for the following host consumers too.
        // Device/tenferro consumers keep their own execution lifecycle.
        let work_width = if pfaffian_batched {
            n_qp_full.saturating_mul(batch_size)
        } else {
            n_qp_full
        };
        crate::threading::with_qp_region_team(
            work_width,
            crate::pfaffian::pfaffian_qp_cost_ns(n_size),
            calculate_samples,
        );
    } else {
        calculate_samples();
    }
    state.electron_config.rbm_sample = None;
    state.measurement_batch = batch;
    if let Some(phys) = &mut state.phys_quantities {
        phys.guide = guide;
        phys.lanczos_accounting = accounting;
    }
    observe_physcal_green(data, state, use_fsz);
    if eps == 0.0 && !checked_lanczos && data.modpara.reweight != 1 {
        normalize_physcal_green(state, use_fsz, all_complex);
    }
    // C finalizes the stored OO only for NVMCCalMode==0 (`vmccal.c:318`).
    if use_store && data.modpara.vmc_calc_mode == 0 {
        timer.start(45);
        let options = crate::observables::StoreFinalization {
            sample_start: 0,
            diagonal_only: sampled_cg,
            reweight: data.modpara.reweight == 1,
        };
        if all_complex {
            crate::observables::finalize_oo_store(
                &mut state.sr_opt.sr_opt_oo,
                &state.sr_opt.sr_opt_o_store,
                sr_opt_size,
                n_vmc_sample,
                options,
            );
        } else {
            crate::observables::finalize_oo_store_real(
                &mut state.sr_opt.sr_opt_oo_real,
                &state.sr_opt.sr_opt_o_store_real,
                sr_opt_size,
                n_vmc_sample,
                options,
            );
        }
        timer.stop(45);
    }
}

/// Exchange batch slot `slot` with the working inverse/Pfaffian tables of the active mode.
fn swap_batch_tables(
    state: &mut VmcOptimizationState,
    real: &mut [crate::measurement_batch::TableSet<f64>],
    complex: &mut [crate::measurement_batch::TableSet<Complex64>],
    slot: usize,
    all_complex: bool,
) {
    if all_complex {
        complex[slot].swap_with(
            &mut state.slater_matrix.inv_m,
            &mut state.slater_matrix.pf_m,
        );
    } else {
        real[slot].swap_with(
            &mut state.slater_matrix.inv_m_real,
            &mut state.slater_matrix.pf_m_real,
        );
    }
}

/// Rebuild the saved-walker Pfaffian using the mode selected by C's
/// `AllComplexFlag`. Real-FSZ must refresh its real shadows before the shared
/// observable kernels consume them.
pub(crate) fn refresh_fsz_observation_matrix(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    all_complex: bool,
    ele_idx: &[i64],
    ele_spn: &[i64],
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), crate::pfaffian::CalcMAllError> {
    let n_site = data.modpara.nsite.max(0) as usize;
    let n_elec = data.modpara.nelec.max(0) as usize;
    let n_qp_full = state.slater_matrix.pf_m.len();
    if all_complex {
        crate::pfaffian::calc_m_all_fsz_complex(
            ele_idx,
            ele_spn,
            &state.slater_matrix.slater_elm,
            &mut state.slater_matrix.inv_m,
            &mut state.slater_matrix.pf_m,
            0,
            n_qp_full,
            n_site,
            n_elec,
            pool,
        )
    } else {
        crate::pfaffian::calc_m_all_fsz_real(
            ele_idx,
            ele_spn,
            &mut state.slater_matrix,
            0,
            n_qp_full,
            n_site,
            n_elec,
            pool,
        )?;
        sync_real_fsz_shadow(state);
        Ok(())
    }
}

#[cfg(test)]
mod callback_tests;

#[cfg(test)]
mod physcal_green_observer_tests;
