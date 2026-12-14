//! Selective sampler repair of the real normal-orbital first-Lanczos sampler (#743).
//!
//! C reference: `extern/mVMC-develop/src/mVMC/sampler_repair.c` at `98478590`
//! (issp-center-dev/mVMC#162), called from `vmcmake_real.c`. mVMC 1.4.0, the numerical
//! authority otherwise, has no counterpart; `docs/PROJECT_DECISIONS.md`, "Second C
//! reference for the first Lanczos step", records why this behaviour follows `develop`.
//!
//! This module is C's static `Sr` state, its decisions and its initialization for one
//! definition group ([`init_sampler_repair`]), without the sampler. The sampler
//! ([`crate::sampling::engine::HostEngine`]) supplies the Pfaffians, the component and
//! full rebuilds and the configuration rollback; PhysCal owns the state for the whole
//! run, and the caller stops the run and writes the drift records.
//! Every function keeps C's order of comparisons, its handling of zero and non-finite
//! values and its counter updates, including the counters that C updates while the
//! drift log is off. Where C stops the run, a function records what C records first and
//! returns a [`RepairStop`].

use std::ffi::{OsStr, OsString};

use mvmc_expert_parsers::utils::c_math;
use mvmc_expert_parsers::ExpertModeData;

use crate::reducer::Reducer;

/// C `SAMPLER_REPAIR_GROWTH`: the growth factor of all three rebuild rules.
pub const SAMPLER_REPAIR_GROWTH: f64 = 1000.0;
/// C `SAMPLER_REPAIR_EVENT_LIMIT_PER_KIND`: exceptional events kept per kind and run.
pub const SAMPLER_REPAIR_EVENT_LIMIT_PER_KIND: u32 = 4;
/// Environment variable of the repair switch.
pub const MVMC_SAMPLER_REPAIR: &str = "MVMC_SAMPLER_REPAIR";
/// Environment variable of the drift-diagnostics switch.
pub const MVMC_SAMPLER_DRIFT_LOG: &str = "MVMC_SAMPLER_DRIFT_LOG";

/// C `SamplerRepairKappa`: `kappa[q] = |pf[q]| / max_q' |pf[q']|`.
///
/// A zero or non-finite maximum gives 0 for every component. A NaN component does not
/// enter the maximum and gives 0.
pub fn repair_kappa(pf: &[f64], kappa: &mut [f64]) {
    assert_eq!(pf.len(), kappa.len(), "kappa and Pfaffian lengths differ");
    let mut maximum = 0.0_f64;
    for value in pf {
        if value.abs() > maximum {
            maximum = value.abs();
        }
    }
    for (slot, value) in kappa.iter_mut().zip(pf) {
        let ratio = if maximum > 0.0 && maximum.is_finite() {
            value.abs() / maximum
        } else {
            0.0
        };
        *slot = if ratio.is_finite() { ratio } else { 0.0 };
    }
}

/// C `SamplerRepairLogAccept`: the Metropolis decision in log space.
///
/// `old_log` and `proposed_log` are the sampling log weights (C `logIpOld`, `logIpNew`)
/// and `projection_ratio` is the projection log ratio `x`. C evaluates
/// `x + (logIpNew - logIpOld)` with these parentheses; a finite overflow of the
/// difference accepts instead of rejecting as NaN. `uniform` is the single
/// `genrand_real2` draw, taken by the caller even when the decision is deterministic.
pub fn repair_log_accept(
    old_log: f64,
    proposed_log: f64,
    projection_ratio: f64,
    uniform: f64,
) -> bool {
    if !old_log.is_finite() || !projection_ratio.is_finite() || !proposed_log.is_finite() {
        return false;
    }
    let half_log_ratio = projection_ratio + (proposed_log - old_log);
    if half_log_ratio.is_nan() {
        return false;
    }
    if half_log_ratio >= 0.0 {
        return true;
    }
    // Finite logs are positive weights even if their difference overflows. A zero
    // draw of genrand_real2 accepts; the true zero weight was rejected above.
    if uniform == 0.0 {
        return true;
    }
    0.5 * c_math::log(uniform) < half_log_ratio
}

/// C `w = exp(2.0 * (x + (logIpNew - logIpOld)))` of `vmcmake_real.c`, unclipped.
///
/// Without the repair C accepts when `isfinite(w) && w > uniform`; with it, `w` only
/// feeds the proposal diagnostics ([`SamplerRepair::proposal`]).
pub fn real_acceptance_ratio(old_log: f64, proposed_log: f64, projection_ratio: f64) -> f64 {
    c_math::exp(2.0 * (projection_ratio + (proposed_log - old_log)))
}

/// The inputs of C `SamplerRepairSupported`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepairPath {
    /// `NVMCCalMode`.
    pub nvmc_cal_mode: i64,
    /// `NLanczosMode`.
    pub n_lanczos_mode: i64,
    /// `NLanczosStep`.
    pub n_lanczos_step: i64,
    /// `NLanczosEstimatorMode`.
    pub n_lanczos_estimator_mode: i64,
    /// C `AllComplexFlag != 0`.
    pub all_complex: bool,
    /// C `iFlgOrbitalGeneral != 0` (FSZ orbitals).
    pub orbital_general: bool,
    /// C `NBackFlowIdx != 0`.
    pub backflow: bool,
    /// C `FlagGrandCanonical`.
    pub grand_canonical: bool,
    /// C `FlagRBM`.
    pub rbm: bool,
    /// C `FlagLanczosGuide`.
    pub lanczos_guide: bool,
    /// `NSplitSize`.
    pub n_split_size: i64,
    /// `NExUpdatePath`.
    pub n_ex_update_path: i64,
    /// The C `_pf_block_update` build, which never supports the repair.
    pub block_update: bool,
}

impl RepairPath {
    /// The path of a PhysCal run of `data` (after PhysCal set `NVMCCalMode=1`).
    ///
    /// `NLanczosStep`, `NLanczosEstimatorMode` and `DLanczosGuideEps` come from
    /// `modpara.def` (C's guide flag is `DLanczosGuideEps > 0`); `mvmc_core::validation`
    /// limits sampler repair to the unguided first step. C sets `FlagRBM` when the
    /// namelist names an RBM file; Rust counts RBM terms or a declared nonzero width,
    /// so only a listed RBM file with no terms and zero widths is classified differently.
    pub fn physcal(data: &ExpertModeData, all_complex: bool) -> Self {
        Self {
            nvmc_cal_mode: data.modpara.vmc_calc_mode,
            n_lanczos_mode: data.modpara.lanczos_mode,
            n_lanczos_step: data.modpara.lanczos_step,
            n_lanczos_estimator_mode: data.modpara.lanczos_estimator_mode,
            all_complex,
            orbital_general: data.i_flg_orbital_general != 0,
            backflow: data.backflow.is_some(),
            grand_canonical: data.modpara.grand_canonical,
            rbm: data.has_rbm_terms() || data.rbm_section_widths.iter().any(|&width| width > 0),
            lanczos_guide: data.modpara.lanczos_guide_eps > 0.0,
            n_split_size: data.modpara.nsplit_size,
            n_ex_update_path: data.modpara.nex_update_path,
            block_update: false,
        }
    }

    /// C `SamplerRepairSupported`: the only path on which the repair may run.
    pub fn supported(&self) -> bool {
        !self.block_update
            && self.nvmc_cal_mode == 1
            && self.n_lanczos_mode == 1
            && self.n_lanczos_step == 1
            && self.n_lanczos_estimator_mode == 0
            && !self.all_complex
            && !self.orbital_general
            && !self.backflow
            && !self.grand_canonical
            && !self.rbm
            && !self.lanczos_guide
            && self.n_split_size == 1
            && self.n_ex_update_path == 1
    }
}

/// One environment switch as C `SamplerRepairSwitch` reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepairSwitch {
    /// Unset or empty: C's default `-1`.
    Unset,
    /// `"0"`.
    Off,
    /// `"1"`.
    On,
}

/// C `SamplerRepairSwitch`: only an unset or empty value, `"0"` and `"1"` are accepted.
pub fn parse_repair_switch(value: Option<&OsStr>) -> Result<RepairSwitch, RepairSettingsError> {
    match value {
        None => Ok(RepairSwitch::Unset),
        Some(value) if value.is_empty() => Ok(RepairSwitch::Unset),
        Some(value) if value == "0" => Ok(RepairSwitch::Off),
        Some(value) if value == "1" => Ok(RepairSwitch::On),
        Some(_) => Err(RepairSettingsError::InvalidSwitch),
    }
}

/// One switch as an integer for the broadcast: C's `-1`, `0` and `1`, and `2` for a
/// value C rejects.
fn switch_code(value: Result<RepairSwitch, RepairSettingsError>) -> i64 {
    match value {
        Ok(RepairSwitch::Unset) => -1,
        Ok(RepairSwitch::Off) => 0,
        Ok(RepairSwitch::On) => 1,
        Err(_) => 2,
    }
}

fn switch_from_code(code: i64) -> Result<RepairSwitch, RepairSettingsError> {
    match code {
        -1 => Ok(RepairSwitch::Unset),
        0 => Ok(RepairSwitch::Off),
        1 => Ok(RepairSwitch::On),
        _ => Err(RepairSettingsError::InvalidSwitch),
    }
}

/// C `SamplerRepairInit` for one definition group (C `comm_parent`).
///
/// C reads both switches on rank 0 of the group and broadcasts them in the group. Here
/// every rank reads `var` and rank 0's values replace them in the broadcast, so a
/// reducer without a broadcast (one process) keeps its own reading. Every rank then
/// resolves the same values, so a settings error is returned on every rank. `n_qp` is
/// `NQPFull`.
pub fn init_sampler_repair<R, V>(
    path: RepairPath,
    n_qp: usize,
    reducer: &R,
    var: V,
) -> Result<SamplerRepair, String>
where
    R: Reducer + ?Sized,
    V: Fn(&str) -> Option<OsString>,
{
    let mut switches = [MVMC_SAMPLER_REPAIR, MVMC_SAMPLER_DRIFT_LOG]
        .map(|name| switch_code(parse_repair_switch(var(name).as_deref())));
    reducer
        .broadcast_i64(0, &mut switches)
        .map_err(|error| format!("sampler repair settings broadcast: {error}"))?;
    let settings = (|| {
        let repair = switch_from_code(switches[0])?;
        let drift_log = switch_from_code(switches[1])?;
        RepairSettings::for_measurement(path, repair, drift_log)
    })()
    .map_err(|error| error.to_string())?;
    // sampler_repair.c:124-128: rank 0 of the group reports the resolved settings.
    if reducer.rank() == 0 {
        println!(
            "Sampler component repair: {}; growth=1000; drift_log={}",
            if settings.enabled { "on" } else { "off" },
            i32::from(settings.logging)
        );
    }
    let mut sampler = SamplerRepair::new(settings, n_qp).map_err(|error| error.to_string())?;
    if settings.logging && path.backflow {
        sampler.backflow_rejects = Some([0; 2]);
    }
    Ok(sampler)
}

/// Why C `SamplerRepairInit` stops the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepairSettingsError {
    /// A switch is neither unset, empty, `0` nor `1`.
    InvalidSwitch,
    /// `MVMC_SAMPLER_REPAIR=1` outside the supported path.
    EnabledOutsideSupportedPath,
    /// `MVMC_SAMPLER_DRIFT_LOG=1` outside the supported path.
    LoggingOutsideSupportedPath,
    /// The repair is on but there is no QP component.
    InvalidWorkspace,
}

impl RepairSettingsError {
    /// The message C prints after `Error: sampler repair: `.
    pub fn c_message(self) -> &'static str {
        match self {
            Self::InvalidSwitch => {
                "MVMC_SAMPLER_REPAIR and MVMC_SAMPLER_DRIFT_LOG accept only 0 or 1"
            }
            Self::EnabledOutsideSupportedPath => {
                "enabled outside real non-FSZ/no-BF/no-RBM canonical, non-block, split1, \
                 hop/exchange, unguided legacy first-Lanczos measurement"
            }
            Self::LoggingOutsideSupportedPath => {
                "drift logging requested outside the supported measurement path"
            }
            Self::InvalidWorkspace => "invalid workspace dimensions",
        }
    }
}

impl std::fmt::Display for RepairSettingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sampler repair: {}", self.c_message())
    }
}

impl std::error::Error for RepairSettingsError {}

/// The switches after C `SamplerRepairInit` (read on rank 0 of the definition group).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepairSettings {
    /// C `Sr.enabled`: repair, log-space acceptance and recovery are active.
    pub enabled: bool,
    /// C `Sr.logging`: the drift diagnostics are recorded.
    pub logging: bool,
}

impl RepairSettings {
    /// C 1.5 SamplerDriftLogSupported also admits measurement-only logging
    /// on normal BackFlow, independently of component repair.
    pub fn for_measurement(
        path: RepairPath,
        repair: RepairSwitch,
        drift_log: RepairSwitch,
    ) -> Result<Self, RepairSettingsError> {
        if path.backflow
            && path.nvmc_cal_mode == 1
            && !path.orbital_general
            && !path.grand_canonical
            && path.n_split_size == 1
        {
            if repair == RepairSwitch::On {
                return Err(RepairSettingsError::EnabledOutsideSupportedPath);
            }
            return Ok(Self {
                enabled: false,
                logging: match drift_log {
                    RepairSwitch::Unset => path.n_lanczos_mode == 1,
                    RepairSwitch::On => true,
                    RepairSwitch::Off => false,
                },
            });
        }
        Self::resolve(path.supported(), repair, drift_log)
    }

    /// Both switches off.
    pub const OFF: Self = Self {
        enabled: false,
        logging: false,
    };

    /// C `SamplerRepairInit`: the repair is automatic on the supported path, forcing it
    /// elsewhere is an error, and the drift log follows the repair unless set.
    pub fn resolve(
        supported: bool,
        repair: RepairSwitch,
        drift_log: RepairSwitch,
    ) -> Result<Self, RepairSettingsError> {
        if repair == RepairSwitch::On && !supported {
            return Err(RepairSettingsError::EnabledOutsideSupportedPath);
        }
        let enabled = supported && repair != RepairSwitch::Off;
        let logging = match drift_log {
            RepairSwitch::Unset => enabled,
            RepairSwitch::Off => false,
            RepairSwitch::On => true,
        };
        if logging && !supported {
            return Err(RepairSettingsError::LoggingOutsideSupportedPath);
        }
        Ok(Self { enabled, logging })
    }

    /// The line C prints to standard output on rank 0 of the definition group.
    pub fn report_line(self) -> String {
        format!(
            "Sampler component repair: {}; growth=1000; drift_log={}",
            if self.enabled { "on" } else { "off" },
            i32::from(self.logging)
        )
    }
}

/// Where the sampler is, as C keeps it in `Sr.out_step`, `Sr.in_step` and `Sr.move`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepairPosition {
    /// Outer step, `-1` outside the sweep.
    pub out_step: i64,
    /// Inner step, `-1` outside the sweep.
    pub in_step: i64,
    /// `0` none, `1` hop, `2` exchange.
    pub move_kind: i64,
}

impl RepairPosition {
    /// Outside the sweep (C `-1, -1, 0`).
    pub const NONE: Self = Self {
        out_step: -1,
        in_step: -1,
        move_kind: 0,
    };
}

/// The decision inputs and result of one proposal, for [`SamplerRepair::proposal`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProposalOutcome {
    /// C `logIpOld`.
    pub old_log: f64,
    /// C `logIpNew` of the proposal.
    pub proposed_log: f64,
    /// C `x`, the projection log ratio.
    pub projection_ratio: f64,
    /// C `w`, see [`real_acceptance_ratio`].
    pub ratio: f64,
    /// Whether the proposal was provisionally accepted.
    pub accepted: bool,
}

/// The kind of an exceptional event (C `SamplerRepairEvent`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftEventKind {
    /// A proposal with a zero, underflowing or non-finite ratio.
    Proposal,
    /// A rebuilt component with a zero or non-finite value, or a failed rebuild.
    Component,
    /// A non-finite current amplitude, its recovery or its failure.
    Current,
    /// A measurement with a non-finite log, a zero weight or a skip.
    Measure,
}

impl DriftEventKind {
    /// The kind as C writes it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Proposal => "proposal",
            Self::Component => "component",
            Self::Current => "current",
            Self::Measure => "measure",
        }
    }

    fn category(self) -> usize {
        match self {
            Self::Proposal => 0,
            Self::Component => 1,
            Self::Current => 2,
            Self::Measure => 3,
        }
    }
}

/// One `E` row: `E bin out in move kind qp mask a b c d e f info action`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftEvent {
    /// Bin, 0-based (`-1` before the first bin).
    pub bin: i64,
    /// Position of the sampler when the event happened.
    pub position: RepairPosition,
    /// Event kind.
    pub kind: DriftEventKind,
    /// QP component, `-1` when the event is not about one component.
    pub qp: i64,
    /// Rebuild rules that selected the component: 1 reference, 2 one step, 4 minimum.
    pub mask: i32,
    /// The values `a` to `f`; their meaning depends on the kind (see the C source).
    pub values: [f64; 6],
    /// Factorization or outcome code.
    pub info: i32,
    /// What the sampler did.
    pub action: &'static str,
}

/// The `Q` row of one bin, without the bin number.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DriftBinCounts {
    /// Measured samples.
    pub samples: u64,
    /// Samples whose drift is not finite.
    pub nonfinite: u64,
    /// Largest finite drift `|2 (log|ip| + projection) - stored log weight|`.
    pub max_abs_drift: f64,
    /// Finite drifts above `1e-6`.
    pub gt1e6: u64,
    /// Finite drifts above `1e-3`.
    pub gt1e3: u64,
    /// Finite drifts above 1.
    pub gt1: u64,
    /// Accepted proposals (counted by the sampler, see [`SamplerRepair::record_accept`]).
    pub accepts: u64,
    /// Accepted proposals with at least one rebuilt component.
    pub refresh_accepts: u64,
    /// Rebuilt components.
    pub components: u64,
}

/// The `Z` row of one bin, without the bin number and the run totals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DriftZeroCounts {
    /// Proposals whose log weight is `-inf`.
    pub proposal_zero: u64,
    /// Proposals whose finite inputs gave a zero ratio.
    pub ratio_underflow: u64,
    /// Proposals whose ratio is not finite.
    pub ratio_nonfinite: u64,
    /// Non-finite current amplitudes.
    pub current_nonfinite: u64,
    /// Rebuilt components that were zero before the rebuild.
    pub component_zero_pre: u64,
    /// Successfully rebuilt components that are zero after the rebuild.
    pub component_zero_post: u64,
    /// Measurements whose log amplitude is `-inf`.
    pub measurement_zero: u64,
    /// Failed component rebuilds.
    pub repair_failed: u64,
    /// Measurements with a zero weight.
    pub measure_weight_zero: u64,
    /// Measurements skipped for their weight.
    pub skip_weight: u64,
    /// Measurements skipped for their energy.
    pub skip_energy: u64,
    /// Measurements skipped because the factorization failed.
    pub measure_factor_failed: u64,
}

/// The `R` row of one bin, without the bin number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DriftRecoveryCounts {
    /// Full rebuilds of the current configuration.
    pub full_rebuild: u64,
    /// Accepted proposals recovered to a finite amplitude.
    pub recovered: u64,
    /// Accepted proposals with a zero amplitude, rolled back.
    pub rollback: u64,
    /// Recoveries that failed (the run stops).
    pub failed: u64,
}

/// One record of `sampler_drift_rNNNN.dat`, in the order C writes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DriftRecord {
    /// BackFlow-only B row after the recovery counters.
    Backflow {
        /// Zero-based measurement bin.
        bin: i64,
        /// Candidate rebuild and nonfinite vector rejections, in C order.
        rejected: [u64; 2],
    },
    /// An `E` row.
    Event(DriftEvent),
    /// The `Q`, `Z` and `R` rows of one bin, written in this order.
    Bin {
        /// Bin, 0-based.
        bin: i64,
        /// `Q` row.
        q: DriftBinCounts,
        /// `Z` row, except its last two columns.
        z: DriftZeroCounts,
        /// `Z` column `detailsTotal`: events written so far in the run.
        events_written: u64,
        /// `Z` column `suppressedTotal`: events suppressed so far in the run.
        events_suppressed: u64,
        /// `R` row.
        r: DriftRecoveryCounts,
    },
    /// The final `F refreshTotal` row.
    Final {
        /// Components rebuilt in the run.
        refresh_total: u64,
    },
}

/// The four header lines of `sampler_drift_rNNNN.dat` (develop sampler_repair.c:148-151).
pub const DRIFT_FILE_HEADER: &str = "# Z bin proposalZero ratioUnderflow ratioNonfinite \
currentNonfinite componentZeroPre componentZeroPost measurementZero repairFailed \
measureWeightZero skipWeight skipEnergy measureFactorFailed detailsTotal suppressedTotal\n\
# E bin out in move kind qp mask a b c d e f info action; max 4 per kind/rank/run\n\
# R bin fullRebuild recovered rollback failed\n\
# Q bin samples nonfinite maxAbsDrift gt1e6 gt1e3 gt1 accepts refreshAccepts components\n";

/// C's drift file name for `MPI_COMM_WORLD` rank `world_rank` (sampler_repair.c:145).
pub fn drift_file_name(world_rank: usize) -> String {
    format!("sampler_drift_r{world_rank:04}.dat")
}

/// The rows of one record in C's format (sampler_repair.c:48-50, :157-175, :416).
pub fn format_drift_record(record: &DriftRecord) -> String {
    let e17 = |value: f64| crate::io::format_c_e(value, 17);
    match record {
        DriftRecord::Backflow {
            bin,
            rejected: [rebuild, nonfinite],
        } => format!("B {bin} {rebuild} {nonfinite}\n"),
        DriftRecord::Event(event) => {
            let mut row = format!(
                "E {} {} {} {} {} {} {}",
                event.bin,
                event.position.out_step,
                event.position.in_step,
                event.position.move_kind,
                event.kind.name(),
                event.qp,
                event.mask,
            );
            for value in event.values {
                row.push(' ');
                row.push_str(&e17(value));
            }
            row.push_str(&format!(" {} {}\n", event.info, event.action));
            row
        }
        DriftRecord::Bin {
            bin,
            q,
            z,
            events_written,
            events_suppressed,
            r,
        } => format!(
            "Q {bin} {} {} {} {} {} {} {} {} {}\n\
             Z {bin} {} {} {} {} {} {} {} {} {} {} {} {} {} {}\n\
             R {bin} {} {} {} {}\n",
            q.samples,
            q.nonfinite,
            e17(q.max_abs_drift),
            q.gt1e6,
            q.gt1e3,
            q.gt1,
            q.accepts,
            q.refresh_accepts,
            q.components,
            z.proposal_zero,
            z.ratio_underflow,
            z.ratio_nonfinite,
            z.current_nonfinite,
            z.component_zero_pre,
            z.component_zero_post,
            z.measurement_zero,
            z.repair_failed,
            z.measure_weight_zero,
            z.skip_weight,
            z.skip_energy,
            z.measure_factor_failed,
            events_written,
            events_suppressed,
            r.full_rebuild,
            r.recovered,
            r.rollback,
            r.failed,
        ),
        DriftRecord::Final { refresh_total } => format!("F refreshTotal {refresh_total}\n"),
    }
}

/// A failed component rebuild; C prints it and stops the run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComponentRepairFailure {
    /// Bin of the failure.
    pub bin: i64,
    /// Position of the sampler.
    pub position: RepairPosition,
    /// QP component.
    pub qp: usize,
    /// Status of the rebuild.
    pub info: i32,
    /// Pfaffian of the component before the rebuild.
    pub pf_before: f64,
    /// Pfaffian of the component after the rebuild.
    pub pf_after: f64,
}

impl ComponentRepairFailure {
    /// The message C prints after `Error: sampler repair: `.
    pub const C_MESSAGE: &'static str = "component factorization failed";
}

/// A current amplitude that could not be made finite; C prints it and stops the run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecoveryFailure {
    /// Bin of the failure.
    pub bin: i64,
    /// Position of the sampler.
    pub position: RepairPosition,
    /// Status of the last factorization.
    pub info: i32,
    /// Log amplitude before the attempt.
    pub log_before: f64,
    /// Log amplitude after the attempt.
    pub log_after: f64,
    /// What failed (C `action`).
    pub action: &'static str,
}

impl RecoveryFailure {
    /// The message C prints after `Error: sampler repair: `.
    pub const C_MESSAGE: &'static str = "cannot establish a finite current amplitude";
}

/// Why the sampler repair stops the run (C `SamplerRepairFail` after its detail line).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RepairStop {
    /// A rebuilt component reported a nonzero status.
    Component(ComponentRepairFailure),
    /// No finite current amplitude could be established.
    Recovery(RecoveryFailure),
}

impl RepairStop {
    /// The message C prints after `Error: sampler repair: `.
    pub fn c_message(&self) -> &'static str {
        match self {
            Self::Component(_) => ComponentRepairFailure::C_MESSAGE,
            Self::Recovery(_) => RecoveryFailure::C_MESSAGE,
        }
    }
}

impl From<ComponentRepairFailure> for RepairStop {
    fn from(failure: ComponentRepairFailure) -> Self {
        Self::Component(failure)
    }
}

impl From<RecoveryFailure> for RepairStop {
    fn from(failure: RecoveryFailure) -> Self {
        Self::Recovery(failure)
    }
}

/// C's detail line without the world rank, which the sampler does not know, followed by
/// the C message. Values use Rust's exponent notation, not C's `%.17e`.
impl std::fmt::Display for RepairStop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Component(c) => write!(
                f,
                "sampler repair failure bin={} out={} in={} qp={} info={} pf_before={:e} \
                 pf_after={:e}; sampler repair: {}",
                c.bin,
                c.position.out_step,
                c.position.in_step,
                c.qp,
                c.info,
                c.pf_before,
                c.pf_after,
                self.c_message()
            ),
            Self::Recovery(r) => write!(
                f,
                "sampler recovery failure bin={} out={} in={} move={} info={} log_before={:e} \
                 log_after={:e} action={}; sampler repair: {}",
                r.bin,
                r.position.out_step,
                r.position.in_step,
                r.position.move_kind,
                r.info,
                r.log_before,
                r.log_after,
                r.action,
                self.c_message()
            ),
        }
    }
}

impl std::error::Error for RepairStop {}

/// Error of a repair step that calls the Pfaffian backend.
#[derive(Debug, Clone, PartialEq)]
pub enum RepairError {
    /// The repair stops the run as C does.
    Stop(RepairStop),
    /// The backend could not run a rebuild at all. This is a Rust precondition or device
    /// error, not a C status, and nothing was recorded for it.
    Backend(String),
}

impl From<RepairStop> for RepairError {
    fn from(stop: RepairStop) -> Self {
        Self::Stop(stop)
    }
}

impl std::fmt::Display for RepairError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stop(stop) => stop.fmt(f),
            Self::Backend(error) => write!(f, "sampler repair backend: {error}"),
        }
    }
}

impl std::error::Error for RepairError {}

/// How a measured sample ended (C `SamplerRepairMeasureFinish` outcome).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeasureOutcome {
    /// Accumulated (C `0`).
    Accumulate,
    /// Skipped for its weight (C `1`).
    SkipWeight,
    /// Skipped for its energy (C `2`).
    SkipEnergy,
}

impl MeasureOutcome {
    /// C outcome code.
    pub fn code(self) -> i32 {
        match self {
            Self::Accumulate => 0,
            Self::SkipWeight => 1,
            Self::SkipEnergy => 2,
        }
    }
}

/// What the sampler provides to [`SamplerRepair::resolve_accepted`].
pub trait RepairRecovery {
    /// C `CalculateMAll_real` over the QP range of the walker; returns its `info`. An
    /// `Err` means the backend could not run the rebuild (not a C status).
    fn rebuild_all(&mut self) -> Result<i32, String>;
    /// C `CalculateLogIP_real` of the current Pfaffians. Called only after a
    /// successful [`Self::rebuild_all`].
    fn log_ip(&mut self) -> f64;
    /// The current Pfaffians (C `PfM_real`).
    fn pfaffians(&self) -> &[f64];
    /// Undo the provisional move: for an exchange the second electron first, then the
    /// first (C `revertEleConfig` order).
    fn revert_move(&mut self);
}

/// C's static `Sr`: the repair state and the drift counters of one sampler.
#[derive(Debug, Clone)]
pub struct SamplerRepair {
    settings: RepairSettings,
    n_qp: usize,
    reference: Vec<f64>,
    floor: Vec<f64>,
    old_pf: Vec<f64>,
    new_pf: Vec<f64>,
    kappa: Vec<f64>,
    old_kappa: Vec<f64>,
    new_kappa: Vec<f64>,
    selected: Vec<bool>,
    bin: i64,
    position: RepairPosition,
    q: DriftBinCounts,
    z: DriftZeroCounts,
    r: DriftRecoveryCounts,
    refresh_total: u64,
    events_written: u64,
    events_suppressed: u64,
    events_by_kind: [u32; 4],
    measure_log: f64,
    measure_projection: f64,
    measure_stored: f64,
    measure_issue: bool,
    records: Vec<DriftRecord>,
    backflow_rejects: Option<[u64; 2]>,
    /// C `logSqPfFullSlater[sample]` of the saved samples, kept only while logging.
    stored_log_weight: Vec<f64>,
}

impl SamplerRepair {
    /// C `SamplerRepairInit` after the switches are resolved, for `n_qp` components.
    pub fn new(settings: RepairSettings, n_qp: usize) -> Result<Self, RepairSettingsError> {
        if settings.enabled && n_qp == 0 {
            return Err(RepairSettingsError::InvalidWorkspace);
        }
        let len = if settings.enabled { n_qp } else { 0 };
        Ok(Self {
            settings,
            n_qp,
            reference: vec![0.0; len],
            floor: vec![0.0; len],
            old_pf: vec![0.0; len],
            new_pf: vec![0.0; len],
            kappa: vec![0.0; len],
            old_kappa: vec![0.0; len],
            new_kappa: vec![0.0; len],
            selected: vec![false; len],
            bin: -1,
            position: RepairPosition::NONE,
            q: DriftBinCounts::default(),
            z: DriftZeroCounts::default(),
            r: DriftRecoveryCounts::default(),
            refresh_total: 0,
            events_written: 0,
            events_suppressed: 0,
            events_by_kind: [0; 4],
            measure_log: 0.0,
            measure_projection: 0.0,
            measure_stored: 0.0,
            measure_issue: false,
            records: Vec::new(),
            backflow_rejects: None,
            stored_log_weight: Vec::new(),
        })
    }

    /// C `saveEleConfig` (develop vmcmake.c:571-572): `logSqPfFullSlater[sample] =
    /// 2 (LogProjVal + creal(logIp))` of a saved sample, read back by [`Self::measure`]'s
    /// caller. Kept only while logging.
    pub fn save_log_weight(&mut self, sample: usize, log_weight: f64) {
        if !self.settings.logging {
            return;
        }
        if self.stored_log_weight.len() <= sample {
            self.stored_log_weight.resize(sample + 1, f64::NAN);
        }
        self.stored_log_weight[sample] = log_weight;
    }

    /// The saved `logSqPfFullSlater[sample]` (NaN if it was not saved).
    pub fn stored_log_weight(&self, sample: usize) -> f64 {
        self.stored_log_weight
            .get(sample)
            .copied()
            .unwrap_or(f64::NAN)
    }

    /// A repair that is off and records nothing: every sampler run outside PhysCal,
    /// where C never calls `SamplerRepairInit`.
    pub fn disabled() -> Self {
        Self::new(RepairSettings::OFF, 0).expect("an off repair needs no workspace")
    }

    /// The resolved switches.
    pub fn settings(&self) -> RepairSettings {
        self.settings
    }

    /// Whether the repair is active (C `Sr.enabled`).
    pub fn enabled(&self) -> bool {
        self.settings.enabled
    }

    /// Whether the drift diagnostics are recorded (C `Sr.logging`).
    pub fn logging(&self) -> bool {
        self.settings.logging
    }

    /// Number of QP components (C `NQPFull`).
    pub fn n_qp(&self) -> usize {
        self.n_qp
    }

    /// Normalized Pfaffian of each component when it was last rebuilt or recomputed.
    /// Empty while the repair is off.
    pub fn reference(&self) -> &[f64] {
        &self.reference
    }

    /// Smallest normalized Pfaffian of each component since its last rebuild.
    /// Empty while the repair is off.
    pub fn floor(&self) -> &[f64] {
        &self.floor
    }

    /// The counters of the current bin (`Q` row).
    pub fn bin_counts(&self) -> DriftBinCounts {
        self.q
    }

    /// The counters of the current bin (`Z` row).
    pub fn zero_counts(&self) -> DriftZeroCounts {
        self.z
    }

    /// The counters of the current bin (`R` row).
    pub fn recovery_counts(&self) -> DriftRecoveryCounts {
        self.r
    }

    /// Components rebuilt in the run (`F` row).
    pub fn refresh_total(&self) -> u64 {
        self.refresh_total
    }

    /// Events written in the run.
    pub fn events_written(&self) -> u64 {
        self.events_written
    }

    /// Events suppressed in the run.
    pub fn events_suppressed(&self) -> u64 {
        self.events_suppressed
    }

    /// Records not yet taken by the writer.
    pub fn pending_records(&self) -> &[DriftRecord] {
        &self.records
    }

    /// Hand the records written so far to the drift-file writer. Without a flush this is
    /// what C's file holds when the run stops early (C `fflush` and `MPI_Abort`: no
    /// `Q`/`Z`/`R` rows for the current bin and no `F` row).
    pub fn take_records(&mut self) -> Vec<DriftRecord> {
        std::mem::take(&mut self.records)
    }

    /// Set the position of the sampler (C assigns `Sr.out_step`, `Sr.in_step`, `Sr.move`).
    pub fn set_position(&mut self, position: RepairPosition) {
        self.position = position;
    }

    fn event(
        &mut self,
        kind: DriftEventKind,
        qp: i64,
        mask: i32,
        values: [f64; 6],
        info: i32,
        action: &'static str,
    ) {
        if !self.settings.logging {
            return;
        }
        let category = kind.category();
        if self.events_by_kind[category] >= SAMPLER_REPAIR_EVENT_LIMIT_PER_KIND {
            self.events_suppressed += 1;
            return;
        }
        self.records.push(DriftRecord::Event(DriftEvent {
            bin: self.bin,
            position: self.position,
            kind,
            qp,
            mask,
            values,
            info,
            action,
        }));
        self.events_written += 1;
        self.events_by_kind[category] += 1;
    }

    /// C `SamplerRepairFlush`: record the `Q`, `Z` and `R` rows of the current bin and
    /// reset the per-bin counters. The event budget and totals are for the whole run.
    pub fn flush(&mut self) {
        if self.settings.logging && self.bin >= 0 {
            self.records.push(DriftRecord::Bin {
                bin: self.bin,
                q: self.q,
                z: self.z,
                events_written: self.events_written,
                events_suppressed: self.events_suppressed,
                r: self.r,
            });
            if let Some(counts) = &mut self.backflow_rejects {
                self.records.push(DriftRecord::Backflow {
                    bin: self.bin,
                    rejected: std::mem::take(counts),
                });
            }
        }
        self.r = DriftRecoveryCounts::default();
        self.z = DriftZeroCounts::default();
        self.q = DriftBinCounts::default();
    }

    /// C `SamplerRepairSetBin`.
    pub fn set_bin(&mut self, bin: i64) {
        self.flush();
        self.bin = bin;
        self.position = RepairPosition {
            out_step: -1,
            in_step: -1,
            move_kind: 0,
        };
    }

    /// C `SamplerRepairFinalize`: flush the last bin and add the `F` row.
    pub fn finalize(mut self) -> Vec<DriftRecord> {
        self.flush();
        if self.settings.logging {
            self.records.push(DriftRecord::Final {
                refresh_total: self.refresh_total,
            });
        }
        self.records
    }

    /// C `SamplerRepairRecompute`: after a full rebuild, the references and minima
    /// become the current normalized Pfaffians.
    pub fn recompute(&mut self, pf: &[f64]) {
        if !self.settings.enabled {
            return;
        }
        repair_kappa(pf, &mut self.reference);
        self.floor.copy_from_slice(&self.reference);
    }

    /// C `SamplerRepairProposal`: record the position and the proposal diagnostics.
    pub fn proposal(&mut self, position: RepairPosition, proposal: ProposalOutcome) {
        self.position = position;
        if !self.settings.logging {
            return;
        }
        let ProposalOutcome {
            old_log,
            proposed_log,
            projection_ratio,
            ratio,
            accepted,
        } = proposal;
        self.z.proposal_zero += u64::from(proposed_log == f64::NEG_INFINITY);
        self.z.ratio_underflow += u64::from(
            ratio == 0.0
                && old_log.is_finite()
                && proposed_log.is_finite()
                && projection_ratio.is_finite(),
        );
        self.z.ratio_nonfinite += u64::from(!ratio.is_finite());
        if proposed_log == f64::NEG_INFINITY || ratio == 0.0 || !ratio.is_finite() {
            self.event(
                DriftEventKind::Proposal,
                -1,
                0,
                [old_log, proposed_log, projection_ratio, ratio, 0.0, 0.0],
                0,
                if accepted { "accept-log" } else { "reject" },
            );
        }
    }

    /// C `SamplerRepairCurrent`: record a non-finite current amplitude.
    pub fn current(
        &mut self,
        position: RepairPosition,
        before: f64,
        after: f64,
        action: &'static str,
    ) {
        self.position = position;
        if !self.settings.logging || (before.is_finite() && after.is_finite()) {
            return;
        }
        self.z.current_nonfinite += u64::from(!after.is_finite());
        self.event(
            DriftEventKind::Current,
            -1,
            0,
            [before, after, 0.0, 0.0, 0.0, 0.0],
            0,
            action,
        );
    }

    /// C `Sr.accepts++` of the sampler after a committed proposal.
    pub fn record_accept(&mut self) {
        if self.settings.logging {
            self.q.accepts += 1;
        }
    }

    fn recovery_failure(
        &mut self,
        before: f64,
        after: f64,
        info: i32,
        action: &'static str,
    ) -> RecoveryFailure {
        self.r.failed += 1;
        self.event(
            DriftEventKind::Current,
            -1,
            0,
            [before, after, f64::NAN, f64::NAN, f64::NAN, f64::NAN],
            info,
            action,
        );
        let failure = RecoveryFailure {
            bin: self.bin,
            position: self.position,
            info,
            log_before: before,
            log_after: after,
            action,
        };
        self.flush();
        failure
    }

    /// C `SamplerRepairRequireCurrent`: after a completed full factorization (initial
    /// state or periodic rebuild), a failed factorization or a non-finite amplitude
    /// stops the run while the repair is on. It is never retried.
    pub fn require_current(
        &mut self,
        log_value: f64,
        info: i32,
        action: &'static str,
    ) -> Result<(), RecoveryFailure> {
        if self.settings.enabled && (info != 0 || !log_value.is_finite()) {
            return Err(self.recovery_failure(log_value, log_value, info, action));
        }
        Ok(())
    }

    /// C `SamplerRepairAcceptPre`: keep the current and the proposed Pfaffians of an
    /// accepted proposal, before the fast inverse update.
    pub fn accept_pre(&mut self, current_pf: &[f64], proposed_pf: &[f64]) {
        if !self.settings.enabled {
            return;
        }
        self.old_pf.copy_from_slice(current_pf);
        self.new_pf.copy_from_slice(proposed_pf);
    }

    /// C `SamplerRepairAcceptPost`: after the accepted hop or exchange update, rebuild
    /// the components selected by the three growth rules.
    ///
    /// `pf` holds the Pfaffians after the fast update. `rebuild(q, &mut pf[q])` rebuilds
    /// component `q` from scratch, writes its value into the slot (C leaves the slot
    /// unchanged when the factorization fails) and returns C's status.
    /// Components are visited in increasing order. Returns whether any component was
    /// rebuilt; the caller then recomputes the log amplitude. A nonzero status stops at
    /// once, after its event and the bin rows are recorded. A backend error returns at
    /// once with nothing recorded.
    pub fn accept_post<F>(&mut self, pf: &mut [f64], mut rebuild: F) -> Result<bool, RepairError>
    where
        F: FnMut(usize, &mut f64) -> Result<i32, String>,
    {
        if !self.settings.enabled {
            return Ok(false);
        }
        assert_eq!(pf.len(), self.n_qp, "Pfaffian count differs from NQPFull");
        repair_kappa(pf, &mut self.kappa);
        let proposal_finite = self
            .old_pf
            .iter()
            .zip(&self.new_pf)
            .all(|(old, new)| old.is_finite() && new.is_finite());
        repair_kappa(&self.old_pf, &mut self.old_kappa);
        repair_kappa(&self.new_pf, &mut self.new_kappa);
        if proposal_finite {
            for (floor, &old) in self.floor.iter_mut().zip(&self.old_kappa) {
                if old < *floor {
                    *floor = old;
                }
            }
        }
        let mut any = false;
        for (q, component) in pf.iter_mut().enumerate() {
            let grown = self.reference[q] <= 0.0
                || self.kappa[q] > SAMPLER_REPAIR_GROWTH * self.reference[q];
            let post =
                proposal_finite && self.new_kappa[q] > SAMPLER_REPAIR_GROWTH * self.old_kappa[q];
            let minimum =
                proposal_finite && self.new_kappa[q] > SAMPLER_REPAIR_GROWTH * self.floor[q];
            self.selected[q] = grown || post || minimum;
            if !self.selected[q] {
                continue;
            }
            let before = *component;
            let mask = i32::from(grown) + 2 * i32::from(post) + 4 * i32::from(minimum);
            let info = rebuild(q, component).map_err(RepairError::Backend)?;
            let after = *component;
            if self.settings.logging {
                self.z.component_zero_pre += u64::from(before == 0.0);
                self.z.component_zero_post += u64::from(info == 0 && after == 0.0);
                self.z.repair_failed += u64::from(info != 0);
                if before == 0.0
                    || self.old_pf[q] == 0.0
                    || after == 0.0
                    || !before.is_finite()
                    || !after.is_finite()
                    || info != 0
                {
                    let values = [
                        self.old_pf[q],
                        self.new_pf[q],
                        before,
                        after,
                        self.reference[q],
                        self.floor[q],
                    ];
                    let action = if info == 0 { "refresh" } else { "abort" };
                    self.event(
                        DriftEventKind::Component,
                        q as i64,
                        mask,
                        values,
                        info,
                        action,
                    );
                }
            }
            if info != 0 {
                let failure = ComponentRepairFailure {
                    bin: self.bin,
                    position: self.position,
                    qp: q,
                    info,
                    pf_before: before,
                    pf_after: after,
                };
                self.flush();
                return Err(RepairStop::Component(failure).into());
            }
            any = true;
            self.q.components += 1;
            self.refresh_total += 1;
            // C keeps the pre-repair kappa as the new reference.
            self.reference[q] = self.kappa[q];
        }
        self.q.refresh_accepts += u64::from(any);
        if any {
            repair_kappa(pf, &mut self.kappa);
        }
        for ((floor, &kappa), &selected) in
            self.floor.iter_mut().zip(&self.kappa).zip(&self.selected)
        {
            if selected || kappa < *floor {
                *floor = kappa;
            }
        }
        Ok(any)
    }

    /// C `SamplerRepairResolveAccepted`: make the amplitude of an accepted proposal
    /// finite before it is committed. Returns whether to commit it.
    ///
    /// A finite `new_log` (or the repair off) commits at once. Otherwise the proposal
    /// is rebuilt from scratch: a finite amplitude is committed, a directly computed
    /// zero (`-inf`) is rolled back and the old configuration rebuilt, and a failed
    /// factorization, NaN or `+inf` stops the run. A failed factorization is never
    /// taken as a zero amplitude. The caller sets the position first and, after a
    /// recovery, sets the window's accepted count to zero. A backend error returns at
    /// once.
    pub fn resolve_accepted<R>(
        &mut self,
        recovery: &mut R,
        new_log: &mut f64,
        old_log: &mut f64,
    ) -> Result<bool, RepairError>
    where
        R: RepairRecovery + ?Sized,
    {
        if !self.settings.enabled || new_log.is_finite() {
            return Ok(true);
        }
        let before = *new_log;
        self.z.current_nonfinite += 1;
        self.r.full_rebuild += 1;
        let info = recovery.rebuild_all().map_err(RepairError::Backend)?;
        *new_log = if info == 0 {
            recovery.log_ip()
        } else {
            f64::NAN
        };
        if info != 0 || new_log.is_nan() || *new_log == f64::INFINITY {
            let failure = self.recovery_failure(before, *new_log, info, "abort-proposal-rebuild");
            return Err(RepairStop::Recovery(failure).into());
        }
        let nan = f64::NAN;
        if new_log.is_finite() {
            self.recompute(recovery.pfaffians());
            self.r.recovered += 1;
            self.event(
                DriftEventKind::Current,
                -1,
                0,
                [before, *new_log, nan, nan, nan, nan],
                0,
                "recovered-accepted",
            );
            return Ok(true);
        }
        self.event(
            DriftEventKind::Current,
            -1,
            0,
            [before, *new_log, nan, nan, nan, nan],
            0,
            "rollback-zero",
        );
        recovery.revert_move();
        let before = *old_log;
        self.r.full_rebuild += 1;
        let info = recovery.rebuild_all().map_err(RepairError::Backend)?;
        *old_log = if info == 0 {
            recovery.log_ip()
        } else {
            f64::NAN
        };
        if info != 0 || !old_log.is_finite() {
            let failure = self.recovery_failure(before, *old_log, info, "abort-rollback");
            return Err(RepairStop::Recovery(failure).into());
        }
        self.recompute(recovery.pfaffians());
        self.r.rollback += 1;
        self.event(
            DriftEventKind::Current,
            -1,
            0,
            [before, *old_log, nan, nan, nan, nan],
            0,
            "restored-old-reject",
        );
        Ok(false)
    }

    /// C `SamplerRepairMeasure`: the drift between the measured amplitude and the
    /// stored log weight of one sample.
    pub fn measure(&mut self, log_abs_ip: f64, projection: f64, stored_log_weight: f64) {
        if !self.settings.logging {
            return;
        }
        let drift = (2.0 * (log_abs_ip + projection) - stored_log_weight).abs();
        self.q.samples += 1;
        self.z.measurement_zero += u64::from(log_abs_ip == f64::NEG_INFINITY);
        self.measure_log = log_abs_ip;
        self.measure_projection = projection;
        self.measure_stored = stored_log_weight;
        self.measure_issue = !log_abs_ip.is_finite() || !stored_log_weight.is_finite();
        if !drift.is_finite() {
            self.q.nonfinite += 1;
        } else {
            if drift > self.q.max_abs_drift {
                self.q.max_abs_drift = drift;
            }
            self.q.gt1e6 += u64::from(drift > 1e-6);
            self.q.gt1e3 += u64::from(drift > 1e-3);
            self.q.gt1 += u64::from(drift > 1.0);
        }
    }

    /// C `SamplerRepairMeasureFinish`: record how the measured sample ended.
    pub fn measure_finish(
        &mut self,
        sample: usize,
        weight: f64,
        energy: f64,
        outcome: MeasureOutcome,
    ) {
        if !self.settings.logging {
            return;
        }
        self.z.measure_weight_zero += u64::from(weight == 0.0);
        self.z.skip_weight += u64::from(outcome == MeasureOutcome::SkipWeight);
        self.z.skip_energy += u64::from(outcome == MeasureOutcome::SkipEnergy);
        if self.measure_issue || weight == 0.0 || outcome != MeasureOutcome::Accumulate {
            self.position = RepairPosition::NONE;
            let action = match outcome {
                MeasureOutcome::SkipWeight => "skip-weight",
                MeasureOutcome::SkipEnergy => "skip-energy",
                MeasureOutcome::Accumulate if weight == 0.0 => "zero-contribution",
                MeasureOutcome::Accumulate => "accumulate",
            };
            let values = [
                self.measure_log,
                self.measure_projection,
                self.measure_stored,
                weight,
                energy,
                sample as f64,
            ];
            self.event(
                DriftEventKind::Measure,
                -1,
                0,
                values,
                outcome.code(),
                action,
            );
        }
    }

    /// C SamplerRepairMeasureLanczosReject keeps separate counters and
    /// shares the measurement event budget with other skips.
    pub(crate) fn measure_lanczos_reject(
        &mut self,
        sample: usize,
        weight: f64,
        energy: f64,
        rebuild_failed: bool,
    ) {
        let Some(counts) = &mut self.backflow_rejects else {
            return;
        };
        let index = usize::from(!rebuild_failed);
        counts[index] += 1;
        self.position = RepairPosition::NONE;
        self.event(
            DriftEventKind::Measure,
            -1,
            0,
            [
                self.measure_log,
                self.measure_projection,
                self.measure_stored,
                weight,
                energy,
                sample as f64,
            ],
            index as i32 + 1,
            ["skip-lanczos-rebuild", "skip-lanczos-nonfinite"][index],
        );
    }

    /// C `SamplerRepairMeasureFactorFailure`: a measured sample whose factorization failed.
    pub fn measure_factor_failure(&mut self, sample: usize, info: i32) {
        if !self.settings.logging {
            return;
        }
        self.z.measure_factor_failed += 1;
        self.position = RepairPosition::NONE;
        let nan = f64::NAN;
        self.event(
            DriftEventKind::Measure,
            -1,
            0,
            [nan, nan, nan, nan, nan, sample as f64],
            info,
            "skip-factorization",
        );
    }
}

#[cfg(test)]
mod tests {
    //! Cases ported from `extern/mVMC-develop/test/sampler_repair_unit.c` (`98478590`),
    //! plus boundaries the C test does not cover. Values that C asserts with `==` are
    //! asserted exactly here: they are copies or quotients of exactly representable
    //! numbers, computed in the same order as C.

    use super::*;

    /// The rows of each record kind in C's `fprintf` formats (sampler_repair.c:48, :157,
    /// :164, :173, :416). The values have exact decimal expansions, so `%.17e` is exact.
    #[test]
    fn drift_records_use_c_row_formats() {
        let event = DriftRecord::Event(DriftEvent {
            bin: 1,
            position: RepairPosition {
                out_step: 2,
                in_step: 3,
                move_kind: 4,
            },
            kind: DriftEventKind::Component,
            qp: 5,
            mask: 6,
            values: [1.5, -0.25, f64::NAN, f64::INFINITY, 0.0, 3.0],
            info: 0,
            action: "refresh",
        });
        assert_eq!(
            format_drift_record(&event),
            "E 1 2 3 4 component 5 6 1.50000000000000000e+00 -2.50000000000000000e-01 nan \
             inf 0.00000000000000000e+00 3.00000000000000000e+00 0 refresh\n"
        );
        let bin = DriftRecord::Bin {
            bin: 0,
            q: DriftBinCounts {
                samples: 100,
                nonfinite: 1,
                max_abs_drift: 0.125,
                gt1e6: 2,
                gt1e3: 3,
                gt1: 4,
                accepts: 50,
                refresh_accepts: 7,
                components: 9,
            },
            z: DriftZeroCounts {
                proposal_zero: 1,
                ratio_underflow: 2,
                ratio_nonfinite: 3,
                current_nonfinite: 4,
                component_zero_pre: 5,
                component_zero_post: 6,
                measurement_zero: 7,
                repair_failed: 8,
                measure_weight_zero: 9,
                skip_weight: 10,
                skip_energy: 11,
                measure_factor_failed: 12,
            },
            events_written: 13,
            events_suppressed: 14,
            r: DriftRecoveryCounts {
                full_rebuild: 1,
                recovered: 2,
                rollback: 3,
                failed: 4,
            },
        };
        assert_eq!(
            format_drift_record(&bin),
            "Q 0 100 1 1.25000000000000000e-01 2 3 4 50 7 9\n\
             Z 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14\n\
             R 0 1 2 3 4\n"
        );
        assert_eq!(
            format_drift_record(&DriftRecord::Final { refresh_total: 445 }),
            "F refreshTotal 445\n"
        );
        assert_eq!(drift_file_name(3), "sampler_drift_r0003.dat");
        assert_eq!(DRIFT_FILE_HEADER.lines().count(), 4);
        assert!(DRIFT_FILE_HEADER.starts_with("# Z bin proposalZero ratioUnderflow "));
    }

    #[test]
    fn saved_log_weights_are_kept_only_while_logging() {
        let mut off = SamplerRepair::new(ON, 2).unwrap();
        off.save_log_weight(3, 1.5);
        assert!(off.stored_log_weight(3).is_nan());
        let mut logged = SamplerRepair::new(ON_LOGGED, 2).unwrap();
        logged.save_log_weight(3, 1.5);
        assert_eq!(logged.stored_log_weight(3), 1.5);
        assert!(logged.stored_log_weight(0).is_nan());
        assert!(logged.stored_log_weight(9).is_nan());
    }

    const ON: RepairSettings = RepairSettings {
        enabled: true,
        logging: false,
    };
    const ON_LOGGED: RepairSettings = RepairSettings {
        enabled: true,
        logging: true,
    };
    const REFRESHED: f64 = 0.08;

    /// The C test's `accept(q1)`: propose `[1, q1, 1e-9]`, apply it as the fast update
    /// and run the post-accept repair with a factorizer that returns `REFRESHED`.
    fn accept(repair: &mut SamplerRepair, pf: &mut [f64; 3], q1: f64, calls: &mut Vec<usize>) {
        let proposal = [1.0, q1, 1e-9];
        repair.accept_pre(pf, &proposal);
        *pf = proposal;
        repair
            .accept_post(pf, |q, slot| {
                calls.push(q);
                *slot = REFRESHED;
                Ok(0)
            })
            .expect("deterministic factorizer succeeds");
        repair.record_accept();
    }

    #[test]
    fn log_accept_separates_finite_overflow_underflow_zero_and_nan() {
        assert!(repair_log_accept(0.0, 1000.0, 0.0, 0.9));
        assert!(!repair_log_accept(0.0, -1000.0, 0.0, 0.1));
        assert!(repair_log_accept(0.0, -1000.0, 0.0, 0.0));
        assert!(repair_log_accept(f64::MAX, -f64::MAX, 0.0, 0.0));
        assert!(!repair_log_accept(f64::MAX, -f64::MAX, 0.0, 0.1));
        assert!(repair_log_accept(-f64::MAX, f64::MAX, 0.0, 0.9));
        assert!(!repair_log_accept(0.0, f64::NEG_INFINITY, 0.0, 0.0));
        assert!(!repair_log_accept(0.0, f64::NAN, 0.0, 0.5));
        assert!(!repair_log_accept(0.0, f64::INFINITY, 0.0, 0.5));
        assert!(repair_log_accept(0.0, 0.0, 0.0, 0.9));
        assert!(!repair_log_accept(0.0, 0.0, -1.0, 0.5));
        assert!(repair_log_accept(0.0, 0.0, -1.0, 0.1));
        // Non-finite old log and projection ratio reject, like a non-finite proposal.
        assert!(!repair_log_accept(f64::NEG_INFINITY, 0.0, 0.0, 0.0));
        assert!(!repair_log_accept(0.0, 0.0, f64::NAN, 0.0));
        // A finite sum that overflows to -inf is a certain rejection unless u = 0.
        assert!(!repair_log_accept(f64::MAX, 0.0, -f64::MAX, 0.5));
        assert!(repair_log_accept(f64::MAX, 0.0, -f64::MAX, 0.0));
    }

    #[test]
    fn log_accept_keeps_c_parentheses() {
        // C: h = x + (new - old) = -0.5. Left to right, (x + new) - old would round
        // -0.5 + 1e16 to 1e16 and give h = 0, an acceptance for every draw.
        let (old, new, x) = (1.0e16, 1.0e16, -0.5);
        assert_eq!(x + (new - old), -0.5);
        assert_eq!((x + new) - old, 0.0);
        // 0.5 log 0.5 = -0.347 is not below -0.5; 0.5 log 0.3 = -0.602 is.
        assert!(!repair_log_accept(old, new, x, 0.5));
        assert!(repair_log_accept(old, new, x, 0.3));
    }

    #[test]
    fn acceptance_ratio_is_the_unclipped_c_weight() {
        assert_eq!(real_acceptance_ratio(0.0, 0.0, 0.0), 1.0);
        assert_eq!(real_acceptance_ratio(0.0, -1000.0, 0.0), 0.0);
        assert_eq!(real_acceptance_ratio(0.0, 1000.0, 0.0), f64::INFINITY);
        assert!(real_acceptance_ratio(0.0, f64::NAN, 0.0).is_nan());
    }

    #[test]
    fn kappa_normalizes_by_the_largest_magnitude() {
        let mut kappa = [0.0; 4];
        repair_kappa(&[2.0, -1.0, 0.5, 0.0], &mut kappa);
        assert_eq!(kappa, [1.0, 0.5, 0.25, 0.0]);
        repair_kappa(&[0.0, 0.0, -0.0, 0.0], &mut kappa);
        assert_eq!(kappa, [0.0; 4]);
        repair_kappa(&[1.0, f64::INFINITY, 2.0, 0.0], &mut kappa);
        assert_eq!(kappa, [0.0; 4]);
        // NaN does not enter the maximum and its own kappa is 0.
        repair_kappa(&[f64::NAN, 4.0, -2.0, 1.0], &mut kappa);
        assert_eq!(kappa, [0.0, 1.0, 0.5, 0.25]);
        repair_kappa(&[f64::NAN; 4], &mut kappa);
        assert_eq!(kappa, [0.0; 4]);
    }

    #[test]
    fn switches_accept_only_unset_empty_zero_and_one() {
        assert_eq!(parse_repair_switch(None), Ok(RepairSwitch::Unset));
        assert_eq!(
            parse_repair_switch(Some(OsStr::new(""))),
            Ok(RepairSwitch::Unset)
        );
        assert_eq!(
            parse_repair_switch(Some(OsStr::new("0"))),
            Ok(RepairSwitch::Off)
        );
        assert_eq!(
            parse_repair_switch(Some(OsStr::new("1"))),
            Ok(RepairSwitch::On)
        );
        for junk in ["junk", " 1", "1 ", "01", "true", "-1", "2"] {
            let error = parse_repair_switch(Some(OsStr::new(junk))).unwrap_err();
            assert_eq!(error, RepairSettingsError::InvalidSwitch, "{junk:?}");
            assert!(error.to_string().contains("accept only 0 or 1"));
        }
    }

    #[test]
    fn settings_follow_c_init() {
        use RepairSwitch::{Off, On, Unset};
        let resolve = RepairSettings::resolve;
        let on = |enabled, logging| Ok(RepairSettings { enabled, logging });
        assert_eq!(resolve(true, Unset, Unset), on(true, true));
        assert_eq!(resolve(true, Unset, Off), on(true, false));
        assert_eq!(resolve(true, On, Off), on(true, false));
        assert_eq!(resolve(true, Off, Unset), on(false, false));
        // Diagnostics without the repair are allowed on the supported path.
        assert_eq!(resolve(true, Off, On), on(false, true));
        assert_eq!(resolve(false, Unset, Unset), on(false, false));
        assert_eq!(resolve(false, Off, Off), on(false, false));
        assert_eq!(
            resolve(false, On, Unset),
            Err(RepairSettingsError::EnabledOutsideSupportedPath)
        );
        assert_eq!(
            resolve(false, On, Off),
            Err(RepairSettingsError::EnabledOutsideSupportedPath)
        );
        assert_eq!(
            resolve(false, Unset, On),
            Err(RepairSettingsError::LoggingOutsideSupportedPath)
        );
        assert!(RepairSettingsError::EnabledOutsideSupportedPath
            .to_string()
            .contains("enabled outside"));
        assert_eq!(
            on(true, true).unwrap().report_line(),
            "Sampler component repair: on; growth=1000; drift_log=1"
        );
        assert_eq!(
            RepairSettings::OFF.report_line(),
            "Sampler component repair: off; growth=1000; drift_log=0"
        );
    }

    const SUPPORTED: RepairPath = RepairPath {
        nvmc_cal_mode: 1,
        n_lanczos_mode: 1,
        n_lanczos_step: 1,
        n_lanczos_estimator_mode: 0,
        all_complex: false,
        orbital_general: false,
        backflow: false,
        grand_canonical: false,
        rbm: false,
        lanczos_guide: false,
        n_split_size: 1,
        n_ex_update_path: 1,
        block_update: false,
    };

    /// One rank of a definition group: rank 0 keeps its own switches, the others receive
    /// `root` (C's `MPI_Bcast` on `comm_parent`).
    struct GroupRank {
        rank: usize,
        root: [i64; 2],
    }

    impl Reducer for GroupRank {
        fn broadcast_i64(&self, root: usize, buf: &mut [i64]) -> Result<(), String> {
            assert_eq!(root, 0);
            if self.rank != 0 {
                buf.copy_from_slice(&self.root);
            }
            Ok(())
        }
        fn allreduce_sum_f64(&self, _buf: &mut [f64]) {}
        fn allreduce_sum_c64(&self, _buf: &mut [num_complex::Complex64]) {}
        fn allreduce_sum_i64(&self, _buf: &mut [i64]) {}
        fn rank(&self) -> usize {
            self.rank
        }
    }

    fn switches(
        repair: Option<&'static str>,
        drift_log: Option<&'static str>,
    ) -> impl Fn(&str) -> Option<OsString> {
        move |name| match name {
            MVMC_SAMPLER_REPAIR => repair.map(OsString::from),
            MVMC_SAMPLER_DRIFT_LOG => drift_log.map(OsString::from),
            other => panic!("unexpected variable {other}"),
        }
    }

    #[test]
    fn backflow_drift_is_independent_of_repair_and_resets_reject_counts_per_bin() {
        let path = RepairPath {
            backflow: true,
            all_complex: true,
            ..SUPPORTED
        };
        let init = |p, repair, log| {
            init_sampler_repair(
                p,
                0,
                &crate::reducer::SingleProcessReducer,
                switches(repair, log),
            )
        };
        assert!(init(path, Some("1"), None).is_err());
        for unsupported in [
            RepairPath {
                grand_canonical: true,
                ..path
            },
            RepairPath {
                orbital_general: true,
                ..path
            },
            RepairPath {
                n_split_size: 2,
                ..path
            },
            RepairPath {
                nvmc_cal_mode: 0,
                ..path
            },
        ] {
            assert!(!init(unsupported, None, None).unwrap().logging());
            assert!(init(unsupported, None, Some("1")).is_err());
        }
        let mut sampler = init(path, Some("0"), None).unwrap();
        assert!(sampler.logging() && !sampler.settings().enabled);
        sampler.set_bin(3);
        for (i, rebuild) in [true, false, false, false, true].into_iter().enumerate() {
            sampler.measure(1., 0., 2.);
            sampler.measure_lanczos_reject(i, 1., 3., rebuild);
        }
        sampler.set_bin(4);
        let rows = sampler
            .finalize()
            .iter()
            .map(format_drift_record)
            .collect::<String>();
        assert_eq!(rows.matches("skip-lanczos-rebuild").count(), 1);
        assert_eq!(rows.matches("skip-lanczos-nonfinite").count(), 3);
        assert!(rows.contains(" 1 skip-lanczos-rebuild\n"));
        assert!(rows.contains(" 2 skip-lanczos-nonfinite\n"));
        assert!(rows.contains("B 3 2 3\nQ 4 "));
        assert!(rows.ends_with("B 4 0 0\nF refreshTotal 0\n"));
    }

    #[test]
    fn init_resolves_the_switches_of_the_group_root() {
        let serial = crate::reducer::SingleProcessReducer;
        let unsupported = RepairPath {
            n_ex_update_path: 0,
            ..SUPPORTED
        };
        let settings = |path, repair, drift_log| {
            init_sampler_repair(path, 4, &serial, switches(repair, drift_log))
                .map(|repair| repair.settings())
        };
        let on = |enabled, logging| Ok(RepairSettings { enabled, logging });
        assert_eq!(settings(SUPPORTED, None, None), on(true, true));
        assert_eq!(settings(SUPPORTED, Some(""), Some("")), on(true, true));
        assert_eq!(settings(SUPPORTED, Some("1"), Some("0")), on(true, false));
        assert_eq!(settings(SUPPORTED, Some("0"), None), on(false, false));
        assert_eq!(settings(SUPPORTED, Some("0"), Some("1")), on(false, true));
        assert_eq!(settings(unsupported, None, None), on(false, false));
        assert_eq!(
            settings(unsupported, Some("0"), Some("0")),
            on(false, false)
        );
        let error = |path, repair, drift_log| settings(path, repair, drift_log).unwrap_err();
        assert_eq!(
            error(SUPPORTED, Some("yes"), None),
            RepairSettingsError::InvalidSwitch.to_string()
        );
        assert_eq!(
            error(SUPPORTED, None, Some("2")),
            RepairSettingsError::InvalidSwitch.to_string()
        );
        assert_eq!(
            error(unsupported, Some("1"), None),
            RepairSettingsError::EnabledOutsideSupportedPath.to_string()
        );
        assert_eq!(
            error(unsupported, None, Some("1")),
            RepairSettingsError::LoggingOutsideSupportedPath.to_string()
        );
        // Another rank follows rank 0 of its group whatever it reads itself, including a
        // value it could not parse; a value rank 0 could not parse fails every rank.
        let follower = GroupRank {
            rank: 1,
            root: [0, 1],
        };
        let repair =
            init_sampler_repair(SUPPORTED, 4, &follower, switches(Some("junk"), None)).unwrap();
        assert_eq!(
            repair.settings(),
            RepairSettings::resolve(true, RepairSwitch::Off, RepairSwitch::On).unwrap()
        );
        let follower = GroupRank {
            rank: 1,
            root: [2, -1],
        };
        assert_eq!(
            init_sampler_repair(SUPPORTED, 4, &follower, switches(Some("1"), None)).unwrap_err(),
            RepairSettingsError::InvalidSwitch.to_string()
        );
        // The repair on needs at least one component.
        assert_eq!(
            init_sampler_repair(SUPPORTED, 0, &serial, switches(None, None)).unwrap_err(),
            RepairSettingsError::InvalidWorkspace.to_string()
        );
    }

    #[test]
    fn backend_errors_return_with_nothing_recorded() {
        let mut repair = SamplerRepair::new(ON_LOGGED, 2).unwrap();
        repair.set_bin(0);
        repair.recompute(&[1.0, 0.0]);
        let mut pf = [1.0, 0.5];
        repair.accept_pre(&pf, &pf);
        let error = repair
            .accept_post(&mut pf, |_, _| Err("no device".into()))
            .unwrap_err();
        assert_eq!(error, RepairError::Backend("no device".into()));
        assert!(repair.pending_records().is_empty());
        assert_eq!(repair.bin_counts(), DriftBinCounts::default());
        struct Unavailable;
        impl RepairRecovery for Unavailable {
            fn rebuild_all(&mut self) -> Result<i32, String> {
                Err("no device".into())
            }
            fn log_ip(&mut self) -> f64 {
                unreachable!()
            }
            fn pfaffians(&self) -> &[f64] {
                unreachable!()
            }
            fn revert_move(&mut self) {
                unreachable!()
            }
        }
        let (mut new_log, mut old_log) = (f64::NAN, 1.0);
        let error = repair
            .resolve_accepted(&mut Unavailable, &mut new_log, &mut old_log)
            .unwrap_err();
        assert_eq!(error, RepairError::Backend("no device".into()));
        assert!(repair.pending_records().is_empty());
    }

    #[test]
    fn supported_path_requires_every_condition() {
        let base = SUPPORTED;
        assert!(base.supported());
        let variants = [
            RepairPath {
                nvmc_cal_mode: 0,
                ..base
            },
            RepairPath {
                n_lanczos_mode: 0,
                ..base
            },
            RepairPath {
                n_lanczos_mode: 2,
                ..base
            },
            RepairPath {
                n_lanczos_step: 2,
                ..base
            },
            RepairPath {
                n_lanczos_estimator_mode: 1,
                ..base
            },
            RepairPath {
                all_complex: true,
                ..base
            },
            RepairPath {
                orbital_general: true,
                ..base
            },
            RepairPath {
                backflow: true,
                ..base
            },
            RepairPath {
                grand_canonical: true,
                ..base
            },
            RepairPath { rbm: true, ..base },
            RepairPath {
                lanczos_guide: true,
                ..base
            },
            RepairPath {
                n_split_size: 2,
                ..base
            },
            RepairPath {
                n_ex_update_path: 0,
                ..base
            },
            RepairPath {
                n_ex_update_path: 2,
                ..base
            },
            RepairPath {
                block_update: true,
                ..base
            },
        ];
        for variant in variants {
            assert!(!variant.supported(), "{variant:?}");
        }
    }

    #[test]
    fn off_repair_has_no_state_and_never_rebuilds() {
        let mut repair = SamplerRepair::new(RepairSettings::OFF, 3).unwrap();
        assert!(repair.reference().is_empty() && repair.floor().is_empty());
        repair.recompute(&[1.0, 2.0, 3.0]);
        repair.accept_pre(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]);
        let mut pf = [0.0, 0.0, 0.0];
        let any = repair
            .accept_post(&mut pf, |_, _| panic!("no rebuild while off"))
            .unwrap();
        assert!(!any);
        assert_eq!(
            repair.require_current(f64::NEG_INFINITY, 8, "abort-initial"),
            Ok(())
        );
        assert!(SamplerRepair::new(ON, 0).is_err());
        assert!(SamplerRepair::new(RepairSettings::OFF, 0).is_ok());
    }

    #[test]
    fn grown_component_is_rebuilt_with_pre_repair_reference() {
        let mut repair = SamplerRepair::new(ON, 3).unwrap();
        let mut pf = [1.0, 1e-5, 1e-9];
        repair.recompute(&pf);
        let mut calls = Vec::new();
        accept(&mut repair, &mut pf, 0.1, &mut calls);
        assert_eq!(calls, [1]);
        assert_eq!(pf, [1.0, REFRESHED, 1e-9]);
        assert_eq!(repair.reference(), &[1.0, 0.1, 1e-9]);
        assert_eq!(repair.floor(), &[1.0, REFRESHED, 1e-9]);
        assert_eq!(repair.refresh_total(), 1);
        assert_eq!(repair.bin_counts().components, 1);
        assert_eq!(repair.bin_counts().refresh_accepts, 1);
    }

    #[test]
    fn minimum_history_selects_gradual_growth() {
        // An initially small component that fell, then grew gradually, is selected by
        // the minimum rule although neither the reference nor one step reaches 1000x.
        let mut repair = SamplerRepair::new(ON, 3).unwrap();
        let mut pf = [1.0, 0.01, 1e-9];
        repair.recompute(&pf);
        let mut calls = Vec::new();
        accept(&mut repair, &mut pf, 1e-9, &mut calls);
        accept(&mut repair, &mut pf, 1e-7, &mut calls);
        assert!(calls.is_empty());
        assert_eq!(repair.floor()[1], 1e-9);
        accept(&mut repair, &mut pf, 2e-6, &mut calls);
        assert_eq!(calls, [1]);
        assert_eq!(repair.floor()[1], REFRESHED);
        assert_eq!(repair.reference()[1], 2e-6);
        pf[1] = 0.02;
        repair.recompute(&pf);
        assert_eq!(repair.reference()[1], 0.02);
        assert_eq!(repair.floor()[1], 0.02);
    }

    #[test]
    fn zero_reference_is_rebuilt_not_excluded() {
        let mut repair = SamplerRepair::new(ON, 3).unwrap();
        let mut pf = [1.0, 0.0, 1e-9];
        repair.recompute(&pf);
        let mut calls = Vec::new();
        accept(&mut repair, &mut pf, 0.0, &mut calls);
        assert_eq!(calls, [1]);
        assert_eq!(repair.reference()[1], 0.0);
        assert_eq!(repair.floor()[1], REFRESHED);
    }

    #[test]
    fn growth_rules_use_a_strict_thousandfold_boundary() {
        // 1000 / 1024 and its neighbours are exact, so kappa = pf / 1 is exact too.
        let reference = 1.0 / 1024.0;
        let at = SAMPLER_REPAIR_GROWTH * reference;
        assert_eq!(at, 0.9765625);
        let above = f64::from_bits(at.to_bits() + 1);
        for (value, expected) in [(at, false), (above, true)] {
            // Reference rule (and the minimum rule, whose floor is also 1/1024 here);
            // the old and new kappa agree, so the one-step rule cannot fire.
            let mut repair = SamplerRepair::new(ON, 2).unwrap();
            repair.recompute(&[1.0, reference]);
            repair.accept_pre(&[1.0, value], &[1.0, value]);
            let mut pf = [1.0, value];
            let mut calls = Vec::new();
            repair
                .accept_post(&mut pf, |q, slot| {
                    calls.push(q);
                    *slot = value;
                    Ok(0)
                })
                .unwrap();
            assert_eq!(calls.contains(&1), expected, "reference rule at {value:e}");
            // One-step rule. The floor is first lowered to the old kappa, so the
            // minimum rule always fires with it; the reference rule cannot (kappa 1).
            let mut repair = SamplerRepair::new(ON, 2).unwrap();
            repair.recompute(&[1.0, 1.0]);
            repair.accept_pre(&[1.0, reference], &[1.0, value]);
            let mut pf = [1.0, 1.0];
            let mut calls = Vec::new();
            repair
                .accept_post(&mut pf, |q, slot| {
                    calls.push(q);
                    *slot = 1.0;
                    Ok(0)
                })
                .unwrap();
            assert_eq!(calls.contains(&1), expected, "one-step rule at {value:e}");
        }
    }

    #[test]
    fn nonfinite_proposal_disables_step_and_minimum_rules() {
        let mut repair = SamplerRepair::new(ON, 2).unwrap();
        repair.recompute(&[1.0, 1.0]);
        // One step from 1e-9 to 1: the one-step rule would select component 1, but the
        // old Pfaffians contain a NaN, so only the reference rule may fire (it does not).
        repair.accept_pre(&[f64::NAN, 1e-9], &[1.0, 1.0]);
        let mut pf = [1.0, 1.0];
        let any = repair
            .accept_post(&mut pf, |_, _| panic!("no rule may fire"))
            .unwrap();
        assert!(!any);
        // The floor is not lowered by the non-finite proposal's old kappa.
        assert_eq!(repair.floor(), &[1.0, 1.0]);
    }

    #[test]
    fn component_failure_returns_after_recording_the_bin() {
        let mut repair = SamplerRepair::new(ON_LOGGED, 3).unwrap();
        repair.set_bin(0);
        let mut pf = [1.0, 0.02, 1e-9];
        repair.recompute(&pf);
        let mut calls = Vec::new();
        accept(&mut repair, &mut pf, 1e-6, &mut calls);
        assert!(calls.is_empty());
        let proposal = [1.0, 0.1, 1e-9];
        repair.accept_pre(&pf, &proposal);
        pf = proposal;
        repair.set_position(RepairPosition {
            out_step: 3,
            in_step: 7,
            move_kind: 1,
        });
        // C leaves the slot unchanged when the factorization fails.
        let error = repair.accept_post(&mut pf, |_, _| Ok(1)).unwrap_err();
        let RepairError::Stop(RepairStop::Component(failure)) = error else {
            panic!("a nonzero status stops the run: {error:?}");
        };
        assert_eq!(failure.qp, 1);
        assert_eq!(failure.info, 1);
        assert_eq!(failure.pf_before, 0.1);
        assert_eq!(failure.pf_after, 0.1);
        assert_eq!(failure.bin, 0);
        assert_eq!(failure.position.in_step, 7);
        let records = repair.take_records();
        let DriftRecord::Event(event) = records[0] else {
            panic!("the failed component is an event first: {records:?}");
        };
        assert_eq!(event.kind, DriftEventKind::Component);
        assert_eq!(event.action, "abort");
        // One-step (2) and minimum (4); the reference 0.02 is not exceeded 1000-fold.
        assert_eq!(event.mask, 6);
        assert_eq!(event.info, 1);
        let DriftRecord::Bin { z, .. } = records[1] else {
            panic!("the bin rows follow: {records:?}");
        };
        assert_eq!(z.repair_failed, 1);
        assert_eq!(records.len(), 2);
    }

    #[test]
    fn measurement_drift_is_summarized_per_bin() {
        let mut repair = SamplerRepair::new(ON_LOGGED, 3).unwrap();
        repair.set_bin(0);
        repair.measure(1.0, 0.0, 0.0);
        repair.measure(f64::NAN, 0.0, 0.0);
        let q = repair.bin_counts();
        assert_eq!(
            (q.samples, q.nonfinite, q.gt1, q.max_abs_drift),
            (2, 1, 1, 2.0)
        );
        assert_eq!((q.gt1e6, q.gt1e3), (1, 1));
        repair.set_bin(1);
        assert_eq!(repair.bin_counts(), DriftBinCounts::default());
        let records = repair.take_records();
        assert_eq!(records.len(), 1);
        let DriftRecord::Bin { bin, q, .. } = records[0] else {
            panic!("bin 0 rows: {records:?}");
        };
        assert_eq!((bin, q.samples, q.max_abs_drift), (0, 2, 2.0));
        // Diagnostics off: nothing is counted or recorded.
        let mut quiet = SamplerRepair::new(ON, 3).unwrap();
        quiet.set_bin(0);
        quiet.measure(1.0, 0.0, 0.0);
        quiet.set_bin(1);
        assert_eq!(quiet.bin_counts(), DriftBinCounts::default());
        assert!(quiet.finalize().is_empty());
    }

    #[test]
    fn event_detail_has_a_per_kind_run_budget() {
        let mut repair = SamplerRepair::new(ON_LOGGED, 3).unwrap();
        repair.set_bin(0);
        let at = |out_step, in_step| RepairPosition {
            out_step,
            in_step,
            move_kind: 1,
        };
        let proposal = |proposed_log, ratio| ProposalOutcome {
            old_log: 0.0,
            proposed_log,
            projection_ratio: 0.0,
            ratio,
            accepted: false,
        };
        for i in 0..40 {
            repair.proposal(at(1, i), proposal(f64::NEG_INFINITY, 0.0));
        }
        repair.proposal(at(2, 0), proposal(-1000.0, 0.0));
        repair.proposal(at(2, 1), proposal(1000.0, f64::INFINITY));
        for i in 0..40 {
            repair.current(at(3, i), 0.0, f64::NEG_INFINITY, "continue-after-repair");
        }
        for i in 0..40 {
            repair.measure(f64::NEG_INFINITY, 0.0, 0.0);
            repair.measure_finish(i, 0.0, f64::NAN, MeasureOutcome::SkipEnergy);
        }
        // Each rebuild receives a zero current component; record the actual output.
        let mut calls = Vec::new();
        for _ in 0..40 {
            let mut pf = [1.0, 0.0, 1e-9];
            repair.recompute(&pf);
            accept(&mut repair, &mut pf, 0.0, &mut calls);
        }
        let z = repair.zero_counts();
        assert_eq!(
            (z.proposal_zero, z.ratio_underflow, z.ratio_nonfinite),
            (40, 1, 1)
        );
        assert_eq!((z.current_nonfinite, z.measurement_zero), (40, 40));
        assert_eq!((z.measure_weight_zero, z.skip_energy), (40, 40));
        assert_eq!((z.component_zero_pre, z.component_zero_post), (40, 0));
        assert_eq!(repair.bin_counts().accepts, 40);
        assert_eq!(
            (repair.events_written(), repair.events_suppressed()),
            (16, 146)
        );
        repair.set_bin(1);
        assert_eq!(repair.events_written(), 16);
        assert_eq!(repair.zero_counts().proposal_zero, 0);
        repair.proposal(at(4, 0), proposal(f64::NEG_INFINITY, 0.0));
        assert_eq!(repair.events_written(), 16);
        let records = repair.finalize();
        let events = records
            .iter()
            .filter(|r| matches!(r, DriftRecord::Event(_)))
            .count();
        let bins: Vec<_> = records
            .iter()
            .filter_map(|r| match r {
                DriftRecord::Bin {
                    bin,
                    events_written,
                    events_suppressed,
                    ..
                } => Some((*bin, *events_written, *events_suppressed)),
                _ => None,
            })
            .collect();
        assert_eq!(events, 16);
        assert_eq!(bins, [(0, 16, 146), (1, 16, 147)]);
        assert_eq!(
            records.last(),
            Some(&DriftRecord::Final { refresh_total: 40 })
        );
        let first_measure = records
            .iter()
            .find_map(|r| match r {
                DriftRecord::Event(e) if e.kind == DriftEventKind::Measure => Some(*e),
                _ => None,
            })
            .unwrap();
        assert_eq!(first_measure.position, RepairPosition::NONE);
        assert_eq!(first_measure.action, "skip-energy");
        assert_eq!(first_measure.info, 2);
    }

    /// The C test's rebuild stubs: each full rebuild overwrites every Pfaffian with
    /// `(i + 1) / 8` and reports a prescribed status and log amplitude.
    struct Recovery {
        infos: [i32; 2],
        logs: [f64; 2],
        calls: usize,
        electrons_reverted: usize,
        exchange: bool,
        pf: Vec<f64>,
    }

    impl Recovery {
        fn new(exchange: bool) -> Self {
            Self {
                infos: [0, 0],
                logs: [f64::NEG_INFINITY, 3.0],
                calls: 0,
                electrons_reverted: 0,
                exchange,
                pf: vec![9.0; 3],
            }
        }
    }

    impl RepairRecovery for Recovery {
        fn rebuild_all(&mut self) -> Result<i32, String> {
            assert!(self.calls < 2, "at most a proposal and a rollback rebuild");
            self.calls += 1;
            self.pf = vec![0.125, 0.25, 0.375];
            Ok(self.infos[self.calls - 1])
        }

        fn log_ip(&mut self) -> f64 {
            assert!(self.calls > 0 && self.infos[self.calls - 1] == 0);
            self.logs[self.calls - 1]
        }

        fn pfaffians(&self) -> &[f64] {
            &self.pf
        }

        fn revert_move(&mut self) {
            self.electrons_reverted += if self.exchange { 2 } else { 1 };
        }
    }

    fn run_recovery(
        recovery: &mut Recovery,
        new_log: f64,
    ) -> (Result<bool, RepairError>, f64, f64, SamplerRepair) {
        let mut repair = SamplerRepair::new(ON_LOGGED, 3).unwrap();
        repair.set_bin(0);
        repair.set_position(RepairPosition {
            out_step: 5,
            in_step: 6,
            move_kind: if recovery.exchange { 2 } else { 1 },
        });
        let (mut new_log, mut old_log) = (new_log, 2.0);
        let result = repair.resolve_accepted(recovery, &mut new_log, &mut old_log);
        (result, new_log, old_log, repair)
    }

    fn assert_recomputed(repair: &SamplerRepair) {
        for (i, (&floor, &reference)) in repair.floor().iter().zip(repair.reference()).enumerate() {
            assert_eq!(floor, reference);
            assert_eq!(reference, (i + 1) as f64 / 3.0);
        }
    }

    #[test]
    fn finite_fast_amplitude_commits_without_rebuild() {
        let mut recovery = Recovery::new(true);
        let (result, new_log, old_log, repair) = run_recovery(&mut recovery, 4.0);
        assert_eq!(result, Ok(true));
        assert_eq!((recovery.calls, recovery.electrons_reverted), (0, 0));
        assert_eq!((new_log, old_log), (4.0, 2.0));
        assert_eq!(repair.recovery_counts(), DriftRecoveryCounts::default());
    }

    #[test]
    fn nonfinite_amplitude_recovers_by_full_rebuild() {
        for start in [f64::NEG_INFINITY, f64::NAN, f64::INFINITY] {
            let mut recovery = Recovery::new(true);
            recovery.logs[0] = 4.0;
            let (result, new_log, old_log, repair) = run_recovery(&mut recovery, start);
            assert_eq!(result, Ok(true), "start {start}");
            assert_eq!((recovery.calls, recovery.electrons_reverted), (1, 0));
            assert_eq!((new_log, old_log), (4.0, 2.0));
            assert_recomputed(&repair);
            let r = repair.recovery_counts();
            assert_eq!(
                (r.full_rebuild, r.recovered, r.rollback, r.failed),
                (1, 1, 0, 0)
            );
            assert_eq!(repair.zero_counts().current_nonfinite, 1);
        }
    }

    #[test]
    fn zero_amplitude_rolls_back_the_move() {
        for exchange in [true, false] {
            let mut recovery = Recovery::new(exchange);
            let (result, new_log, old_log, mut repair) =
                run_recovery(&mut recovery, f64::NEG_INFINITY);
            assert_eq!(result, Ok(false));
            assert_eq!(recovery.calls, 2);
            assert_eq!(recovery.electrons_reverted, if exchange { 2 } else { 1 });
            assert_eq!((new_log, old_log), (f64::NEG_INFINITY, 3.0));
            assert_recomputed(&repair);
            let r = repair.recovery_counts();
            assert_eq!(
                (r.full_rebuild, r.recovered, r.rollback, r.failed),
                (2, 0, 1, 0)
            );
            repair.flush();
            let records = repair.take_records();
            let actions: Vec<_> = records
                .iter()
                .filter_map(|r| match r {
                    DriftRecord::Event(e) => Some(e.action),
                    _ => None,
                })
                .collect();
            assert_eq!(actions, ["rollback-zero", "restored-old-reject"]);
            let bins = records
                .iter()
                .filter(|r| matches!(r, DriftRecord::Bin { .. }))
                .count();
            assert_eq!(bins, 1);
        }
    }

    #[test]
    fn failed_recoveries_stop_with_the_c_action() {
        type Setup = fn(&mut Recovery);
        let cases: [(&str, Setup, &str, i32); 4] = [
            (
                "rollback-fails",
                |r| r.logs[1] = f64::NEG_INFINITY,
                "abort-rollback",
                0,
            ),
            (
                "rebuild-fails",
                |r| r.infos[0] = 7,
                "abort-proposal-rebuild",
                7,
            ),
            (
                "rollback-factor-fails",
                |r| r.infos[1] = 9,
                "abort-rollback",
                9,
            ),
            (
                "rebuild-nan",
                |r| r.logs[0] = f64::NAN,
                "abort-proposal-rebuild",
                0,
            ),
        ];
        for (name, setup, action, info) in cases {
            let mut recovery = Recovery::new(true);
            setup(&mut recovery);
            let (result, _, _, repair) = run_recovery(&mut recovery, f64::NEG_INFINITY);
            let Err(RepairError::Stop(RepairStop::Recovery(failure))) = result else {
                panic!("{name}: the recovery stops the run: {result:?}");
            };
            assert_eq!((failure.action, failure.info), (action, info), "{name}");
            assert_eq!(failure.bin, 0, "{name}");
            assert_eq!(failure.position.out_step, 5, "{name}");
            // The failure flushed the bin, so its counters are already reset.
            let records = repair.pending_records();
            let Some(DriftRecord::Bin { r, .. }) = records.last() else {
                panic!("{name}: bin rows recorded at the failure: {records:?}");
            };
            assert_eq!(r.failed, 1, "{name}");
            // A failed factorization is never taken as a zero amplitude.
            if name == "rebuild-fails" {
                assert_eq!(recovery.electrons_reverted, 0);
                assert!(failure.log_after.is_nan());
            }
        }
        // +inf after the proposal rebuild is a failure, not a recovery.
        let mut recovery = Recovery::new(true);
        recovery.logs[0] = f64::INFINITY;
        let (result, ..) = run_recovery(&mut recovery, f64::NEG_INFINITY);
        let Err(RepairError::Stop(RepairStop::Recovery(failure))) = result else {
            panic!("+inf stops the run: {result:?}");
        };
        assert_eq!(failure.action, "abort-proposal-rebuild");
    }

    #[test]
    fn require_current_rejects_failed_or_nonfinite_full_factorizations() {
        let mut repair = SamplerRepair::new(ON_LOGGED, 3).unwrap();
        let failure = repair
            .require_current(f64::NEG_INFINITY, 0, "abort-initial")
            .unwrap_err();
        assert_eq!((failure.action, failure.info), ("abort-initial", 0));
        let failure = repair
            .require_current(2.0, 8, "abort-full-recompute")
            .unwrap_err();
        assert_eq!((failure.action, failure.info), ("abort-full-recompute", 8));
        assert_eq!(failure.log_before, 2.0);
        assert_eq!(repair.require_current(2.0, 0, "abort-initial"), Ok(()));
        // Without the repair, C keeps its 1.4.0 behaviour here.
        let mut off = SamplerRepair::new(RepairSettings::OFF, 3).unwrap();
        assert_eq!(off.require_current(f64::NAN, 3, "abort-initial"), Ok(()));
        let mut recovery = Recovery::new(true);
        let (mut new_log, mut old_log) = (f64::NEG_INFINITY, 2.0);
        assert_eq!(
            off.resolve_accepted(&mut recovery, &mut new_log, &mut old_log),
            Ok(true)
        );
        assert_eq!(recovery.calls, 0);
    }
}
