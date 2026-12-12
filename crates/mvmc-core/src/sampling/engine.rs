//! Block-level sampling engine seam (issue #547).
//!
//! [`crate::sampling::driver::vmc_make_sample_real_engine`] owns the outer structure of the
//! real normal-mode sampler (initialization, burn/restore, the warm-up + measurement block
//! counts, the save points, the per-step counters). The per-block iteration - proposal
//! generation, projection delta, Pfaffian ratio, the acceptance draw, the inverse update and
//! the rebuild window - is a [`SamplingEngine`].
//!
//! [`HostEngine`] runs the production per-proposal body verbatim (`CpuStage` / a device
//! `RealPfStage` as its Pfaffian backend). A device-resident engine can replace it and select
//! the proposals on the accelerator, which the per-proposal [`RealPfStage`] seam cannot
//! express.
//!
//! The sampler repair of the first Lanczos step (#743, C `vmcmake_real.c` of `98478590`)
//! runs inside [`HostEngine`]: when it is on, a proposal is decided in log space, an
//! accepted one is committed only after the component rebuilds and the amplitude recovery,
//! and every full rebuild must succeed with a finite amplitude. When it is off the body
//! is the 1.4.0 order; with only the drift log on, it also records the diagnostics.

use mvmc_expert_parsers::ExpertModeData;
use num_complex::Complex64;

use crate::c_timer::CTimer;
use crate::reducer::Reducer;
use crate::sampling::candidate::{
    make_candidate_hopping, select_update, two_electron_candidate, UpdateType,
};
use crate::sampling::driver::sampling_log_ip_real;
use crate::sampling::metropolis::{
    metropolis_decision, repair_metropolis_decision, REAL_SAMPLER_ORDER,
};
use crate::sampling::projection::{
    log_proj_ratio, revert_ele_config, update_ele_config, update_proj_cnt,
};
use crate::sampling::rbm::{log_rbm_ratio, make_rbm_cnt, update_rbm_cnt_hopping, RbmConfig};
use crate::sampling::repair::{
    real_acceptance_ratio, ProposalOutcome, RecoveryFailure, RepairError, RepairPosition,
    RepairRecovery, RepairStop, SamplerRepair,
};
use crate::sampling::rng::SamplingRng;
use crate::sampling::stage::{ComponentTables, RealPfStage, StageGeom, StageResult, StageTables};
use crate::state::{InvMColMajor, SlaterElmFlat, ThreadedPfaPackWorkspace};

/// Mutable working state of one walker shared with the engine for one block.
///
/// The fields are disjoint borrows of the driver's working state, so an engine can mutate the
/// configuration, the projection counters and the tables without copying them.
pub struct BlockCtx<'a, G: SamplingRng, R: Reducer + ?Sized> {
    /// Run data (model, projection tables, dimensions).
    pub data: &'a ExpertModeData,
    /// The chain's reducer (sampling IP reduction; a device engine also rendezvous here).
    pub reducer: &'a R,
    /// The walker's word source (host engine draws here).
    pub rng: &'a mut G,
    /// Shared sizes of this walker (`StageGeom`).
    pub geom: StageGeom,
    /// Slater orbital table `[NQP][2 Nsite][2 Nsite]`.
    pub slater_elm: &'a SlaterElmFlat<f64>,
    /// Host inverse table, mVMC convention.
    pub inv_m: &'a mut InvMColMajor<f64>,
    /// Pfaffians per QP.
    pub pf_m: &'a mut Vec<f64>,
    /// PfaPack workspace of the CPU path.
    pub pool: &'a ThreadedPfaPackWorkspace,
    /// Six statistical counters (`counter[0]` proposes, `[1]` accepts, ...).
    pub counter: &'a mut [i64],
    /// Working electron configuration (`ele_idx`).
    pub ele_idx: &'a mut [i64],
    /// Working occupancy (`ele_cfg`).
    pub ele_cfg: &'a mut [i64],
    /// Working per-site electron numbers (`ele_num`).
    pub ele_num: &'a mut [i64],
    /// Working projection counters.
    pub ele_proj_cnt: &'a mut [i64],
    /// Scratch projection counters of the candidate.
    pub proj_cnt_new: &'a mut [i64],
    /// Scratch Pfaffians of the candidate.
    pub pf_m_new: &'a mut [f64],
    /// Local-spin definition (offsets where ordinary hopping is blocked).
    pub loc_spn: &'a [i64],
    /// `Nsite`.
    pub n_site: usize,
    /// Electrons per spin.
    pub n_elec: usize,
    /// `NExUpdatePath`.
    pub n_ex_path: i64,
    /// `iFlgOrbitalGeneral`.
    pub i_flg_general: i64,
    /// `2Sz`.
    pub two_sz: i64,
    /// Cached `log|inner product|` of the current configuration.
    pub log_ip_old: &'a mut f64,
    /// Accepted moves since the last recomputation.
    pub n_accept_window: &'a mut usize,
    /// Total accepted moves of this series.
    pub accepted_total: &'a mut usize,
    /// RBM hidden-field counters of the working configuration; `None` without RBM terms.
    pub rbm: Option<RbmCounters<'a>>,
    /// Sampler repair of the run (#743). Off outside the supported PhysCal path.
    pub repair: &'a mut SamplerRepair,
    /// Outer step of this block (C `outStep`), for the repair positions.
    pub out_step: usize,
}

/// Why [`SamplingEngine::run_block`] stopped.
#[derive(Debug, Clone, PartialEq)]
pub enum BlockError {
    /// The Pfaffian backend failed: a Rust precondition or a device error.
    Stage(String),
    /// The sampler repair stopped the run where C aborts (#743).
    Repair(RepairStop),
}

impl From<String> for BlockError {
    fn from(error: String) -> Self {
        Self::Stage(error)
    }
}

impl From<RecoveryFailure> for BlockError {
    fn from(failure: RecoveryFailure) -> Self {
        Self::Repair(RepairStop::Recovery(failure))
    }
}

impl From<RepairError> for BlockError {
    fn from(error: RepairError) -> Self {
        match error {
            RepairError::Stop(stop) => Self::Repair(stop),
            RepairError::Backend(error) => Self::Stage(error),
        }
    }
}

impl std::fmt::Display for BlockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stage(error) => f.write_str(error),
            Self::Repair(stop) => stop.fmt(f),
        }
    }
}

impl std::error::Error for BlockError {}

/// How to undo a provisional move, in C's `revertEleConfig` order.
#[derive(Debug, Clone, Copy)]
enum MoveUndo {
    Hop {
        mi: usize,
        ri: usize,
        rj: usize,
        spin: u8,
    },
    Exchange {
        mi: usize,
        mj: usize,
        second_src: usize,
        second_dst: usize,
        ri: usize,
        rj: usize,
        spin: u8,
        spin_other: u8,
    },
}

impl MoveUndo {
    fn move_kind(self) -> i64 {
        match self {
            Self::Hop { .. } => 1,
            Self::Exchange { .. } => 2,
        }
    }

    /// For an exchange the second electron first, then the first.
    fn revert(
        self,
        ele_idx: &mut [i64],
        ele_cfg: &mut [i64],
        ele_num: &mut [i64],
        n_site: usize,
        n_elec: usize,
    ) {
        match self {
            Self::Hop { mi, ri, rj, spin } => {
                revert_ele_config(mi, ri, rj, spin, ele_idx, ele_cfg, ele_num, n_site, n_elec);
            }
            Self::Exchange {
                mi,
                mj,
                second_src,
                second_dst,
                ri,
                rj,
                spin,
                spin_other,
            } => {
                revert_ele_config(
                    mj, second_src, second_dst, spin_other, ele_idx, ele_cfg, ele_num, n_site,
                    n_elec,
                );
                revert_ele_config(mi, ri, rj, spin, ele_idx, ele_cfg, ele_num, n_site, n_elec);
            }
        }
    }
}

/// The full rebuilds and the rollback of C `SamplerRepairResolveAccepted`, on the walker's
/// tables and configuration.
struct EngineRecovery<'r, S: RealPfStage, R: Reducer + ?Sized> {
    stage: &'r mut S,
    geom: StageGeom,
    slater_elm: &'r SlaterElmFlat<f64>,
    inv_m: &'r mut InvMColMajor<f64>,
    pf_m: &'r mut Vec<f64>,
    pool: &'r ThreadedPfaPackWorkspace,
    ele_idx: &'r mut [i64],
    ele_cfg: &'r mut [i64],
    ele_num: &'r mut [i64],
    data: &'r ExpertModeData,
    reducer: &'r R,
    undo: MoveUndo,
}

impl<S: RealPfStage, R: Reducer + ?Sized> RepairRecovery for EngineRecovery<'_, S, R> {
    fn rebuild_all(&mut self) -> Result<i32, String> {
        self.stage.recompute_info(
            &self.geom,
            &mut StageTables {
                slater_elm: self.slater_elm,
                inv_m: &mut *self.inv_m,
                pf_m: &mut *self.pf_m,
                pool: self.pool,
            },
            self.ele_idx,
        )
    }

    fn log_ip(&mut self) -> f64 {
        sampling_log_ip_real(self.pf_m, self.data, self.reducer)
    }

    fn pfaffians(&self) -> &[f64] {
        self.pf_m
    }

    fn revert_move(&mut self) {
        self.undo.revert(
            self.ele_idx,
            self.ele_cfg,
            self.ele_num,
            self.geom.n_site,
            self.geom.n_elec,
        );
    }
}

/// RBM counters of one walker (C `TmpRBMCnt` and its candidate `rbmCntNew`).
///
/// C's real sampler (`vmcmake_real.c`) has no RBM code, a C defect (issue #669,
/// tmisawa/Julia-mVMC#59). Rust follows C's complex normal sampler (`vmcmake.c`): every
/// proposal adds `LogRBMRatio` of the `UpdateRBMCnt` counters to the Metropolis exponent, and
/// an accepted move keeps the candidate counters.
pub struct RbmCounters<'a> {
    /// RBM tables and coefficients.
    pub cfg: &'a RbmConfig<'a>,
    /// Counters of the working configuration.
    pub old: &'a mut [Complex64],
    /// Counters of the candidate.
    pub new: &'a mut [Complex64],
    /// Scratch for the first hop of an exchange.
    pub mid: &'a mut [Complex64],
}

impl RbmCounters<'_> {
    /// Candidate counters after the hop `ri -> rj` of `spin`; returns `LogRBMRatio`.
    fn propose_hop(&mut self, ri: usize, rj: usize, spin: u8) -> Complex64 {
        update_rbm_cnt_hopping(self.new, self.old, ri as i64, rj as i64, spin, self.cfg);
        log_rbm_ratio(self.new, self.old, self.cfg)
    }

    /// Candidate counters after C's two exchange hops; returns `LogRBMRatio`.
    fn propose_exchange(&mut self, ri: usize, rj: usize, spin: u8, spin_other: u8) -> Complex64 {
        update_rbm_cnt_hopping(self.mid, self.old, ri as i64, rj as i64, spin, self.cfg);
        update_rbm_cnt_hopping(
            self.new, self.mid, rj as i64, ri as i64, spin_other, self.cfg,
        );
        log_rbm_ratio(self.new, self.old, self.cfg)
    }

    fn accept(&mut self) {
        self.old.copy_from_slice(self.new);
    }

    /// Rebuild from the occupations after a full Pfaffian recomputation, as the complex
    /// sampler does.
    fn rebuild(&mut self, ele_num: &[i64]) {
        self.old.copy_from_slice(&make_rbm_cnt(ele_num, self.cfg));
    }
}

/// One per-walker sampling engine: the per-block iteration seam of the real sampler.
pub trait SamplingEngine {
    /// Optionally initialize the real Pfaffian/inverse tables before the first proposal.
    /// Return `true` only when the tables are ready. `false` retains the ordinary C real
    /// setup.
    /// This stage never draws random words or changes the configuration.
    fn initialize_real<R: Reducer + ?Sized>(
        &mut self,
        _geom: &StageGeom,
        _tables: &mut StageTables<'_>,
        _ele_idx: &[i64],
        _n_in_step: usize,
        _reducer: &R,
    ) -> StageResult<bool> {
        Ok(false)
    }

    /// Called once after the initial configuration and tables exist (`RealPfStage::begin`).
    fn begin(
        &mut self,
        geom: &StageGeom,
        tables: &mut StageTables<'_>,
        ele_idx: &[i64],
    ) -> StageResult<()> {
        let _ = (geom, tables, ele_idx);
        Ok(())
    }

    /// Whether the engine runs the sampler repair (#743). The driver refuses an enabled
    /// repair before its first draw otherwise.
    fn supports_repair(&self) -> bool {
        false
    }

    /// Advance the walker by `n_in_step` proposals. On return the working configuration, its
    /// projection counters, the Pfaffians and `log_ip_old` reflect the block, the counters are
    /// updated, and the walker consumed exactly its own draws.
    fn run_block<const TIMED: bool, G: SamplingRng, R: Reducer + ?Sized>(
        &mut self,
        ctx: &mut BlockCtx<'_, G, R>,
        timer: &mut CTimer<TIMED>,
        n_in_step: usize,
    ) -> Result<(), BlockError>;
}

/// The production per-proposal engine: the unchanged host body around a [`RealPfStage`].
pub struct HostEngine<'a, S: RealPfStage> {
    /// Pfaffian backend (the CPU kernels in production; a device stage under the lock-step runner).
    pub stage: &'a mut S,
}

impl<S: RealPfStage> HostEngine<'_, S> {
    /// The Metropolis decision of one proposal and C `SamplerRepairProposal`.
    ///
    /// With the repair on, the decision is C's log-space decision; otherwise it is the
    /// existing [`metropolis_decision`]. Either draws `genrand_real2()` once.
    fn decide<G: SamplingRng, R: Reducer + ?Sized>(
        &mut self,
        ctx: &mut BlockCtx<'_, G, R>,
        log_proj_delta: f64,
        rbm_delta: Complex64,
        log_ip_new: f64,
        position: RepairPosition,
    ) -> bool {
        let log_ip_old = *ctx.log_ip_old;
        // C's `x`: the projection log ratio plus the real RBM log ratio.
        let projection_ratio = log_proj_delta + rbm_delta.re;
        let (decision, ratio) = if ctx.repair.enabled() {
            let (decision, ratio) =
                repair_metropolis_decision(log_ip_old, log_ip_new, projection_ratio, ctx.rng);
            (decision, Some(ratio))
        } else {
            let decision = metropolis_decision(
                REAL_SAMPLER_ORDER,
                log_proj_delta,
                rbm_delta,
                Complex64::new(log_ip_new, 0.0),
                Complex64::new(log_ip_old, 0.0),
                ctx.rng,
            );
            (decision, None)
        };
        let accepted = self.stage.decide(&decision);
        if ctx.repair.logging() {
            let ratio = ratio
                .unwrap_or_else(|| real_acceptance_ratio(log_ip_old, log_ip_new, projection_ratio));
            ctx.repair.proposal(
                position,
                ProposalOutcome {
                    old_log: log_ip_old,
                    proposed_log: log_ip_new,
                    projection_ratio,
                    ratio,
                    accepted,
                },
            );
        } else {
            ctx.repair.set_position(position);
        }
        accepted
    }

    /// C `SamplerRepairAcceptPost` and `SamplerRepairResolveAccepted` after the inverse
    /// update of an accepted proposal. Returns the log amplitude to commit and whether it
    /// came from a full rebuild, or `None` when the move was rolled back.
    fn settle_accepted<G: SamplingRng, R: Reducer + ?Sized>(
        &mut self,
        ctx: &mut BlockCtx<'_, G, R>,
        mut log_ip_new: f64,
        undo: MoveUndo,
        position: RepairPosition,
    ) -> Result<Option<(f64, bool)>, BlockError> {
        if !ctx.repair.enabled() {
            return Ok(Some((log_ip_new, false)));
        }
        let geom = ctx.geom;
        let stage = &mut *self.stage;
        let ele_idx: &[i64] = ctx.ele_idx;
        let mut tables = ComponentTables {
            slater_elm: ctx.slater_elm,
            inv_m: &mut *ctx.inv_m,
            pool: ctx.pool,
        };
        let rebuilt = ctx.repair.accept_post(ctx.pf_m.as_mut_slice(), |qp, pf| {
            stage.rebuild_component(&geom, &mut tables, ele_idx, qp, pf)
        })?;
        if rebuilt {
            log_ip_new = sampling_log_ip_real(ctx.pf_m, ctx.data, ctx.reducer);
        }
        if log_ip_new.is_finite() {
            return Ok(Some((log_ip_new, false)));
        }
        ctx.repair.set_position(RepairPosition {
            move_kind: undo.move_kind(),
            ..position
        });
        let mut recovery = EngineRecovery {
            stage: &mut *self.stage,
            geom,
            slater_elm: ctx.slater_elm,
            inv_m: &mut *ctx.inv_m,
            pf_m: &mut *ctx.pf_m,
            pool: ctx.pool,
            ele_idx: &mut *ctx.ele_idx,
            ele_cfg: &mut *ctx.ele_cfg,
            ele_num: &mut *ctx.ele_num,
            data: ctx.data,
            reducer: ctx.reducer,
            undo,
        };
        let commit = ctx
            .repair
            .resolve_accepted(&mut recovery, &mut log_ip_new, ctx.log_ip_old)?;
        // The recovery rebuilt the current inverse from scratch.
        *ctx.n_accept_window = 0;
        Ok(commit.then_some((log_ip_new, true)))
    }

    /// Commit an accepted move after the repair (C's second `if (accepted)` block).
    fn commit<G: SamplingRng, R: Reducer + ?Sized>(
        ctx: &mut BlockCtx<'_, G, R>,
        log_ip_new: f64,
        rebuilt: bool,
        counter: usize,
    ) {
        ctx.ele_proj_cnt.copy_from_slice(ctx.proj_cnt_new);
        if let Some(rbm) = ctx.rbm.as_mut() {
            rbm.accept();
        }
        *ctx.log_ip_old = log_ip_new;
        *ctx.accepted_total += 1;
        if !rebuilt {
            *ctx.n_accept_window += 1;
        }
        ctx.repair.record_accept();
        ctx.counter[counter] += 1;
    }
}

impl<S: RealPfStage> SamplingEngine for HostEngine<'_, S> {
    fn begin(
        &mut self,
        geom: &StageGeom,
        tables: &mut StageTables<'_>,
        ele_idx: &[i64],
    ) -> StageResult<()> {
        self.stage.begin(geom, tables, ele_idx)
    }

    fn supports_repair(&self) -> bool {
        self.stage.supports_repair()
    }

    fn run_block<const TIMED: bool, G: SamplingRng, R: Reducer + ?Sized>(
        &mut self,
        ctx: &mut BlockCtx<'_, G, R>,
        timer: &mut CTimer<TIMED>,
        n_in_step: usize,
    ) -> Result<(), BlockError> {
        let out_step = ctx.out_step as i64;
        for in_step in 0..n_in_step {
            let update_type = select_update(
                ctx.n_ex_path,
                ctx.i_flg_general,
                ctx.two_sz,
                ctx.data.update_weights,
                ctx.rng,
            );
            let position = move |move_kind| RepairPosition {
                out_step,
                in_step: in_step as i64,
                move_kind,
            };
            match update_type {
                UpdateType::Hopping | UpdateType::SpinHopping => {
                    ctx.counter[0] += 1;
                    timer.start(31);
                    let candidate = make_candidate_hopping(
                        update_type == UpdateType::SpinHopping,
                        ctx.ele_idx,
                        ctx.ele_cfg,
                        ctx.n_site,
                        ctx.n_elec,
                        ctx.loc_spn,
                        ctx.rng,
                    );
                    timer.stop(31);
                    if candidate.reject {
                        continue;
                    }
                    timer.start(32);
                    timer.start(60);
                    update_ele_config(
                        candidate.mi,
                        candidate.ri,
                        candidate.rj,
                        candidate.spin,
                        ctx.ele_idx,
                        ctx.ele_cfg,
                        ctx.ele_num,
                        ctx.n_site,
                        ctx.n_elec,
                    );
                    update_proj_cnt(
                        candidate.ri as i64,
                        candidate.rj as i64,
                        candidate.spin,
                        ctx.proj_cnt_new,
                        ctx.ele_proj_cnt,
                        ctx.ele_num,
                        ctx.data,
                    );
                    timer.stop(60);
                    timer.start(61);
                    self.stage.propose_hop(
                        &ctx.geom,
                        &mut StageTables {
                            slater_elm: ctx.slater_elm,
                            inv_m: &mut *ctx.inv_m,
                            pf_m: &mut *ctx.pf_m,
                            pool: ctx.pool,
                        },
                        ctx.ele_idx,
                        candidate.mi,
                        candidate.spin,
                        ctx.pf_m_new,
                    )?;
                    timer.stop(61);
                    timer.start(62);
                    let log_ip_new = sampling_log_ip_real(ctx.pf_m_new, ctx.data, ctx.reducer);
                    timer.stop(62);
                    let log_proj_delta =
                        log_proj_ratio(ctx.proj_cnt_new, ctx.ele_proj_cnt, ctx.data);
                    let rbm_delta = ctx.rbm.as_mut().map_or(Complex64::new(0.0, 0.0), |rbm| {
                        rbm.propose_hop(candidate.ri, candidate.rj, candidate.spin)
                    });
                    let undo = MoveUndo::Hop {
                        mi: candidate.mi,
                        ri: candidate.ri,
                        rj: candidate.rj,
                        spin: candidate.spin,
                    };
                    let at = position(1);
                    if self.decide(ctx, log_proj_delta, rbm_delta, log_ip_new, at) {
                        ctx.repair.accept_pre(ctx.pf_m, ctx.pf_m_new);
                        timer.start(63);
                        self.stage.accept_hop(
                            &ctx.geom,
                            &mut StageTables {
                                slater_elm: ctx.slater_elm,
                                inv_m: &mut *ctx.inv_m,
                                pf_m: &mut *ctx.pf_m,
                                pool: ctx.pool,
                            },
                            ctx.ele_idx,
                            candidate.mi,
                            candidate.spin,
                            ctx.pf_m_new,
                        )?;
                        timer.stop(63);
                        if let Some((log_ip, rebuilt)) =
                            self.settle_accepted(ctx, log_ip_new, undo, at)?
                        {
                            Self::commit(ctx, log_ip, rebuilt, 1);
                        }
                    } else {
                        undo.revert(
                            ctx.ele_idx,
                            ctx.ele_cfg,
                            ctx.ele_num,
                            ctx.n_site,
                            ctx.n_elec,
                        );
                    }
                    timer.stop(32);
                }
                UpdateType::Exchange | UpdateType::PairHopping => {
                    ctx.counter[2] += 1;
                    timer.start(31);
                    let candidate = two_electron_candidate(
                        update_type,
                        ctx.ele_idx,
                        ctx.ele_cfg,
                        ctx.n_site,
                        ctx.n_elec,
                        ctx.ele_num,
                        ctx.rng,
                    );
                    timer.stop(31);
                    if candidate.reject {
                        continue;
                    }
                    timer.start(33);
                    let ri_old = candidate.ri;
                    let rj_old = candidate.rj;
                    let (second_src, second_dst) = candidate.second_hop();
                    timer.start(65);
                    update_ele_config(
                        candidate.mi,
                        ri_old,
                        rj_old,
                        candidate.spin,
                        ctx.ele_idx,
                        ctx.ele_cfg,
                        ctx.ele_num,
                        ctx.n_site,
                        ctx.n_elec,
                    );
                    update_proj_cnt(
                        ri_old as i64,
                        rj_old as i64,
                        candidate.spin,
                        ctx.proj_cnt_new,
                        ctx.ele_proj_cnt,
                        ctx.ele_num,
                        ctx.data,
                    );
                    update_ele_config(
                        candidate.mj,
                        second_src,
                        second_dst,
                        candidate.spin_other,
                        ctx.ele_idx,
                        ctx.ele_cfg,
                        ctx.ele_num,
                        ctx.n_site,
                        ctx.n_elec,
                    );
                    let mid = ctx.proj_cnt_new.to_vec();
                    update_proj_cnt(
                        second_src as i64,
                        second_dst as i64,
                        candidate.spin_other,
                        ctx.proj_cnt_new,
                        &mid,
                        ctx.ele_num,
                        ctx.data,
                    );
                    timer.stop(65);
                    timer.start(66);
                    self.stage.propose_exchange(
                        &ctx.geom,
                        &mut StageTables {
                            slater_elm: ctx.slater_elm,
                            inv_m: &mut *ctx.inv_m,
                            pf_m: &mut *ctx.pf_m,
                            pool: ctx.pool,
                        },
                        ctx.ele_idx,
                        [
                            (candidate.mi, candidate.spin),
                            (candidate.mj, candidate.spin_other),
                        ],
                        ctx.pf_m_new,
                    )?;
                    timer.stop(66);
                    timer.start(67);
                    let log_ip_new = sampling_log_ip_real(ctx.pf_m_new, ctx.data, ctx.reducer);
                    timer.stop(67);
                    let log_proj_delta =
                        log_proj_ratio(ctx.proj_cnt_new, ctx.ele_proj_cnt, ctx.data);
                    let rbm_delta = ctx.rbm.as_mut().map_or(Complex64::new(0.0, 0.0), |rbm| {
                        rbm.propose_exchange(ri_old, rj_old, candidate.spin, candidate.spin_other)
                    });
                    let undo = MoveUndo::Exchange {
                        mi: candidate.mi,
                        mj: candidate.mj,
                        second_src,
                        second_dst,
                        ri: ri_old,
                        rj: rj_old,
                        spin: candidate.spin,
                        spin_other: candidate.spin_other,
                    };
                    let at = position(2);
                    if self.decide(ctx, log_proj_delta, rbm_delta, log_ip_new, at) {
                        ctx.repair.accept_pre(ctx.pf_m, ctx.pf_m_new);
                        timer.start(68);
                        self.stage.accept_exchange(
                            &ctx.geom,
                            &mut StageTables {
                                slater_elm: ctx.slater_elm,
                                inv_m: &mut *ctx.inv_m,
                                pf_m: &mut *ctx.pf_m,
                                pool: ctx.pool,
                            },
                            ctx.ele_idx,
                            [
                                (candidate.mi, candidate.spin),
                                (candidate.mj, candidate.spin_other),
                            ],
                            [ri_old, second_src],
                        )?;
                        timer.stop(68);
                        if let Some((log_ip, rebuilt)) =
                            self.settle_accepted(ctx, log_ip_new, undo, at)?
                        {
                            Self::commit(ctx, log_ip, rebuilt, 3);
                        }
                    } else {
                        undo.revert(
                            ctx.ele_idx,
                            ctx.ele_cfg,
                            ctx.ele_num,
                            ctx.n_site,
                            ctx.n_elec,
                        );
                    }
                    timer.stop(33);
                }
                _ => {}
            }

            // Periodic Pfaffian recomputation (mirrors the upstream `n_accept > n_site` guard).
            if *ctx.n_accept_window > ctx.n_site {
                timer.start(34);
                let before = *ctx.log_ip_old;
                let mut tables = StageTables {
                    slater_elm: ctx.slater_elm,
                    inv_m: &mut *ctx.inv_m,
                    pf_m: &mut *ctx.pf_m,
                    pool: ctx.pool,
                };
                if ctx.repair.enabled() {
                    // C: an already completed full factorization must succeed with a finite
                    // amplitude; it is never retried.
                    let info = self
                        .stage
                        .recompute_info(&ctx.geom, &mut tables, ctx.ele_idx)?;
                    *ctx.log_ip_old = sampling_log_ip_real(ctx.pf_m, ctx.data, ctx.reducer);
                    ctx.repair.current(
                        position(0),
                        before,
                        *ctx.log_ip_old,
                        "check-after-full-recompute",
                    );
                    ctx.repair
                        .require_current(*ctx.log_ip_old, info, "abort-full-recompute")?;
                    if let Some(rbm) = ctx.rbm.as_mut() {
                        rbm.rebuild(ctx.ele_num);
                    }
                    ctx.repair.recompute(ctx.pf_m);
                } else {
                    let recompute_failed =
                        self.stage.recompute(&ctx.geom, &mut tables, ctx.ele_idx)?;
                    if !ctx.reducer.sampling_any_failure(recompute_failed) {
                        *ctx.log_ip_old = sampling_log_ip_real(ctx.pf_m, ctx.data, ctx.reducer);
                        if let Some(rbm) = ctx.rbm.as_mut() {
                            rbm.rebuild(ctx.ele_num);
                        }
                    }
                    ctx.repair.current(
                        position(0),
                        before,
                        *ctx.log_ip_old,
                        "check-after-full-recompute",
                    );
                }
                *ctx.n_accept_window = 0;
                timer.stop(34);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "repair_engine_tests.rs"]
mod repair_engine_tests;
