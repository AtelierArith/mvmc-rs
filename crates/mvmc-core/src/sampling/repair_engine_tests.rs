//! The sampler repair through [`HostEngine`] (#743), forced by a fault-injecting stage.
//!
//! The walker is the phase 0.5 input `tests/fixtures/native_c_lanczos_repair/_sources/
//! pp_L4_U4_SP` (a 4x4 Hubbard model at half filling with 8 spin-projection points and 4
//! translations, so 32 QP components). Each test runs single proposals until the first
//! accepted move of the chosen kind and compares it with a paired walker that sees no
//! fault: until that move both walkers are bitwise identical (every earlier proposal was
//! rejected), so equal word counts show that the repair draws no random word.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use mvmc_expert_parsers::utils::qp_weight::init_qp_weight;
use sfmt19937::Sfmt19937Rng;

use super::*;
use crate::pfaffian::{calc_m_all_real, calc_m_all_real_repair_info};
use crate::reducer::SingleProcessReducer;
use crate::sampling::normal_initial::NormalInitializationError;
use crate::sampling::repair::{DriftEventKind, DriftRecord, RepairSettings};
use crate::sampling::stage::CpuStage;

const ON_LOGGED: RepairSettings = RepairSettings {
    enabled: true,
    logging: true,
};
const LOGGED_ONLY: RepairSettings = RepairSettings {
    enabled: false,
    logging: true,
};
/// `NExUpdatePath` that proposes only hops (0) or only exchanges (2, normal orbitals).
const HOPS: i64 = 0;
const EXCHANGES: i64 = 2;
/// Proposals tried before a test gives up on finding an accepted move.
const MAX_STEPS: usize = 4000;

fn fixture_data() -> ExpertModeData {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/native_c_lanczos_repair/_sources/pp_L4_U4_SP");
    let dir = std::env::temp_dir().join(format!(
        "mvmc-repair-engine-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    for entry in std::fs::read_dir(source.join("inputs")).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        if name == "namelist.def" {
            // The fixture's Green-function files are not part of the copied input.
            let text = std::fs::read_to_string(entry.path()).unwrap();
            let kept: String = text
                .lines()
                .filter(|line| !line.contains("OneBodyG") && !line.contains("TwoBodyG"))
                .map(|line| format!("{line}\n"))
                .collect();
            std::fs::write(dir.join(&name), kept).unwrap();
        } else {
            std::fs::copy(entry.path(), dir.join(&name)).unwrap();
        }
    }
    let prepared = crate::run::prepare_phys_cal_from_namelist(
        dir.join("namelist.def"),
        source.join("zqp_opt.dat"),
        "real",
        Some(7),
    );
    let _ = std::fs::remove_dir_all(&dir);
    let mut data = prepared.unwrap().data;
    data.modpara.vmc_calc_mode = 1;
    data.modpara.nvmc_warmup = 2;
    data.modpara.nvmc_sample = 2;
    init_qp_weight(&mut data);
    data
}

/// One walker with its own tables, configuration and RNG.
#[derive(Clone)]
struct Walker {
    data: ExpertModeData,
    slater: SlaterElmFlat<f64>,
    inv_m: InvMColMajor<f64>,
    pf_m: Vec<f64>,
    ele_idx: Vec<i64>,
    ele_cfg: Vec<i64>,
    ele_num: Vec<i64>,
    ele_proj_cnt: Vec<i64>,
    proj_cnt_new: Vec<i64>,
    pf_m_new: Vec<f64>,
    loc_spn: Vec<i64>,
    counter: Vec<i64>,
    log_ip_old: f64,
    window: usize,
    accepted_total: usize,
    rng: Sfmt19937Rng,
    n_site: usize,
    n_elec: usize,
}

impl Walker {
    /// A walker after a short ordinary sampling run, with tables rebuilt from scratch.
    fn new() -> Self {
        let mut data = fixture_data();
        let mut state = crate::run::state_from_data(&data).unwrap();
        crate::slater_update::update_slater_elm(&mut data, &mut state);
        let mut rng = Sfmt19937Rng::new(2026);
        crate::sampling::driver::vmc_make_sample_real(&data, &mut state, &mut rng).unwrap();
        let config = &state.electron_config;
        let n_site = data.modpara.nsite as usize;
        let n_elec = config.tmp_ele_idx.len() / 2;
        let mut walker = Self {
            slater: state.slater_matrix.slater_elm_real.clone(),
            inv_m: state.slater_matrix.inv_m_real.clone(),
            pf_m: state.slater_matrix.pf_m_real.clone(),
            ele_idx: config.tmp_ele_idx.clone(),
            ele_cfg: config.tmp_ele_cfg.clone(),
            ele_num: config.tmp_ele_num.clone(),
            ele_proj_cnt: config.tmp_ele_proj_cnt.clone(),
            proj_cnt_new: vec![0; config.tmp_ele_proj_cnt.len()],
            pf_m_new: vec![0.0; state.slater_matrix.pf_m_real.len()],
            loc_spn: state.workspace.loc_spn.clone(),
            counter: vec![0; config.counter.len()],
            log_ip_old: 0.0,
            window: 0,
            accepted_total: 0,
            rng,
            n_site,
            n_elec,
            data,
        };
        let (inv_m, pf_m) = walker.full_rebuild();
        walker.inv_m = inv_m;
        walker.pf_m = pf_m;
        walker.log_ip_old = walker.log_ip(&walker.pf_m);
        assert!(walker.log_ip_old.is_finite());
        assert_eq!(
            walker.n_qp(),
            32,
            "8 spin-projection points x 4 translations"
        );
        walker
    }

    fn n_qp(&self) -> usize {
        self.pf_m.len()
    }

    fn n_size(&self) -> usize {
        2 * self.n_elec
    }

    fn log_ip(&self, pf: &[f64]) -> f64 {
        sampling_log_ip_real(pf, &self.data, &SingleProcessReducer)
    }

    /// An independent rebuild of every component of the current configuration.
    fn full_rebuild(&self) -> (InvMColMajor<f64>, Vec<f64>) {
        let mut inv_m = self.inv_m.clone();
        let mut pf_m = vec![0.0; self.n_qp()];
        let pool = ThreadedPfaPackWorkspace::new(self.n_size(), 1);
        let info = calc_m_all_real_repair_info(
            &self.ele_idx,
            &self.slater,
            &mut inv_m,
            &mut pf_m,
            0,
            self.n_qp(),
            self.n_site,
            self.n_elec,
            &pool,
        )
        .unwrap();
        assert_eq!(info, 0);
        (inv_m, pf_m)
    }

    /// One proposal through [`HostEngine::run_block`].
    fn step<S: RealPfStage>(
        &mut self,
        stage: &mut S,
        repair: &mut SamplerRepair,
        n_ex_path: i64,
    ) -> Result<(), BlockError> {
        let n_size = self.n_size();
        let pool = ThreadedPfaPackWorkspace::new(n_size, 1);
        let geom = StageGeom {
            n_site: self.n_site,
            n_elec: self.n_elec,
            qp_start: 0,
            qp_end: self.pf_m.len(),
            inv_stride: n_size * n_size + 1,
        };
        let mut ctx = BlockCtx {
            data: &self.data,
            reducer: &SingleProcessReducer,
            rng: &mut self.rng,
            geom,
            slater_elm: &self.slater,
            inv_m: &mut self.inv_m,
            pf_m: &mut self.pf_m,
            pool: &pool,
            counter: &mut self.counter,
            ele_idx: &mut self.ele_idx,
            ele_cfg: &mut self.ele_cfg,
            ele_num: &mut self.ele_num,
            ele_proj_cnt: &mut self.ele_proj_cnt,
            proj_cnt_new: &mut self.proj_cnt_new,
            pf_m_new: &mut self.pf_m_new,
            loc_spn: &self.loc_spn,
            n_site: self.n_site,
            n_elec: self.n_elec,
            n_ex_path,
            i_flg_general: 0,
            two_sz: 0,
            log_ip_old: &mut self.log_ip_old,
            n_accept_window: &mut self.window,
            accepted_total: &mut self.accepted_total,
            rbm: None,
            repair,
            out_step: 0,
        };
        HostEngine { stage }.run_block::<false, _, _>(&mut ctx, &mut CTimer::<false>::new(), 1)
    }

    /// Counter of accepted moves of `n_ex_path` (C `Counter[1]` or `Counter[3]`).
    fn accepted(&self, n_ex_path: i64) -> i64 {
        self.counter[if n_ex_path == HOPS { 1 } else { 3 }]
    }

    fn configuration(&self) -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
        (
            self.ele_idx.clone(),
            self.ele_cfg.clone(),
            self.ele_num.clone(),
            self.ele_proj_cnt.clone(),
        )
    }
}

/// Make the reference of `qp` zero, so its next accepted move rebuilds it (C's grown rule
/// with a zero reference).
fn force_component(repair: &mut SamplerRepair, pf: &[f64], qp: usize) {
    let mut forced = pf.to_vec();
    forced[qp] = 0.0;
    repair.recompute(&forced);
}

#[derive(Debug, Clone, Copy)]
enum ComponentFault {
    /// Rebuild correctly, then store this value.
    Value(f64),
    /// Report this status without rebuilding.
    Status(i32),
}

#[derive(Debug, Clone, Copy)]
enum RebuildFault {
    /// Rebuild correctly.
    None,
    /// Rebuild correctly, then zero every Pfaffian (a directly computed zero amplitude).
    Zero,
    /// Rebuild correctly, then report this status.
    Status(i32),
}

/// [`CpuStage`] with recorded calls and injected faults.
#[derive(Default)]
struct FaultStage {
    cpu: CpuStage,
    component: Option<ComponentFault>,
    /// Faults of the successive full rebuilds; missing entries rebuild correctly.
    full: Vec<RebuildFault>,
    rebuilt: Vec<usize>,
    full_rebuilds: usize,
    /// Pfaffians and inverse table right after the last fast update.
    after_update: Option<(Vec<f64>, Vec<f64>)>,
}

impl RealPfStage for FaultStage {
    fn propose_hop(
        &mut self,
        g: &StageGeom,
        t: &mut StageTables<'_>,
        ele_idx: &[i64],
        ma: usize,
        spin: u8,
        pf_new: &mut [f64],
    ) -> StageResult<()> {
        self.cpu.propose_hop(g, t, ele_idx, ma, spin, pf_new)
    }

    fn accept_hop(
        &mut self,
        g: &StageGeom,
        t: &mut StageTables<'_>,
        ele_idx: &[i64],
        ma: usize,
        spin: u8,
        pf_new: &[f64],
    ) -> StageResult<()> {
        self.cpu.accept_hop(g, t, ele_idx, ma, spin, pf_new)?;
        self.after_update = Some((t.pf_m.clone(), t.inv_m.as_slice().to_vec()));
        Ok(())
    }

    fn propose_exchange(
        &mut self,
        g: &StageGeom,
        t: &mut StageTables<'_>,
        ele_idx: &[i64],
        slots: [(usize, u8); 2],
        pf_new: &mut [f64],
    ) -> StageResult<()> {
        self.cpu.propose_exchange(g, t, ele_idx, slots, pf_new)
    }

    fn accept_exchange(
        &mut self,
        g: &StageGeom,
        t: &mut StageTables<'_>,
        ele_idx: &[i64],
        slots: [(usize, u8); 2],
        old_sites: [usize; 2],
    ) -> StageResult<()> {
        self.cpu.accept_exchange(g, t, ele_idx, slots, old_sites)?;
        self.after_update = Some((t.pf_m.clone(), t.inv_m.as_slice().to_vec()));
        Ok(())
    }

    fn recompute(
        &mut self,
        g: &StageGeom,
        t: &mut StageTables<'_>,
        ele_idx: &[i64],
    ) -> StageResult<bool> {
        self.cpu.recompute(g, t, ele_idx)
    }

    fn supports_repair(&self) -> bool {
        true
    }

    fn recompute_info(
        &mut self,
        g: &StageGeom,
        t: &mut StageTables<'_>,
        ele_idx: &[i64],
    ) -> StageResult<i32> {
        let fault = self
            .full
            .get(self.full_rebuilds)
            .copied()
            .unwrap_or(RebuildFault::None);
        self.full_rebuilds += 1;
        let info = self.cpu.recompute_info(g, t, ele_idx)?;
        assert_eq!(info, 0, "the true rebuild succeeds");
        Ok(match fault {
            RebuildFault::None => 0,
            RebuildFault::Zero => {
                t.pf_m.fill(0.0);
                0
            }
            RebuildFault::Status(info) => info,
        })
    }

    fn rebuild_component(
        &mut self,
        g: &StageGeom,
        t: &mut ComponentTables<'_>,
        ele_idx: &[i64],
        qp: usize,
        pf: &mut f64,
    ) -> StageResult<i32> {
        self.rebuilt.push(qp);
        match self.component {
            Some(ComponentFault::Status(info)) => Ok(info),
            fault => {
                let info = self.cpu.rebuild_component(g, t, ele_idx, qp, pf)?;
                if let Some(ComponentFault::Value(value)) = fault {
                    *pf = value;
                }
                Ok(info)
            }
        }
    }
}

/// A stage without the repair rebuilds.
struct PlainStage(CpuStage);

impl RealPfStage for PlainStage {
    fn propose_hop(
        &mut self,
        g: &StageGeom,
        t: &mut StageTables<'_>,
        ele_idx: &[i64],
        ma: usize,
        spin: u8,
        pf_new: &mut [f64],
    ) -> StageResult<()> {
        self.0.propose_hop(g, t, ele_idx, ma, spin, pf_new)
    }

    fn accept_hop(
        &mut self,
        g: &StageGeom,
        t: &mut StageTables<'_>,
        ele_idx: &[i64],
        ma: usize,
        spin: u8,
        pf_new: &[f64],
    ) -> StageResult<()> {
        self.0.accept_hop(g, t, ele_idx, ma, spin, pf_new)
    }

    fn propose_exchange(
        &mut self,
        g: &StageGeom,
        t: &mut StageTables<'_>,
        ele_idx: &[i64],
        slots: [(usize, u8); 2],
        pf_new: &mut [f64],
    ) -> StageResult<()> {
        self.0.propose_exchange(g, t, ele_idx, slots, pf_new)
    }

    fn accept_exchange(
        &mut self,
        g: &StageGeom,
        t: &mut StageTables<'_>,
        ele_idx: &[i64],
        slots: [(usize, u8); 2],
        old_sites: [usize; 2],
    ) -> StageResult<()> {
        self.0.accept_exchange(g, t, ele_idx, slots, old_sites)
    }

    fn recompute(
        &mut self,
        g: &StageGeom,
        t: &mut StageTables<'_>,
        ele_idx: &[i64],
    ) -> StageResult<bool> {
        self.0.recompute(g, t, ele_idx)
    }
}

/// The outcome of running a forced walker and its unforced pair to the first accepted move.
struct Paired {
    /// The forced walker after the move, and the walker before it.
    forced: Walker,
    before: Walker,
    /// The unforced walker after the same proposal.
    plain: Walker,
    stage: FaultStage,
    repair: SamplerRepair,
    result: Result<(), BlockError>,
}

/// Step a forced walker (component `qp` forced before every proposal, `stage` faults) and an
/// unforced pair until the first proposal the unforced walker accepts.
fn run_to_first_accept(n_ex_path: i64, qp: usize, mut stage: FaultStage) -> Paired {
    let mut forced = Walker::new();
    let mut plain = forced.clone();
    let mut repair = SamplerRepair::new(ON_LOGGED, forced.n_qp()).unwrap();
    let mut plain_repair = SamplerRepair::new(ON_LOGGED, plain.n_qp()).unwrap();
    repair.set_bin(0);
    plain_repair.set_bin(0);
    repair.recompute(&forced.pf_m);
    plain_repair.recompute(&plain.pf_m);
    for _ in 0..MAX_STEPS {
        let before = forced.clone();
        let accepted = plain.accepted(n_ex_path);
        force_component(&mut repair, &forced.pf_m, qp);
        let result = forced.step(&mut stage, &mut repair, n_ex_path);
        plain
            .step(&mut CpuStage, &mut plain_repair, n_ex_path)
            .unwrap();
        if plain.accepted(n_ex_path) > accepted {
            return Paired {
                forced,
                before,
                plain,
                stage,
                repair,
                result,
            };
        }
        result.unwrap();
        assert_eq!(forced.configuration(), plain.configuration());
    }
    panic!("no accepted move in {MAX_STEPS} proposals");
}

/// The component and current events recorded so far. Proposal events are left out: a
/// strongly rejected proposal may underflow its ratio and record one.
fn events(repair: &mut SamplerRepair) -> Vec<(DriftEventKind, &'static str, i64)> {
    repair
        .take_records()
        .into_iter()
        .filter_map(|record| match record {
            DriftRecord::Event(event) if event.kind != DriftEventKind::Proposal => {
                Some((event.kind, event.action, event.qp))
            }
            _ => None,
        })
        .collect()
}

/// The events of a move whose rebuilt components all came out non-finite: one `refresh`
/// component event per rebuilt component, in the increasing order the repair visits them,
/// then the current-amplitude events. Besides the forced component, a move may select
/// others by the post and minimum rules (the first accepted exchange of this fixture
/// selects 7, 9 and 31), and the fault makes each of them non-finite.
fn expected_events(
    rebuilt: &[usize],
    current: &[&'static str],
) -> Vec<(DriftEventKind, &'static str, i64)> {
    rebuilt
        .iter()
        .map(|&qp| (DriftEventKind::Component, "refresh", qp as i64))
        .chain(
            current
                .iter()
                .map(|&action| (DriftEventKind::Current, action, -1)),
        )
        .collect()
}

/// `max |X X^-1 - I|` of plane `qp`, with `inv_m = -X^-1` in mVMC's convention.
fn inverse_residual(walker: &Walker, qp: usize) -> f64 {
    let n = walker.n_size();
    let site = |m: usize| (walker.ele_idx[m] + (m / walker.n_elec * walker.n_site) as i64) as usize;
    let mut worst = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..n {
                sum += walker.slater.get(qp, site(i), site(k)) * -walker.inv_m.get(qp, k, j);
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            worst = worst.max((sum - expected).abs());
        }
    }
    worst
}

fn plane(table: &[f64], walker: &Walker, qp: usize) -> Vec<f64> {
    let stride = walker.n_size() * walker.n_size() + 1;
    table[qp * stride..(qp + 1) * stride].to_vec()
}

fn component_repair_rebuilds_only_the_selected_components(n_ex_path: i64) {
    const QP: usize = 5;
    let mut paired = run_to_first_accept(n_ex_path, QP, FaultStage::default());
    paired.result.unwrap();
    let walker = &paired.forced;
    assert_eq!(walker.accepted(n_ex_path), 1);
    assert!(
        paired.stage.rebuilt.contains(&QP),
        "{:?}",
        paired.stage.rebuilt
    );
    let (after_pf, after_inv) = paired.stage.after_update.clone().unwrap();
    let (full_inv, full_pf) = walker.full_rebuild();
    for qp in 0..walker.n_qp() {
        let current = plane(walker.inv_m.as_slice(), walker, qp);
        if paired.stage.rebuilt.contains(&qp) {
            // The component rebuild is the full rebuild's kernel on the same configuration.
            assert_eq!(walker.pf_m[qp].to_bits(), full_pf[qp].to_bits(), "qp {qp}");
            let full = plane(full_inv.as_slice(), walker, qp);
            let n2 = walker.n_size() * walker.n_size();
            assert_eq!(current[..n2], full[..n2], "plane {qp}");
        } else {
            assert_eq!(walker.pf_m[qp].to_bits(), after_pf[qp].to_bits(), "qp {qp}");
            assert_eq!(current, plane(&after_inv, walker, qp), "plane {qp}");
        }
        // The pad slot after every plane is untouched by the rebuild.
        let stride = walker.n_size() * walker.n_size() + 1;
        assert_eq!(
            walker.inv_m.as_slice()[qp * stride + stride - 1].to_bits(),
            after_inv[qp * stride + stride - 1].to_bits()
        );
    }
    // Inverse of the rebuilt plane, as accurate as a fresh factorization. Measured on Linux
    // aarch64 (2026-12-01): 8.4e-15 (exchange) and 1.9e-14 (hop), equal to a fresh full
    // rebuild of the same plane; the planes still on fast updates reach 3.9e-13 and 2.2e-11.
    // The bound keeps a margin of about 50 over the measured values and rejects the
    // fast-update level.
    let residual = inverse_residual(walker, QP);
    assert!(residual < 1e-12, "inverse residual {residual:e}");
    // The committed log amplitude is recomputed from the repaired Pfaffians.
    assert_eq!(
        walker.log_ip_old.to_bits(),
        walker.log_ip(&walker.pf_m).to_bits()
    );
    assert_eq!((walker.window, walker.accepted_total), (1, 1));
    let q = paired.repair.bin_counts();
    assert_eq!(q.components, paired.stage.rebuilt.len() as u64);
    assert_eq!((q.refresh_accepts, q.accepts), (1, 1));
    assert_eq!(paired.stage.full_rebuilds, 0);
    // The repair changes no decision and draws no word.
    assert_eq!(walker.configuration(), paired.plain.configuration());
    assert_eq!(
        walker.rng.words_consumed(),
        paired.plain.rng.words_consumed()
    );
    assert!(paired.before.rng.words_consumed() < walker.rng.words_consumed());
    // A finite, nonzero rebuild records no event.
    assert!(events(&mut paired.repair).is_empty());
}

#[test]
fn hop_component_repair_rebuilds_only_the_selected_components() {
    component_repair_rebuilds_only_the_selected_components(HOPS);
}

#[test]
fn exchange_component_repair_rebuilds_only_the_selected_components() {
    component_repair_rebuilds_only_the_selected_components(EXCHANGES);
}

fn nonfinite_amplitude_recovers_by_a_full_rebuild(n_ex_path: i64) {
    const QP: usize = 3;
    let stage = FaultStage {
        component: Some(ComponentFault::Value(f64::INFINITY)),
        ..FaultStage::default()
    };
    let mut paired = run_to_first_accept(n_ex_path, QP, stage);
    paired.result.unwrap();
    let walker = &paired.forced;
    // Committed as the proposal, with tables rebuilt from scratch.
    assert_eq!(walker.configuration(), paired.plain.configuration());
    assert_eq!(walker.accepted(n_ex_path), 1);
    assert_eq!(paired.stage.full_rebuilds, 1);
    let (full_inv, full_pf) = walker.full_rebuild();
    assert_eq!(walker.pf_m, full_pf);
    assert_eq!(walker.inv_m.as_slice(), full_inv.as_slice());
    assert_eq!(
        walker.log_ip_old.to_bits(),
        walker.log_ip(&full_pf).to_bits()
    );
    // C: nAccept = 0 and the rebuilt move does not count toward the window.
    assert_eq!((walker.window, walker.accepted_total), (0, 1));
    let r = paired.repair.recovery_counts();
    assert_eq!(
        (r.full_rebuild, r.recovered, r.rollback, r.failed),
        (1, 1, 0, 0)
    );
    // The references and minima follow the rebuilt Pfaffians.
    let mut kappa = vec![0.0; walker.n_qp()];
    crate::sampling::repair::repair_kappa(&walker.pf_m, &mut kappa);
    assert_eq!(paired.repair.reference(), kappa.as_slice());
    assert_eq!(paired.repair.floor(), kappa.as_slice());
    assert_eq!(
        walker.rng.words_consumed(),
        paired.plain.rng.words_consumed()
    );
    assert!(
        paired.stage.rebuilt.contains(&QP),
        "{:?}",
        paired.stage.rebuilt
    );
    assert_eq!(
        events(&mut paired.repair),
        expected_events(&paired.stage.rebuilt, &["recovered-accepted"])
    );
}

#[test]
fn hop_nonfinite_amplitude_recovers_by_a_full_rebuild() {
    nonfinite_amplitude_recovers_by_a_full_rebuild(HOPS);
}

#[test]
fn exchange_nonfinite_amplitude_recovers_by_a_full_rebuild() {
    nonfinite_amplitude_recovers_by_a_full_rebuild(EXCHANGES);
}

fn zero_amplitude_rolls_back_the_move(n_ex_path: i64) {
    const QP: usize = 11;
    let stage = FaultStage {
        component: Some(ComponentFault::Value(f64::INFINITY)),
        full: vec![RebuildFault::Zero, RebuildFault::None],
        ..FaultStage::default()
    };
    let mut paired = run_to_first_accept(n_ex_path, QP, stage);
    paired.result.unwrap();
    let walker = &paired.forced;
    let before = &paired.before;
    // Every electron moved back, the projection counters never committed.
    assert_eq!(walker.configuration(), before.configuration());
    assert_ne!(walker.configuration(), paired.plain.configuration());
    assert_eq!(walker.accepted(n_ex_path), 0);
    assert_eq!(paired.stage.full_rebuilds, 2);
    let (full_inv, full_pf) = walker.full_rebuild();
    assert_eq!(walker.pf_m, full_pf);
    assert_eq!(walker.inv_m.as_slice(), full_inv.as_slice());
    assert_eq!(
        walker.log_ip_old.to_bits(),
        walker.log_ip(&full_pf).to_bits()
    );
    assert_eq!((walker.window, walker.accepted_total), (0, 0));
    let r = paired.repair.recovery_counts();
    assert_eq!(
        (r.full_rebuild, r.recovered, r.rollback, r.failed),
        (2, 0, 1, 0)
    );
    assert_eq!(paired.repair.bin_counts().accepts, 0);
    assert_eq!(
        walker.rng.words_consumed(),
        paired.plain.rng.words_consumed()
    );
    assert!(
        paired.stage.rebuilt.contains(&QP),
        "{:?}",
        paired.stage.rebuilt
    );
    assert_eq!(
        events(&mut paired.repair),
        expected_events(
            &paired.stage.rebuilt,
            &["rollback-zero", "restored-old-reject"]
        )
    );
}

#[test]
fn hop_zero_amplitude_rolls_back_the_move() {
    zero_amplitude_rolls_back_the_move(HOPS);
}

#[test]
fn exchange_zero_amplitude_rolls_back_the_move() {
    zero_amplitude_rolls_back_the_move(EXCHANGES);
}

fn stop_of(result: Result<(), BlockError>) -> RepairStop {
    match result {
        Err(BlockError::Repair(stop)) => stop,
        other => panic!("the repair stops the run: {other:?}"),
    }
}

#[test]
fn failed_factorizations_stop_the_run() {
    for n_ex_path in [HOPS, EXCHANGES] {
        let move_kind = if n_ex_path == HOPS { 1 } else { 2 };
        // A failed component rebuild.
        let stage = FaultStage {
            component: Some(ComponentFault::Status(2)),
            ..FaultStage::default()
        };
        let paired = run_to_first_accept(n_ex_path, 7, stage);
        let RepairStop::Component(failure) = stop_of(paired.result) else {
            panic!("component failure");
        };
        assert_eq!((failure.qp, failure.info), (7, 2));
        assert_eq!(failure.position.move_kind, move_kind);
        // The slot keeps the fast-update value, as C's PfM does.
        assert_eq!(failure.pf_before.to_bits(), failure.pf_after.to_bits());

        // A failed proposal rebuild whose amplitude is finite (INFO alone fails it).
        let stage = FaultStage {
            component: Some(ComponentFault::Value(f64::INFINITY)),
            full: vec![RebuildFault::Status(3)],
            ..FaultStage::default()
        };
        let paired = run_to_first_accept(n_ex_path, 7, stage);
        let RepairStop::Recovery(failure) = stop_of(paired.result) else {
            panic!("recovery failure");
        };
        assert_eq!(
            (failure.action, failure.info),
            ("abort-proposal-rebuild", 3)
        );
        assert!(
            failure.log_after.is_nan(),
            "a failed factorization has no amplitude"
        );
        assert_eq!(
            paired.repair.recovery_counts().failed,
            0,
            "flushed at the failure"
        );

        // A failed rollback rebuild.
        let stage = FaultStage {
            component: Some(ComponentFault::Value(f64::INFINITY)),
            full: vec![RebuildFault::Zero, RebuildFault::Status(4)],
            ..FaultStage::default()
        };
        let paired = run_to_first_accept(n_ex_path, 7, stage);
        let RepairStop::Recovery(failure) = stop_of(paired.result) else {
            panic!("rollback failure");
        };
        assert_eq!((failure.action, failure.info), ("abort-rollback", 4));
    }
}

#[test]
fn failed_periodic_rebuild_stops_the_run() {
    let mut walker = Walker::new();
    let mut repair = SamplerRepair::new(ON_LOGGED, walker.n_qp()).unwrap();
    repair.set_bin(0);
    repair.recompute(&walker.pf_m);
    let mut stage = FaultStage {
        full: vec![RebuildFault::Status(1)],
        ..FaultStage::default()
    };
    // The window is already past Nsite, so this proposal ends with the full rebuild.
    walker.window = walker.n_site + 1;
    let result = walker.step(&mut stage, &mut repair, HOPS);
    let RepairStop::Recovery(failure) = stop_of(result) else {
        panic!("recovery failure");
    };
    assert_eq!((failure.action, failure.info), ("abort-full-recompute", 1));
    assert_eq!(failure.position.move_kind, 0);
    assert!(failure.log_after.is_finite());
    assert_eq!(stage.full_rebuilds, 1);
}

#[test]
fn successful_periodic_rebuild_resets_references() {
    let mut walker = Walker::new();
    let mut repair = SamplerRepair::new(ON_LOGGED, walker.n_qp()).unwrap();
    repair.set_bin(0);
    force_component(&mut repair, &walker.pf_m, 0);
    walker.window = walker.n_site + 1;
    let mut stage = FaultStage::default();
    walker.step(&mut stage, &mut repair, HOPS).unwrap();
    assert_eq!(stage.full_rebuilds, 1);
    assert_eq!(walker.window, 0);
    let mut kappa = vec![0.0; walker.n_qp()];
    crate::sampling::repair::repair_kappa(&walker.pf_m, &mut kappa);
    assert_eq!(repair.reference(), kappa.as_slice());
    assert_eq!(
        walker.log_ip_old.to_bits(),
        walker.log_ip(&walker.pf_m).to_bits()
    );
}

/// The drift log alone leaves the 1.4.0 body unchanged: the same proposals, decisions,
/// tables and draws as with everything off.
#[test]
fn drift_log_without_repair_changes_no_state() {
    let mut off = Walker::new();
    let mut logged = off.clone();
    let mut off_repair = SamplerRepair::disabled();
    let mut logged_repair = SamplerRepair::new(LOGGED_ONLY, logged.n_qp()).unwrap();
    logged_repair.set_bin(0);
    for n_ex_path in [1, HOPS, EXCHANGES] {
        for _ in 0..400 {
            off.step(&mut CpuStage, &mut off_repair, n_ex_path).unwrap();
            logged
                .step(&mut CpuStage, &mut logged_repair, n_ex_path)
                .unwrap();
        }
    }
    assert_eq!(off.configuration(), logged.configuration());
    assert_eq!(off.pf_m, logged.pf_m);
    assert_eq!(off.inv_m.as_slice(), logged.inv_m.as_slice());
    assert_eq!(off.log_ip_old.to_bits(), logged.log_ip_old.to_bits());
    assert_eq!(off.counter, logged.counter);
    assert_eq!(off.rng.words_consumed(), logged.rng.words_consumed());
    // The log counted every committed move and rebuilt nothing.
    let q = logged_repair.bin_counts();
    assert_eq!(q.accepts as i64, logged.counter[1] + logged.counter[3]);
    assert!(q.accepts > 0);
    assert_eq!((q.components, q.refresh_accepts), (0, 0));
    assert!(off_repair.pending_records().is_empty());
}

/// Without forced events the enabled repair keeps every table consistent with a full
/// rebuild of the walker's configuration (the drift it exists to bound).
#[test]
fn enabled_repair_keeps_tables_close_to_a_full_rebuild() {
    let mut walker = Walker::new();
    let mut repair = SamplerRepair::new(ON_LOGGED, walker.n_qp()).unwrap();
    repair.set_bin(0);
    repair.recompute(&walker.pf_m);
    let mut stage = FaultStage::default();
    for _ in 0..2000 {
        walker.step(&mut stage, &mut repair, 1).unwrap();
    }
    assert!(walker.counter[1] + walker.counter[3] > 0);
    let (_, full_pf) = walker.full_rebuild();
    let scale = full_pf.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (qp, (&fast, &full)) in walker.pf_m.iter().zip(&full_pf).enumerate() {
        // Relative to the largest component (|Pf| 3.6e2; the smallest is 1.6e-3). Measured
        // on Linux aarch64 (2026-12-01): max |fast - full| / scale = 8.5e-12 after 700
        // accepted moves and 343 component rebuilds. The same run with the repair off gives
        // the same value, so this checks that the repair does not move the tables away from
        // a full rebuild, not that it reduces the drift of this short run. The bound keeps a
        // margin of about 100.
        assert!(
            (fast - full).abs() <= 1e-9 * scale,
            "qp {qp}: fast {fast:e} full {full:e}"
        );
    }
}

#[test]
fn driver_refuses_an_enabled_repair_without_engine_support() {
    let mut data = fixture_data();
    let mut state = crate::run::state_from_data(&data).unwrap();
    crate::slater_update::update_slater_elm(&mut data, &mut state);
    let mut rng = Sfmt19937Rng::new(1);
    let mut repair =
        SamplerRepair::new(ON_LOGGED, state.slater_matrix.slater_elm.n_qp_full()).unwrap();
    let mut stage = PlainStage(CpuStage);
    let result = crate::sampling::driver::vmc_make_sample_real_engine(
        &data,
        &mut state,
        &mut rng,
        &mut CTimer::<false>::new(),
        &SingleProcessReducer,
        &mut HostEngine { stage: &mut stage },
        &mut repair,
    );
    assert!(
        matches!(result, Err(NormalInitializationError::Precondition(ref e)) if e.contains("sampler repair")),
        "{result:?}"
    );
    assert_eq!(rng.words_consumed(), 0);
    // The same stage runs while the repair is off.
    let mut off = SamplerRepair::disabled();
    crate::sampling::driver::vmc_make_sample_real_engine(
        &data,
        &mut state,
        &mut rng,
        &mut CTimer::<false>::new(),
        &SingleProcessReducer,
        &mut HostEngine { stage: &mut stage },
        &mut off,
    )
    .unwrap();
}

/// An engine whose initial tables have a zero amplitude (C remakes the sample once, then
/// requires a finite amplitude).
struct ZeroInitialEngine;

impl SamplingEngine for ZeroInitialEngine {
    fn initialize_real<R: Reducer + ?Sized>(
        &mut self,
        _geom: &StageGeom,
        tables: &mut StageTables<'_>,
        _ele_idx: &[i64],
        _n_in_step: usize,
        _reducer: &R,
    ) -> StageResult<bool> {
        tables.pf_m.fill(0.0);
        Ok(true)
    }

    fn supports_repair(&self) -> bool {
        true
    }

    fn run_block<const TIMED: bool, G: SamplingRng, R: Reducer + ?Sized>(
        &mut self,
        _ctx: &mut BlockCtx<'_, G, R>,
        _timer: &mut CTimer<TIMED>,
        _n_in_step: usize,
    ) -> Result<(), BlockError> {
        unreachable!("the run stops before the first block")
    }
}

#[test]
fn zero_initial_amplitude_stops_the_run_after_one_remake() {
    let mut data = fixture_data();
    let mut state = crate::run::state_from_data(&data).unwrap();
    crate::slater_update::update_slater_elm(&mut data, &mut state);
    let mut rng = Sfmt19937Rng::new(1);
    let mut repair =
        SamplerRepair::new(ON_LOGGED, state.slater_matrix.slater_elm.n_qp_full()).unwrap();
    repair.set_bin(0);
    let result = crate::sampling::driver::vmc_make_sample_real_engine(
        &data,
        &mut state,
        &mut rng,
        &mut CTimer::<false>::new(),
        &SingleProcessReducer,
        &mut ZeroInitialEngine,
        &mut repair,
    );
    let Err(NormalInitializationError::Repair(RepairStop::Recovery(failure))) = result else {
        panic!("a zero initial amplitude stops the run: {result:?}");
    };
    assert_eq!((failure.action, failure.info), ("abort-initial", 0));
    assert_eq!(failure.log_after, f64::NEG_INFINITY);
    let actions: Vec<_> = events(&mut repair)
        .into_iter()
        .map(|(_, action, _)| action)
        .collect();
    assert_eq!(
        actions,
        ["remake-initial", "check-after-remake", "abort-initial"]
    );
}

#[test]
fn component_rebuild_reports_c_status_and_touches_only_its_plane() {
    let walker = Walker::new();
    let pool = ThreadedPfaPackWorkspace::new(walker.n_size(), 1);
    let stride = walker.n_size() * walker.n_size() + 1;
    let qp = 9;
    let mut inv_m = walker.inv_m.clone();
    // Damage the plane and the pad; only the plane and the slot are rewritten.
    inv_m.as_mut_slice()[qp * stride..(qp + 1) * stride - 1].fill(0.25);
    inv_m.set_pad_slot(qp, 7.0);
    let mut pf = -1.0;
    let info = crate::pfaffian::calc_m_all_real_component_info(
        &walker.ele_idx,
        &walker.slater,
        &mut inv_m,
        &mut pf,
        qp,
        0,
        walker.n_qp(),
        walker.n_site,
        walker.n_elec,
        &pool,
    )
    .unwrap();
    assert_eq!(info, 0);
    assert_eq!(pf.to_bits(), walker.pf_m[qp].to_bits());
    for other in 0..walker.n_qp() {
        let expected = plane(walker.inv_m.as_slice(), &walker, other);
        let mut actual = plane(inv_m.as_slice(), &walker, other);
        if other == qp {
            assert_eq!(actual.pop(), Some(7.0), "pad slot");
            assert_eq!(&actual[..], &expected[..stride - 1]);
        } else {
            assert_eq!(actual, expected, "plane {other}");
        }
    }
    // An all-zero Slater plane: C's zero pivot, the slot unchanged.
    let mut slater = walker.slater.clone();
    let n_site2 = 2 * walker.n_site;
    for row in 0..n_site2 {
        for col in 0..n_site2 {
            slater.set(qp, row, col, 0.0);
        }
    }
    let mut pf = -1.0;
    let info = crate::pfaffian::calc_m_all_real_component_info(
        &walker.ele_idx,
        &slater,
        &mut inv_m,
        &mut pf,
        qp,
        0,
        walker.n_qp(),
        walker.n_site,
        walker.n_elec,
        &pool,
    )
    .unwrap();
    assert!(info > 0, "zero pivot, info {info}");
    assert_eq!(pf, -1.0);
    // The full rebuild reports C's INFO where the 1.4.0-compatible kernel reports the
    // Rust-only all-zero guard.
    let mut pf_m = vec![0.0; walker.n_qp()];
    let mut inv_full = walker.inv_m.clone();
    let info = calc_m_all_real_repair_info(
        &walker.ele_idx,
        &slater,
        &mut inv_full,
        &mut pf_m,
        0,
        walker.n_qp(),
        walker.n_site,
        walker.n_elec,
        &pool,
    )
    .unwrap();
    assert!(info > 0);
    let guarded = calc_m_all_real(
        &walker.ele_idx,
        &slater,
        &mut inv_full,
        &mut pf_m,
        0,
        walker.n_qp(),
        walker.n_site,
        walker.n_elec,
        &pool,
    );
    assert!(
        matches!(
            guarded,
            Err(crate::pfaffian::CalcMAllError::AllZero { qp: 9 })
        ),
        "{guarded:?}"
    );
    // A component outside the owned range is a precondition, not a status.
    let mut pf = 0.0;
    assert!(crate::pfaffian::calc_m_all_real_component_info(
        &walker.ele_idx,
        &walker.slater,
        &mut inv_m,
        &mut pf,
        walker.n_qp(),
        0,
        walker.n_qp(),
        walker.n_site,
        walker.n_elec,
        &pool,
    )
    .is_err());
}

#[test]
fn backend_errors_propagate_without_records() {
    let mut walker = Walker::new();
    let mut repair = SamplerRepair::new(ON_LOGGED, walker.n_qp()).unwrap();
    repair.set_bin(0);
    let mut stage = PlainStage(CpuStage);
    // PlainStage has no component rebuild: the first forced repair reports its error.
    for _ in 0..MAX_STEPS {
        force_component(&mut repair, &walker.pf_m, 0);
        let accepted = walker.accepted(HOPS);
        let result = walker.step(&mut stage, &mut repair, HOPS);
        if walker.accepted(HOPS) > accepted || result.is_err() {
            let Err(BlockError::Stage(error)) = result else {
                panic!("a backend error: {result:?}");
            };
            assert!(error.contains("sampler repair"), "{error}");
            assert_eq!(repair.bin_counts().components, 0);
            return;
        }
    }
    panic!("no accepted move");
}
