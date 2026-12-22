//! Observer invariance tests, not independent numerical reference generation.
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;
use mvmc_core::sr::{observer, stochastic_opt_complex, stochastic_opt_real, SrMode};
use mvmc_core::{ExpertModeData, VmcOptimizationState};
use num_complex::Complex64;

fn problem(complex: bool, failure: bool) -> (ExpertModeData, VmcOptimizationState) {
    let mut data = ExpertModeData::new();
    data.modpara.n_orbital_idx = 2;
    data.modpara.dsr_opt_red_cut = 0.0;
    data.modpara.dsr_opt_sta_del = 0.0;
    data.modpara.dsr_opt_step_dt = 0.5;
    data.slater_params = vec![Complex64::new(10.0, 0.0); 2];
    data.optimization_flags = vec![1, 0, 1, 0];
    let mut state = VmcOptimizationState::zeros(1, 1, 0, 2, 1, 2, complex, false);
    let size = state.sr_opt.sr_opt_size;
    if complex {
        let lda = 2 * size;
        state.sr_opt.sr_opt_oo[2 * lda + 2] = Complex64::new(2.0, 0.0);
        state.sr_opt.sr_opt_oo[4 * lda + 4] = Complex64::new(3.0, 0.0);
        state.sr_opt.sr_opt_ho[2] = Complex64::new(if failure { f64::NAN } else { 1.0 }, 0.0);
        state.sr_opt.sr_opt_ho[4] = Complex64::new(2.0, 0.0);
    } else {
        state.sr_opt.sr_opt_oo_real[size + 1] = 2.0;
        state.sr_opt.sr_opt_oo_real[2 * size + 2] = 3.0;
        state.sr_opt.sr_opt_ho_real[1] = if failure { f64::NAN } else { 1.0 };
        state.sr_opt.sr_opt_ho_real[2] = 2.0;
    }
    (data, state)
}

fn solve(complex: bool, data: &mut ExpertModeData, state: &mut VmcOptimizationState) -> i32 {
    if complex {
        stochastic_opt_complex(data, state)
    } else {
        stochastic_opt_real(data, state)
    }
}

#[test]
fn direct_sr_rejects_incomplete_moments_before_observation_or_mutation() {
    // Include the real entry point selecting its available complex workspace.
    for (complex, request_complex) in [(false, false), (true, true), (true, false)] {
        let ld = if complex { 6 } else { 3 };
        for (size, matrix, vector) in [
            (3, ld * ld - 1, ld),
            (3, ld * ld, ld - 1),
            (2, ld * ld, ld), // Missing a declared parameter.
            (usize::MAX, ld * ld, ld),
        ] {
            let (mut data, mut state) = problem(complex, false);
            let sr = &mut state.sr_opt;
            sr.sr_opt_size = size;
            if complex {
                sr.sr_opt_oo.truncate(matrix);
                sr.sr_opt_ho.truncate(vector);
            } else {
                sr.sr_opt_oo_real.truncate(matrix);
                sr.sr_opt_ho_real.truncate(vector);
            }
            data.optimization_flags.clear();
            let before = data.slater_params.clone();
            let guard = observer::capture().unwrap();
            assert_eq!(solve(request_complex, &mut data, &mut state), 1);
            assert!(guard.finish().is_empty());
            assert_eq!(data.slater_params, before);
            assert!(data.optimization_flags.is_empty());
        }
    }
}

#[test]
fn direct_sr_accepts_a_complete_square_without_spare_columns() {
    for complex in [false, true] {
        let (mut data, mut state) = problem(complex, false);
        let sr = &mut state.sr_opt;
        let n = sr.sr_opt_size;
        if complex {
            sr.sr_opt_oo.truncate(4 * n * n);
        } else {
            sr.sr_opt_oo_real.truncate(n * n);
        }
        assert_eq!(solve(complex, &mut data, &mut state), 0);
        // S=diag(2,3), g=(-1,-2). Each final parameter includes a
        // square root, two substitutions and an addition to ten.
        for (actual, expected) in data.slater_params.iter().zip([9.5, 10. - 2. / 3.]) {
            assert!((*actual - expected).norm() <= 8. * f64::EPSILON * expected);
        }
    }
}

#[test]
fn two_columns_suffice_for_one_real_parameter() {
    let (mut data, mut state) = problem(false, false);
    data.modpara.n_orbital_idx = 1;
    data.slater_params.truncate(1);
    data.optimization_flags.truncate(2);
    let sr = &mut state.sr_opt;
    sr.sr_opt_size = 2;
    sr.sr_opt_oo_real = vec![1., 0., 0., 2.];
    sr.sr_opt_ho_real = vec![0., 1.];
    assert_eq!(stochastic_opt_real(&mut data, &mut state), 0);
    // S=2 and g=-1. The final value includes two substitutions.
    assert!((data.slater_params[0] - 9.5).norm() <= 8. * f64::EPSILON * 9.5);
}

#[test]
fn real_entry_point_falls_back_to_the_available_complex_moments() {
    let (mut data, mut state) = problem(true, false);
    let guard = observer::capture().unwrap();
    assert_eq!(stochastic_opt_real(&mut data, &mut state), 0);
    let records = guard.finish();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].mode, SrMode::Complex);
    assert_eq!(records[0].active_indices, [0, 2]);
}

#[test]
fn direct_capture_preserves_original_success_and_failure_outputs() {
    for complex in [false, true] {
        for failure in [false, true] {
            let (mut baseline, mut baseline_state) = problem(complex, failure);
            let baseline_status = solve(complex, &mut baseline, &mut baseline_state);
            let guard = observer::capture().unwrap();
            let (mut observed, mut observed_state) = problem(complex, failure);
            let observed_status = solve(complex, &mut observed, &mut observed_state);
            let records = guard.finish();
            assert_eq!(observed_status, baseline_status);
            assert_eq!(observed_status, i32::from(failure));
            assert_eq!(records.len(), 1);
            let record = &records[0];
            assert_eq!(record.dimension, 2);
            assert_eq!(record.active_indices, [0, 2]);
            assert_eq!(record.flags, [1, 0, 1, 0]);
            assert_eq!(record.status, Some(observed_status));
            assert_eq!(record.factor_info, Some(0));
            assert_eq!(record.solve_info, Some(0));
            numerical_comparison::assert_values_close(
                record.matrix.iter().copied(),
                [2.0, 0.0, 0.0, 3.0],
                16.0 * f64::EPSILON,
                16.0 * f64::EPSILON,
                "actual original matrix",
            );
            if failure {
                assert!(record.rhs[0].is_nan());
                assert!(record.increment.iter().any(|value| !value.is_finite()));
            } else {
                numerical_comparison::assert_values_close(
                    record.rhs.iter().copied(),
                    [-1.0, -2.0],
                    16.0 * f64::EPSILON,
                    16.0 * f64::EPSILON,
                    "actual original RHS",
                );
                numerical_comparison::assert_values_close(
                    record.increment.iter().copied(),
                    [-0.5, -2.0 / 3.0],
                    32.0 * f64::EPSILON,
                    32.0 * f64::EPSILON,
                    "actual original increment",
                );
            }
            numerical_comparison::assert_values_close(
                observed
                    .slater_params
                    .iter()
                    .flat_map(|value| [value.re, value.im]),
                baseline
                    .slater_params
                    .iter()
                    .flat_map(|value| [value.re, value.im]),
                32.0 * f64::EPSILON,
                32.0 * f64::EPSILON,
                "observer on/off parameter invariance",
            );
            assert_eq!(
                observed_state.electron_config.ele_idx,
                baseline_state.electron_config.ele_idx
            );
            assert_eq!(
                observed_state.electron_config.counter,
                baseline_state.electron_config.counter
            );
            // Disabling capture does not leave a record in a later scope.
            solve(complex, &mut observed, &mut observed_state);
            assert!(observer::capture().unwrap().finish().is_empty());
        }
    }
}

#[test]
fn c_factor_failure_bypasses_substitution_and_preserves_parameters() {
    for complex in [false, true] {
        let run = |enabled: bool| {
            let (mut data, mut state) = problem(complex, false);
            if complex {
                let lda = 2 * state.sr_opt.sr_opt_size;
                state.sr_opt.sr_opt_oo[2 * lda + 2] = Complex64::new(0.0, 0.0);
            } else {
                let size = state.sr_opt.sr_opt_size;
                state.sr_opt.sr_opt_oo_real[size + 1] = 0.0;
            }
            // Zero cutoff retains the singular component. C's DPOSV bypasses
            // substitution on positive factor INFO. Historical Julia discarded
            // that status and produced a nonfinite increment; that defect is
            // not the authoritative failure contract.
            let guard = enabled.then(|| observer::capture().unwrap());
            let status = solve(complex, &mut data, &mut state);
            let records = guard
                .map(observer::CaptureGuard::finish)
                .unwrap_or_default();
            (status, data, records)
        };
        let (baseline_status, baseline, _) = run(false);
        let (status, observed, records) = run(true);
        assert_eq!(status, baseline_status);
        assert_eq!(status, 1);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].factor_info, Some(1));
        assert_eq!(records[0].solve_info, None);
        assert_eq!(records[0].status, Some(1));
        assert_eq!(records[0].increment, records[0].rhs);
        assert!(records[0].increment.iter().all(|value| value.is_finite()));
        numerical_comparison::assert_values_close(
            observed
                .slater_params
                .iter()
                .flat_map(|value| [value.re, value.im]),
            baseline
                .slater_params
                .iter()
                .flat_map(|value| [value.re, value.im]),
            32.0 * f64::EPSILON,
            32.0 * f64::EPSILON,
            "factor/substitution failure on/off invariance",
        );
    }
}

#[test]
fn upper_triangle_failure_reports_the_first_minor_with_the_original_stride() {
    let mut data = ExpertModeData::new();
    data.modpara.n_orbital_idx = 3;
    data.modpara.dsr_opt_red_cut = 0.;
    data.modpara.dsr_opt_sta_del = 0.;
    data.modpara.dsr_opt_step_dt = 0.5;
    data.slater_params = vec![Complex64::ONE; 3];
    data.optimization_flags = vec![1, 0, 1, 0, 1, 0];
    let before = data.slater_params.clone();
    let mut state = VmcOptimizationState::zeros(1, 1, 0, 3, 1, 2, false, false);
    let sr = &mut state.sr_opt;
    let ld = sr.sr_opt_size;
    for i in 1..=3 {
        sr.sr_opt_oo_real[i * ld + i] = 1.;
        sr.sr_opt_ho_real[i] = i as f64;
    }
    // S[0,1] reads OO[2,1]. Its leading 2×2 block fails when read
    // with stride 3. A packed stride of 2 would report pivot 3 instead.
    sr.sr_opt_oo_real[ld + 2] = 2.;
    let guard = observer::capture().unwrap();
    assert_eq!(stochastic_opt_real(&mut data, &mut state), 1);
    assert_eq!(data.slater_params, before);
    let records = guard.finish();
    assert_eq!(records.len(), 1);
    let record = &records[0];
    assert_eq!(record.triangle, 'U');
    assert_eq!(record.factor_info, Some(2));
    assert_eq!(record.solve_info, None);
    assert_eq!(record.increment, record.rhs);
    numerical_comparison::assert_values_close(
        record.matrix.iter().copied(),
        [1., 0., 0., 2., 1., 0., 0., 0., 1.],
        f64::EPSILON,
        f64::EPSILON,
        "original matrix before the upper factorization",
    );
}

#[test]
fn capture_is_thread_local_and_nested_failure_preserves_outer_scope() {
    let guard = observer::capture().unwrap();
    assert!(observer::capture().is_err());
    let (mut data, mut state) = problem(false, false);
    assert_eq!(solve(false, &mut data, &mut state), 0);
    std::thread::spawn(|| {
        let (mut data, mut state) = problem(false, false);
        assert_eq!(solve(false, &mut data, &mut state), 0);
        let guard = observer::capture().unwrap();
        assert_eq!(solve(false, &mut data, &mut state), 0);
        assert_eq!(guard.finish().len(), 1);
    })
    .join()
    .unwrap();
    assert_eq!(guard.finish().len(), 1);
}

#[test]
fn dropping_or_unwinding_clears_capture_and_no_active_components_are_not_fake_solves() {
    let result = std::panic::catch_unwind(|| {
        let _guard = observer::capture().unwrap();
        let (mut data, mut state) = problem(false, false);
        solve(false, &mut data, &mut state);
        panic!("exercise capture cleanup");
    });
    assert!(result.is_err());
    let guard = observer::capture().unwrap();
    let (mut data, mut state) = problem(false, false);
    data.optimization_flags.fill(0);
    assert_eq!(solve(false, &mut data, &mut state), 0);
    let records = guard.finish();
    assert_eq!(records.len(), 1);
    assert_eq!(
        records[0].not_solved,
        Some(observer::NotSolvedReason::NoActiveComponents)
    );
    assert_eq!(records[0].status, Some(0));
    assert!(
        records[0].matrix.is_empty()
            && records[0].rhs.is_empty()
            && records[0].increment.is_empty()
    );
    assert_eq!(records[0].factor_info, None);
    assert_eq!(records[0].solve_info, None);
    drop(observer::capture().unwrap());
    assert!(observer::capture().unwrap().finish().is_empty());
}

#[test]
fn actual_sampling_outputs_configurations_and_rng_are_unchanged_by_capture() {
    struct Output(std::path::PathBuf);
    impl Drop for Output {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let run = |enabled: bool| {
        let input = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../extern/Julia-mVMC/test/integration/reference/heisenberg_chain_real/inputs/namelist.def");
        let mut data = mvmc_expert_parsers::parse_expert_mode_files(input).unwrap();
        let mut rng = sfmt19937::Sfmt19937Rng::new(data.modpara.rnd_seed as u32);
        mvmc_expert_parsers::utils::parameter_init::init_parameter(&mut data, &mut rng).unwrap();
        mvmc_core::sync::sync_modified_parameter_local(&mut data, true);
        mvmc_core::qp::init_qp_weight(&mut data);
        data.modpara.nsr_opt_itr_step = 2;
        data.modpara.nsr_opt_itr_smp = 2;
        let mut state = VmcOptimizationState::zeros(
            data.modpara.nsite as usize,
            data.modpara.nelec as usize,
            data.projection_layout().n_proj,
            data.count_variational_parameters(),
            data.modpara.nsp_gauss_leg.max(1) as usize
                * data.modpara.nmp_trans.unsigned_abs() as usize
                * data.n_qp_opt_trans.max(1) as usize,
            data.modpara.nvmc_sample as usize,
            mvmc_core::get_all_complex_flag(&data).unwrap(),
            false,
        );
        let id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let output = Output(
            std::env::temp_dir().join(format!("mvmc-sr-observer-{}-{id}", std::process::id())),
        );
        std::fs::create_dir(&output.0).unwrap();
        let mut guard = enabled.then(|| observer::capture_with_normalized().unwrap());
        if enabled {
            mvmc_core::sampling::driver::trace::start_with_raw_checkpoints();
        }
        mvmc_core::vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            Some(&output.0),
            &mvmc_core::SingleProcessReducer,
            mvmc_core::OptimizationOptions::default(),
        )
        .unwrap();
        let trace = if enabled {
            mvmc_core::sampling::driver::trace::finish()
        } else {
            Vec::new()
        };
        let normalized = guard
            .as_mut()
            .map(|guard| guard.take_normalized())
            .unwrap_or_default();
        let raw = rng.state_snapshot();
        let count = rng.words_consumed();
        let records = guard
            .map(observer::CaptureGuard::finish)
            .unwrap_or_default();
        let words: Vec<_> = (0..624).map(|_| rng.gen_rand32()).collect();
        let streams: Vec<_> = ["zvo_out_001.dat", "zvo_var_001.dat", "zqp_opt.dat"]
            .iter()
            .map(|name| std::fs::read_to_string(output.0.join(name)).unwrap())
            .collect();
        (
            data, state, words, streams, records, normalized, raw, count, trace,
        )
    };
    let (
        baseline,
        baseline_state,
        baseline_rng,
        baseline_output,
        baseline_records,
        baseline_normalized,
        baseline_raw,
        baseline_count,
        baseline_trace,
    ) = run(false);
    let (
        observed,
        observed_state,
        observed_rng,
        observed_output,
        records,
        normalized,
        observed_raw,
        observed_count,
        trace,
    ) = run(true);
    assert!(baseline_trace.is_empty());
    let raw_events: Vec<_> = trace
        .iter()
        .enumerate()
        .filter(|(_, event)| event[0] == 10)
        .collect();
    assert_eq!(raw_events.len(), 2);
    for (index, event) in &raw_events {
        assert!(*index > 0 && trace[index - 1][0] == 8);
        assert_eq!(event.len(), 627);
    }
    let last_raw = raw_events.last().unwrap().1;
    assert_eq!(last_raw[1], observed_raw.1 as i64);
    assert_eq!(last_raw[2], observed_count as i64);
    assert_eq!(last_raw[3..], observed_raw.0.map(i64::from));
    assert!(baseline_normalized.is_empty());
    assert_eq!(normalized.len(), 2);
    assert_eq!(
        normalized
            .iter()
            .map(|record| record.step)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert!(normalized.iter().all(|record| record.mode == SrMode::Real));
    assert!(normalized
        .iter()
        .all(|record| record.energy.len() == 5 && !record.oo_real.is_empty()));
    assert_eq!(baseline_raw, observed_raw);
    assert_eq!(baseline_count, observed_count);
    assert_eq!(
        baseline_state.electron_config.ele_spn,
        observed_state.electron_config.ele_spn
    );
    assert!(baseline_records.is_empty());
    assert_eq!(records.len(), 2);
    assert!(records
        .iter()
        .all(|record| record.status == Some(0) && record.not_solved.is_none()));
    assert_eq!(baseline_rng, observed_rng);
    assert_eq!(
        baseline_state.electron_config.ele_idx,
        observed_state.electron_config.ele_idx
    );
    assert_eq!(
        baseline_state.electron_config.ele_cfg,
        observed_state.electron_config.ele_cfg
    );
    assert_eq!(
        baseline_state.electron_config.ele_num,
        observed_state.electron_config.ele_num
    );
    assert_eq!(
        baseline_state.electron_config.ele_proj_cnt,
        observed_state.electron_config.ele_proj_cnt
    );
    assert_eq!(
        baseline_state.electron_config.burn_ele_idx,
        observed_state.electron_config.burn_ele_idx
    );
    assert_eq!(
        baseline_state.electron_config.counter,
        observed_state.electron_config.counter
    );
    numerical_comparison::assert_values_close(
        baseline
            .slater_params
            .iter()
            .flat_map(|value| [value.re, value.im]),
        observed
            .slater_params
            .iter()
            .flat_map(|value| [value.re, value.im]),
        32.0 * f64::EPSILON,
        32.0 * f64::EPSILON,
        "observer on/off sampled parameter invariance",
    );
    for (baseline, observed) in baseline_output.iter().zip(&observed_output) {
        numerical_comparison::assert_numeric_text(
            baseline,
            observed,
            32.0 * f64::EPSILON,
            32.0 * f64::EPSILON,
            &[],
            "observer on/off output invariance",
        );
    }
}
