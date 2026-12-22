mod historical_overlay_stage {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/support/historical_overlay_stage.rs"
    ));
}
use super::*;

fn prepared(steps: i64) -> (ExpertModeData, VmcOptimizationState, Sfmt19937Rng) {
    prepared_case(steps, "heisenberg_chain_real")
}

#[test]
fn remote_sr_failure_restores_successful_local_parameter_update() {
    struct RemoteSrFailure;
    impl Reducer for RemoteSrFailure {
        fn sampling_max_info(&self, info: i32) -> Result<i32, String> {
            // This double's comm1 peers share the local initialization
            // INFO. Only the later SR status reduction injects failure.
            // Signed MAX(info, info) preserves negative INFO unchanged.
            Ok(info)
        }
        fn allreduce_sum_f64(&self, _: &mut [f64]) {}
        fn allreduce_sum_c64(&self, _: &mut [Complex64]) {}
        fn allreduce_sum_i64(&self, values: &mut [i64]) {
            if values.len() == 1 {
                assert_eq!(values[0], 0, "local SR must succeed before peer failure");
                values[0] = 1;
            }
        }
        fn any_failure(&self, failed: bool) -> bool {
            failed
        }
        fn reduction_size(&self) -> usize {
            2
        }
    }
    let (mut data, mut state, mut rng) = prepared(1);
    let before = data.clone();
    let output = fresh_output_directory().unwrap();
    let error = vmc_para_opt(
        &mut data,
        &mut state,
        &mut rng,
        Some(&output),
        &RemoteSrFailure,
        OptimizationOptions::default(),
    )
    .unwrap_err();
    assert!(error.contains("local status 0"), "{error}");
    assert_eq!(data.slater_params, before.slater_params);
    assert_eq!(data.projection_parameters(), before.projection_parameters());
    assert_eq!(data.qp_weights, before.qp_weights);
    assert_eq!(data.optimization_flags, before.optimization_flags);
    fs::remove_dir_all(output).unwrap();
}

fn prepared_case(steps: i64, name: &str) -> (ExpertModeData, VmcOptimizationState, Sfmt19937Rng) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../extern/Julia-mVMC/examples/inputs")
        .join(name)
        .join("namelist.def");
    prepared_namelist(steps, &path)
}

fn prepared_namelist(
    steps: i64,
    path: &Path,
) -> (ExpertModeData, VmcOptimizationState, Sfmt19937Rng) {
    // These Julia mixed-DH models relied on global complex mode enabling
    // real-orbital imaginary flags. C uses only orbital headers; explicit
    // complex AP replacements preserve these historical SR/RNG workloads.
    // RBM legacy workloads also use explicit binary flags: C flag 2 is
    // fixed for SR, while Julia had converted it to true. These helpers
    // never change flags on a parsed production model.
    let input = path.to_string_lossy();
    let replacement = [
        ("dh2/production_cmp/namelist.def", "dh2_cmp"),
        ("dh4/production_dh4_cmp/namelist.def", "dh4_cmp"),
        ("dh4/production_dh24_cmp/namelist.def", "dh24_cmp"),
        ("rbm/run_rbm_real/namelist.def", "rbm_real"),
        ("rbm/run_rbm_cmp/namelist.def", "rbm_cmp"),
        ("rbm/run_rbm_general_cmp/namelist.def", "rbm_general_cmp"),
        ("rbm/run_rbm_dh24_cmp/namelist.def", "rbm_dh24_cmp"),
        ("rbm/run_rbm_fsz/namelist.def", "rbm_fsz"),
        (
            "opttrans/run_opt_dh24_rbm_cmp/namelist.def",
            "opt_dh24_rbm_cmp",
        ),
    ]
    .into_iter()
    .find(|(suffix, _)| input.ends_with(suffix))
    .map(|(_, name)| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../tests/fixtures/c_orbital_inputs/namelist_{name}.def"
        ))
    });
    let path = replacement.as_deref().unwrap_or(path);

    // C-complete RBM controls include fixed-zero padding. Reconstruct the
    // archived sparse model for these Julia trajectory regressions, just
    // as the kernel tests do; production keeps the full declared widths.
    let mut data = crate::historical_orbital_model::historical_kernel_model(path).unwrap();
    data.modpara.nsr_opt_itr_step = steps;
    data.modpara.nsr_opt_itr_smp = steps;
    let mut rng = Sfmt19937Rng::new(1);
    init_parameter(&mut data, &mut rng).unwrap();
    if !data.doublon_holon_2site_indices.is_empty()
        || !data.doublon_holon_4site_indices.is_empty()
        || data.has_rbm_terms()
    {
        historical_overlay_stage::read_input_parameters(&mut data, path).unwrap();
    }
    sync_modified_parameter(&mut data, true);
    init_qp_weight(&mut data);
    let state = state_from_data(&data).unwrap();
    (data, state, rng)
}

#[test]
fn fsz_measurements_preserve_real_and_complex_optimization_sampling_and_rng() {
    use mvmc_expert_parsers::{GreenOneTerm, GreenTwoTerm, Spin};
    for complex in [false, true] {
        let (mut baseline, _, base_rng) = prepared_case(3, "heisenberg_chain_fsz");
        baseline.complex_flags = vec![i64::from(complex)];
        if !complex {
            for value in &mut baseline.slater_params {
                value.im = 0.0;
            }
            sync_modified_parameter(&mut baseline, true);
        }
        assert_eq!(get_all_complex_flag(&baseline).unwrap(), complex);
        baseline.green_one_terms = vec![
            GreenOneTerm {
                site1: 0,
                spin1: Spin::Up,
                site2: 0,
                spin2: Spin::Up,
            },
            GreenOneTerm {
                site1: 0,
                spin1: Spin::Up,
                site2: 1,
                spin2: Spin::Down,
            },
            GreenOneTerm {
                site1: 1,
                spin1: Spin::Down,
                site2: 0,
                spin2: Spin::Up,
            },
        ];
        baseline.green_two_terms = vec![
            GreenTwoTerm {
                site1: 0,
                spin1: Spin::Up,
                site2: 1,
                spin2: Spin::Up,
                site3: 1,
                spin3: Spin::Down,
                site4: 0,
                spin4: Spin::Down,
            },
            GreenTwoTerm {
                site1: 0,
                spin1: Spin::Up,
                site2: 0,
                spin2: Spin::Up,
                site3: 1,
                spin3: Spin::Down,
                site4: 1,
                spin4: Spin::Down,
            },
        ];
        baseline.green_two_terms.push(baseline.green_two_terms[0]);
        baseline.green_two_ex_indices = vec![(0, 0), (1, 2), (1, 2)];
        let mut observed = baseline.clone();
        let mut base_state = state_from_data(&baseline).unwrap();
        let mut state = state_from_data(&observed).unwrap();
        state.phys_quantities = Some(crate::state::PhysicalQuantities::zeros(3, 3, 3));
        let mut base_rng = base_rng;
        let mut rng = base_rng.clone();
        let base_dir = fresh_output_directory().unwrap();
        let dir = fresh_output_directory().unwrap();
        for step in 0..3 {
            baseline.modpara.nsr_opt_itr_step = 1;
            observed.modpara.nsr_opt_itr_step = 1;
            baseline.modpara.nsr_opt_itr_smp = 1;
            observed.modpara.nsr_opt_itr_smp = 1;
            vmc_para_opt(
                &mut baseline,
                &mut base_state,
                &mut base_rng,
                Some(&base_dir),
                &SingleProcessReducer,
                OptimizationOptions::default(),
            )
            .unwrap();
            vmc_para_opt(
                &mut observed,
                &mut state,
                &mut rng,
                Some(&dir),
                &SingleProcessReducer,
                OptimizationOptions::default(),
            )
            .unwrap();
            assert_eq!(
                observed.slater_params, baseline.slater_params,
                "complex={complex}, step={step}"
            );
            assert_eq!(state.electron_config, base_state.electron_config);
            assert_eq!(state.slater_matrix, base_state.slater_matrix);
            assert_eq!(state.energy, base_state.energy);
            assert_eq!(state.sr_opt, base_state.sr_opt);
            assert_eq!(state.opt_data, base_state.opt_data);
            let phys = state.phys_quantities.as_ref().unwrap();
            assert!(phys.phys_cis_ajs[0].norm() > 0.0);
            // Compare a full SFMT block after each SR step without advancing
            // either live generator, so the next chain continues unchanged.
            let mut actual = rng.clone();
            let mut expected = base_rng.clone();
            for word in 0..624 {
                assert_eq!(
                    actual.gen_rand32(),
                    expected.gen_rand32(),
                    "complex={complex}, step={step}, RNG word={word}"
                );
            }
        }
        fs::remove_dir_all(base_dir).unwrap();
        fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn callbacks_observe_post_sync_parameters_and_do_not_change_rng_trajectory() {
    let (mut baseline, mut base_state, mut base_rng) = prepared(3);
    let base_dir = fresh_output_directory().unwrap();
    vmc_para_opt(
        &mut baseline,
        &mut base_state,
        &mut base_rng,
        Some(&base_dir),
        &SingleProcessReducer,
        OptimizationOptions::default(),
    )
    .unwrap();
    let (mut data, mut state, mut rng) = prepared(3);
    let dir = fresh_output_directory().unwrap();
    let mut records = Vec::new();
    let mut callback = |step, data: &mut ExpertModeData, energy, info| {
        records.push((step, data.slater_params.clone(), energy, info));
        Ok(())
    };
    vmc_para_opt(
        &mut data,
        &mut state,
        &mut rng,
        Some(&dir),
        &SingleProcessReducer,
        OptimizationOptions {
            callback: Some(&mut callback),
            skip_sr: false,
            file_flush_interval: None,
            binary_output: false,
        },
    )
    .unwrap();
    assert_eq!(
        records.iter().map(|record| record.0).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert!(records.iter().all(|record| record.3 == 0));
    assert_eq!(records[2].1, data.slater_params);
    assert_eq!(records[2].2, state.energy.etot);
    assert_eq!(data.orbital_terms, baseline.orbital_terms);
    assert_eq!(data.slater_params, baseline.slater_params);
    assert_eq!(
        state.electron_config.ele_idx,
        base_state.electron_config.ele_idx
    );
    assert_eq!(
        fs::read(dir.join("zvo_out_001.dat")).unwrap(),
        fs::read(base_dir.join("zvo_out_001.dat")).unwrap()
    );
    let mut hash = 0xcbf29ce484222325_u64;
    for _ in 0..624 {
        let word = rng.gen_rand32();
        assert_eq!(word, base_rng.gen_rand32());
        hash = (hash ^ u64::from(word)).wrapping_mul(0x100000001b3);
    }
    assert_eq!(hash, 382483484918994011);
    fs::remove_dir_all(dir).unwrap();
    fs::remove_dir_all(base_dir).unwrap();
}

#[test]
fn mpi_measurement_partition_preserves_full_chain_count_and_rng() {
    struct MeasurementRank(usize);
    impl Reducer for MeasurementRank {
        fn sampling_max_info(&self, info: i32) -> Result<i32, String> {
            // Replicated sampling uses identical comm1 initializer INFO;
            // measurement partitioning must not consume SR collectives.
            Ok(info)
        }
        fn allreduce_sum_f64(&self, _: &mut [f64]) {}
        fn allreduce_sum_c64(&self, _: &mut [Complex64]) {}
        fn allreduce_sum_i64(&self, _: &mut [i64]) {}
        fn world_size(&self) -> usize {
            2
        }
        fn rank(&self) -> usize {
            self.0
        }
        fn supports_grouped_sampling(&self) -> bool {
            true
        }
    }
    let (mut baseline, _, initial_rng) = prepared(1);
    baseline.modpara.nvmc_sample = 3;
    let mut baseline_state = state_from_data(&baseline).unwrap();
    let mut baseline_rng = initial_rng.clone();
    let dir = fresh_output_directory().unwrap();
    vmc_para_opt(
        &mut baseline,
        &mut baseline_state,
        &mut baseline_rng,
        Some(&dir),
        &SingleProcessReducer,
        OptimizationOptions {
            skip_sr: true,
            file_flush_interval: None,
            binary_output: false,
            ..OptimizationOptions::default()
        },
    )
    .unwrap();
    for rank in 0..2 {
        let (mut data, _, _) = prepared(1);
        data.modpara.nvmc_sample = 3;
        let mut state = state_from_data(&data).unwrap();
        let mut rng = initial_rng.clone();
        vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            Some(&dir),
            &MeasurementRank(rank),
            OptimizationOptions {
                skip_sr: true,
                file_flush_interval: None,
                binary_output: false,
                ..OptimizationOptions::default()
            },
        )
        .unwrap();
        assert_eq!(data.modpara.nvmc_sample, 3);
        assert_eq!(state.electron_config, baseline_state.electron_config);
        let mut expected_rng = baseline_rng.clone();
        for word in 0..624 {
            assert_eq!(
                rng.gen_rand32(),
                expected_rng.gen_rand32(),
                "rank {rank}, word {word}"
            );
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn sampling_only_stops_after_one_output_and_before_sr_or_final_parameters() {
    let (mut data, mut state, mut rng) = prepared(3);
    data.modpara.dsr_opt_step_dt = f64::NAN; // Prove the solver is skipped.
    let before = data.slater_params.clone();
    let dir = fresh_output_directory().unwrap();
    let mut calls = Vec::new();
    let mut callback = |step, _: &mut ExpertModeData, energy, info| {
        calls.push((step, energy, info));
        Ok(())
    };
    vmc_para_opt(
        &mut data,
        &mut state,
        &mut rng,
        Some(&dir),
        &SingleProcessReducer,
        OptimizationOptions {
            callback: Some(&mut callback),
            skip_sr: true,
            file_flush_interval: None,
            binary_output: false,
        },
    )
    .unwrap();
    assert_eq!(calls, [(0, state.energy.etot, 0)]);
    assert_eq!(before, data.slater_params);
    assert_eq!(
        fs::read_to_string(dir.join("zvo_out_001.dat"))
            .unwrap()
            .lines()
            .count(),
        1
    );
    assert!(!dir.join("zqp_opt.dat").exists());
    let (mut control, mut control_state, mut control_rng) = prepared(1);
    control.modpara.dsr_opt_step_dt = f64::NAN;
    let control_dir = fresh_output_directory().unwrap();
    assert!(vmc_para_opt(
        &mut control,
        &mut control_state,
        &mut control_rng,
        Some(&control_dir),
        &SingleProcessReducer,
        OptimizationOptions::default()
    )
    .is_err());
    let mut hash = 0xcbf29ce484222325_u64;
    for _ in 0..624 {
        let word = rng.gen_rand32();
        assert_eq!(word, control_rng.gen_rand32());
        hash = (hash ^ u64::from(word)).wrapping_mul(0x100000001b3);
    }
    assert_eq!(hash, 13510181319970448127);
    fs::remove_dir_all(dir).unwrap();
    fs::remove_dir_all(control_dir).unwrap();
}

#[test]
fn distributed_callback_keeps_component_boundaries_and_cg_controls_fixed() {
    let mut data = ExpertModeData::new();
    data.modpara.nsrcg = 1;
    data.modpara.n_orbital_idx = 2;
    data.slater_params = vec![Complex64::ONE; 2];
    data.n_gutzwiller_idx = 2;
    data.n_jastrow_idx = 1;
    data.ensure_optimization_flags(data.count_variational_parameters());
    let check = optimization_callback::guard(&data);
    data.slater_params[0].re += 0.25;
    data.modpara.nsr_opt_itr_smp = 100;
    check(&data).unwrap();

    let mut other = data.clone();
    other.optimization_flags.fill(0);
    assert!(check(&other).unwrap_err().contains("optimization_flags"));
    let mut other = data.clone();
    other.update_weights = Some([0.5, 0.25, 0.25]);
    assert!(check(&other).unwrap_err().contains("controls"));
    let mutations: [fn(&mut mvmc_expert_parsers::ModParaParameters); 12] = [
        |p| p.nsrcg = 0,
        |p| p.nstore_o += 1,
        |p| p.nsr_opt_cg_max_iter += 1,
        |p| p.nsrcg_fallback = !p.nsrcg_fallback,
        |p| p.nsrcg_abort_on_fail = !p.nsrcg_abort_on_fail,
        |p| p.use_diag_scale = !p.use_diag_scale,
        |p| p.rescale_smat = !p.rescale_smat,
        |p| p.dsr_opt_red_cut += 0.25,
        |p| p.dsr_opt_cg_tol += 0.25,
        |p| p.dsr_opt_step_dt += 0.25,
        |p| p.dsr_opt_sta_del += 0.25,
        |p| p.nvmc_sample += 1,
    ];
    for change in mutations {
        let mut other = data.clone();
        change(&mut other.modpara);
        assert!(check(&other).unwrap_err().contains("controls"));
    }
    let mut other = data.clone();
    other.n_gutzwiller_idx -= 1;
    other.n_jastrow_idx += 1;
    assert_eq!(
        other.count_variational_parameters(),
        data.count_variational_parameters()
    );
    assert!(check(&other).unwrap_err().contains("component layout"));
    let mut other = data.clone();
    other.slater_params.pop();
    assert!(check(&other).unwrap_err().contains("component layout"));
    data.rbm_section_widths = [usize::MAX; 9];
    assert!(check(&data).unwrap_err().contains("component layout"));
}

pub(super) fn kondo_callback_input() -> (ExpertModeData, Sfmt19937Rng) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stdface/KondoChain/expected/namelist.def");
    let mut data = parse_expert_mode_files(path).unwrap();
    data.modpara.nsplit_size = 2;
    data.modpara.nsr_opt_itr_step = 2;
    data.modpara.nsr_opt_itr_smp = 1;
    data.modpara.nvmc_sample = 8;
    let mut rng = Sfmt19937Rng::new(2);
    init_parameter(&mut data, &mut rng).unwrap();
    sync_modified_parameter(&mut data, true);
    init_qp_weight(&mut data);
    assert_eq!(data.locspin_terms[0].spin_value, 1);
    assert_eq!(data.locspin_terms[4].spin_value, 0);
    (data, rng)
}

pub(super) fn move_local_spin(data: &mut ExpertModeData) {
    // The counts and the parameter layout stay the same, but the set of
    // eligible hopping sites and the sequence of comm1 sums can change.
    data.locspin_terms[0].spin_value = 0;
    data.locspin_terms[4].spin_value = 1;
}

#[test]
fn distributed_callback_keeps_kondo_localized_sites_fixed() {
    let (mut data, _) = kondo_callback_input();
    let check = optimization_callback::guard(&data);
    check(&data).unwrap();
    move_local_spin(&mut data);
    assert!(check(&data).unwrap_err().contains("LocSpin"));
}

#[test]
fn sampling_only_callback_uses_existing_agreement_for_either_distributed_size() {
    use std::cell::Cell;
    struct Peer {
        world: usize,
        reductions: usize,
        agreements: Cell<usize>,
    }
    impl Reducer for Peer {
        fn world_size(&self) -> usize {
            self.world
        }
        fn reduction_size(&self) -> usize {
            self.reductions
        }
        fn sampling_max_info(&self, info: i32) -> Result<i32, String> {
            Ok(info)
        }
        fn allreduce_sum_f64(&self, _: &mut [f64]) {}
        fn allreduce_sum_c64(&self, _: &mut [Complex64]) {}
        fn allreduce_sum_i64(&self, _: &mut [i64]) {}
        fn any_failure(&self, failed: bool) -> bool {
            self.agreements.set(self.agreements.get() + 1);
            failed
        }
    }
    let (mut initial, _, initial_rng) = prepared(1);
    initial.modpara.nvmc_sample = 3;
    initial.modpara.nsrcg = 0;
    for (world, reductions) in [(1, 1), (2, 1), (1, 2)] {
        let run = |mutate| {
            let reducer = Peer {
                world,
                reductions,
                agreements: Cell::new(0),
            };
            let mut data = initial.clone();
            let mut state = state_from_data(&data).unwrap();
            let mut rng = initial_rng.clone();
            let mut callback = |step, data: &mut ExpertModeData, _, status| {
                assert_eq!((step, status), (0, 0));
                data.modpara.nsrcg = 1;
                Ok(())
            };
            let output = fresh_output_directory().unwrap();
            let result = vmc_para_opt(
                &mut data,
                &mut state,
                &mut rng,
                Some(&output),
                &reducer,
                OptimizationOptions {
                    callback: if mutate { Some(&mut callback) } else { None },
                    skip_sr: true,
                    ..Default::default()
                },
            );
            fs::remove_dir_all(output).unwrap();
            (result, reducer.agreements.get(), rng.state_snapshot())
        };
        let (baseline, agreements, rng) = run(false);
        baseline.unwrap();
        let (result, actual_agreements, actual_rng) = run(true);
        assert_eq!(actual_agreements, agreements);
        assert_eq!(actual_rng, rng);
        if world == 1 && reductions == 1 {
            result.unwrap();
        } else {
            assert!(result.unwrap_err().contains("controls"));
        }
    }
}

#[test]
fn callback_errors_propagate_and_failed_sr_does_not_call_callback() {
    let (mut data, mut state, mut rng) = prepared(3);
    let dir = fresh_output_directory().unwrap();
    let mut calls = 0;
    let mut callback = |_, _: &mut ExpertModeData, _, _| {
        calls += 1;
        Err("callback failed".into())
    };
    let error = vmc_para_opt(
        &mut data,
        &mut state,
        &mut rng,
        Some(&dir),
        &SingleProcessReducer,
        OptimizationOptions {
            callback: Some(&mut callback),
            skip_sr: false,
            file_flush_interval: None,
            binary_output: false,
        },
    )
    .unwrap_err();
    assert_eq!(error, "callback failed");
    assert_eq!(calls, 1);
    assert!(!dir.join("zqp_opt.dat").exists());
    let (mut data, mut state, mut rng) = prepared(3);
    data.modpara.dsr_opt_step_dt = f64::NAN;
    let mut callback = |_, _: &mut ExpertModeData, _, _| {
        calls += 1;
        Ok(())
    };
    assert!(vmc_para_opt(
        &mut data,
        &mut state,
        &mut rng,
        Some(&dir),
        &SingleProcessReducer,
        OptimizationOptions {
            callback: Some(&mut callback),
            skip_sr: false,
            file_flush_interval: None,
            binary_output: false,
        }
    )
    .is_err());
    assert_eq!(calls, 1);
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn final_window_history_is_stored_before_callback_and_uses_initial_window() {
    for window in [2, 3] {
        let (mut data, mut state, mut rng) = prepared(3);
        data.modpara.nsr_opt_itr_smp = window;
        let dir = fresh_output_directory().unwrap();
        let mut records = Vec::new();
        let mut callback = |step, data: &mut ExpertModeData, energy, _| {
            records.push((
                step,
                data.gutzwiller_terms
                    .iter()
                    .map(|t| t.value)
                    .chain(data.jastrow_terms.iter().map(|t| t.value))
                    .chain(data.slater_params.iter().copied())
                    .collect::<Vec<_>>(),
                energy,
            ));
            data.modpara.nsr_opt_itr_smp = 100; // Julia captures n_smp before the loop.
            data.slater_params[data.orbital_terms[0].idx as usize].re += 0.001;
            Ok(())
        };
        vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            Some(&dir),
            &SingleProcessReducer,
            OptimizationOptions {
                callback: Some(&mut callback),
                skip_sr: false,
                file_flush_interval: None,
                binary_output: false,
            },
        )
        .unwrap();
        let effective_window = window;
        assert_eq!(state.opt_data.len(), effective_window as usize);
        for (index, point) in state.opt_data.iter().enumerate() {
            let step = index as i64 + 3 - effective_window;
            assert_eq!(point.parameters, records[step as usize].1);
            assert_eq!(point.energy, records[step as usize].2);
        }
        assert_ne!(state.opt_data.last().unwrap().parameters.last(), None);
        let snapshot = state.opt_data.last().unwrap().parameters.clone();
        data.slater_params[data.orbital_terms[0].idx as usize].re = 999.0;
        assert_eq!(state.opt_data.last().unwrap().parameters, snapshot);
        fs::remove_dir_all(dir).unwrap();
    }
}
#[test]
fn oversized_optimization_window_rejects_before_mutation_output_or_rng() {
    let (mut data, mut state, mut rng) = prepared(3);
    data.modpara.nsr_opt_itr_smp = 5;
    let before_parameters = data.slater_params.clone();
    let before_configs = state.electron_config.ele_idx.clone();
    let mut before_rng = rng.clone();
    let directory = fresh_output_directory().unwrap();
    let error = vmc_para_opt(
        &mut data,
        &mut state,
        &mut rng,
        Some(&directory),
        &SingleProcessReducer,
        OptimizationOptions::default(),
    )
    .unwrap_err();
    assert!(error.contains("must be >= nsmp"), "{error}");
    assert_eq!(data.slater_params, before_parameters);
    assert_eq!(state.electron_config.ele_idx, before_configs);
    assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
    for _ in 0..624 {
        assert_eq!(rng.gen_rand32(), before_rng.gen_rand32());
    }
    fs::remove_dir(directory).unwrap();
}

#[test]
fn enabled_sections_preserve_parameters_samples_energy_and_rng() {
    for case in [
        "heisenberg_chain_real",
        "heisenberg_chain_cmp",
        "heisenberg_chain_fsz",
        "hubbard_chain_real",
    ] {
        let (mut baseline, mut base_state, mut base_rng) = prepared_case(3, case);
        let base_dir = fresh_output_directory().unwrap();
        vmc_para_opt(
            &mut baseline,
            &mut base_state,
            &mut base_rng,
            Some(&base_dir),
            &SingleProcessReducer,
            OptimizationOptions::default(),
        )
        .unwrap();
        let (mut data, mut state, mut rng) = prepared_case(3, case);
        let dir = fresh_output_directory().unwrap();
        let mut timer = crate::c_timer::CTimer::<true>::new();
        timer.diagnostics = TimerEnv {
            calham1: true,
            slater: true,
            maincal: true,
            weightavg: true,
            ..TimerEnv::default()
        };
        vmc_para_opt_timed(
            &mut data,
            &mut state,
            &mut rng,
            Some(&dir),
            &SingleProcessReducer,
            OptimizationOptions::default(),
            &mut timer,
        )
        .unwrap();
        for id in [
            2, 20, 3, 4, 21, 24, 25, 22, 5, 23, 30, 31, 35, 40, 41, 42, 43, 50, 51, 52, 56, 57, 70,
            71, 72, 960, 962, 965, 966,
        ] {
            assert!(timer.elapsed_ns[id] > 0, "{case}: missing timer {id}");
        }
        if case == "hubbard_chain_real" {
            // Serial real Transfer in the sampler runs Julia's CalH1 fast path (#207): prep,
            // term loop, combine, direct projection ratio and the fused PfM2+IP kernel.
            for id in [32, 60, 61, 62, 63] {
                assert!(timer.elapsed_ns[id] > 0, "{case}: missing timer {id}");
            }
            assert_eq!(timer.elapsed_ns[33], 0);
            // The measurement evaluates this transfer energy as the stage's tensor
            // contraction, not the C-order CalH1 kernel and its sub-diagnostics (#778).
            for id in [925, 926, 929, 935, 936] {
                assert_eq!(
                    timer.elapsed_ns[id], 0,
                    "{case}: C-order CalH1 diagnostic {id}"
                );
            }
        } else {
            for id in [33, 65, 66, 67, 68] {
                assert!(timer.elapsed_ns[id] > 0, "{case}: missing timer {id}");
            }
        }
        if case != "heisenberg_chain_fsz" {
            for id in [930, 940, 941, 942, 943, 944, 945, 946, 948] {
                assert!(timer.elapsed_ns[id] > 0, "{case}: missing diag {id}");
            }
        }
        // Slater-derivative sub-diagnostics 931-934 belong to the C-order kernel, which the
        // measurement stage runs only outside its tensor class (here the complex case);
        // the real cases fold the derivative as a tensor contraction (#778).
        let c_order_slater = case == "heisenberg_chain_cmp";
        for id in [931, 932, 933, 934] {
            assert_eq!(
                timer.elapsed_ns[id] > 0,
                c_order_slater,
                "{case}: Slater sub-diagnostic {id}"
            );
        }
        if case == "heisenberg_chain_fsz" {
            for id in [
                930, 931, 932, 933, 934, 940, 941, 942, 943, 944, 945, 946, 948,
            ] {
                assert_eq!(timer.elapsed_ns[id], 0, "unexpected FSZ diagnostic {id}");
            }
        }
        assert!(
            timer.elapsed_ns[2]
                >= [20, 3, 4, 21, 22, 5, 23]
                    .iter()
                    .map(|&id| timer.elapsed_ns[id])
                    .sum::<u64>()
        );
        assert!(
            timer.elapsed_ns[3]
                >= [30, 31, 32, 33, 34, 35, 36]
                    .iter()
                    .map(|&id| timer.elapsed_ns[id])
                    .sum::<u64>()
        );
        assert!(
            timer.elapsed_ns[960]
                >= [962, 965, 966]
                    .iter()
                    .map(|&id| timer.elapsed_ns[id])
                    .sum::<u64>()
        );
        assert_eq!(timer.elapsed_ns[12], 0);
        assert_eq!(timer.elapsed_ns[55], 0);
        assert_eq!(baseline.orbital_terms, data.orbital_terms);
        assert_eq!(baseline.slater_params, data.slater_params);
        assert_eq!(base_state.electron_config, state.electron_config);
        assert_eq!(base_state.energy, state.energy);
        assert_eq!(base_state.opt_data, state.opt_data);
        assert_eq!(
            fs::read(base_dir.join("zvo_out_001.dat")).unwrap(),
            fs::read(dir.join("zvo_out_001.dat")).unwrap()
        );
        for _ in 0..624 {
            assert_eq!(base_rng.gen_rand32(), rng.gen_rand32());
        }
        fs::remove_dir_all(base_dir).unwrap();
        fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn normal_interall_equivalents_preserve_sr_parameters_samples_energy_and_rng() {
    for complex in [false, true] {
        for (cg, store) in [(0, 0), (0, 1), (1, 0)] {
            let mut runs = Vec::new();
            for interall in [false, true] {
                let (mut data, _, mut rng) = prepared_case(3, "hubbard_chain_real");
                data.modpara.nsrcg = cg;
                data.modpara.nsrcg_abort_on_fail = false; // short CG solves may hit their limit (NSRCGAbortOnFail 0)
                data.modpara.nstore_o = store;
                data.exchange_terms.clear();
                if complex {
                    data.complex_flags = vec![1];
                    for (i, value) in data.slater_params.iter_mut().enumerate() {
                        value.im = (i + 1) as f64 / 32.0;
                    }
                    // PairHop and InterAll evaluate the same complex
                    // operators in the same position after Transfer.
                    data.pair_hop_terms = [
                        (0, 1, 0.3),
                        (1, 0, 0.3),
                        (2, 3, -0.125),
                        (3, 2, -0.125),
                        (0, 1, 0.0625),
                    ]
                    .into_iter()
                    .map(|(site1, site2, value)| mvmc_expert_parsers::PairHopTerm {
                        site1,
                        site2,
                        value,
                    })
                    .collect();
                    if interall {
                        data.inter_all_terms = data
                            .pair_hop_terms
                            .iter()
                            .map(|term| mvmc_expert_parsers::InterAllTerm {
                                site0: term.site1,
                                spin0: 0,
                                site1: term.site2,
                                spin1: 0,
                                site2: term.site1,
                                spin2: 1,
                                site3: term.site2,
                                spin3: 1,
                                value: Complex64::new(term.value, 0.0),
                                is_complex: false,
                            })
                            .collect();
                        data.pair_hop_terms.clear();
                    }
                } else {
                    // Density reductions give an exact real identity
                    // independently of historical Julia quotient order.
                    data.transfer_terms.clear();
                    data.coulomb_inter_terms.clear();
                    data.hund_terms.clear();
                    data.coulomb_intra_terms = [(0, 0.375), (1, -0.25), (2, 0.125)]
                        .into_iter()
                        .map(|(site, value)| mvmc_expert_parsers::CoulombIntraTerm { site, value })
                        .collect();
                    if interall {
                        data.inter_all_terms = data
                            .coulomb_intra_terms
                            .iter()
                            .map(|term| mvmc_expert_parsers::InterAllTerm {
                                site0: term.site,
                                spin0: 0,
                                site1: term.site,
                                spin1: 0,
                                site2: term.site,
                                spin2: 1,
                                site3: term.site,
                                spin3: 1,
                                value: Complex64::new(term.value, 0.0),
                                is_complex: false,
                            })
                            .collect();
                        data.coulomb_intra_terms.clear();
                    }
                }
                sync_modified_parameter(&mut data, true);
                let mut state = state_from_data(&data).unwrap();
                let mut records = Vec::new();
                let directory = fresh_output_directory().unwrap();
                let mut callback = |step, data: &mut ExpertModeData, energy: Complex64, info| {
                    let parameters: Vec<_> = data
                        .projection_parameters()
                        .iter()
                        .chain(&data.slater_params)
                        .flat_map(|v| [v.re, v.im])
                        .collect();
                    records.push((step, energy.re, energy.im, info, parameters));
                    Ok(())
                };
                vmc_para_opt(
                    &mut data,
                    &mut state,
                    &mut rng,
                    Some(&directory),
                    &SingleProcessReducer,
                    OptimizationOptions {
                        callback: Some(&mut callback),
                        skip_sr: false,
                        file_flush_interval: None,
                        binary_output: false,
                    },
                )
                .unwrap();
                assert_eq!(records.len(), 3);
                assert!(records.iter().any(|record| record.1.abs() > 1e-6));
                let rng_words: Vec<_> = (0..624).map(|_| rng.gen_rand32()).collect();
                runs.push((records, state.electron_config, rng_words));
                fs::remove_dir_all(directory).unwrap();
            }
            assert_eq!(
                runs[0].1, runs[1].1,
                "equivalent Hamiltonian configurations"
            );
            assert_eq!(runs[0].2, runs[1].2, "equivalent Hamiltonian RNG");
            for (a, b) in runs[0].0.iter().zip(&runs[1].0) {
                assert_eq!((a.0, a.3), (b.0, b.3), "step/status");
                crate::numerical_comparison::assert_values_close(
                    [a.1, a.2],
                    [b.1, b.2],
                    1e-12,
                    1e-12,
                    "equivalent energy",
                );
                crate::numerical_comparison::assert_values_close(
                    a.4.iter().copied(),
                    b.4.iter().copied(),
                    1e-11,
                    1e-11,
                    "equivalent SR parameters",
                );
            }
        }
    }
}

/// Real-mode OptTrans derivatives occupy their own slots (#370).
///
/// Each sample has `ipAll = sum_i w_i * ip_i` and derivative `O_i = ip_i / ipAll`,
/// so `sum_i w_i * O_i = 1` for every sample and for the weighted mean. Native C
/// writes these through a complex pointer offset in real mode (`vmccal.c`
/// `calculateOptTransDiff`), which drops derivative 1, stores derivative 2 in
/// slot 1 and leaves the last slot zero; that layout violates this identity.
/// Rust keeps the mathematically correct layout (tmisawa/Julia-mVMC#55).
#[test]
fn real_mode_opttrans_derivatives_use_their_own_slots() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/opttrans/run_opt_real/namelist.def");
    let (mut data, mut state, mut rng) = prepared_namelist(1, &path);
    data.modpara.nsrcg = 1;
    data.modpara.nsrcg_abort_on_fail = false; // short CG solves may hit their limit (NSRCGAbortOnFail 0)
    data.modpara.nstore_o = 0;
    assert!(!get_all_complex_flag(&data).unwrap());
    let weights: Vec<f64> = data.opt_trans.iter().map(|w| w.re).collect();
    assert_eq!(weights.len(), 3);
    let dir = fresh_output_directory().unwrap();
    vmc_para_opt(
        &mut data,
        &mut state,
        &mut rng,
        Some(&dir),
        &SingleProcessReducer,
        OptimizationOptions::default(),
    )
    .unwrap();
    fs::remove_dir_all(dir).unwrap();
    let size = state.sr_opt.sr_opt_size;
    let first = size - weights.len();
    let derivatives = &state.sr_opt.sr_opt_o_real[first..size];
    assert!(derivatives.iter().all(|d| *d != 0.0), "{derivatives:?}");
    let sum: f64 = weights.iter().zip(derivatives).map(|(w, d)| w * d).sum();
    assert!((sum - 1.0).abs() < 1e-12, "sum w_i O_i = {sum}");
}

#[test]
fn canonical_cg_fixed_seed_same_configuration_is_repeatable() {
    let run = || {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../extern/Julia-mVMC/test/integration/reference/general_rbm_cmp/inputs/namelist.def");
        let mut data = parse_expert_mode_files(&path).unwrap();
        data.modpara.nsr_opt_itr_step = 3;
        data.modpara.nsr_opt_itr_smp = 3;
        data.modpara.nsrcg = 1;
        data.modpara.nsrcg_abort_on_fail = false; // short CG solves may hit their limit (NSRCGAbortOnFail 0)
        data.modpara.nstore_o = 0;
        let mut rng = Sfmt19937Rng::new(12395);
        init_parameter(&mut data, &mut rng).unwrap();
        assert!(read_initial_def(&mut data, path.parent().unwrap().join("initial.def")).unwrap());
        read_input_parameters(&mut data, &path).unwrap();
        sync_modified_parameter(&mut data, true);
        init_qp_weight(&mut data);
        let mut state = state_from_data(&data).unwrap();
        let dir = fresh_output_directory().unwrap();
        vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            Some(&dir),
            &SingleProcessReducer,
            OptimizationOptions::default(),
        )
        .unwrap();
        (data, state, rng, dir)
    };
    let (a, sa, mut ra, da) = run();
    let (b, sb, mut rb, db) = run();
    // Same Rust implementation/configuration: exact identity is appropriate,
    // not a cross-language computed-floating comparison policy.
    assert_eq!(a.projection_parameters(), b.projection_parameters());
    assert_eq!(a.rbm_parameters(), b.rbm_parameters());
    assert_eq!(a.slater_params, b.slater_params);
    assert_eq!(a.opt_trans, b.opt_trans);
    assert_eq!(a.optimization_flags, b.optimization_flags);
    assert_eq!(sa.energy.wc, sb.energy.wc);
    assert_eq!(sa.energy.etot, sb.energy.etot);
    assert_eq!(sa.energy.etot2, sb.energy.etot2);
    assert_eq!(sa.sr_opt.sr_opt_oo, sb.sr_opt.sr_opt_oo);
    assert_eq!(sa.sr_opt.sr_opt_ho, sb.sr_opt.sr_opt_ho);
    assert_eq!(sa.sr_opt.sr_opt_o_store, sb.sr_opt.sr_opt_o_store);
    assert_eq!(sa.electron_config.ele_idx, sb.electron_config.ele_idx);
    assert_eq!(sa.electron_config.ele_cfg, sb.electron_config.ele_cfg);
    assert_eq!(sa.electron_config.ele_num, sb.electron_config.ele_num);
    assert_eq!(sa.electron_config.ele_spn, sb.electron_config.ele_spn);
    assert_eq!(
        sa.electron_config.ele_proj_cnt,
        sb.electron_config.ele_proj_cnt
    );
    assert_eq!(
        sa.electron_config.burn_ele_idx,
        sb.electron_config.burn_ele_idx
    );
    assert_eq!(sa.electron_config.counter, sb.electron_config.counter);
    assert_eq!(ra.words_consumed(), rb.words_consumed());
    for _ in 0..624 {
        assert_eq!(ra.gen_rand32(), rb.gen_rand32());
    }
    let files = |dir: &Path| {
        let mut files: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .filter(|name| !name.to_string_lossy().contains("time"))
            .collect();
        files.sort();
        files
    };
    let names = files(&da);
    assert_eq!(names, files(&db));
    for name in names {
        assert_eq!(
            fs::read(da.join(&name)).unwrap(),
            fs::read(db.join(&name)).unwrap(),
            "{name:?}"
        );
    }
    fs::remove_dir_all(da).unwrap();
    fs::remove_dir_all(db).unwrap();
}

#[test]
fn optimization_measurement_observer_rejects_nesting_and_cleans_up_unwind() {
    use std::{cell::Cell, rc::Rc};
    struct Counter(Cell<usize>);
    impl OptimizationMeasurementObserver for Counter {
        fn measured(&self, _: OptimizationMeasurementView<'_>) {
            self.0.set(self.0.get() + 1);
        }
    }
    let outer = Rc::new(Counter(Cell::new(0)));
    let guard = install_optimization_measurement_observer(outer.clone()).unwrap();
    assert!(install_optimization_measurement_observer(Rc::new(Counter(Cell::new(0)))).is_err());
    std::thread::spawn(|| {
        let guard =
            install_optimization_measurement_observer(Rc::new(Counter(Cell::new(0)))).unwrap();
        drop(guard);
        assert!(OPTIMIZATION_MEASUREMENT_OBSERVER.with(|slot| slot.borrow().is_none()));
    })
    .join()
    .unwrap();
    let (data, state, _) = prepared_case(1, "heisenberg_chain_real");
    observe_optimization_measurement(OptimizationMeasurementView {
        data: &data,
        state: &state,
        sample: 0,
        overlap: Complex64::new(1.0, 0.0),
        local_energy: Complex64::new(2.0, 0.0),
        weight: 1.0,
    });
    assert_eq!(outer.0.get(), 1);
    let mut physcal = data.clone();
    physcal.modpara.vmc_calc_mode = 1;
    observe_optimization_measurement(OptimizationMeasurementView {
        data: &physcal,
        state: &state,
        sample: 0,
        overlap: Complex64::new(1.0, 0.0),
        local_energy: Complex64::new(2.0, 0.0),
        weight: 1.0,
    });
    assert_eq!(outer.0.get(), 1);
    drop(guard);
    assert!(std::panic::catch_unwind(|| {
        let _guard =
            install_optimization_measurement_observer(Rc::new(Counter(Cell::new(0)))).unwrap();
        panic!("observer scope unwinds");
    })
    .is_err());
    assert!(OPTIMIZATION_MEASUREMENT_OBSERVER.with(|slot| slot.borrow().is_none()));
}

pub(super) fn cg_callback_input() -> ExpertModeData {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/physcal_181/heisenberg_chain_real");
    let mut data = parse_expert_mode_files(root.join("inputs/namelist.def")).unwrap();
    read_opt_para_file(&mut data, root.join("zqp_opt.dat")).unwrap();
    data.namelist.retain(|(kind, _)| kind != "TwoBodyGEx");
    data.green_two_ex_terms.clear();
    data.modpara.vmc_calc_mode = 0;
    data.modpara.nsr_opt_itr_step = 2;
    data.modpara.nsr_opt_itr_smp = 1;
    data.modpara.nvmc_sample = 8;
    data.modpara.nvmc_warmup = 1;
    data.modpara.nvmc_interval = 1;
    data.modpara.nsrcg = 1;
    // This converged state can stop plain CG before its first product.
    // DiagScale computes g - S x even at x = 0 for every nonempty active set.
    data.modpara.use_diag_scale = true;
    data.modpara.nsrcg_abort_on_fail = false;
    init_qp_weight(&mut data);
    data
}

/// Check the real broadcast boundary on both steps with the same seed as
/// the rank-local mutation test. Only the serial control may clear flags.
pub(super) fn check_cg_callback_products(
    input: &ExpertModeData,
    reducer: &impl Reducer,
    clear_flags: bool,
) {
    use crate::sr::cg::{install_cg_observer, CgObserver, CgProductPhase};
    use std::{cell::Cell, rc::Rc};
    struct Broadcast(Cell<bool>);
    impl CgObserver for Broadcast {
        fn product(&self, phase: CgProductPhase, search: &[f64], _: &[f64]) {
            if phase == CgProductPhase::RootSearch && !search.is_empty() {
                self.0.set(true);
            }
        }
    }
    let observer = Rc::new(Broadcast(Cell::new(false)));
    let _guard = install_cg_observer(observer.clone()).unwrap();
    let mut products = Vec::new();
    let mut callback = |step, data: &mut ExpertModeData, _, _| {
        products.push(observer.0.replace(false));
        if clear_flags && step == 0 {
            data.optimization_flags.fill(0);
        }
        Ok(())
    };
    let mut data = input.clone();
    let mut state = state_from_data(&data).unwrap();
    let mut rng = Sfmt19937Rng::new(11272 + reducer.rank() as u32);
    let output = fresh_output_directory().unwrap();
    let result = vmc_para_opt(
        &mut data,
        &mut state,
        &mut rng,
        Some(&output),
        reducer,
        OptimizationOptions {
            callback: Some(&mut callback),
            ..Default::default()
        },
    );
    fs::remove_dir_all(output).unwrap();
    assert!(
        !reducer.any_failure(result.is_err() || products != [true, !clear_flags]),
        "CG product observations {products:?} with result {result:?}"
    );
}

#[test]
fn clearing_serial_callback_flags_skips_cg_broadcasts_on_the_next_step() {
    let data = cg_callback_input();
    check_cg_callback_products(&data, &SingleProcessReducer, false);
    check_cg_callback_products(&data, &SingleProcessReducer, true);
}

#[test]
fn actual_cg_sampling_observer_preserves_configs_rng_count_and_next624() {
    use crate::sr::cg::{CgObserver, CgProductPhase};
    use std::{cell::Cell, rc::Rc};
    #[derive(Default)]
    struct CountProducts(Cell<usize>);
    impl CgObserver for CountProducts {
        fn product(&self, _: CgProductPhase, _: &[f64], _: &[f64]) {
            self.0.set(self.0.get() + 1);
        }
    }
    #[derive(Default)]
    struct CountMeasurements(Cell<usize>);
    impl OptimizationMeasurementObserver for CountMeasurements {
        fn measured(&self, view: OptimizationMeasurementView<'_>) {
            assert_eq!(view.data.modpara.vmc_calc_mode, 0);
            assert!(view.sample < view.data.modpara.nvmc_sample as usize);
            assert!(view.overlap.norm() > 0.0);
            assert!(view.local_energy.re.is_finite());
            assert!(!view.state.sr_opt.sr_opt_o.is_empty());
            self.0.set(self.0.get() + 1);
        }
    }
    for case in [
        "heisenberg_chain_real",
        "heisenberg_chain_cmp",
        "heisenberg_chain_fsz",
    ] {
        for (cg, store) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let (mut baseline, mut base_state, mut base_rng) = prepared_case(3, case);
            baseline.modpara.nsrcg = cg;
            baseline.modpara.nsrcg_abort_on_fail = false; // short CG solves may hit their limit (NSRCGAbortOnFail 0)
            baseline.modpara.nstore_o = store;
            let (mut data, mut state, mut rng) = prepared_case(3, case);
            data.modpara.nsrcg = cg;
            data.modpara.nsrcg_abort_on_fail = false; // short CG solves may hit their limit (NSRCGAbortOnFail 0)
            data.modpara.nstore_o = store;
            let baseline_dir = fresh_output_directory().unwrap();
            let observed_dir = fresh_output_directory().unwrap();
            vmc_para_opt(
                &mut baseline,
                &mut base_state,
                &mut base_rng,
                Some(&baseline_dir),
                &SingleProcessReducer,
                OptimizationOptions::default(),
            )
            .unwrap();
            let observer = Rc::new(CountProducts::default());
            let guard = crate::sr::cg::install_cg_observer(observer.clone()).unwrap();
            let measurements = Rc::new(CountMeasurements::default());
            let measurement_guard =
                install_optimization_measurement_observer(measurements.clone()).unwrap();
            vmc_para_opt(
                &mut data,
                &mut state,
                &mut rng,
                Some(&observed_dir),
                &SingleProcessReducer,
                OptimizationOptions::default(),
            )
            .unwrap();
            drop(guard);
            drop(measurement_guard);
            assert_eq!(
                observer.0.get() > 0,
                cg != 0,
                "{case} CG={cg} store={store}"
            );
            assert_eq!(measurements.0.get(), 3 * data.modpara.nvmc_sample as usize);
            // Exact Rust-to-Rust observer identity, not a floating reference policy.
            let parameters = |data: &ExpertModeData| {
                data.projection_parameters()
                    .into_iter()
                    .chain(data.rbm_parameters())
                    .chain(data.slater_params.iter().copied())
                    .chain(data.opt_trans.iter().copied())
                    .collect::<Vec<_>>()
            };
            assert_eq!(parameters(&data), parameters(&baseline));
            assert_eq!(data.optimization_flags, baseline.optimization_flags);
            assert_eq!(state.energy.wc, base_state.energy.wc);
            assert_eq!(state.energy.etot, base_state.energy.etot);
            assert_eq!(state.energy.etot2, base_state.energy.etot2);
            assert_eq!(
                state.sr_opt.sr_opt_oo_real,
                base_state.sr_opt.sr_opt_oo_real
            );
            assert_eq!(
                state.sr_opt.sr_opt_ho_real,
                base_state.sr_opt.sr_opt_ho_real
            );
            assert_eq!(state.sr_opt.sr_opt_oo, base_state.sr_opt.sr_opt_oo);
            assert_eq!(state.sr_opt.sr_opt_ho, base_state.sr_opt.sr_opt_ho);
            assert_eq!(
                state.sr_opt.sr_opt_o_store_real,
                base_state.sr_opt.sr_opt_o_store_real
            );
            assert_eq!(
                state.sr_opt.sr_opt_o_store,
                base_state.sr_opt.sr_opt_o_store
            );
            let files = |directory: &Path| {
                let mut files: Vec<_> = fs::read_dir(directory)
                    .unwrap()
                    .map(|entry| entry.unwrap().file_name())
                    .filter(|name| !name.to_string_lossy().contains("_time_"))
                    .collect();
                files.sort();
                files
            };
            let expected_files = files(&baseline_dir);
            assert_eq!(files(&observed_dir), expected_files);
            for file in expected_files {
                assert_eq!(
                    fs::read(observed_dir.join(&file)).unwrap(),
                    fs::read(baseline_dir.join(&file)).unwrap(),
                    "observer identity: {file:?}"
                );
            }
            assert_eq!(
                state.electron_config.ele_cfg,
                base_state.electron_config.ele_cfg
            );
            assert_eq!(
                state.electron_config.ele_idx,
                base_state.electron_config.ele_idx
            );
            assert_eq!(
                state.electron_config.ele_num,
                base_state.electron_config.ele_num
            );
            assert_eq!(
                state.electron_config.ele_spn,
                base_state.electron_config.ele_spn
            );
            assert_eq!(
                state.electron_config.counter,
                base_state.electron_config.counter
            );
            assert_eq!(rng.words_consumed(), base_rng.words_consumed());
            assert_eq!(format!("{rng:?}"), format!("{base_rng:?}"));
            for _ in 0..624 {
                assert_eq!(rng.gen_rand32(), base_rng.gen_rand32());
            }
            fs::remove_dir_all(baseline_dir).unwrap();
            fs::remove_dir_all(observed_dir).unwrap();
        }
    }
}

#[test]
fn standard_cg_runs_three_steps_and_writes_srinfo() {
    for case in [
        "heisenberg_chain_real",
        "heisenberg_chain_cmp",
        "heisenberg_chain_fsz",
    ] {
        let (mut data, mut state, mut rng) = prepared_case(3, case);
        data.modpara.nsrcg = 1;
        data.modpara.nsrcg_abort_on_fail = false; // short CG solves may hit their limit (NSRCGAbortOnFail 0)
        data.modpara.nstore_o = 0;
        let dir = fresh_output_directory().unwrap();
        vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            Some(&dir),
            &SingleProcessReducer,
            OptimizationOptions::default(),
        )
        .unwrap();
        let info = fs::read_to_string(dir.join("zvo_SRinfo.dat")).unwrap();
        assert_eq!(info.lines().count(), 4, "{case}");
        assert!(info.starts_with("#Npara") && info.lines().next().unwrap().ends_with(" info"));
        for row in info.lines().skip(1) {
            // C 1.4.0 CG rows end with " info" ("%5d %d") and print the
            // global NPara (not 2*NPara).
            let fields: Vec<&str> = row.split_whitespace().collect();
            assert_eq!(fields.len(), 9, "{case}: {row}");
            assert!(!row.contains(','), "{case}: {row}");
            assert_eq!(
                fields[0].parse::<usize>().unwrap(),
                data.count_variational_parameters(),
                "{case}: {row}"
            );
        }
        let time = fs::read_to_string(
            dir.join(format!("zvo_time_{:03}.dat", data.modpara.n_data_idx_start)),
        )
        .unwrap();
        assert_eq!(time.lines().count(), 4, "{case}\n{time}");
        assert_eq!(state.opt_data.len(), 3);
        assert!(data
            .slater_params
            .iter()
            .all(|t| t.re.is_finite() && t.im.is_finite()));
        let mut hash = 0xcbf29ce484222325_u64;
        for _ in 0..624 {
            hash = (hash ^ u64::from(rng.gen_rand32())).wrapping_mul(0x100000001b3);
        }
        let julia_hash = match case {
            "heisenberg_chain_real" => 382483484918994011,
            "heisenberg_chain_cmp" => 5883921295860317420,
            "heisenberg_chain_fsz" => 6705941385670463079,
            _ => unreachable!(),
        };
        assert_eq!(hash, julia_hash, "{case}: Julia SFMT block mismatch");
        fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn cg_accumulation_forces_store_even_when_nstore_is_zero() {
    for case in [
        "heisenberg_chain_real",
        "heisenberg_chain_cmp",
        "heisenberg_chain_fsz",
    ] {
        let (mut data, mut state, mut rng) = prepared_case(1, case);
        let dir = fresh_output_directory().unwrap();
        vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            Some(&dir),
            &SingleProcessReducer,
            OptimizationOptions {
                skip_sr: true,
                file_flush_interval: None,
                binary_output: false,
                ..OptimizationOptions::default()
            },
        )
        .unwrap();
        // Exercise the CG accumulator with the already sampled walkers.
        data.modpara.nstore_o = 0;
        data.modpara.nsrcg = 1;
        data.modpara.nsrcg_abort_on_fail = false; // short CG solves may hit their limit (NSRCGAbortOnFail 0)
        clear_phys_quantity(&mut state);
        let complex = get_all_complex_flag(&data).unwrap();
        let fsz = data.i_flg_orbital_general != 0;
        let mut timer = CTimer::<true>::new();
        accumulate_observables(
            &data,
            &mut state,
            complex,
            fsz,
            &mut timer,
            &SingleProcessReducer,
            &mut crate::sampling::repair::SamplerRepair::disabled(),
        );
        assert!(timer.elapsed_ns[45] > 0);
        let samples = data.modpara.nvmc_sample as usize;
        let n = state.sr_opt.sr_opt_size;
        if complex {
            assert_eq!(
                state.sr_opt.sr_opt_oo[0],
                Complex64::new(samples as f64, 0.0)
            );
            let n = 2 * n;
            for i in 0..n {
                let mut mean = Complex64::new(0.0, 0.0);
                let mut diagonal = 0.0;
                for s in 0..samples {
                    let o = state.sr_opt.sr_opt_o_store[i + s * n];
                    mean += o;
                    diagonal += o.norm_sqr();
                }
                assert_eq!(state.sr_opt.sr_opt_oo[i], mean);
                assert_eq!(state.sr_opt.sr_opt_oo[i + n], Complex64::new(diagonal, 0.0));
            }
            assert!(state.sr_opt.sr_opt_oo[2 * n..]
                .iter()
                .all(|&z| z == Complex64::new(0.0, 0.0)));
        } else {
            assert_eq!(state.sr_opt.sr_opt_oo_real[0], samples as f64);
            for i in 0..n {
                let mut mean = 0.0;
                let mut diagonal = 0.0;
                for s in 0..samples {
                    let o = state.sr_opt.sr_opt_o_store_real[i + s * n];
                    mean += o;
                    diagonal += o * o;
                }
                assert_eq!(state.sr_opt.sr_opt_oo_real[i], mean);
                assert_eq!(state.sr_opt.sr_opt_oo_real[i + n], diagonal);
            }
            assert!(state.sr_opt.sr_opt_oo_real[2 * n..]
                .iter()
                .all(|&v| v == 0.0));
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn nonfinite_local_energy_skips_energy_sr_and_sample_store() {
    for case in [
        "heisenberg_chain_real",
        "heisenberg_chain_cmp",
        "heisenberg_chain_fsz",
    ] {
        let (mut data, mut state, mut rng) = prepared_case(1, case);
        data.modpara.nstore_o = 1;
        let dir = fresh_output_directory().unwrap();
        vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            Some(&dir),
            &SingleProcessReducer,
            OptimizationOptions {
                skip_sr: true,
                file_flush_interval: None,
                binary_output: false,
                ..OptimizationOptions::default()
            },
        )
        .unwrap();
        assert!(state.energy.wc.re > 0.0);
        data.coulomb_intra_terms = vec![mvmc_expert_parsers::CoulombIntraTerm {
            site: 0,
            value: f64::NAN,
        }];
        clear_phys_quantity(&mut state);
        let complex = get_all_complex_flag(&data).unwrap();
        let fsz = data.i_flg_orbital_general != 0;
        accumulate_observables(
            &data,
            &mut state,
            complex,
            fsz,
            &mut CTimer::<false>::new(),
            &SingleProcessReducer,
            &mut crate::sampling::repair::SamplerRepair::disabled(),
        );
        assert_eq!(state.energy.wc, Complex64::new(0.0, 0.0), "{case}");
        assert_eq!(state.energy.etot, Complex64::new(0.0, 0.0), "{case}");
        assert!(state
            .sr_opt
            .sr_opt_oo
            .iter()
            .all(|&z| z == Complex64::new(0.0, 0.0)));
        assert!(state
            .sr_opt
            .sr_opt_ho
            .iter()
            .all(|&z| z == Complex64::new(0.0, 0.0)));
        assert!(state
            .sr_opt
            .sr_opt_o_store
            .iter()
            .all(|&z| z == Complex64::new(0.0, 0.0)));
        assert!(state.sr_opt.sr_opt_oo_real.iter().all(|&v| v == 0.0));
        assert!(state.sr_opt.sr_opt_ho_real.iter().all(|&v| v == 0.0));
        assert!(state.sr_opt.sr_opt_o_store_real.iter().all(|&v| v == 0.0));
        fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn invalid_saved_walkers_clear_previous_sample_store() {
    for case in [
        "heisenberg_chain_real",
        "heisenberg_chain_cmp",
        "heisenberg_chain_fsz",
    ] {
        let (mut data, mut state, _) = prepared_case(1, case);
        data.modpara.nstore_o = 1;
        state.electron_config.ele_idx.fill(-1);
        state
            .sr_opt
            .sr_opt_o_store
            .fill(Complex64::new(123.0, -456.0));
        state.sr_opt.sr_opt_o_store_real.fill(123.0);
        clear_phys_quantity(&mut state);
        let complex = get_all_complex_flag(&data).unwrap();
        let fsz = data.i_flg_orbital_general != 0;
        let mut timer = CTimer::<true>::new();
        accumulate_observables(
            &data,
            &mut state,
            complex,
            fsz,
            &mut timer,
            &SingleProcessReducer,
            &mut crate::sampling::repair::SamplerRepair::disabled(),
        );
        assert!(timer.elapsed_ns[45] > 0);
        assert!(state
            .sr_opt
            .sr_opt_o_store
            .iter()
            .all(|z| *z == Complex64::new(0.0, 0.0)));
        assert!(state.sr_opt.sr_opt_o_store_real.iter().all(|&v| v == 0.0));
        assert!(state
            .sr_opt
            .sr_opt_oo
            .iter()
            .all(|z| *z == Complex64::new(0.0, 0.0)));
        assert!(state.sr_opt.sr_opt_oo_real.iter().all(|&v| v == 0.0));
    }
}

#[test]
fn nstore_preserves_three_step_optimization_trajectory() {
    for case in [
        "heisenberg_chain_real",
        "heisenberg_chain_cmp",
        "heisenberg_chain_fsz",
        "hubbard_chain_real",
    ] {
        let (mut direct, mut direct_state, mut direct_rng) = prepared_case(3, case);
        direct.modpara.nstore_o = 0;
        let direct_dir = fresh_output_directory().unwrap();
        vmc_para_opt(
            &mut direct,
            &mut direct_state,
            &mut direct_rng,
            Some(&direct_dir),
            &SingleProcessReducer,
            OptimizationOptions::default(),
        )
        .unwrap();
        let (mut stored, mut stored_state, mut stored_rng) = prepared_case(3, case);
        stored.modpara.nstore_o = 1;
        let stored_dir = fresh_output_directory().unwrap();
        vmc_para_opt(
            &mut stored,
            &mut stored_state,
            &mut stored_rng,
            Some(&stored_dir),
            &SingleProcessReducer,
            OptimizationOptions::default(),
        )
        .unwrap();
        // Julia also produces different optimized parameters for NStore=0
        // and 1 (different OO reduction paths). Compare the discrete
        // trajectory exactly rather than asserting equality of those APIs.
        assert_eq!(
            direct_state.electron_config, stored_state.electron_config,
            "{case}"
        );
        let mut hash = 0xcbf29ce484222325_u64;
        for _ in 0..624 {
            let word = direct_rng.gen_rand32();
            assert_eq!(word, stored_rng.gen_rand32(), "{case}");
            hash = (hash ^ u64::from(word)).wrapping_mul(0x100000001b3);
        }
        // Julia v0.5.0, seed=1, three SR steps, both NStore settings.
        // Regenerate via scripts/check_sample_store_parity.jl.
        let julia_hash = match case {
            "heisenberg_chain_real" => 382483484918994011,
            "heisenberg_chain_cmp" => 5883921295860317420,
            "heisenberg_chain_fsz" => 6705941385670463079,
            "hubbard_chain_real" => 5863593240845525434,
            _ => unreachable!(),
        };
        assert_eq!(hash, julia_hash, "{case}: Julia SFMT block mismatch");
        fs::remove_dir_all(direct_dir).unwrap();
        fs::remove_dir_all(stored_dir).unwrap();
    }
}

#[test]
fn nsrcg_three_with_store_fails_before_sampling() {
    for case in [
        "heisenberg_chain_real",
        "heisenberg_chain_cmp",
        "hubbard_chain_real",
    ] {
        let (mut data, mut state, mut rng) = prepared_case(3, case);
        data.modpara.nsrcg = 3;
        data.modpara.nstore_o = 1;
        let before = rng.state_snapshot();
        let error = vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            None,
            &SingleProcessReducer,
            OptimizationOptions::default(),
        )
        .unwrap_err();
        assert!(error.contains("NSRCG=3"));
        assert_eq!(before, rng.state_snapshot());
    }
}

#[test]
fn nstore_controls_production_buffers_without_changing_sampling() {
    for case in [
        "heisenberg_chain_real",
        "heisenberg_chain_cmp",
        "heisenberg_chain_fsz",
        "hubbard_chain_real",
    ] {
        let (mut direct, mut direct_state, mut direct_rng) = prepared_case(1, case);
        direct.modpara.nstore_o = 0;
        let direct_dir = fresh_output_directory().unwrap();
        vmc_para_opt(
            &mut direct,
            &mut direct_state,
            &mut direct_rng,
            Some(&direct_dir),
            &SingleProcessReducer,
            OptimizationOptions {
                skip_sr: true,
                file_flush_interval: None,
                binary_output: false,
                ..OptimizationOptions::default()
            },
        )
        .unwrap();
        let (mut stored, mut stored_state, mut stored_rng) = prepared_case(1, case);
        stored.modpara.nstore_o = 1;
        // Only current valid samples may survive a new main-calculation call.
        stored_state
            .sr_opt
            .sr_opt_o_store
            .fill(Complex64::new(123.0, -456.0));
        stored_state.sr_opt.sr_opt_o_store_real.fill(123.0);
        let stored_dir = fresh_output_directory().unwrap();
        let mut timer = CTimer::<true>::new();
        vmc_para_opt_timed(
            &mut stored,
            &mut stored_state,
            &mut stored_rng,
            Some(&stored_dir),
            &SingleProcessReducer,
            OptimizationOptions {
                skip_sr: true,
                file_flush_interval: None,
                binary_output: false,
                ..OptimizationOptions::default()
            },
            &mut timer,
        )
        .unwrap();
        assert!(timer.elapsed_ns[45] > 0, "{case}: no Gram finalization");
        if get_all_complex_flag(&stored).unwrap() {
            assert_eq!(
                stored_state.sr_opt.sr_opt_o_store[0],
                Complex64::new(1.0, 0.0)
            );
            assert!(direct_state
                .sr_opt
                .sr_opt_o_store
                .iter()
                .all(|value| value.norm() == 0.0));
        } else {
            assert_eq!(stored_state.sr_opt.sr_opt_o_store_real[0], 1.0);
            assert!(direct_state
                .sr_opt
                .sr_opt_o_store_real
                .iter()
                .all(|&value| value == 0.0));
        }
        for (left, right) in direct_state
            .sr_opt
            .sr_opt_oo
            .iter()
            .zip(&stored_state.sr_opt.sr_opt_oo)
        {
            // The direct and the store finalizer both use C's orientation (#759).
            assert!(
                (*left - *right).norm() < 1e-12,
                "{case}: complex OO mismatch"
            );
        }
        for (left, right) in direct_state
            .sr_opt
            .sr_opt_oo_real
            .iter()
            .zip(&stored_state.sr_opt.sr_opt_oo_real)
        {
            assert!((left - right).abs() < 1e-12, "{case}: real OO mismatch");
        }
        assert_eq!(direct_state.sr_opt.sr_opt_ho, stored_state.sr_opt.sr_opt_ho);
        assert_eq!(
            direct_state.sr_opt.sr_opt_ho_real,
            stored_state.sr_opt.sr_opt_ho_real
        );
        assert_eq!(direct_state.electron_config, stored_state.electron_config);
        assert_eq!(direct_state.energy, stored_state.energy);
        assert_eq!(
            fs::read(direct_dir.join("zvo_out_001.dat")).unwrap(),
            fs::read(stored_dir.join("zvo_out_001.dat")).unwrap()
        );
        for _ in 0..624 {
            assert_eq!(direct_rng.gen_rand32(), stored_rng.gen_rand32());
        }
        fs::remove_dir_all(direct_dir).unwrap();
        fs::remove_dir_all(stored_dir).unwrap();
    }
}
