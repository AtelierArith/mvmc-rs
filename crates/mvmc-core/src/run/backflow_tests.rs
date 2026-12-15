//! BackFlow restart layout, validation and saved-weight estimator.
use super::*;
use mvmc_expert_parsers::parse_expert_mode_files;

fn fixtures() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_805")
}

#[test]
fn single_step_restart_preserves_both_complex_parameter_blocks() {
    let base = fixtures();
    let mut data = parse_expert_mode_files(base.join("inputs/namelist_complex.def")).unwrap();
    let path = base.join("expected_opt_complex/zqp_opt.dat");
    assert_eq!(read_opt_para_file(&mut data, &path).unwrap(), 26);
    let values = std::fs::read_to_string(path)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse::<f64>().unwrap())
        .collect::<Vec<_>>();
    let packed = crate::pack_parameters(&data).unwrap();
    for (i, triple) in values[6..].as_chunks::<3>().0.iter().enumerate() {
        let z = Complex64::new(triple[0], triple[1]);
        assert!((packed[i] - z).norm() <= f64::EPSILON);
    }
    let z = Complex64::new(0.5, -0.25);
    for i in [9, 10] {
        crate::set_parameter_value(&mut data, i, z).unwrap();
        assert!((crate::get_parameter_value(&data, i).unwrap() - z).norm() <= f64::EPSILON);
    }
    assert!((data.backflow.as_ref().unwrap().params[9] - z).norm() <= f64::EPSILON);
    assert!((data.slater_params[0] - z).norm() <= f64::EPSILON);
}

#[test]
fn weight_shift_scales_raw_energy_and_preserves_normalized_green() {
    let base = fixtures().join("inputs");
    let mut prep = prepare_phys_cal_from_namelist(
        base.join("namelist_nbody_complex.def"),
        base.join("complex.dat"),
        "cmp",
        None,
    )
    .unwrap();
    prep.data.modpara.reweight = 1;
    let PhysCalResult {
        data, mut state, ..
    } = vmc_phys_cal(prep).unwrap();
    let original = state.energy.etot;
    let green = state.phys_quantities.clone().unwrap();
    // As in C BFTestStoredWeightShift, perturb the saved weight before
    // remeasurement. A uniform log(2) shift halves every unnormalized sum.
    for log in &mut state.electron_config.sampled_log_weight {
        *log += std::f64::consts::LN_2;
    }
    clear_phys_quantity(&mut state);
    accumulate_observables(
        &data,
        &mut state,
        true,
        false,
        &mut CTimer::<false>::new(),
        &SingleProcessReducer,
        &mut crate::sampling::repair::SamplerRepair::disabled(),
    );
    // The 16-term reduction is well conditioned on this four-site input.
    assert!((state.energy.wc.re - 8.0).abs() < 1e-13);
    assert!((state.energy.etot - 8.0 * original).norm() < 1e-12);
    // Weighted bins are normalized after the global reduction.
    normalize_physcal_green(&mut state, false, true);
    let measured = state.phys_quantities.unwrap();
    for (before, after) in [
        (green.phys_cis_ajs, measured.phys_cis_ajs),
        (
            green.phys_cis_ajs_ckt_alt_dc,
            measured.phys_cis_ajs_ckt_alt_dc,
        ),
        (green.phys_n_body_g, measured.phys_n_body_g),
    ] {
        assert!(!before.is_empty());
        for (a, b) in before.iter().zip(after) {
            assert!((a - b).norm() < 1e-12);
        }
    }
}

#[test]
fn unsupported_combinations_fail_before_sampling() {
    let base = fixtures().join("inputs");
    let mut data = parse_expert_mode_files(base.join("namelist.def")).unwrap();
    data.modpara.lanczos_mode = 2;
    assert!(crate::validation::validate_phys_cal(&data)
        .unwrap_err()
        .contains("BackFlow"));
    data.modpara.lanczos_mode = 0;
    data.n_body_g.push(vec![[0, 0, 1, 0]]);
    assert!(crate::validation::validate_phys_cal(&data)
        .unwrap_err()
        .contains("complex"));
    let mut data = parse_expert_mode_files(base.join("namelist_nbody_complex.def")).unwrap();
    data.modpara.lanczos_mode = 1;
    assert!(crate::validation::validate_phys_cal(&data)
        .unwrap_err()
        .contains("NBody"));
}

#[test]
fn backflow_lanczos_peer_rejection_stops_before_bin_output() {
    // The independent 805 inputs have 64 finite local vectors. Simulate
    // one rejected sample on a peer with an otherwise empty range.
    struct RejectingPeer;
    impl Reducer for RejectingPeer {
        fn allreduce_sum_f64(&self, _: &mut [f64]) {}
        fn allreduce_sum_c64(&self, _: &mut [Complex64]) {}
        fn allreduce_sum_i64(&self, totals: &mut [i64]) {
            if totals == [64, 0, 0] {
                totals.copy_from_slice(&[65, 1, 0]);
            }
        }
    }

    let base = fixtures().join("inputs");
    for (suffix, params, mode) in [("", "init.dat", "real"), ("_complex", "complex.dat", "cmp")] {
        let prep = prepare_phys_cal_from_namelist(
            base.join(format!("namelist_ls{suffix}.def")),
            base.join(params),
            mode,
            None,
        )
        .unwrap();
        let dir = std::env::temp_dir().join(format!("mvmc-1016{suffix}-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let work = dir;
        let dir = work.join("output");
        std::fs::create_dir(&dir).unwrap();
        let result = vmc_phys_cal_with_reducer(prep, Some(&dir), &RejectingPeer);
        let files = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<Vec<_>>();
        let drift = std::fs::read_to_string(work.join("sampler_drift_r0000.dat")).unwrap();
        std::fs::remove_dir_all(&work).unwrap();
        assert!(drift.ends_with("B 0 0 0\n"), "{drift}");
        let err = result.unwrap_err();
        assert!(err.contains("BackFlow Lanczos rejected 1/65"), "{err}");
        // C InitFile creates the timing file before sampling. No bin data may follow.
        assert_eq!(files, ["zvo_time_001.dat"]);
    }
}
