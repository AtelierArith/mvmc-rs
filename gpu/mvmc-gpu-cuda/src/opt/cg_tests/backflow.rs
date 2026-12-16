//! BackFlow uses complex device tables even when C solves the real system.
//! Compare the GPU solve with the CPU solver on exactly the same samples.
use super::*;

fn model(name: &str, config: &OptConfig, rescale: bool, limit: i64) -> Model {
    let (file, initial) = match name {
        "normal_real" => ("backflow_805/inputs/namelist.def", "init.dat"),
        "normal_complex" => ("backflow_805/inputs/namelist_ap_complex.def", "complex.dat"),
        "real_fixed" => (
            "backflow_fsz_809/namelist_real_fixed_phys.def",
            "initial_real.dat",
        ),
        "real_free" => (
            "backflow_fsz_809/namelist_real_free_phys.def",
            "initial_real.dat",
        ),
        "complex_fixed" => (
            "backflow_fsz_809/namelist_complex_fixed_phys.def",
            "initial_complex.dat",
        ),
        "complex_free" => (
            "backflow_fsz_809/namelist_complex_free_phys.def",
            "initial_complex.dat",
        ),
        _ => unreachable!(),
    };
    let path = repo("../../tests/fixtures").join(file);
    let m = Model::prepare_physcal(&path, config, Some(&path.with_file_name(initial))).unwrap();
    let mut data = m.data;
    if rescale {
        // Add one conventional coefficient before the ten BF parameters.
        // Only Slater gets rescaled. Its offset is now neither 0 nor NProj.
        data.n_gutzwiller_idx = 1;
        data.gutzwiller_idx = vec![0; m.ns];
        data.gutzwiller_terms = vec![mvmc_expert_parsers::types::GutzwillerTerm {
            site: 0,
            value: (-0.3).into(),
            is_complex: false,
        }];
        data.optimization_flags.splice(0..0, [1, 0]);
    }
    let mp = &mut data.modpara;
    mp.vmc_calc_mode = 0;
    mp.nstore_o = 0;
    mp.nsrcg = 1;
    mp.reweight = i64::from(!m.fsz);
    mp.use_diag_scale = limit == 500;
    mp.nsr_opt_cg_max_iter = limit;
    mp.nsrcg_fallback = !mp.use_diag_scale;
    mp.nsrcg_abort_on_fail = false;
    mp.rescale_smat = rescale;
    Model::from_data(data, m.seed).unwrap()
}

#[test]
#[ignore = "requires CUDA for BackFlow real and complex SR-CG"]
fn resident_cg_backflow_matches_cpu_c_order() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let config = OptConfig {
        samples_per_walker: 2,
        ..config(32, 16)
    };
    for name in [
        "normal_real",
        "normal_complex",
        "real_fixed",
        "real_free",
        "complex_fixed",
        "complex_free",
    ] {
        // DiagScale at full convergence and both variants at one iteration.
        // The latter exposes the update before recurrence drift can grow.
        let mut cases = vec![(false, 500), (true, 500), (false, 1)];
        if name == "real_fixed" {
            // Plain CG hits the cap. DiagScale converges on the same samples.
            cases.push((false, 40));
        }
        for (rescale, limit) in cases {
            let m = model(name, &config, rescale, limit);
            assert_eq!(m.real_backflow_cg(), name.contains("real"));
            assert!(m.data.slater_offset() > m.nproj);
            let mut state = State::prepare(&mut backend, m, &config).unwrap();
            assert_eq!(state.buffers.reweight.is_some(), !state.model.fsz);
            state.initialize(&mut backend).unwrap();
            let solve = if !state.model.fsz && rescale {
                solve_with_nonunit_weights(&mut backend, &mut state)
            } else {
                solve_once(&mut backend, &mut state, None)
            };
            state.resident.check_status(&mut backend).unwrap();
            let label = format!("{name}/rescale={rescale}/limit={limit}");
            let m = &state.model;
            let bf = 2 * m.nproj..2 * m.data.slater_offset();
            assert_eq!(solve.active[bf.start + 1], 0, "{label}: imaginary eta");
            assert!(
                solve.active[bf.clone()].contains(&1),
                "{label}: no BF updates"
            );
            if rescale {
                within(
                    &format!("{label}: BF parameters before increment"),
                    &solve.after[bf.clone()],
                    &solve.before[bf],
                    |i| EPS * solve.before[2 * m.nproj + i].abs(),
                );
            }
            complex::compare(&label, m, &solve, state.samples);
        }
    }
}

#[test]
#[ignore = "requires CUDA for BackFlow with DH projections"]
fn resident_cg_backflow_dh_matches_cpu() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let base = repo("../../tests/fixtures/backflow_dh_1117");
    for name in [
        "normal_real",
        "normal_complex",
        "general_real",
        "general_complex",
    ] {
        let config = OptConfig {
            initial_def: InitialDef::Path(base.join(format!("{name}.dat"))),
            samples_per_walker: 2,
            ..config(32, 16)
        };
        let model = Model::prepare(&base.join(format!("{name}_opt.def")), &config).unwrap();
        let mut data = model.data;
        let mp = &mut data.modpara;
        mp.nsrcg = 1;
        mp.use_diag_scale = true;
        mp.nsr_opt_cg_max_iter = 500;
        mp.rescale_smat = true;
        mp.nstore_o = 0;
        let m = Model::from_data(data, model.seed).unwrap();
        assert_eq!((m.n2, m.n4, m.nproj), (1, 1, 16));
        assert_eq!(m.real_backflow_cg(), name.ends_with("_real"));
        let mut state = State::prepare(&mut backend, m, &config).unwrap();
        state.initialize(&mut backend).unwrap();
        let solve = solve_once(&mut backend, &mut state, None);
        state.resident.check_status(&mut backend).unwrap();
        let m = &state.model;
        for block in [0..12, 12..32, 32..2 * m.data.slater_offset()] {
            assert!(solve.active[block.clone()].contains(&1), "{name} {block:?}");
        }
        complex::compare(name, m, &solve, state.samples);
    }
}
