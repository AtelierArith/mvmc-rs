//! Supplied-tape BackFlow parity with the C-order CPU pairing implementation.
use super::complex_tests::{assert_stage, complex, complex_sr_backward_error, download, Cpu};
use super::dh_tests::tape;
use super::fsz_complex_tests::ComplexFszCpu;
use super::*;

fn fixtures() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

#[test]
fn resident_backflow_rejects_unimplemented_combinations() {
    let base = fixtures().join("backflow_805/inputs");
    let config = OptConfig::default();
    let model = Model::prepare_physcal(
        &base.join("namelist_ap_complex.def"),
        &config,
        Some(&base.join("complex.dat")),
    )
    .unwrap();
    let reject = |data: mvmc_core::ExpertModeData, reason| {
        let error = Model::from_data(data, model.seed)
            .err()
            .expect("accepted unsupported input");
        assert!(error.contains(reason), "{error}");
    };
    let mut gc = model.data.clone();
    gc.modpara.grand_canonical = true;
    reject(gc, "grand canonical sampling");
    let mut projected = model.data.clone();
    projected.modpara.nex_update_path = 4;
    reject(projected, "NExUpdatePath");
    let mut reweighted = model.data.clone();
    reweighted.modpara.reweight = 1;
    assert!(Model::from_data(reweighted, model.seed).is_ok());
    let nbody = Model::prepare_physcal(
        &base.join("namelist_nbody_complex.def"),
        &config,
        Some(&base.join("complex.dat")),
    )
    .unwrap();
    assert!(!nbody.nbody.is_empty());
}

#[test]
fn resident_backflow_opttrans_requires_one_fsz_sector() {
    let root = fixtures().join("backflow_opttrans_809");
    let model = Model::prepare_physcal(
        &root.join("namelist_phys.def"),
        &OptConfig::default(),
        Some(&root.join("initial.dat")),
    )
    .unwrap();
    assert!(model.fsz);
    assert_eq!(model.nopt, 1);
    let mut data = model.data;
    data.n_qp_opt_trans = 2;
    assert_eq!(
        Model::from_data(data, model.seed).err().as_deref(),
        Some("resident BackFlow OptTrans requires FSZ and a single sector")
    );
}

#[test]
fn resident_backflow_rejects_doublon_holon_with_normal_orbitals() {
    use mvmc_expert_parsers::types::{DoublonHolon2SiteIndex, DoublonHolon4SiteIndex};

    let base = fixtures().join("backflow_805/inputs");
    for (input, initial) in [
        ("namelist.def", "init.dat"),
        ("namelist_complex.def", "complex.dat"),
    ] {
        let model = Model::prepare_physcal(
            &base.join(input),
            &OptConfig::default(),
            Some(&base.join(initial)),
        )
        .unwrap();
        assert!(!model.fsz);
        let mut dh2 = model.data.clone();
        dh2.doublon_holon_2site_indices
            .push(DoublonHolon2SiteIndex {
                neighbors: (0..4).map(|i| [(i + 1) % 4, (i + 3) % 4]).collect(),
            });
        dh2.doublon_holon_2site_params = vec![0.0.into(); 6];
        let mut dh4 = model.data;
        dh4.doublon_holon_4site_indices
            .push(DoublonHolon4SiteIndex {
                neighbors: (0..4)
                    .map(|i| [(i + 1) % 4, (i + 2) % 4, (i + 3) % 4, i])
                    .collect(),
            });
        dh4.doublon_holon_4site_params = vec![0.0.into(); 10];
        for data in [dh2, dh4] {
            let error = Model::from_data(data, model.seed)
                .err()
                .expect("accepted DH BackFlow");
            assert_eq!(
                error,
                "resident BackFlow does not support DH2/DH4 projections"
            );
        }
    }
}

fn assert_tape_hops(
    name: &str,
    state: &mut State,
    backend: &mut CudaEngine,
    tape: &[u32],
    mut replay: impl FnMut(&Model, &[i32], &[u32]) -> (Vec<i32>, Vec<i32>),
) {
    let walkers = state.resident.sampler.geom.walkers;
    let mut configuration = state.resident.snapshot(backend).unwrap().ele;
    let mut total_accepts = 0;
    let full_interval = std::mem::replace(&mut state.resident.sampler.total_hops, 1);
    for (hop, words) in tape.chunks_exact(5 * walkers).enumerate() {
        let (expected, accepts) = replay(&state.model, &configuration, words);
        state.resident.advance_with_tape(backend, words).unwrap();
        let actual = state.resident.snapshot(backend).unwrap().ele;
        assert_eq!(actual, expected, "{name} hop {hop}: configurations");
        assert_eq!(
            state.resident.accepted(backend).unwrap(),
            accepts,
            "{name} hop {hop}: per-walker acceptance increment"
        );
        configuration = expected;
        total_accepts += accepts.iter().sum::<i32>();
    }
    state.resident.sampler.total_hops = full_interval;
    assert!(total_accepts > 0, "{name}: tape accepted no moves");
}

#[test]
#[ignore = "requires CUDA for resident BackFlow Opt and fixed-tape replay"]
fn resident_backflow_normal_and_general_match_cpu() {
    let root = fixtures();
    let walkers = 12;
    let hops = 32;
    let config = OptConfig {
        nsteps: 1,
        walkers: Some(walkers),
        warmup: Some(0),
        interval: Some(hops),
        seed: Some(79),
        initial_def: InitialDef::None,
        ..Default::default()
    };
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (name, initial) in [
        ("backflow_805/inputs/namelist.def", "init.dat"),
        ("backflow_805/inputs/namelist_ap_complex.def", "complex.dat"),
        (
            "backflow_fsz_809/namelist_real_fixed_phys.def",
            "initial_real.dat",
        ),
        (
            "backflow_fsz_809/namelist_complex_free_phys.def",
            "initial_complex.dat",
        ),
        ("backflow_opttrans_809/namelist_phys.def", "initial.dat"),
    ] {
        let path = root.join(name);
        let mut model =
            Model::prepare_physcal(&path, &config, Some(&path.with_file_name(initial))).unwrap();
        if name.contains("ap_complex") {
            // Exercise a nonzero projection ratio and the parameter offset of
            // BackFlow after a conventional projection coefficient.
            let mut data = model.data;
            data.n_gutzwiller_idx = 1;
            data.gutzwiller_idx = vec![0; model.ns];
            data.gutzwiller_terms = vec![mvmc_expert_parsers::types::GutzwillerTerm {
                site: 0,
                value: (-0.3).into(),
                is_complex: false,
            }];
            data.optimization_flags.splice(0..0, [1, 0]);
            model = Model::from_data(data, model.seed).unwrap();
        }
        let mut state = State::prepare(&mut backend, model, &config).unwrap();
        state.initialize(&mut backend).unwrap();
        let tape = tape(walkers, hops);
        let m = &state.model;
        if m.fsz {
            let mut cpu = ComplexFszCpu::new(m, &m.parameters);
            assert_stage(name, "initial", &mut cpu, &state, &mut backend);
            assert_tape_hops(name, &mut state, &mut backend, &tape, |m, cfg, words| {
                let host = super::fsz_tests::replay(&mut cpu, m, cfg, words, walkers, 1);
                (host.cfg, host.accepted)
            });
            assert_stage(name, "after tape", &mut cpu, &state, &mut backend);
        } else {
            let mut cpu = Cpu::new(m, &m.parameters);
            let mut plain = Cpu::real_weights(m, &m.parameters);
            assert_stage(name, "initial", &mut cpu, &state, &mut backend);
            assert_tape_hops(name, &mut state, &mut backend, &tape, |m, cfg, words| {
                let host =
                    super::complex_tests::replay(&mut cpu, &mut plain, m, cfg, words, walkers, 1);
                (host.cfg, host.accepted)
            });
            assert_stage(name, "after tape", &mut cpu, &state, &mut backend);
        }
        let m = &state.model;
        let (update, energy, derivatives, after) =
            with_raw_exec(&mut backend, "backflow.sr", |exec| {
                let module = crate::load_module(exec, SOURCE, KERNELS)?;
                state.observe(exec, &module)?;
                let energy = download::<f64>(exec, &state.buffers.local_energy, 2 * walkers)?;
                let derivatives =
                    download::<f64>(exec, &state.buffers.derivatives, 4 * walkers * m.np)?;
                state.update(exec, &module, 0)?;
                Ok((
                    download::<f64>(exec, &state.buffers.rhs, 2 * m.np)?,
                    energy,
                    derivatives,
                    download::<f64>(exec, &state.buffers.parameters, 2 * m.np)?,
                ))
            })
            .unwrap();
        state.resident.check_status(&mut backend).unwrap();
        let residual = complex_sr_backward_error(m, &derivatives, &energy, &update);
        assert!(residual < 1e-11, "{name}: SR backward error {residual:e}");
        assert_eq!(complex(&after)[m.nproj].im, 0.);
        if m.nopt > 0 {
            let weight = complex(&after)[m.np - 1];
            assert!((weight.norm() - 1.0).abs() <= 1e-14);
            let mut cpu = ComplexFszCpu::new(m, &after);
            assert_stage(
                name,
                "after normalized update",
                &mut cpu,
                &state,
                &mut backend,
            );
        }
    }
}

#[test]
#[ignore = "requires CUDA; independently replay the resident XORWOW tape and next draws"]
fn resident_backflow_preserves_xorwow_draw_order() {
    for (input, initial) in [
        ("backflow_805/inputs/namelist_ap_complex.def", "complex.dat"),
        ("backflow_opttrans_809/namelist_phys.def", "initial.dat"),
    ] {
        check_backflow_rng(&fixtures().join(input), initial);
    }
}

fn check_backflow_rng(path: &Path, initial: &str) {
    use tenferro_ext::raw_exec::{raw_exec_counters, DeviceRng};

    let walkers = 8;
    let hops = 16;
    let seed = 77;
    let config = OptConfig {
        nsteps: 1,
        walkers: Some(walkers),
        warmup: Some(0),
        interval: Some(hops),
        seed: Some(79),
        initial_def: InitialDef::None,
        ..Default::default()
    };
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let model = Model::prepare_physcal(path, &config, Some(&path.with_file_name(initial))).unwrap();
    let mut state = State::prepare_with_derivatives(&mut backend, model, &config, false).unwrap();
    state.initialize(&mut backend).unwrap();
    let words = 5 * walkers * hops;
    let (expected, next) = with_raw_exec(&mut backend, "backflow.reference_rng", |exec| {
        let mut rng = DeviceRng::new(exec, seed)?;
        let mut tape = exec.alloc_bytes(words * 4)?;
        rng.fill_u32(exec, &mut tape, words)?;
        let first = download::<u32>(exec, &tape, words)?;
        rng.fill_u32(exec, &mut tape, 16)?;
        let next = download::<u32>(exec, &tape, 16)?;
        state.resident.rng.reseed(exec, seed)?;
        Ok((first, next))
    })
    .unwrap();
    let before = raw_exec_counters();
    state.resident.advance(&mut backend).unwrap();
    let traffic = raw_exec_counters() - before;
    assert_eq!((traffic.upload_bytes, traffic.download_bytes), (0, 0));
    let (actual, after) = with_raw_exec(&mut backend, "backflow.check_rng", |exec| {
        let actual = download::<u32>(exec, &state.resident.sampler.tape, words)?;
        let mut data = exec.alloc_bytes(16 * 4)?;
        state.resident.rng.fill_u32(exec, &mut data, 16)?;
        Ok((actual, download::<u32>(exec, &data, 16)?))
    })
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(after, next);
}

#[test]
#[ignore = "requires CUDA; seeded resident BackFlow Opt repeatability"]
fn resident_backflow_repeats_twenty_opt_updates() {
    use tenferro_ext::raw_exec::raw_exec_counters;

    let path = fixtures().join("backflow_805/inputs/namelist_opt_complex.def");
    let config = OptConfig {
        nsteps: 20,
        walkers: Some(64),
        warmup: Some(32),
        interval: Some(16),
        seed: Some(79),
        initial_def: InitialDef::None,
        ..Default::default()
    };
    let run = || {
        let before = raw_exec_counters();
        let start = std::time::Instant::now();
        let result = run_gpu_para_opt_from_namelist(&path, config.clone()).unwrap();
        println!(
            "BackFlow Opt 64 walkers, 20 updates, wall {:?}: {:?}",
            start.elapsed(),
            raw_exec_counters() - before
        );
        result
    };
    let first = run();
    let repeat = run();
    assert_eq!(first.energies.len(), config.nsteps);
    assert_eq!(first.energies.len(), repeat.energies.len());
    assert_eq!(first.parameters.len(), repeat.parameters.len());
    assert_eq!(first.parameters_imag.len(), repeat.parameters_imag.len());
    for (a, b) in first
        .energies
        .into_iter()
        .zip(repeat.energies)
        .chain(first.parameters.into_iter().zip(repeat.parameters))
        .chain(
            first
                .parameters_imag
                .into_iter()
                .zip(repeat.parameters_imag),
        )
    {
        assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0));
    }
}

#[test]
#[ignore = "requires CUDA for resident BackFlow SR-CG"]
fn resident_backflow_cg_repeats_twenty_updates() {
    use tenferro_ext::raw_exec::raw_exec_counters;
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (src, controls, initial, normal, real) in [
        (
            "backflow_805/inputs/namelist.def",
            "modpara.def",
            "init.dat",
            true,
            true,
        ),
        (
            "backflow_805/inputs/namelist_ap_complex.def",
            "modpara_ap.def",
            "complex.dat",
            true,
            false,
        ),
        (
            "backflow_fsz_809/namelist_real_fixed_opt.def",
            "modpara_fixed_opt.def",
            "initial_real.dat",
            false,
            true,
        ),
        (
            "backflow_fsz_809/namelist_complex_free_opt.def",
            "modpara_free_opt.def",
            "initial_complex.dat",
            false,
            false,
        ),
    ] {
        let source = fixtures().join(src);
        let mut edits = vec![
            (controls, "NStore         1", "NStore 0"),
            (controls, "NSRCG          0", "NSRCG 2\nNSROptCGMaxIter 500"),
        ];
        if normal {
            edits.push((controls, "NVMCCalMode    1", "NVMCCalMode 0\nreweight 1"));
        }
        let path = super::scope_tests::edited_from(&source, "bf-cg-repeat", &edits)
            .with_file_name(source.file_name().unwrap());
        let mut run = |seed| {
            let cfg = OptConfig {
                walkers: Some(64),
                nsteps: 20,
                warmup: Some(32),
                interval: Some(16),
                seed: Some(seed),
                initial_def: InitialDef::Path(source.with_file_name(initial)),
                ..Default::default()
            };
            let start = std::time::Instant::now();
            let model = Model::prepare(&path, &cfg).unwrap();
            assert_eq!(model.real_backflow_cg(), real);
            let mut state = State::prepare(&mut backend, model, &cfg).unwrap();
            state.initialize(&mut backend).unwrap();
            let before = raw_exec_counters();
            let loop_start = std::time::Instant::now();
            state.run(&mut backend).unwrap();
            let elapsed = loop_start.elapsed();
            let traffic = raw_exec_counters() - before;
            assert_eq!(
                (
                    traffic.upload_calls,
                    traffic.download_calls,
                    traffic.synchronizations,
                    traffic.scopes
                ),
                (0, 0, 1, 1)
            );
            let result = state.result(&mut backend).unwrap();
            eprintln!(
                "{src} seed={seed} loop={elapsed:?} e2e={:?} {traffic:?} iterations={:?}",
                start.elapsed(),
                result.cg_iterations
            );
            assert_eq!(result.cg_iterations.len(), 20);
            assert!(result.cg_iterations.iter().all(|&k| k > 0));
            assert!(result.cg_no_active.iter().all(|x| !*x));
            if real {
                assert!(result
                    .parameters_imag
                    .iter()
                    .all(|x| x.abs() <= f64::EPSILON));
            }
            result
        };
        let first = run(79);
        run(83);
        let repeat = run(79);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        assert_eq!(first.cg_iterations, repeat.cg_iterations);
        assert_eq!(first.cg_fallback, repeat.cg_fallback);
        for (a, b) in [
            (first.energies, repeat.energies),
            (first.parameters, repeat.parameters),
            (first.parameters_imag, repeat.parameters_imag),
        ] {
            super::tests::close(src, &a, &b, 1e-12, 1e-12);
        }
    }
}
