//! Supplied-tape BackFlow parity with the C-order CPU pairing implementation.
use super::complex_tests::{assert_stage, complex, complex_sr_backward_error, download, Cpu};
use super::dh_tests::tape;
use super::fsz_complex_tests::ComplexFszCpu;
use super::*;

fn fixtures() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

#[path = "../../../../tests/support/backflow_weak_trial.rs"]
mod weak_trial;

#[test]
#[ignore = "requires CUDA for the one-packet BackFlow decision"]
fn resident_backflow_two_sector_first_hop_accepts_the_lower_weak_trial() {
    use super::tests::close;
    use tenferro_ext::raw_exec::DeviceRng;
    use weak_trial::{two_sectors, H, HOP, NEW, OLD};

    let config = OptConfig {
        walkers: Some(1),
        interval: Some(1),
        warmup: Some(0),
        nsteps: 1,
        ..Default::default()
    };
    let data = two_sectors();
    let seed = data.modpara.rnd_seed as u64;
    let model = Model::from_data(data, seed).unwrap();
    assert!(model.real_backflow());
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut state = State::prepare_with_derivatives(&mut backend, model, &config, false).unwrap();
    // Supply only the starting sites. Rebuild both planes on the device,
    // replacing the zero placeholders before replaying the first proposal.
    state
        .resident
        .sampler
        .upload_walker(
            &mut backend,
            0,
            &OLD.map(|r| r as i32),
            &[0.; 64],
            &[0.; 4],
            0,
            0.,
        )
        .unwrap();
    with_raw_exec(&mut backend, "backflow.weak.rebuild", |exec| {
        let module = crate::load_module(exec, KERNELS)?;
        state.rebuild_all(exec, &module)
    })
    .unwrap();
    let live = &mut state.resident;
    let old = live.snapshot(&mut backend).unwrap();
    // These dyadic products need only a few rounded operations. The
    // absolute log bound covers four ulps of the host/device logarithms.
    let check = |pf: &[f64], log: &[f64], p: f64, q: f64| {
        close("Pf", pf, &[p, 0., q, 0.], 0., 8. * f64::EPSILON);
        close("log IP", log, &[(p + q).abs().ln()], 3e-14, 0.);
    };
    check(&old.pf, &old.logip, -6. * H, 4. * H);

    // Word 2 selects rank 1 of the vacant down sites [1,3]. Word 3 is
    // unused for path 0. The lower-first pivot gives -3h instead of the
    // C upper trial -2h(3+h), so the resident ratio squared is 9/4.
    let [slot, spin, rank, draw] = HOP;
    live.advance_with_tape(&mut backend, &[slot, spin, rank, 0, draw])
        .unwrap();
    let new = live.snapshot(&mut backend).unwrap();
    assert_eq!(live.accepted(&mut backend).unwrap(), [1]);
    assert_eq!(new.ele, NEW.map(|r| r as i32));
    check(&new.pf, &new.logip, -3. * H, 6. * H);

    // A supplied packet must not consume any of the resident XORWOW stream.
    with_raw_exec(&mut backend, "backflow.weak.rng", |exec| {
        assert_eq!(exec.download_i32(&live.sampler.hop_off, 1)?, [1]);
        let mut fresh = DeviceRng::new(exec, seed)?;
        let mut buf = exec.alloc_bytes(5 * 4)?;
        fresh.fill_u32(exec, &mut buf, 5)?;
        let expected = download::<u32>(exec, &buf, 5)?;
        live.rng.fill_u32(exec, &mut buf, 5)?;
        assert_eq!(download::<u32>(exec, &buf, 5)?, expected);
        Ok(())
    })
    .unwrap();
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

const DH_CASES: [(&str, &str); 4] = [
    ("backflow_dh_1117/normal_real.def", "normal_real.dat"),
    ("backflow_dh_1117/normal_complex.def", "normal_complex.dat"),
    ("backflow_dh_1117/general_real.def", "general_real.dat"),
    (
        "backflow_dh_1117/general_complex.def",
        "general_complex.dat",
    ),
];

#[test]
fn resident_real_backflow_checks_both_qp_lanes_before_projection() {
    let path = fixtures().join("backflow_dh_1117/normal_real.def");
    let base = Model::prepare_physcal(
        &path,
        &OptConfig::default(),
        Some(&path.with_file_name("normal_real.dat")),
    )
    .unwrap();
    assert!(base.real_backflow());
    let mut data = base.data;
    let weights = data.qp_weights.as_mut().unwrap();
    weights.qp_full_weight[0] = num_complex::Complex64::new(-3., 4.);
    let projected = Model::from_data(data.clone(), base.seed).unwrap();
    assert_eq!(&projected.weights[..2], &[-3., 0.]);
    assert!(projected.weights[1].is_sign_positive());
    assert!(projected.fix.is_empty());
    data.qp_weights.as_mut().unwrap().qp_full_weight[0].im = f64::INFINITY;
    assert_eq!(
        Model::from_data(data, base.seed).err().as_deref(),
        Some("nonfinite GPU QP weight")
    );
}

#[test]
fn resident_backflow_places_dh_before_backflow_and_slater() {
    let values = std::fs::read_to_string(fixtures().join("backflow_dh_1117/dh.dat")).unwrap();
    let expected: Vec<f64> = values
        .split_whitespace()
        .step_by(3)
        .map(|s| s.parse().unwrap())
        .collect();
    for (name, initial) in DH_CASES {
        let path = fixtures().join(name);
        let model = Model::prepare_physcal(
            &path,
            &OptConfig::default(),
            Some(&path.with_file_name(initial)),
        )
        .unwrap();
        assert_eq!(model.fsz, name.contains("general"));
        assert_eq!(
            mvmc_core::get_all_complex_flag(&model.data).unwrap(),
            name.contains("complex")
        );
        assert_eq!((model.n2, model.n4, model.nproj), (1, 1, 16));
        assert!(complex(&model.parameters)[..16].iter().all(|z| z.re != 0.0));
        super::tests::close(
            name,
            &model.projection(),
            &expected,
            f64::EPSILON,
            f64::EPSILON,
        );
        assert_eq!(
            model.data.slater_offset(),
            16 + model.data.count_backflow_parameters()
        );
        assert_eq!(model.flags[2 * model.nproj + 1], 0);
    }
}

pub(super) fn check_dh_update(name: &str, m: &Model, update: &[f64], after: &[f64]) {
    for (label, mut block) in [
        ("DH2", m.ng..m.ng + 6),
        ("DH4", m.ng + 6..m.nproj),
        ("BackFlow", m.nproj..m.data.slater_offset()),
    ] {
        assert!(
            block.any(|p| update[2 * p] != 0.),
            "{name}: no {label} update"
        );
    }
    // Apply the device increment to the initial parameters, then independently
    // shift DH groups and normalize Slater using C's parameter layout.
    let pre: Vec<_> = complex(&m.parameters)
        .into_iter()
        .zip(complex(update))
        .map(|(p, u)| p + u)
        .collect();
    let mut data = m.data.clone();
    mvmc_core::unpack_parameters(&mut data, &pre).unwrap();
    mvmc_core::sync::sync_modified_parameter_local(&mut data, true);
    let expected: Vec<_> = mvmc_core::pack_parameters(&data)
        .unwrap()
        .into_iter()
        .flat_map(|z| [z.re, z.im])
        .collect();
    // As in complex_tests, allow for the CUDA hypot in the Slater scale.
    let (ratio, _) = super::dh_tests::worst(after, &expected, 1e-15, 4.0 * f64::EPSILON);
    assert!(ratio <= 1., "{name}: gauge ratio {ratio:e}");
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
    ]
    .into_iter()
    .chain(DH_CASES)
    {
        let path = root.join(name);
        let mut model =
            Model::prepare_physcal(&path, &config, Some(&path.with_file_name(initial))).unwrap();
        if name.contains("ap_complex") || name.ends_with("normal_complex.def") {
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
        // The packed BackFlow table replaces the four ordinary orbital
        // maps. Their logical lengths are zero even with non-null storage.
        with_raw_exec(&mut backend, "backflow.tables", |exec| {
            let b = &state.buffers;
            for empty in [&b.pa, &b.pb, &b.sa, &b.sb] {
                assert!(empty.is_empty());
                assert_ne!(exec.ptr(empty)?, 0);
            }
            let (table, _) = state.resident.backflow.as_ref().unwrap();
            let expected = &state.model.backflow;
            assert_eq!(exec.download_i32(table, expected.len())?, *expected);
            Ok(())
        })
        .unwrap();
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
        let (update, energy, derivatives, after, cutoff) =
            with_raw_exec(&mut backend, "backflow.sr", |exec| {
                let module = crate::load_module(exec, KERNELS)?;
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
                    download::<f64>(exec, &state.buffers.cutoff, 1)?[0],
                ))
            })
            .unwrap();
        state.resident.check_status(&mut backend).unwrap();
        if m.real_backflow() {
            // Independently center the real columns. Imaginary padding must
            // contribute nothing, even before the optimization flags apply.
            let mut largest = 0f64;
            let mut scale = 0f64;
            for p in 0..m.np {
                let rows = derivatives[..2 * walkers * m.np].chunks_exact(2 * m.np);
                let values = rows.map(|row| row[2 * p]);
                let mean = values.clone().sum::<f64>() / walkers as f64;
                for x in values.clone() {
                    scale = scale.max(x * x);
                }
                let variance = values.map(|x| (x - mean).powi(2)).sum::<f64>() / walkers as f64;
                largest = largest.max(variance);
            }
            let ratio = m.data.modpara.dsr_opt_red_cut;
            // Cover both 12-row reductions and covariance subtraction.
            let bound = 8. * walkers as f64 * f64::EPSILON * scale * ratio;
            assert!(
                (cutoff - largest * ratio).abs() <= bound,
                "{name}: {cutoff}"
            );
        }
        let residual = complex_sr_backward_error(m, &derivatives, &energy, &update);
        assert!(residual < 1e-11, "{name}: SR backward error {residual:e}");
        assert_eq!(complex(&after)[m.nproj].im, 0.);
        if m.n2 != 0 {
            check_dh_update(name, m, &update, &after);
        }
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
    ]
    .into_iter()
    .chain(DH_CASES)
    {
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
        check_cg_repeat(
            &mut backend,
            src,
            source.with_file_name(initial),
            real,
            |cfg| Model::prepare(&path, cfg).unwrap(),
        );
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
    for (src, initial) in DH_CASES {
        let source = fixtures().join(src);
        let path = source.with_file_name(initial.replace(".dat", "_opt.def"));
        check_cg_repeat(
            &mut backend,
            src,
            source.with_file_name(initial),
            src.ends_with("_real.def"),
            |cfg| {
                let m = Model::prepare(&path, cfg).unwrap();
                let mut data = m.data;
                data.modpara.nstore_o = 0;
                data.modpara.nsrcg = 1;
                data.modpara.use_diag_scale = true;
                data.modpara.nsr_opt_cg_max_iter = 500;
                Model::from_data(data, m.seed).unwrap()
            },
        );
    }
}

fn check_cg_repeat(
    backend: &mut CudaEngine,
    src: &str,
    initial: std::path::PathBuf,
    real: bool,
    prepare: impl Fn(&OptConfig) -> Model,
) {
    use tenferro_ext::raw_exec::raw_exec_counters;
    let mut run = |seed| {
        let cfg = OptConfig {
            walkers: Some(64),
            nsteps: 20,
            warmup: Some(32),
            interval: Some(16),
            seed: Some(seed),
            initial_def: InitialDef::Path(initial.clone()),
            ..Default::default()
        };
        let start = std::time::Instant::now();
        let model = prepare(&cfg);
        assert_eq!(model.real_backflow_cg(), real);
        let mut state = State::prepare(backend, model, &cfg).unwrap();
        state.initialize(backend).unwrap();
        let before = raw_exec_counters();
        let loop_start = std::time::Instant::now();
        state.run(backend).unwrap();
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
        let result = state.result(backend).unwrap();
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

#[test]
#[ignore = "requires CUDA to verify DH-dependent BackFlow decisions"]
fn resident_backflow_dh_changes_acceptance() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let (walkers, hops) = (32, 32);
    let cfg = OptConfig {
        walkers: Some(walkers),
        warmup: Some(0),
        interval: Some(hops),
        seed: Some(79),
        ..Default::default()
    };
    let words = tape(walkers, hops);
    for (name, initial) in DH_CASES {
        let path = fixtures().join(name);
        let base =
            Model::prepare_physcal(&path, &cfg, Some(&path.with_file_name(initial))).unwrap();
        for dh2 in [true, false] {
            // Isolate one family and amplify its effect on the acceptance
            // boundary. The ordinary tests use the unmodified C inputs.
            let mut data = base.data.clone();
            let params = if dh2 {
                data.doublon_holon_4site_indices.clear();
                data.doublon_holon_4site_params.clear();
                data.optimization_flags.drain(12..32);
                &mut data.doublon_holon_2site_params
            } else {
                data.doublon_holon_2site_indices.clear();
                data.doublon_holon_2site_params.clear();
                data.optimization_flags.drain(..12);
                &mut data.doublon_holon_4site_params
            };
            for p in params {
                *p *= 100.;
            }
            let model = Model::from_data(data, base.seed).unwrap();
            assert_eq!(model.nproj, if dh2 { 6 } else { 10 });
            let mut state = State::prepare(&mut backend, model, &cfg).unwrap();
            state.initialize(&mut backend).unwrap();
            let start = state.resident.snapshot(&mut backend).unwrap().ele;
            let m = &state.model;
            let replay = |params: &[f64]| {
                if m.fsz {
                    let mut cpu = ComplexFszCpu::new(m, params);
                    let host = super::fsz_tests::replay(&mut cpu, m, &start, &words, walkers, hops);
                    (host.cfg, host.accepted)
                } else {
                    let mut cpu = Cpu::new(m, params);
                    let mut plain = Cpu::real_weights(m, params);
                    let host = super::complex_tests::replay(
                        &mut cpu, &mut plain, m, &start, &words, walkers, hops,
                    );
                    (host.cfg, host.accepted)
                }
            };
            let expected = replay(&m.parameters);
            let mut disabled = m.parameters.clone();
            disabled[..2 * m.nproj].fill(0.);
            assert_ne!(expected, replay(&disabled), "{name} DH2={dh2}");
            state
                .resident
                .advance_with_tape(&mut backend, &words)
                .unwrap();
            let actual = state.resident.snapshot(&mut backend).unwrap().ele;
            assert_eq!(actual, expected.0, "{name} DH2={dh2}");
            assert_eq!(state.resident.accepted(&mut backend).unwrap(), expected.1);
        }
    }
}
