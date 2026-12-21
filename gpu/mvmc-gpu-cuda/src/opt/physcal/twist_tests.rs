use super::*;
use std::fs;
use tenferro_ext::raw_exec::{raw_exec_counters, RawExecCounters};

#[test]
fn twist_means_keep_pair_order_and_apply_the_bin_weight() {
    let values = twist_means(&[1., -2., -3., 4.], 2.)
        .unwrap()
        .collect::<Vec<_>>();
    assert_eq!(values.len(), 2);
    // A single division on each component of these small values.
    let expected = [Complex64::new(0.5, -1.), Complex64::new(-1.5, 2.)];
    for (z, expected) in values.into_iter().zip(expected) {
        assert!((z - expected).norm() <= f64::EPSILON * expected.norm());
    }
    assert_eq!(twist_means(&[], 1.).unwrap().count(), 0);
    assert!(twist_means(&[1.], 1.).is_err());
}

#[test]
#[ignore = "requires CUDA; fixed C Twist phases and walker reduction"]
fn resident_twist_fixed_occupations_match_c_phase() {
    let walkers = 33;
    let occupations = [1i32, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1].repeat(walkers / 3);
    let mut result = [0.0_f64; 4];
    with_runtime(0, |backend| {
        with_raw_exec(backend, "twist.fixed", |exec| {
            let occ = upload(exec, &occupations)?;
            let indices = upload(exec, &[3i32, 0, 2, 1, 2, 1, 3, 0])?;
            let phases = upload_f64(exec, &[0.75, 0.0, 0.25, 0.5, -0.25, 0.25, 0.75, 0.0])?;
            let means = exec.alloc_f64(4)?;
            let status = exec.alloc_bytes(4)?;
            let module = crate::load_module(exec, PHYS_SOURCE, PHYS_KERNELS)?;
            let p = |buffer| exec.ptr(buffer).map(Arg::P);
            // SAFETY: 33 contiguous four-slot walkers and two four-row operators.
            unsafe {
                exec.launch(
                    module.function("physcal_twist")?,
                    (2, 1, 1),
                    256,
                    0,
                    &[
                        p(&means)?,
                        p(&occ)?,
                        p(&indices)?,
                        p(&phases)?,
                        i(4),
                        i(walkers),
                        p(&status)?,
                    ],
                )?;
                exec.download(&mut result, exec.ptr(&means)?)
            }
        })
        .map_err(|e| e.to_string())
    })
    .unwrap();

    // calgrn.c: exp(2*pi*i*turns) on the three distinct configurations.
    // Row 0 sees 1/4, 5/4, 3/4 turns. Row 1 sees -1/4, 1, 3/4.
    for (actual, expected) in result
        .into_iter()
        .zip([0.0, 1.0 / 3.0, 1.0 / 3.0, -2.0 / 3.0])
    {
        assert!((actual - expected).abs() < 2e-15, "{actual} vs {expected}");
    }
}

#[test]
#[ignore = "requires CUDA; normal and FSZ Twist parity, timing and residency"]
fn resident_twist_repeats_without_sampling_transfers() {
    for case in ["NBodyG_Compare", "NBodyG_fsz_Compare"] {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/lattice_twist_848")
            .join(case);
        let work =
            std::env::temp_dir().join(format!("mvmc-cuda-twist-{case}-{}", std::process::id()));
        fs::create_dir_all(&work).unwrap();
        for entry in fs::read_dir(fixture).unwrap() {
            let entry = entry.unwrap();
            if entry.path().extension().is_some_and(|ext| ext == "def") {
                fs::copy(entry.path(), work.join(entry.file_name())).unwrap();
            }
        }
        let namelist = work.join("namelist.def");
        let original = fs::read_to_string(&namelist).unwrap();
        // This CUDA stage supports OneBodyG and TwoBodyG. The C fixture's
        // additional NBodyG definition is unrelated to Twist and omitted here.
        let input = original
            .lines()
            .filter(|line| line.split_whitespace().next() != Some("NBodyG"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&namelist, input).unwrap();

        let sampling = OptConfig {
            walkers: Some(64),
            nsteps: 20,
            warmup: Some(32),
            interval: Some(16),
            seed: Some(79),
            ..Default::default()
        };
        let fixed = work.join("initial.def");
        with_runtime(0, |backend| {
            let mut run = |twist: bool, diagnostic: bool| -> Result<_, String> {
                let prepare_start = std::time::Instant::now();
                let mut model = Model::prepare_physcal(&namelist, &sampling, Some(&fixed))?;
                if !twist {
                    model.data.twist.clear();
                }
                let operators = Operators::prepare(&model)?;
                let mut state = State::prepare_with_derivatives(backend, model, &sampling, false)?;
                state.resident.delayed_updates = false;
                state.initialize(backend)?;
                let mut measurement = Measurement::prepare(backend, operators, &state, false)?;
                let before = raw_exec_counters();
                let start = std::time::Instant::now();
                let expected = if diagnostic {
                    let slots = 2 * state.model.ns;
                    let mut occ = vec![0i32; sampling.walkers.unwrap() * slots];
                    let mut expected = vec![Complex64::ZERO; state.model.data.twist.len()];
                    with_raw_exec(backend, "twist.reference_warmup", |exec| {
                        state.resident.enqueue_random(exec, state.warmup)
                    })
                    .map_err(|error| error.to_string())?;
                    for window in 0..state.steps {
                        with_raw_exec(backend, "twist.reference_occupations", |exec| {
                            state.resident.enqueue_random(exec, state.interval)?;
                            // SAFETY: each walker has a contiguous occupation block of `slots` i32s.
                            unsafe {
                                exec.download(&mut occ, exec.ptr(&state.resident.sampler.occ)?)?
                            };
                            measurement.observe(exec, &state, window)
                        })
                        .map_err(|error| error.to_string())?;
                        let lattice = &state.model.data.lattice.as_ref().unwrap().coordinates;
                        for (output, terms) in expected.iter_mut().zip(&state.model.data.twist) {
                            for walker in occ.chunks_exact(slots) {
                                let turns = terms
                                    .iter()
                                    .map(|term| {
                                        let [x, y, z, _] = lattice[term.site];
                                        let [a, b, c] = term.phase;
                                        (f64::from(x) * a + f64::from(y) * b + f64::from(z) * c)
                                            * f64::from(walker[term.site + term.spin * (slots / 2)])
                                    })
                                    .sum::<f64>();
                                *output +=
                                    Complex64::from_polar(1.0, std::f64::consts::TAU * turns);
                            }
                        }
                    }
                    for output in &mut expected {
                        *output /= (state.steps * sampling.walkers.unwrap()) as f64;
                    }
                    Some(expected)
                } else {
                    measurement.run(backend, &mut state)?;
                    None
                };
                let elapsed = start.elapsed();
                let traffic = raw_exec_counters() - before;
                if !diagnostic {
                    assert_eq!(
                        traffic,
                        RawExecCounters {
                            synchronizations: 1,
                            scopes: 1,
                            ..Default::default()
                        }
                    );
                }
                let before = raw_exec_counters();
                let result = measurement.result(backend, &state)?;
                let download = raw_exec_counters() - before;
                let total = prepare_start.elapsed();
                let configuration = state.resident.snapshot(backend)?.ele;
                Ok((result, configuration, elapsed, total, download, expected))
            };
            let (reference, _, _, _, _, expected) = run(true, true)?;
            assert_eq!(reference.twist.len(), 2);
            for (actual, expected) in reference.twist.iter().zip(expected.unwrap()) {
                assert!(
                    (*actual - expected).norm() <= 5e-14,
                    "{case}: {actual} vs {expected}"
                );
            }
            for _ in 0..3 {
                let (base, base_cfg, base_time, base_total, base_io, _) = run(false, false)?;
                let (measured, measured_cfg, time, total, io, _) = run(true, false)?;
                assert_eq!(
                    base_cfg, measured_cfg,
                    "{case}: Twist altered the sampling stream"
                );
                assert_eq!(io.download_calls, base_io.download_calls);
                assert_eq!(io.synchronizations, base_io.synchronizations);
                assert_eq!(io.download_bytes - base_io.download_bytes, 32);
                assert!((base.energy - measured.energy).abs() <= 1e-13);
                for (actual, expected) in measured.twist.iter().zip(&reference.twist) {
                    assert!(
                        (*actual - expected).norm() <= 5e-14,
                        "{case}: {actual} vs {expected}"
                    );
                }
                eprintln!("{case}: 64 walkers, 20 windows, run baseline={base_time:?} twist={time:?}, whole warmed API baseline={base_total:?} twist={total:?}");
            }
            Ok(())
        })
        .unwrap();
        fs::remove_dir_all(work).unwrap();
    }
}
