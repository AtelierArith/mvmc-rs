use super::*;
use crate::opt::complex_tests::{download, weighted_complex_sr_backward_error, Cpu};
use num_complex::Complex64;
use tenferro_ext::raw_exec::raw_exec_counters;

fn config() -> OptConfig {
    OptConfig {
        walkers: Some(12),
        warmup: Some(0),
        interval: Some(16),
        nsteps: 2,
        seed: Some(79),
        initial_def: InitialDef::None,
        ..Default::default()
    }
}

fn inputs() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_805/inputs")
}

fn model(config: &OptConfig, reweight: bool) -> Model {
    let dir = inputs();
    let model = Model::prepare_physcal(
        &dir.join("namelist_ap_complex.def"),
        config,
        Some(&dir.join("complex.dat")),
    )
    .unwrap();
    let mut data = model.data;
    data.modpara.reweight = i64::from(reweight);
    Model::from_data(data, model.seed).unwrap()
}

#[test]
#[ignore = "requires CUDA; verifies nonunit C reweighting on fixed BackFlow walkers"]
fn resident_backflow_reweighted_sr_and_physcal_match_cpu() {
    let config = config();
    let walkers = config.walkers.unwrap();
    with_runtime(0, |backend| {
        let model = model(&config, true);
        let mut cpu = Cpu::new(&model, &model.parameters);
        let operators = Operators::prepare(&model)?;
        let mut state = State::prepare(backend, model, &config)?;
        state.initialize(backend)?;
        state.resident.advance(backend)?;
        let cfg = state.resident.snapshot(backend)?.ele;
        let electrons = 2 * state.model.ne;
        let evaluations: Vec<_> = cfg
            .chunks_exact(electrons)
            .map(|walker| cpu.evaluate(walker))
            .collect();
        let mut wc = 0.0;
        let mut local_energy = Complex64::ZERO;
        let mut energy_squared = 0.0;
        let mut green = 0.0;
        let measurement = Measurement::prepare(backend, operators, &state, true)?;
        for window in 0..state.steps {
            let expected: Vec<_> = evaluations
                .iter()
                .enumerate()
                .map(|(w, _)| 0.5 + (1 + window * 2) as f64 * (w + 1) as f64 / walkers as f64)
                .collect();
            let log: Vec<_> = evaluations
                .iter()
                .zip(&expected)
                .map(|(value, weight)| value.ip.norm().ln() - 0.5 * weight.ln())
                .collect();
            for ((value, &weight), walker) in evaluations
                .iter()
                .zip(&expected)
                .zip(cfg.chunks_exact(electrons))
            {
                wc += weight;
                local_energy += weight * value.energy;
                energy_squared += weight * value.energy.norm_sqr();
                green += weight * f64::from(u8::from(walker[..state.model.ne].contains(&0)));
            }
            with_raw_exec(backend, "reweight.fixed_window", |exec| {
                // SAFETY: the cached overlap table contains one f64 per walker.
                unsafe {
                    exec.upload(exec.ptr(&state.resident.sampler.logip)?, &log)?;
                }
                measurement.observe(exec, &state, window)?;
                let weights = download::<f64>(
                    exec,
                    &state.buffers.reweight.as_ref().unwrap().weights,
                    walkers,
                )?;
                let saved = download::<f64>(exec, &state.resident.sampler.logip, walkers)?;
                for ((actual, expected), (cached, injected)) in weights
                    .into_iter()
                    .zip(&expected)
                    .zip(saved.into_iter().zip(&log))
                {
                    assert!((actual - expected).abs() < 2e-13, "{actual} vs {expected}");
                    assert!((cached - injected).abs() <= f64::EPSILON);
                }
                if window + 1 == state.steps {
                    let module = crate::load_module(exec, SOURCE, KERNELS)?;
                    state.observe(exec, &module)?;
                    state.direct_means(exec, &module)?;
                    state.direct_raw_products(exec)?;
                    state.solve_direct(exec, &module, 0)?;
                    let width = state.model.sr_dimension();
                    let rhs = download::<f64>(exec, &state.buffers.rhs, width)?;
                    let mut derivatives = Vec::new();
                    let mut energy = Vec::new();
                    for value in &evaluations {
                        derivatives.extend(value.derivatives.iter().map(|z| z.re));
                        energy.push(value.energy.re);
                    }
                    for value in &evaluations {
                        derivatives.extend(value.derivatives.iter().map(|z| z.im));
                        energy.push(-value.energy.im);
                    }
                    let residual = weighted_complex_sr_backward_error(
                        &state.model,
                        &derivatives,
                        &energy,
                        &rhs,
                        Some(&expected),
                    );
                    assert!(residual < 1e-11, "weighted SR residual {residual:e}");
                    let mean = download::<f64>(exec, &state.buffers.mean, width + 1)?;
                    let expected_energy = evaluations
                        .iter()
                        .zip(&expected)
                        .map(|(value, weight)| value.energy.re * weight)
                        .sum::<f64>()
                        / expected.iter().sum::<f64>();
                    assert!((mean[width] - expected_energy).abs() < 3e-13);
                }
                Ok(())
            })
            .map_err(|error| error.to_string())?;
        }
        let result = measurement.result(backend, &state)?;
        assert_eq!(result.energy_windows.len(), 2);
        assert_eq!(result.green_windows.as_ref().unwrap().len(), 2);
        // The independent CPU local ratios have a distinct Pfaffian reduction order.
        assert!(
            (Complex64::new(result.energy, result.energy_imag) - local_energy / wc).norm() < 3e-13
        );
        assert!((result.energy_second_moment - energy_squared / wc).abs() < 5e-13);
        assert!((result.green_one[0] - green / wc).abs() < 2e-14);
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA; BackFlow reweighting preserves the resident PhysCal RNG stream"]
fn resident_backflow_reweight_preserves_physcal_rng() {
    let config = OptConfig {
        nsteps: 20,
        ..config()
    };
    with_runtime(0, |backend| {
        let mut run = |reweight: bool, logging: bool| {
            let mut model = model(&config, reweight);
            model.repair.logging = logging;
            let operators = Operators::prepare(&model)?;
            let mut state = State::prepare_with_derivatives(backend, model, &config, false)?;
            state.initialize(backend)?;
            let mut measurement = Measurement::prepare(backend, operators, &state, false)?;
            let before = raw_exec_counters();
            measurement.run(backend, &mut state)?;
            let traffic = raw_exec_counters() - before;
            assert_eq!(
                (
                    traffic.upload_calls,
                    traffic.download_calls,
                    traffic.synchronizations
                ),
                (0, 0, 1)
            );
            let before = raw_exec_counters();
            let result = measurement.result(backend, &state)?;
            let transfers = raw_exec_counters() - before;
            // One status word and one combined output, including Q/B if requested.
            assert_eq!(transfers.download_calls, 2);
            assert!(result.sampler_drift.is_none());
            assert_eq!(result.backflow_drift.is_some(), logging);
            if let Some(drift) = result.backflow_drift {
                assert_eq!(drift.samples, (result.nsamples * result.walkers) as u64);
                assert_eq!(
                    (drift.nonfinite, drift.gt1e6, drift.gt1e3, drift.gt1),
                    (0, 0, 0, 0)
                );
            }
            let snapshot = state.resident.snapshot(backend)?;
            let next = with_raw_exec(backend, "reweight.next_tape", |exec| {
                let mut tape = exec.alloc_bytes(16 * 4)?;
                state.resident.rng.fill_u32(exec, &mut tape, 16)?;
                download::<u32>(exec, &tape, 16)
            })
            .map_err(|e| e.to_string())?;
            Ok::<_, String>((result, snapshot.ele, next))
        };
        let (old, old_configuration, old_rng) = run(false, false)?;
        let (logged, logged_configuration, logged_rng) = run(false, true)?;
        let (weighted, configuration, rng) = run(true, false)?;
        let (repeat, repeat_configuration, repeat_rng) = run(true, true)?;
        assert_eq!(logged_configuration, old_configuration);
        assert_eq!(logged_rng, old_rng);
        assert!((logged.energy - old.energy).abs() < 1e-13);
        assert_eq!(configuration, old_configuration);
        assert_eq!(rng, old_rng);
        assert_eq!(configuration, repeat_configuration);
        assert_eq!(rng, repeat_rng);
        assert!((weighted.energy - repeat.energy).abs() < 1e-13);
        // Fresh Pfaffians differ from the sampled amplitudes by roundoff on this short fixture.
        assert!((weighted.energy - old.energy).abs() < 2e-12);
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA; reweight=1 through the resident Opt namelist and update loop"]
fn resident_backflow_reweighted_opt_repeats_parameter_updates() {
    use std::fs;

    let source = inputs();
    let work = std::env::temp_dir().join(format!("mvmc-reweighted-opt-{}", std::process::id()));
    fs::create_dir(&work).unwrap();
    let native = fs::read_to_string(source.join("namelist_opt_complex.def")).unwrap();
    let mut namelist = String::new();
    for line in native.lines().filter(|line| !line.trim().is_empty()) {
        let mut fields = line.split_ascii_whitespace();
        let key = fields.next().unwrap();
        let filename = fields.next().unwrap();
        if key == "ModPara" {
            let controls = fs::read_to_string(source.join(filename)).unwrap();
            fs::write(
                work.join("modpara.def"),
                format!("{controls}\nreweight 1\n"),
            )
            .unwrap();
            namelist.push_str("ModPara modpara.def\n");
        } else {
            namelist.push_str(&format!("{key} {}\n", source.join(filename).display()));
        }
    }
    let path = work.join("namelist.def");
    fs::write(&path, namelist).unwrap();
    let controls = OptConfig {
        walkers: Some(64),
        nsteps: 20,
        warmup: Some(32),
        initial_def: InitialDef::Path(source.join("complex.dat")),
        ..config()
    };
    let first = run_gpu_para_opt_from_namelist(&path, controls.clone()).unwrap();
    let repeat = run_gpu_para_opt_from_namelist(&path, controls).unwrap();
    assert_eq!(first.energies.len(), 20);
    for (a, b) in first
        .energies
        .iter()
        .zip(&repeat.energies)
        .chain(first.parameters.iter().zip(&repeat.parameters))
        .chain(first.parameters_imag.iter().zip(&repeat.parameters_imag))
    {
        assert!(a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-12 * a.abs().max(1.0));
    }
    fs::remove_dir_all(work).unwrap();
}

#[test]
#[ignore = "requires CUDA; combine different weights across BackFlow windows"]
fn resident_multi_window_reweight_normalizes_once() {
    let config = OptConfig {
        samples_per_walker: 2,
        ..config()
    };
    let w = config.walkers.unwrap();
    with_runtime(0, |backend| {
        let model = model(&config, true);
        let mut cpu = Cpu::new(&model, &model.parameters);
        let mut state = State::prepare(backend, model, &config)?;
        state.initialize(backend)?;
        let mut values = Vec::new();
        let mut weights = Vec::new();
        for window in 0..2 {
            state.resident.advance(backend)?;
            let cfg = state.resident.snapshot(backend)?.ele;
            let mut logs = Vec::new();
            for walker in cfg.chunks_exact(2 * state.model.ne) {
                let value = cpu.evaluate(walker);
                let weight = 0.5 + (values.len() + 1) as f64 / w as f64;
                logs.push(value.ip.norm().ln() - 0.5 * weight.ln());
                values.push(value);
                weights.push(weight);
            }
            state.sample_start = window * w;
            with_raw_exec(backend, "multi.reweight", |exec| {
                // SAFETY: one log for each walker, held through the sync.
                unsafe {
                    exec.upload(exec.ptr(&state.resident.sampler.logip)?, &logs)?;
                }
                let module = crate::load_module(exec, SOURCE, KERNELS)?;
                state.observe(exec, &module)
            })
            .map_err(|e| e.to_string())?;
            state.sample_start = 0;
        }
        let width = state.model.sr_dimension();
        let (got, total, rhs) = with_raw_exec(backend, "multi.fit", |exec| {
            let module = crate::load_module(exec, SOURCE, KERNELS)?;
            state.direct_means(exec, &module)?;
            state.direct_raw_products(exec)?;
            state.solve_direct(exec, &module, 0)?;
            let r = state.buffers.reweight.as_ref().unwrap();
            Ok((
                download::<f64>(exec, &r.weights, 2 * w)?,
                download::<f64>(exec, &r.total, 1)?,
                download::<f64>(exec, &state.buffers.rhs, width)?,
            ))
        })
        .map_err(|e| e.to_string())?;
        for (a, b) in got.iter().zip(&weights) {
            assert!((a - b).abs() < 2e-13);
        }
        assert!((total[0] - weights.iter().sum::<f64>()).abs() < weights.len() as f64 * 2e-13);
        let mut d = Vec::new();
        let mut e = Vec::new();
        for v in &values {
            d.extend(v.derivatives.iter().map(|z| z.re));
            e.push(v.energy.re);
        }
        for v in &values {
            d.extend(v.derivatives.iter().map(|z| z.im));
            e.push(-v.energy.im);
        }
        let residual =
            weighted_complex_sr_backward_error(&state.model, &d, &e, &rhs, Some(&weights));
        assert!(
            residual < 1e-11,
            "weighted multi-window residual {residual:e}"
        );
        Ok(())
    })
    .unwrap();
}
