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
        let indexed = Measurement::prepare_output(
            backend,
            Operators::prepare(&state.model)?,
            &state,
            Output::IndexedBin,
        )?;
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
                indexed.observe(exec, &state, window)?;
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

        // The two windows have different totals. Indexed bins must combine
        // raw numerators, including |E|², before dividing by the bin weight.
        let packed = with_raw_exec(backend, "reweight.bin", |exec| {
            download::<f64>(exec, &indexed.means, indexed.output_len)
        })
        .map_err(|e| e.to_string())?;
        let mut report =
            mvmc_core::state::VmcOptimizationState::zeros(0, 0, 0, 0, 0, 0, true, false);
        indexed.decode_bin(&packed, &state, &mut report)?;
        assert!((report.energy.wc.re - wc).abs() <= 2e-13 * wc);
        assert!((report.energy.etot - local_energy / wc).norm() < 3e-13);
        assert!((report.energy.etot2.re - energy_squared / wc).abs() < 5e-13);
        let greens = report.phys_quantities.unwrap();
        assert!((greens.phys_cis_ajs[0].re - green / wc).abs() < 2e-14);
        for (j, value) in greens.phys_cis_ajs_ckt_alt_dc.iter().enumerate() {
            let expected = Complex64::new(result.green_two[j], result.green_two_imag[j]);
            assert!((*value - expected).norm() <= 8. * f64::EPSILON * expected.norm().max(1.));
        }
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

struct Row {
    ip: f64,
    energy: Complex64,
    derivative: Vec<Complex64>,
}

fn reference_rows(m: &Model, ele: &[i32]) -> Vec<Row> {
    use crate::opt::{
        complex_tests::ComplexReference, dh_tests, fsz_complex_tests::ComplexFszCpu, fsz_tests,
    };
    let walkers = ele.chunks_exact(2 * m.ne);
    if m.complex {
        let mut cpu: Box<dyn ComplexReference> = if m.fsz {
            Box::new(ComplexFszCpu::new(m, &m.parameters))
        } else {
            Box::new(Cpu::new(m, &m.parameters))
        };
        return walkers
            .map(|cfg| {
                let v = cpu.evaluate(cfg);
                Row {
                    ip: v.ip.norm(),
                    energy: v.energy,
                    derivative: v.derivatives,
                }
            })
            .collect();
    }
    let real = |ip: f64, energy: f64, d: Vec<f64>| Row {
        ip: ip.abs(),
        energy: energy.into(),
        derivative: d.into_iter().map(Complex64::from).collect(),
    };
    if m.fsz {
        let mut cpu = fsz_tests::Cpu::new(m, &m.parameters);
        walkers
            .map(|cfg| {
                let v = cpu.evaluate(cfg);
                real(v.ip, v.energy, v.derivatives)
            })
            .collect()
    } else {
        let mut cpu = dh_tests::Cpu::new(m, &m.parameters);
        walkers
            .map(|cfg| {
                let v = cpu.evaluate(cfg);
                real(v.ip, v.energy, v.derivatives)
            })
            .collect()
    }
}

fn ordinary(name: &str, cfg: &OptConfig, enabled: bool) -> Model {
    let input = if name == "complex_rbm" {
        crate::opt::complex_tests::rbm_input("weight-rbm")
    } else {
        crate::opt::cg_tests::cg_input(name, "reweight-direct", &["NSRCG 0"])
    };
    let mut m = Model::prepare(&input, cfg).unwrap();
    std::fs::remove_dir_all(input.parent().unwrap()).unwrap();
    m.data.modpara.reweight = enabled.into();
    m
}

#[test]
#[ignore = "requires CUDA for weighted overlap, local energy and SR rows"]
fn resident_reweight_detached_measurement_matches_cpu() {
    let cfg = config();
    let w = cfg.walkers.unwrap();
    with_runtime(0, |backend| {
        for name in [
            "L16",
            "rbm_L16",
            "complex_rbm",
            "hubbard_fsz_L16",
            "hubbard_fsz_complex_L16",
        ] {
            let model = ordinary(name, &cfg, true);
            let ops = Operators::prepare(&model)?;
            let mut state = State::prepare(backend, model, &cfg)?;
            state.initialize(backend)?;
            state.resident.advance(backend)?;
            let saved = state.resident.snapshot(backend)?;
            let rows = reference_rows(&state.model, &saved.ele);
            let measurement = Measurement::prepare(backend, ops, &state, true)?;
            let weights: Vec<_> = (0..w).map(|j| [0., 0.25, 2., 1.5][j % 4]).collect();
            let total = weights.iter().sum::<f64>();
            let logs: Vec<_> = rows
                .iter()
                .zip(&weights)
                .map(|(row, weight)| row.ip.ln() - 0.5 * weight.ln())
                .collect();
            let np = state.model.sr_dimension();
            let energy = rows
                .iter()
                .zip(&weights)
                .map(|(r, w)| r.energy * w)
                .sum::<Complex64>()
                / total;
            let square = rows
                .iter()
                .zip(&weights)
                .map(|(r, w)| r.energy.norm_sqr() * w)
                .sum::<f64>()
                / total;
            with_raw_exec(backend, "ordinary.reweight", |exec| {
                let s = &state.resident.sampler;
                // An empty first window is valid. Corrupting only the carried
                // factors makes any accidental read in the estimator visible.
                unsafe {
                    exec.upload(exec.ptr(&s.logip)?, &vec![f64::INFINITY; w])?;
                    exec.upload(exec.ptr(&s.pf)?, &vec![f64::NAN; saved.pf.len()])?;
                    exec.upload(
                        exec.ptr(&s.inv)?,
                        &vec![f64::NAN; saved.pf.len() * s.geom.n * s.geom.n],
                    )?;
                }
                measurement.observe(exec, &state, 0)?;
                unsafe {
                    exec.upload(exec.ptr(&s.logip)?, &logs)?;
                }
                measurement.observe(exec, &state, 1)?;
                // Replay the same sample logs for Opt after any scheduled PhysCal refresh.
                unsafe {
                    exec.upload(exec.ptr(&s.logip)?, &logs)?;
                }
                let module = crate::load_module(exec, SOURCE, KERNELS)?;
                state.observe(exec, &module)?;
                let b = &state.buffers;
                let rw = b.reweight.as_ref().unwrap();
                let actual = download::<f64>(exec, &rw.weights, w)?;
                // Independent CPU and device factorizations of the L16
                // matrices enter the squared ratio, then the weighted mean.
                for (a, e) in actual.iter().zip(&weights) {
                    assert!((a - e).abs() < 2e-12, "{name} weight {a} vs {e}");
                }
                state.direct_means(exec, &module)?;
                state.direct_raw_products(exec)?;
                let means = download::<f64>(exec, &b.mean, np + 1)?;
                let ho = download::<f64>(exec, &b.ho, np)?;
                let gram = download::<f64>(exec, &b.gram, np * np)?;
                for p in 0..np {
                    let moment = |f: fn(Complex64, Complex64) -> f64| {
                        rows.iter()
                            .zip(&weights)
                            .map(|(r, w)| w * f(r.derivative[p], r.energy))
                            .sum::<f64>()
                    };
                    let mean = moment(|o, _| o.re) / total;
                    let diag = moment(|o, _| o.norm_sqr());
                    let product = moment(|o, e| (o * e).re);
                    for (a, e) in [(means[p], mean), (ho[p], product), (gram[p * np + p], diag)] {
                        // Products include inverse-dependent derivatives and a
                        // parallel reduction, with cancellation in HO.
                        assert!(
                            (a - e).abs() < 2e-10 * (1. + e.abs()),
                            "{name} slot {p}: {a} vs {e}"
                        );
                    }
                }
                Ok(())
            })
            .map_err(|e| e.to_string())?;
            let result = measurement.result(backend, &state)?;
            let actual = Complex64::new(result.energy, result.energy_imag);
            assert!(
                (actual - energy).norm() < 2e-11 * (1. + energy.norm()),
                "{name}: {actual} vs {energy}"
            );
            assert!((result.energy_second_moment - square).abs() < 4e-11 * (1. + square));
        }
        Ok(())
    })
    .unwrap()
}

#[test]
#[ignore = "requires CUDA for 20 measurement windows with and without detached refactors"]
fn resident_reweight_preserves_acceptance_and_rng() {
    let cfg = OptConfig {
        nsteps: 20,
        ..config()
    };
    with_runtime(0, |backend| {
        for name in [
            "L16",
            "hubbard_complex_L16",
            "hubbard_fsz_L16",
            "hubbard_fsz_complex_L16",
        ] {
            let mut run = |enabled| {
                let model = ordinary(name, &cfg, enabled);
                let operators = Operators::prepare(&model)?;
                let mut state = State::prepare_with_derivatives(backend, model, &cfg, false)?;
                state.initialize(backend)?;
                let mut measurement = Measurement::prepare(backend, operators, &state, false)?;
                let before = raw_exec_counters();
                let start = std::time::Instant::now();
                measurement.run(backend, &mut state)?;
                let traffic = raw_exec_counters() - before;
                eprintln!(
                    "{name} reweight={enabled} 20 windows {:?} {traffic:?}",
                    start.elapsed()
                );
                assert_eq!(
                    (
                        traffic.upload_calls,
                        traffic.download_calls,
                        traffic.synchronizations
                    ),
                    (0, 0, 1)
                );
                let result = measurement.result(backend, &state)?;
                let snapshot = state.resident.snapshot(backend)?;
                let accepted = state.resident.accepted(backend)?;
                let next = with_raw_exec(backend, "ordinary.next_tape", |exec| {
                    let mut tape = exec.alloc_bytes(16 * 4)?;
                    state.resident.rng.fill_u32(exec, &mut tape, 16)?;
                    download::<u32>(exec, &tape, 16)
                })
                .map_err(|e| e.to_string())?;
                Ok::<_, String>(((snapshot.ele, snapshot.aw, accepted, next), result.energy))
            };
            let (original, _) = run(false)?;
            let (weighted, energy) = run(true)?;
            let (repeat, repeat_energy) = run(true)?;
            assert_eq!(original, weighted, "{name}");
            assert_eq!(weighted, repeat, "{name}");
            assert!((energy - repeat_energy).abs() < 1e-13 * (1. + energy.abs()));
        }
        Ok(())
    })
    .unwrap()
}
