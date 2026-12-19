//! C mVMC 1.5.0 normal-orbital BackFlow first-step samples (#1015).
use super::*;
use crate::opt::complex_tests::Cpu as ComplexCpu;

pub(super) fn fixture(complex: bool) -> (PathBuf, PathBuf, &'static str, Vec<i32>) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_805");
    let suffix = if complex { "_complex" } else { "" };
    let path = root.join(format!("inputs/namelist_ls{suffix}.def"));
    let dir = root.join(format!("expected_ls{suffix}"));
    let params = if complex { "complex.dat" } else { "init.dat" };
    let saved = fs::read_to_string(dir.join("state.txt")).unwrap();
    let ele: Vec<i32> = saved
        .lines()
        .find_map(|line| line.strip_prefix("ele_idx "))
        .unwrap()
        .split_whitespace()
        .map(|n| n.parse().unwrap())
        .collect();
    assert_eq!(ele.len(), 64 * 4);
    (path, dir, params, ele)
}

#[test]
#[ignore = "requires CUDA for real diagnostic and complex reweighted BackFlow"]
fn lanczos_backflow_normal_replays_c_samples() {
    with_runtime(0, |backend| {
        for complex in [false, true] {
            let (path, dir, params, ele) = fixture(complex);
            for w in [64, 4] {
                let (state, mut m) = corrected::prepare(backend, &path, params, w, 64 / w)?;
                assert!(state.model.data.backflow.is_some() && !state.model.fsz);
                assert_eq!(state.buffers.reweight.is_some(), complex);
                assert!(!state.model.repair.enabled);
                assert!(state.model.repair.logging);
                let ls = m.lanczos.as_mut().unwrap();
                assert!(ls.tile > 13);
                ls.tile = 13;
                fsz_reject::replay(backend, &state, &m, &ele);
                let result = m.result(backend, &state)?;
                let drift = result.backflow_drift.unwrap();
                assert_eq!((drift.samples, drift.nonfinite), (64, 0));
                assert_eq!((drift.gt1e6, drift.gt1e3, drift.gt1), (0, 0, 0));
                assert_eq!((drift.rebuild_rejects, drift.nonfinite_rejects), (0, 0));
                // The replay rebuilds the saved amplitude, so only the
                // four-site Pfaffian and log rounding budget applies.
                assert!(drift.max_abs_drift.abs() <= 1e-13);
                fsz::check(result, &dir);
            }
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for unequal BackFlow weights across windows"]
fn lanczos_backflow_nonunit_weights_preserve_c_block_sums() {
    let (path, dir, params, mut ele) = fixture(true);
    // In the first eight-row support block, replace A,B,B by A,A,B with
    // weights 1/2,1/2,2. This preserves the independent C sums of every
    // observable and block but changes the first two window totals to 1,3.
    assert_ne!(ele[..4], ele[4..8]);
    assert_eq!(ele[4..8], ele[8..12]);
    ele.copy_within(0..4, 4);
    with_runtime(0, |backend| {
        let (state, m) = corrected::prepare(backend, &path, params, 2, 32)?;
        let mut cpu = ComplexCpu::new(&state.model, &state.model.parameters);
        let sampler = &state.resident.sampler;
        for (window, pair) in ele.as_chunks::<8>().0.iter().enumerate() {
            let logs: Vec<_> = pair
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .map(|(i, cfg)| {
                    let weight: f64 = match 2 * window + i {
                        0 | 1 => 0.5,
                        2 => 2.,
                        _ => 1.,
                    };
                    cpu.factor(&cfg.map(i64::from)).norm().ln() - 0.5 * weight.ln()
                })
                .collect();
            with_raw_exec(backend, "bf.reweight.inject", |exec| {
                let module = crate::load_module(exec, SOURCE, KERNELS)?;
                // SAFETY: two complete electron rows and one sampled log per walker.
                unsafe {
                    exec.upload(exec.ptr(&sampler.ele)?, pair)?;
                }
                state.counts(exec, &module)?;
                state.rebuild_all(exec, &module)?;
                unsafe {
                    exec.upload(exec.ptr(&sampler.logip)?, &logs)?;
                }
                Ok(())
            })
            .unwrap();
            let before = raw_exec_counters();
            with_raw_exec(backend, "bf.reweight.measure", |exec| {
                m.observe(exec, &state, window)
            })
            .unwrap();
            corrected::resident_only(raw_exec_counters() - before);
        }
        // 61 unit weights plus 1/4 + 1/4 + 4 in the sum of squares.
        let result = m.result(backend, &state)?;
        let drift = result.backflow_drift.unwrap();
        assert_eq!((drift.samples, drift.nonfinite), (64, 0));
        assert_eq!((drift.gt1e6, drift.gt1e3, drift.gt1), (3, 3, 0));
        // The three changed weights have identical absolute log drift.
        assert!((drift.max_abs_drift - std::f64::consts::LN_2).abs() <= 1e-13);
        fsz::check_with_ess(result, &dir, Some(64. * 64. / 65.5));
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for fixed-weight BackFlow drift before rebuild"]
fn lanczos_backflow_drift_uses_sampled_logs_without_reweighting() {
    let (path, dir, params, ele) = fixture(false);
    with_runtime(0, |backend| {
        let (state, m) = corrected::prepare(backend, &path, params, 64, 1)?;
        assert!(state.buffers.reweight.is_none());
        let mut cpu = ComplexCpu::new(&state.model, &state.model.parameters);
        // Place one drift in each distinct threshold range. A nonfinite
        // saved log counts separately and cannot affect unit-weight means.
        let shifts = [1e-4, 0.1, 2., f64::NAN];
        let logs: Vec<_> = ele
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .map(|(k, cfg)| {
                cpu.factor(&cfg.map(i64::from)).norm().ln()
                    - 0.5 * shifts.get(k).copied().unwrap_or_default()
            })
            .collect();
        let sampler = &state.resident.sampler;
        with_raw_exec(backend, "bf.drift.inject", |exec| {
            let module = crate::load_module(exec, SOURCE, KERNELS)?;
            // SAFETY: one complete configuration and log per walker.
            unsafe {
                exec.upload(exec.ptr(&sampler.ele)?, &ele)?;
            }
            state.counts(exec, &module)?;
            state.rebuild_all(exec, &module)?;
            unsafe { exec.upload(exec.ptr(&sampler.logip)?, &logs) }
        })
        .unwrap();
        let before = raw_exec_counters();
        with_raw_exec(backend, "bf.drift.measure", |exec| {
            m.observe(exec, &state, 0)
        })
        .unwrap();
        let traffic = raw_exec_counters() - before;
        assert_eq!(
            (
                traffic.upload_calls,
                traffic.download_calls,
                traffic.synchronizations
            ),
            (0, 0, 1)
        );
        let result = m.result(backend, &state)?;
        let drift = result.backflow_drift.unwrap();
        assert_eq!((drift.samples, drift.nonfinite), (64, 1));
        assert_eq!((drift.gt1e6, drift.gt1e3, drift.gt1), (3, 2, 1));
        assert!((drift.max_abs_drift - 2.).abs() <= 1e-13);
        fsz::check(result, &dir);
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for BackFlow bin rejection"]
fn lanczos_backflow_normal_stops_before_reporting_above_one_percent() {
    with_runtime(0, |backend| {
        for complex in [false, true] {
            let (path, dir, params, ele) = fixture(complex);
            let (state, mut m) = corrected::prepare(backend, &path, params, 4, 16)?;
            m.lanczos.as_mut().unwrap().inject_fsz_nonfinite = Some(37);
            fsz_reject::replay(backend, &state, &m, &ele);
            let mut summary = None;
            let error = m
                .result_with_diagnostics(
                    backend,
                    &state,
                    |_, _, _| {
                        panic!(
                            "invalid BackFlow bin emitted a support report for {}",
                            dir.display()
                        )
                    },
                    |d| summary = Some(d),
                    |_| panic!("unexpected alpha failure"),
                )
                .unwrap_err();
            let DriftReport::Backflow(drift) = summary.unwrap() else {
                panic!("expected BackFlow drift")
            };
            // The failure is in H², not in the saved or measured amplitude.
            assert_eq!((drift.samples, drift.nonfinite), (64, 0));
            assert_eq!((drift.rebuild_rejects, drift.nonfinite_rejects), (0, 1));
            assert!(
                error.contains("BackFlow Lanczos rejected 1/64 samples (>1%)"),
                "{error}"
            );
        }
        Ok(())
    })
    .unwrap();
}

// The native XORWOW run fails strict support although the saved C/SFMT
// sample passes. Check the packets and reconstruct H² from CPU energies of
// the moved configurations, independently of the tiled CUDA products.
#[test]
#[ignore = "requires CUDA for the BackFlow strict support stop"]
fn lanczos_backflow_strict_stop_matches_cpu_packet_replay() {
    use crate::opt::complex_tests::{complex, replay};
    use mvmc_core::observables::calculate_hamiltonian_diagonal;
    let (path, _, params, _) = fixture(true);
    with_runtime(0, |backend| {
        let config = OptConfig {
            nsteps: 1,
            ..Default::default()
        };
        let prepare = |backend: &mut CudaEngine| -> Result<State, String> {
            let model = Model::prepare_physcal(&path, &config, Some(&path.with_file_name(params)))?;
            let mut state = State::prepare_with_derivatives(backend, model, &config, false)?;
            state.resident.delayed_updates = false;
            state.initialize(backend)?;
            Ok(state)
        };
        let mut live = prepare(backend)?;
        let mut source = prepare(backend)?;
        let mut cpu = ComplexCpu::new(&live.model, &live.model.parameters);
        let mut plain = ComplexCpu::real_weights(&live.model, &live.model.parameters);
        let mut cfg = source.resident.snapshot(backend)?.ele;
        let w = cfg.len() / 4;
        assert_eq!((w, live.model.nproj), (64, 0));
        let m = Measurement::prepare(backend, Operators::prepare(&live.model)?, &live, false)?;
        let mut saved = Vec::new();
        for hops in [live.warmup, live.interval] {
            let tape = sector_tape::draw(backend, &mut source, w * hops * 5);
            let r = replay(&mut cpu, &mut plain, &live.model, &cfg, &tape, w, hops);
            assert!(r.margin > 1e-10);
            with_raw_exec(backend, "bf.packet", |exec| {
                live.resident.enqueue_random(exec, hops)
            })
            .unwrap();
            let snapshot = live.resident.snapshot(backend)?;
            assert_eq!(snapshot.ele, r.cfg);
            saved = snapshot.logip;
            assert_eq!(live.resident.accepted(backend)?, r.accepted);
            cfg = r.cfg;
        }
        let mut cpu_drift =
            mvmc_core::sampling::repair::SamplerRepair::new(live.model.repair, live.model.nq)
                .unwrap();
        with_raw_exec(backend, "bf.strict", |exec| m.observe(exec, &live, 0)).unwrap();
        assert_eq!(
            sector_tape::draw(backend, &mut live, 64),
            sector_tape::draw(backend, &mut source, 64)
        );
        let powers = complex(
            &with_raw_exec(backend, "bf.powers", |exec| {
                download::<f64>(exec, &m.lanczos.as_ref().unwrap().powers, 4 * w)
            })
            .unwrap(),
        );
        let mut rows = Vec::new();
        for (k, row) in cfg.as_chunks::<4>().0.iter().enumerate() {
            let base = cpu.evaluate(row);
            // This model has no projection parameters. Compare the packet
            // replay's CPU amplitude with the pre-measurement GPU log.
            cpu_drift.measure(base.ip.norm().ln(), 0., 2. * saved[k]);
            let (_, _, num) = arrays(row, 4, 2);
            let mut h2 = base.energy * calculate_hamiltonian_diagonal(&num, &cpu.data);
            for t in &live.model.data.transfer_terms {
                let mut moved = *row;
                let s = 2 * t.spin1.as_code() as usize;
                let sites = &mut moved[s..s + 2];
                if sites.contains(&(t.site1 as i32)) {
                    continue;
                }
                if let Some(src) = sites.iter_mut().find(|x| **x == t.site2 as i32) {
                    *src = t.site1 as i32;
                    let next = cpu.evaluate(&moved);
                    h2 -= t.value * next.energy * (next.ip / base.ip).conj();
                }
            }
            for (a, b) in [(powers[2 * k], base.energy), (powers[2 * k + 1], h2)] {
                // Same four-site contraction budget as the C sample replay.
                assert!(
                    (a - b).norm() <= 5e-11 * (1. + b.norm()),
                    "walker {k}: {a} vs {b}"
                );
            }
            rows.push(
                record_support_sample_complex(
                    &[Complex64::ONE, base.energy, h2, Complex64::ZERO],
                    1.,
                )
                .unwrap(),
            );
        }
        let support = analyze_support(&rows, false);
        assert_eq!(support.status, SupportStatus::Mismatch);
        let mut summary = None;
        let error = m
            .result_with_diagnostics(
                backend,
                &live,
                |_, text, _| {
                    let fields: Vec<_> = text.lines().last().unwrap().split_whitespace().collect();
                    let score = fields[12].parse::<f64>().unwrap();
                    assert!((score - support.score2).abs() < 5e-11);
                    Ok(())
                },
                |d| summary = Some(d),
                |_| panic!("unexpected alpha failure"),
            )
            .unwrap_err();
        let DriftReport::Backflow(drift) = summary.unwrap() else {
            panic!("expected BackFlow drift")
        };
        let q = cpu_drift.bin_counts();
        assert_eq!((drift.samples, drift.nonfinite), (q.samples, q.nonfinite));
        assert_eq!(
            (drift.gt1e6, drift.gt1e3, drift.gt1),
            (q.gt1e6, q.gt1e3, q.gt1)
        );
        assert!((drift.max_abs_drift - q.max_abs_drift).abs() <= 1e-13);
        assert_eq!((drift.rebuild_rejects, drift.nonfinite_rejects), (0, 0));
        assert!(error.contains("support mismatch"), "{error}");
        Ok(())
    })
    .unwrap();
}
