//! Resident PhysCal with DH2/DH4 against the Rust CPU C-order path (#665).
//!
//! Per-walker Hamiltonian and Green operator values of GPU-sampled
//! configurations are compared with mvmc-core's `calculate_local_energy`,
//! `green_func1` and `green_func2` (C `GreenFunc1`/`GreenFunc2`, including
//! the DH projection ratio of `UpdateProjCnt`). The supplied-tape trajectory
//! uses PhysCal's immediate inverse updates.
use super::*;
use crate::opt::dh_tests::{arrays, input, replay, tape, Cpu};
use mvmc_core::observables::{green_func1, green_func2};
use num_complex::Complex64;
use tenferro_ext::raw_exec::raw_exec_counters;

fn download<T: Copy + Default>(
    backend: &mut CudaEngine,
    buffer: &DeviceBuffer,
    len: usize,
) -> Vec<T> {
    let mut out = vec![T::default(); len];
    with_raw_exec(backend, "dh.physcal.download", |exec| {
        // SAFETY: every caller passes a length within the buffer's allocation.
        unsafe { exec.download(&mut out, exec.ptr(buffer)?) }
    })
    .map_err(|e| e.to_string())
    .unwrap();
    out
}

/// Per-walker operator values `[walker][term]` after one observation.
fn values(backend: &mut CudaEngine, state: &State, measurement: &Measurement) -> Vec<f64> {
    with_raw_exec(backend, "dh.physcal.observe", |exec| {
        measurement.observe(exec, state, 0)
    })
    .map_err(|e| e.to_string())
    .unwrap();
    let error: Vec<i32> = download(backend, &state.resident.error, 1);
    assert_eq!(error, [0], "observation latched a failure");
    let w = state.resident.sampler.geom.walkers;
    download(
        backend,
        &measurement.values,
        w * measurement.operators.terms(),
    )
}

fn assert_values(
    name: &str,
    stage: &str,
    backend: &mut CudaEngine,
    state: &State,
    measurement: &Measurement,
    cpu: &mut Cpu,
) {
    let m = &state.model;
    let g = state.resident.sampler.geom;
    let cfg: Vec<i32> = download(backend, &state.resident.sampler.ele, g.walkers * g.n);
    let aw: Vec<i32> = download(backend, &state.resident.sampler.aw, g.walkers);
    let values = values(backend, state, measurement);
    let ops = &measurement.operators;
    let terms = ops.terms();
    let data = &m.data;
    let (mut worst, mut normalized) = (0f64, 0f64);
    for w in 0..g.walkers {
        let walker = &cfg[w * g.n..(w + 1) * g.n];
        let e = cpu.evaluate(walker);
        let (idx, ele_cfg, num) = arrays(walker, m.ns, m.ne);
        let z = Complex64::new(e.ip, 0.);
        let v = &values[w * terms..(w + 1) * terms];
        let energy: f64 = (0..ops.n_energy).map(|t| m.energies[t] * v[t]).sum();
        let mut expected = vec![e.energy];
        let mut actual = vec![energy];
        let mut scale = vec![(0..ops.n_energy)
            .map(|t| (m.energies[t] * v[t]).abs())
            .sum::<f64>()];
        let state = &cpu.state;
        for (k, t) in data.green_one_terms.iter().enumerate() {
            let x = green_func1(
                t.site1 as usize,
                t.site2 as usize,
                t.spin1.as_code(),
                t.spin2.as_code(),
                z,
                &cpu.data,
                state,
                &idx,
                &ele_cfg,
                &num,
                &e.counts,
            );
            expected.push(x.re);
            actual.push(v[ops.n_energy + k]);
            scale.push(x.re.abs());
        }
        for (k, t) in data.green_two_terms.iter().enumerate() {
            let x = green_func2(
                t.site1 as usize,
                t.site2 as usize,
                t.site3 as usize,
                t.site4 as usize,
                t.spin1.as_code(),
                t.spin3.as_code(),
                z,
                &cpu.data,
                state,
                &idx,
                &ele_cfg,
                &num,
                &e.counts,
            );
            expected.push(x.re);
            actual.push(v[ops.n_energy + ops.n_one + k]);
            scale.push(x.re.abs());
        }
        // The Opt stage bound (dh_tests::assert_stage): the device inverse
        // carries ~n eps kappa_F forward error per update since its refactor.
        let budget = 16.0 * (aw[w] + 1) as f64 * g.n as f64 * f64::EPSILON * e.kappa;
        for (row, ((&a, &b), &s)) in actual.iter().zip(&expected).zip(&scale).enumerate() {
            let d = (a - b).abs();
            assert!(
                d <= 1e-13 + budget * s,
                "{name} {stage} walker {w} row {row}: {a} vs {b}"
            );
            worst = worst.max(d);
            if s > 0. {
                normalized = normalized.max(d / (budget * s / 16.0));
            }
        }
    }
    println!(
        "{name} {stage}: max abs diff={worst:e}; normalized by (aw+1) n eps kappa_F \
         scale={normalized:.3} (bound 16)"
    );
}

fn assert_physcal(name: &str) {
    assert_physcal_input(name, &input(name));
}

fn assert_physcal_input(name: &str, path: &std::path::Path) {
    let walkers = 8;
    with_runtime(0, |backend| {
        let probe = Model::prepare_physcal(path, &OptConfig::default(), None)?;
        let steps = 8 * probe.ns.min(16);
        let sampling = OptConfig {
            walkers: Some(walkers),
            nsteps: 1,
            warmup: Some(0),
            interval: Some(steps),
            seed: Some(79),
            initial_def: InitialDef::None,
            ..Default::default()
        };
        let model = Model::prepare_physcal(path, &sampling, None)?;
        assert!(model.n2 + model.n4 > 0);
        let mut cpu = Cpu::new(&model, &model.parameters);
        let operators = Operators::prepare(&model)?;
        let mut state = State::prepare_with_derivatives(backend, model, &sampling, false)?;
        state.resident.delayed_updates = false;
        state.initialize(backend)?;
        let measurement = Measurement::prepare(backend, operators, &state, false)?;
        let initial = state.resident.snapshot(backend)?.ele;
        assert_values(name, "initial", backend, &state, &measurement, &mut cpu);
        let tape = tape(walkers, steps);
        state.resident.advance_with_tape(backend, &tape)?;
        let last = state.resident.snapshot(backend)?.ele;
        let accepted = state.resident.accepted(backend)?;
        let (cfg, host_accepted, margin) =
            replay(&mut cpu, &state.model, &initial, &tape, walkers, steps);
        assert_eq!(last, cfg, "{name}: supplied-tape configurations");
        assert_eq!(accepted, host_accepted, "{name}: acceptance counts");
        println!("{name}: PhysCal accepted {accepted:?}, smallest decision margin {margin:e}");
        assert_values(name, "final", backend, &state, &measurement, &mut cpu);
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA; DH2+DH4 L16 PhysCal operator values against the CPU C-order path"]
fn resident_physcal_dh_l16_matches_cpu_c_order() {
    assert_physcal("hubbard_dh_L16");
}

#[test]
#[ignore = "requires CUDA; DH2+DH4 L128 PhysCal operator values against the CPU C-order path"]
fn resident_physcal_dh_l128_matches_cpu_c_order() {
    assert_physcal("hubbard_dh_L128");
}

#[test]
#[ignore = "requires CUDA; 20-window DH PhysCal repeatability and residency"]
fn resident_physcal_dh_repeats_twenty_windows() {
    for name in ["hubbard_dh_L16", "hubbard_dh_L128"] {
        repeat_windows(name, &input(name));
    }
}

#[test]
#[ignore = "requires CUDA"]
fn spinjastrow_repeats_twenty_resident_windows() {
    let name = "hubbard_dh_L16";
    crate::opt::scope_tests::with_spinjastrow(&input(name), |path| repeat_windows(name, path));
}

fn repeat_windows(name: &str, path: &std::path::Path) {
    let config = PhysCalConfig {
        walkers: Some(64),
        nsamples: Some(20),
        warmup: Some(128),
        interval: Some(128),
        seed: Some(79),
        initial_def: InitialDef::None,
        ..Default::default()
    };
    let start = std::time::Instant::now();
    let first = run_gpu_phys_cal_from_namelist(path, config.clone()).unwrap();
    let first_seconds = start.elapsed().as_secs_f64();
    run_gpu_phys_cal_from_namelist(
        path,
        PhysCalConfig {
            seed: Some(23),
            nsamples: Some(1),
            ..config.clone()
        },
    )
    .unwrap();
    let start = std::time::Instant::now();
    let second = run_gpu_phys_cal_from_namelist(path, config.clone()).unwrap();
    let second_seconds = start.elapsed().as_secs_f64();
    let all = |r: &PhysCalResult| -> Vec<f64> {
        std::iter::once(r.energy)
            .chain(r.green_one.iter().copied())
            .chain(r.green_two.iter().copied())
            .collect()
    };
    for (a, b) in all(&first).iter().zip(all(&second)) {
        // Same implementation, input and seed: repeatability is exact.
        assert!(a.is_finite() && (a - b).abs() <= 1e-12 * a.abs().max(1.0));
    }
    let sampling = OptConfig {
        walkers: config.walkers,
        nsteps: 20,
        warmup: config.warmup,
        interval: config.interval,
        seed: config.seed,
        initial_def: InitialDef::None,
        ..Default::default()
    };
    let (traffic, seconds) = with_runtime(0, |backend| {
        let model = Model::prepare_physcal(path, &sampling, None)?;
        let operators = Operators::prepare(&model)?;
        let mut state = State::prepare_with_derivatives(backend, model, &sampling, false)?;
        state.resident.delayed_updates = false;
        state.initialize(backend)?;
        let mut measurement = Measurement::prepare(backend, operators, &state, false)?;
        let before = raw_exec_counters();
        let start = std::time::Instant::now();
        measurement.run(backend, &mut state)?;
        let seconds = start.elapsed().as_secs_f64();
        let traffic = raw_exec_counters() - before;
        let result = measurement.result(backend, &state)?;
        assert!((result.energy - first.energy).abs() <= 1e-12 * first.energy.abs());
        Ok((traffic, seconds))
    })
    .unwrap();
    assert_eq!(
        (
            traffic.upload_calls,
            traffic.download_calls,
            traffic.synchronizations
        ),
        (0, 0, 1)
    );
    println!(
        "{name}: PhysCal e2e first={first_seconds:.3}s warm={second_seconds:.3}s \
             run={seconds:.3}s traffic={traffic:?} energy={:.9}",
        first.energy
    );
}

#[test]
#[ignore = "requires CUDA"]
fn spinjastrow_matches_cpu_with_supplied_tape() {
    let name = "hubbard_dh_L16";
    crate::opt::scope_tests::with_spinjastrow(&input(name), |path| {
        assert_physcal_input(name, path);
    });
}
