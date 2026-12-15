//! Resident PhysCal with complex normal orbitals against the Rust CPU C-order
//! complex path (#678, #572 milestone 6).
//!
//! Per-walker Hamiltonian and Green operator values of GPU-sampled
//! configurations are compared with mvmc-core's complex
//! `calculate_local_energy`, `green_func1` and `green_func2` (C calham.c,
//! locgrn.c, which return `conj(<x|O|psi>/<x|psi>)`) and C calgrn.c's
//! factored TwoBodyGEx product `G1[idx0] * conj(G1[idx1])`. The supplied-tape
//! trajectory is the complex Opt replay; complex PhysCal and Opt both use
//! immediate C rank-two updates.
use super::*;
use crate::opt::complex_tests::{budget, complex, input, rbm_input, replay, Cpu};
use crate::opt::dh_tests::{arrays, tape};
use mvmc_core::observables::{green_func1, green_func2};
use num_complex::Complex64;
use tenferro_ext::raw_exec::raw_exec_counters;

fn download<T: Copy + Default>(
    backend: &mut CudaEngine,
    buffer: &DeviceBuffer,
    len: usize,
) -> Vec<T> {
    let mut out = vec![T::default(); len];
    with_raw_exec(backend, "complex.physcal.download", |exec| {
        // SAFETY: every caller passes a length within the buffer's allocation.
        unsafe { exec.download(&mut out, exec.ptr(buffer)?) }
    })
    .map_err(|e| e.to_string())
    .unwrap();
    out
}

/// CPU rows of one walker: energy, OneBodyG, TwoBodyG, TwoBodyGEx, plus the
/// magnitude scale of each row and the Frobenius condition number.
fn cpu_rows(cpu: &mut Cpu, model: &Model, walker: &[i32]) -> (Vec<Complex64>, f64) {
    let e = cpu.evaluate(walker);
    let (idx, ele_cfg, num) = arrays(walker, model.ns, model.ne);
    let data = &model.data;
    let one = |cpu: &Cpu, i: i64, j: i64, s: u8| {
        green_func1(
            i as usize, j as usize, s, s, e.ip, &cpu.data, &cpu.state, &idx, &ele_cfg, &num,
            &e.counts,
        )
    };
    let mut rows = vec![e.energy];
    for t in &data.green_one_terms {
        rows.push(one(cpu, t.site1, t.site2, t.spin1.as_code()));
    }
    for t in &data.green_two_terms {
        rows.push(green_func2(
            t.site1 as usize,
            t.site2 as usize,
            t.site3 as usize,
            t.site4 as usize,
            t.spin1.as_code(),
            t.spin3.as_code(),
            e.ip,
            &cpu.data,
            &cpu.state,
            &idx,
            &ele_cfg,
            &num,
            &e.counts,
        ));
    }
    for t in &data.green_two_ex_terms {
        let a = one(cpu, t.site1, t.site2, t.spin1.as_code());
        let b = one(cpu, t.site3, t.site4, t.spin3.as_code());
        rows.push(a * b.conj());
    }
    (rows, e.kappa)
}

/// Device rows of one walker from its operator values, with the magnitude
/// scale of each row (sum |c_t v_t| for the energy; |a||b| for GEx).
fn gpu_rows(model: &Model, ops: &Operators, v: &[Complex64]) -> (Vec<Complex64>, Vec<f64>) {
    let coefficients = complex(&model.energies);
    let mut rows = vec![(0..ops.n_energy)
        .map(|t| coefficients[t] * v[t])
        .sum::<Complex64>()];
    let mut scale = vec![(0..ops.n_energy)
        .map(|t| (coefficients[t] * v[t]).norm())
        .sum::<f64>()];
    for k in 0..ops.n_one + ops.n_two {
        rows.push(v[ops.n_energy + k]);
        scale.push(v[ops.n_energy + k].norm());
    }
    for k in 0..ops.n_ex {
        let first = ops.n_energy + ops.n_one + ops.n_two + 2 * k;
        rows.push(v[first] * v[first + 1].conj());
        // Each factor carries the budget, so the product carries twice it.
        scale.push(2.0 * v[first].norm() * v[first + 1].norm());
    }
    (rows, scale)
}

/// CPU C-order complex PhysCal rows of one walker and its condition number:
/// the normal complex path ([`Cpu`]) or complex FSZ (`fsz_complex_tests`).
pub(crate) trait ComplexRows {
    fn rows(&mut self, model: &Model, walker: &[i32]) -> (Vec<Complex64>, f64);
}

impl ComplexRows for Cpu {
    fn rows(&mut self, model: &Model, walker: &[i32]) -> (Vec<Complex64>, f64) {
        cpu_rows(self, model, walker)
    }
}

pub(crate) fn assert_values(
    name: &str,
    stage: &str,
    backend: &mut CudaEngine,
    state: &State,
    measurement: &Measurement,
    cpu: &mut impl ComplexRows,
) {
    let m = &state.model;
    let g = state.resident.sampler.geom;
    let ops = &measurement.operators;
    let cfg: Vec<i32> = download(backend, &state.resident.sampler.ele, g.walkers * g.n);
    let aw: Vec<i32> = download(backend, &state.resident.sampler.aw, g.walkers);
    let rows = ops.rows();
    let before = complex(&download::<f64>(backend, &measurement.means, 2 * rows));
    with_raw_exec(backend, "complex.physcal.observe", |exec| {
        measurement.observe(exec, state, 0)
    })
    .map_err(|e| e.to_string())
    .unwrap();
    let error: Vec<i32> = download(backend, &state.resident.error, 1);
    assert_eq!(error, [0], "observation latched a failure");
    let terms = ops.terms();
    let values = complex(&download::<f64>(
        backend,
        &measurement.values,
        2 * g.walkers * terms,
    ));
    let after = complex(&download::<f64>(backend, &measurement.means, 2 * rows));
    let (mut worst, mut normalized, mut imag) = (0f64, 0f64, 0f64);
    let mut window = vec![Complex64::new(0., 0.); rows];
    let mut window_scale = vec![0f64; rows];
    for w in 0..g.walkers {
        let walker = &cfg[w * g.n..(w + 1) * g.n];
        let (expected, kappa) = cpu.rows(m, walker);
        let (actual, scale) = gpu_rows(m, ops, &values[w * terms..(w + 1) * terms]);
        // The Opt stage bound (#656 interval bound, see opt::complex_tests).
        let budget = budget(aw[w], g.n, kappa);
        for (row, ((&a, &b), &s)) in actual.iter().zip(&expected).zip(&scale).enumerate() {
            let d = (a - b).norm();
            assert!(
                d <= 1e-13 + budget * s,
                "{name} {stage} walker {w} row {row}: {a} vs {b}"
            );
            worst = worst.max(d);
            if s > 0. {
                normalized = normalized.max(d / (budget * s / 16.0));
            }
            if row > 0 {
                imag = imag.max(b.im.abs());
            }
            window[row] += a;
            window_scale[row] += a.norm();
        }
    }
    // physcal_reduce_c: the window mean of the same device rows, summed in a
    // warp tree instead of the host's order (<= W eps of the magnitude sum).
    for row in 0..rows {
        let mean = window[row] / g.walkers as f64;
        let d = (after[row] - before[row] - mean).norm();
        let bound = 1e-15 + 4.0 * g.walkers as f64 * f64::EPSILON * window_scale[row];
        assert!(
            d <= bound,
            "{name} {stage}: reduced row {row} {} vs {mean}",
            after[row] - before[row]
        );
    }
    assert!(
        m.data.backflow.is_some() || imag > 1e-3,
        "{name} {stage}: Green functions must be complex ({imag:e})"
    );
    println!(
        "{name} {stage}: max abs diff={worst:e}; max |Im G|={imag:.3e}; normalized by \
         (aw+1) n eps kappa_F scale={normalized:.3} (bound 16)"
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
        assert!(model.complex && !model.data.green_two_ex_terms.is_empty());
        let mut cpu = Cpu::new(&model, &model.parameters);
        let mut plain = Cpu::real_weights(&model, &model.parameters);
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
        let host = replay(
            &mut cpu,
            &mut plain,
            &state.model,
            &initial,
            &tape,
            walkers,
            steps,
        );
        assert_eq!(last, host.cfg, "{name}: supplied-tape configurations");
        assert_eq!(accepted, host.accepted, "{name}: acceptance counts");
        assert!(
            host.flips > 0,
            "{name}: Im QPFullWeight changed no decision"
        );
        println!(
            "{name}: PhysCal accepted {accepted:?}, {} decisions changed by Im QPFullWeight, \
             smallest decision margin {:e}",
            host.flips, host.margin
        );
        assert_values(name, "final", backend, &state, &measurement, &mut cpu);
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for complex RBM PhysCal operator values and taped exchanges"]
fn resident_physcal_complex_rbm_matches_cpu_c_order() {
    let path = rbm_input("complex-rbm-physcal");
    assert_physcal_input("complex-rbm-L16", &path);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for complex RBM full Pfaffian and N-body Green ratios"]
fn resident_physcal_complex_rbm_full_endpoints() {
    use mvmc_core::sampling::projection::log_proj_ratio;
    use mvmc_core::sampling::rbm::{log_rbm_ratio, make_rbm_cnt, RbmConfig};

    let path = rbm_input("complex-rbm-endpoints");
    with_runtime(0, |backend| {
        let config = OptConfig {
            walkers: Some(1),
            nsteps: 1,
            seed: Some(79),
            ..Default::default()
        };
        let model = Model::prepare_physcal(&path, &config, None)?;
        let mut cpu = Cpu::new(&model, &model.parameters);
        let mut state = State::prepare_with_derivatives(backend, model, &config, false)?;
        state.initialize(backend)?;
        let cfg = state.resident.snapshot(backend)?.ele;
        let m = &state.model;
        let old = cpu.evaluate(&cfg);
        let rbm = RbmConfig::from(&m.data);
        let fields = |cfg: &[i32]| make_rbm_cnt(&arrays(cfg, m.ns, m.ne).2, &rbm);
        let original = fields(&cfg);
        // Distinct occupied sources and vacant destinations ensure every
        // prefix is allowed. No GreenFuncN reduction to a lower order.
        let mut moved = cfg.clone();
        let mut factors = vec![];
        let mut expected = vec![];
        let mut holes = (0..m.ns).filter(|&r| !cfg[..m.ne].contains(&(r as i32)));
        for i in 0..3 {
            let dst = holes.next().unwrap();
            factors.push([dst, 0, cfg[i] as usize, 0]);
            moved[i] = dst as i32;
            let new = cpu.evaluate(&moved);
            let log = log_rbm_ratio(&fields(&moved), &original, &rbm);
            assert!(log.im.sin().abs() > 1e-4);
            let proj = log_proj_ratio(&new.counts, &old.counts, &m.data).exp();
            let ratio = (log.exp() * proj * new.ip / old.ip).conj();
            // Full refactors incur roundoff at both endpoints.
            expected.push((ratio, budget(0, cfg.len(), old.kappa + new.kappa)));
        }
        let mut ops = vec![moved[0], cfg[0], 0, 0, 0, 0, 1];
        ops.extend([moved[0], cfg[0], 0, moved[1], cfg[1], 0, 2]);
        let mut payload = vec![];
        crate::opt::model::append_nbody(&mut ops, &mut payload, m.ns, &factors)?;
        ops.extend(payload);
        let mut actual = [0.0; 6];
        with_raw_exec(backend, "complex.rbm.endpoints", |exec| {
            let module = crate::load_module(exec, SOURCE, KERNELS)?;
            state.prepare_observation(exec, &module, false)?;
            let mask = state.buffers.ratio_planes.as_ref().unwrap();
            let operators = upload(exec, &ops)?;
            let values = exec.alloc_f64(actual.len())?;
            // SAFETY: one walker with nq i32 flags and three complex results.
            // Force full Pfaffians for the two shorter operators as well.
            unsafe { exec.zero_bytes(exec.ptr(mask)?, 4 * m.nq)? };
            state.energy_fallback(exec, &module, &values, &operators, 3, true)?;
            unsafe { exec.download(&mut actual, exec.ptr(&values)?) }
        })
        .map_err(|e| e.to_string())?;
        for (got, (want, tol)) in complex(&actual).into_iter().zip(expected) {
            assert!(
                (got - want).norm() <= 1e-13 + tol * want.norm(),
                "{got} vs {want}"
            );
        }
        Ok(())
    })
    .unwrap();
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA; complex L16 PhysCal operator values against the CPU C-order path"]
fn resident_physcal_complex_l16_matches_cpu_c_order() {
    assert_physcal("hubbard_complex_L16");
}

#[test]
#[ignore = "requires CUDA; complex L128 PhysCal operator values against the CPU C-order path"]
fn resident_physcal_complex_l128_matches_cpu_c_order() {
    assert_physcal("hubbard_complex_L128");
}

#[test]
#[ignore = "requires CUDA; 20-window complex PhysCal repeatability and residency"]
fn resident_physcal_complex_repeats_twenty_windows() {
    let rbm = rbm_input("complex-rbm-physcal-repeat");
    for (name, path) in [
        ("complex-rbm-L16", rbm.clone()),
        ("hubbard_complex_L16", input("hubbard_complex_L16")),
        ("hubbard_complex_L128", input("hubbard_complex_L128")),
    ] {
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
        let first = run_gpu_phys_cal_from_namelist(&path, config.clone()).unwrap();
        let first_seconds = start.elapsed().as_secs_f64();
        run_gpu_phys_cal_from_namelist(
            &path,
            PhysCalConfig {
                seed: Some(23),
                nsamples: Some(1),
                ..config.clone()
            },
        )
        .unwrap();
        let start = std::time::Instant::now();
        let second = run_gpu_phys_cal_from_namelist(&path, config.clone()).unwrap();
        let second_seconds = start.elapsed().as_secs_f64();
        let all = |r: &PhysCalResult| -> Vec<f64> {
            [r.energy, r.energy_imag]
                .into_iter()
                .chain(r.green_one.iter().copied())
                .chain(r.green_two.iter().copied())
                .chain(r.green_two_ex.iter().copied())
                .chain(r.green_one_imag.iter().copied())
                .chain(r.green_two_imag.iter().copied())
                .chain(r.green_two_ex_imag.iter().copied())
                .collect()
        };
        for (a, b) in all(&first).iter().zip(all(&second)) {
            // Same implementation, input and seed: repeatability is exact.
            assert!(a.is_finite() && (a - b).abs() <= 1e-12 * a.abs().max(1.0));
        }
        assert!(first.green_one_imag.iter().any(|&x| x != 0.0));
        assert_eq!(first.green_two_ex.len(), first.green_two_ex_imag.len());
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
            let model = Model::prepare_physcal(&path, &sampling, None)?;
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
             run={seconds:.3}s traffic={traffic:?} energy={:.9}{:+.9}i",
            first.energy, first.energy_imag
        );
    }
    std::fs::remove_dir_all(rbm.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA; BackFlow PhysCal Green operators and whole-run repeatability"]
fn resident_backflow_physcal_green_matches_cpu() {
    use crate::opt::fsz_complex_tests::ComplexFszCpu;

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let sampling = OptConfig {
        walkers: Some(12),
        warmup: Some(0),
        interval: Some(32),
        seed: Some(79),
        initial_def: InitialDef::None,
        nsteps: 1,
        ..Default::default()
    };
    let path = fixture.join("backflow_805/inputs/namelist_ap_complex.def");
    let fsz = fixture.join("backflow_fsz_809/namelist_complex_free_phys.def");
    with_runtime(0, |backend| {
        let model =
            Model::prepare_physcal(&path, &sampling, Some(&path.with_file_name("complex.dat")))?;
        let operators = Operators::prepare(&model)?;
        let mut cpu = Cpu::new(&model, &model.parameters);
        let mut state = State::prepare_with_derivatives(backend, model, &sampling, false)?;
        state.initialize(backend)?;
        let measurement = Measurement::prepare(backend, operators, &state, false)?;
        assert_values(
            "BackFlow AP",
            "initial",
            backend,
            &state,
            &measurement,
            &mut cpu,
        );
        let model = Model::prepare_physcal(
            &fsz,
            &sampling,
            Some(&fsz.with_file_name("initial_complex.dat")),
        )?;
        let operators = Operators::prepare(&model)?;
        let mut cpu = ComplexFszCpu::new(&model, &model.parameters);
        let mut state = State::prepare_with_derivatives(backend, model, &sampling, false)?;
        state.initialize(backend)?;
        let measurement = Measurement::prepare(backend, operators, &state, false)?;
        assert_values(
            "BackFlow FSZ",
            "initial",
            backend,
            &state,
            &measurement,
            &mut cpu,
        );
        Ok(())
    })
    .unwrap();
    let settings = PhysCalConfig {
        walkers: Some(64),
        nsamples: Some(20),
        warmup: Some(32),
        interval: Some(16),
        seed: Some(79),
        initial_def: InitialDef::None,
        opt_para: Some(path.with_file_name("complex.dat")),
        window_greens: true,
        ..Default::default()
    };
    let run = || {
        let before = raw_exec_counters();
        let start = std::time::Instant::now();
        let result = run_gpu_phys_cal_from_namelist(&path, settings.clone()).unwrap();
        println!(
            "BackFlow AP {} walkers, {} windows, wall {:?}: {:?}",
            result.walkers,
            result.nsamples,
            start.elapsed(),
            raw_exec_counters() - before
        );
        result
    };
    let a = run();
    let b = run();
    let flatten = |result: &PhysCalResult| {
        let energy = result.energy_windows.iter().flat_map(|window| {
            [
                window.energy,
                window.energy_imag,
                window.energy_second_moment,
            ]
        });
        let greens = result
            .green_windows
            .as_ref()
            .unwrap()
            .iter()
            .flat_map(|window| {
                [
                    &window.green_one,
                    &window.green_two,
                    &window.green_two_ex,
                    &window.green_one_imag,
                    &window.green_two_imag,
                    &window.green_two_ex_imag,
                ]
                .into_iter()
                .flatten()
                .copied()
            });
        energy.chain(greens).collect::<Vec<_>>()
    };
    let (a, b) = (flatten(&a), flatten(&b));
    assert_eq!(a.len(), b.len());
    // Same implementation and seed. Allow the reduction roundoff of the
    // 64-walker ensemble and bound each observable independently.
    for (a, b) in a.into_iter().zip(b) {
        assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0));
    }
    with_runtime(0, |backend| {
        let sampling = OptConfig {
            walkers: settings.walkers,
            warmup: settings.warmup,
            interval: settings.interval,
            seed: settings.seed,
            nsteps: 20,
            initial_def: InitialDef::None,
            ..Default::default()
        };
        let free = |backend: &mut CudaEngine| {
            with_raw_exec(backend, "backflow.mem_get_info", |_| {
                cudarc::driver::result::mem_get_info()
                    .map(|(free, _)| free)
                    .map_err(|e| tenferro_tensor::Error::unsupported("mem_get_info", e.to_string()))
            })
            .map_err(|e| e.to_string())
        };
        let baseline = free(backend)?;
        let model = Model::prepare_physcal(&path, &sampling, settings.opt_para.as_deref())?;
        let operators = Operators::prepare(&model)?;
        let mut state = State::prepare_with_derivatives(backend, model, &sampling, false)?;
        state.initialize(backend)?;
        let mut measurement = Measurement::prepare(backend, operators, &state, true)?;
        let s = &state.resident.sampler;
        let b = &state.buffers;
        let metadata = &state.resident.backflow.as_ref().unwrap().0;
        let bytes = [
            &s.ele, &s.occ, &s.inv, &s.pf, &s.logip, &s.tape, &s.planes,
            &s.pfinv_w, &s.pfinv_out, b.parameters.as_ref(), metadata,
            &measurement.ops, &measurement.values, &measurement.means,
        ]
        .into_iter()
        .map(DeviceBuffer::byte_len)
        .sum::<usize>();
        let before = raw_exec_counters();
        let start = std::time::Instant::now();
        measurement.run(backend, &mut state)?;
        let traffic = raw_exec_counters() - before;
        let driver_delta = baseline.saturating_sub(free(backend)?);
        assert_eq!(
            (
                traffic.upload_calls,
                traffic.download_calls,
                traffic.synchronizations
            ),
            (0, 0, 1)
        );
        println!(
            "BackFlow resident windows wall {:?}, principal buffers {bytes} bytes, device use delta {driver_delta} bytes, {traffic:?}",
            start.elapsed()
        );
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA"]
fn spinjastrow_matches_cpu_with_supplied_tape() {
    let name = "hubbard_complex_L16";
    crate::opt::scope_tests::with_spinjastrow(&input(name), |path| {
        assert_physcal_input(name, path);
    });
}

#[test]
#[ignore = "CUDA, C 1.5 saved configurations and ordered N-body products"]
fn resident_nbody_matches_saved_c_samples() {
    use std::fs::read_to_string;
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    with_runtime(0, |backend| {
        for (folder, kind) in [
            ("backflow_805", "nbody_complex"),
            ("backflow_805", "plain_complex"),
            ("nbody_fsz_809", "complex"),
            ("nbody_fsz_809", "backflow"),
            ("nbody_fsz_809", "real"),
        ] {
            let root = fixtures.join(folder);
            let expected = root.join(format!("expected_{kind}"));
            let fsz = folder == "nbody_fsz_809";
            let input = if fsz {
                root.clone()
            } else {
                root.join("inputs")
            };
            let initial = match kind {
                "backflow" => fixtures.join("backflow_fsz_809/initial_complex.dat"),
                "real" | "complex" => input.join(format!("initial_{kind}.dat")),
                "plain_complex" => input.join("plain.dat"),
                _ => input.join("complex.dat"),
            };
            let saved = match kind {
                "backflow" => fixtures.join("backflow_fsz_809/expected_complex_free"),
                "nbody_complex" => root.join("expected_complex"),
                _ => expected.clone(),
            };
            let txt = read_to_string(saved.join("state.txt")).unwrap();
            let field = |key: &str| {
                txt.lines()
                    .find_map(|s| s.strip_prefix(key))
                    .unwrap()
                    .split_whitespace()
                    .map(|x| x.parse::<i32>().unwrap())
                    .collect::<Vec<_>>()
            };
            let mut ele = field("ele_idx ");
            let occ = field("ele_num ");
            if fsz {
                for (r, s) in ele.iter_mut().zip(field("ele_spn ")) {
                    *r += 4 * s;
                }
            }
            let walkers = ele.len() / 4;
            let config = OptConfig {
                walkers: Some(walkers),
                warmup: Some(0),
                interval: Some(1),
                seed: Some(79),
                initial_def: InitialDef::None,
                nsteps: 1,
                ..Default::default()
            };
            let model = Model::prepare_physcal(
                &input.join(format!("namelist_{kind}.def")),
                &config,
                Some(&initial),
            )?;
            assert_eq!(
                (model.ns, model.ne, ele.len(), occ.len()),
                (4, 2, 4 * walkers, 8 * walkers)
            );
            let model = Model::from_data(model.data, model.seed)?;
            let operators = Operators::prepare(&model)?;
            let input_bytes = operators.ops.len() * 4;
            let mut state = State::prepare(backend, model, &config)?;
            state.initialize(backend)?;
            let measurement = Measurement::prepare(backend, operators, &state, true)?;
            with_raw_exec(backend, "nbody.saved", |exec| {
                let module = crate::load_module(exec, SOURCE, KERNELS)?;
                let s = &state.resident.sampler;
                // SAFETY: the lengths above match the full walker allocation.
                unsafe {
                    exec.upload(exec.ptr(&s.ele)?, &ele)?;
                    exec.upload(exec.ptr(&s.occ)?, &occ)?;
                }
                state.rebuild_all(exec, &module)
            })
            .map_err(|e| e.to_string())?;
            // Opt consumes the same local energies and configuration derivatives.
            // Compare every walker against the independent C-order CPU implementation.
            if state.model.complex {
                use crate::opt::complex_tests::assert_stage;
                let m = &state.model;
                if fsz {
                    let mut cpu =
                        crate::opt::fsz_complex_tests::ComplexFszCpu::new(m, &m.parameters);
                    assert_stage(kind, "C samples", &mut cpu, &state, backend);
                } else {
                    let mut cpu = Cpu::new(m, &m.parameters);
                    assert_stage(kind, "C samples", &mut cpu, &state, backend);
                }
            }
            let before = raw_exec_counters();
            let start = std::time::Instant::now();
            with_raw_exec(backend, "nbody.measure", |exec| {
                measurement.observe(exec, &state, 0)
            })
            .map_err(|e| e.to_string())?;
            let traffic = raw_exec_counters() - before;
            println!(
                "{kind} {walkers} walkers {input_bytes} operator bytes {:?} {traffic:?}",
                start.elapsed()
            );
            assert_eq!(traffic.synchronizations, 1);
            assert_eq!((traffic.upload_bytes, traffic.download_bytes), (0, 0));
            let result = measurement.result(backend, &state)?;
            let check = |name: &str, re: f64, im: f64, line: &str| {
                let values = line
                    .split_whitespace()
                    .map(|v| v.parse::<f64>().unwrap())
                    .collect::<Vec<_>>();
                let err = (re - values[0]).hypot(im - values[1]);
                // Tiny 4x4 full refactors vs C rank updates and summation across up to 64 samples.
                assert!(
                    err <= 2e-12 * (1. + values[0].hypot(values[1])),
                    "{kind} {name} {re} {im} vs {line}"
                );
            };
            check(
                "energy",
                result.energy,
                result.energy_imag,
                &read_to_string(expected.join("zvo_out_001.dat")).unwrap(),
            );
            let rows = read_to_string(expected.join("zvo_NBodyG_001.dat")).unwrap();
            assert_eq!(result.green_n_body.len(), rows.lines().count());
            for (i, row) in rows.lines().enumerate() {
                let z = row
                    .split_whitespace()
                    .skip(1 + 4 * state.model.data.n_body_g[i].len())
                    .collect::<Vec<_>>()
                    .join(" ");
                check(row, result.green_n_body[i], result.green_n_body_imag[i], &z);
            }
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "CUDA, resident N-body PhysCal over 20 windows"]
fn resident_nbody_window_means_repeat_without_intermediate_transfers() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_805/inputs");
    let path = root.join("namelist_nbody_complex.def");
    let initial = root.join("complex.dat");
    let config = OptConfig {
        walkers: Some(64),
        nsteps: 20,
        warmup: Some(32),
        interval: Some(16),
        seed: Some(79),
        initial_def: InitialDef::None,
        ..Default::default()
    };
    with_runtime(0, |backend| {
        let mut run = || {
            let total = std::time::Instant::now();
            let model = Model::prepare_physcal(&path, &config, Some(&initial))?;
            let ops = Operators::prepare(&model)?;
            let mut state = State::prepare_with_derivatives(backend, model, &config, false)?;
            state.initialize(backend)?;
            let mut m = Measurement::prepare(backend, ops, &state, true)?;
            let before = raw_exec_counters();
            let start = std::time::Instant::now();
            m.run(backend, &mut state)?;
            let elapsed = start.elapsed();
            let traffic = raw_exec_counters() - before;
            assert_eq!(
                (
                    traffic.upload_calls,
                    traffic.download_calls,
                    traffic.synchronizations
                ),
                (0, 0, 1)
            );
            let r = m.result(backend, &state)?;
            println!(
                "64 walkers 20 windows E2E {:?}, loop {elapsed:?} {traffic:?}",
                total.elapsed()
            );
            let windows = r.green_windows.unwrap();
            assert_eq!(windows.len(), 20);
            let z = |g: &GreenWindow, i: usize| {
                Complex64::new(g.green_n_body[i], g.green_n_body_imag[i])
            };
            let mut values = vec![Complex64::new(r.energy, r.energy_imag)];
            for i in 0..r.green_n_body.len() {
                let mean = windows.iter().map(|g| z(g, i)).sum::<Complex64>() / 20.;
                let reported = Complex64::new(r.green_n_body[i], r.green_n_body_imag[i]);
                let scale = windows.iter().map(|g| z(g, i).norm()).fold(1., f64::max);
                assert!((mean - reported).norm() <= 160. * f64::EPSILON * scale);
                values.extend(windows.iter().map(|g| z(g, i)));
            }
            Ok::<_, String>(values)
        };
        let a = run()?;
        let b = run()?;
        assert_eq!(a.len(), 141);
        for (x, y) in a.into_iter().zip(b) {
            assert!((x - y).norm() <= 8. * f64::EPSILON * (1. + x.norm()));
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "CUDA; C 1.5 saved FSZ BackFlow OptTrans PhysCal samples"]
fn resident_backflow_opttrans_measures_saved_c_samples() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_opttrans_809");
    let expected = root.join("expected");
    let text = std::fs::read_to_string(expected.join("state.txt")).unwrap();
    let field = |key: &str| {
        text.lines()
            .find_map(|line| line.strip_prefix(key))
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse::<i32>().unwrap())
            .collect::<Vec<_>>()
    };
    let sites = 4;
    let ele: Vec<_> = field("ele_idx ")
        .into_iter()
        .zip(field("ele_spn "))
        .map(|(site, spin)| site + sites * spin)
        .collect();
    let occ = field("ele_num ");
    let walkers = ele.len() / sites as usize;
    assert_eq!(walkers, 64);
    assert_eq!(occ.len(), walkers * 2 * sites as usize);
    let config = OptConfig {
        walkers: Some(walkers),
        warmup: Some(0),
        interval: Some(1),
        nsteps: 1,
        initial_def: InitialDef::None,
        ..Default::default()
    };
    with_runtime(0, |backend| {
        let model = Model::prepare_physcal(
            &root.join("namelist_phys.def"),
            &config,
            Some(&root.join("initial.dat")),
        )?;
        let operators = Operators::prepare(&model)?;
        let mut state = State::prepare_with_derivatives(backend, model, &config, false)?;
        state.initialize(backend)?;
        let measurement = Measurement::prepare(backend, operators, &state, false)?;
        with_raw_exec(backend, "backflow.opttrans.c_samples", |exec| {
            let module = crate::load_module(exec, SOURCE, KERNELS)?;
            let sampler = &state.resident.sampler;
            // SAFETY: the fixture contains complete electron and occupation tables.
            unsafe {
                exec.upload(exec.ptr(&sampler.ele)?, &ele)?;
                exec.upload(exec.ptr(&sampler.occ)?, &occ)?;
            }
            state.rebuild_all(exec, &module)
        })
        .map_err(|e| e.to_string())?;
        let before = raw_exec_counters();
        with_raw_exec(backend, "backflow.opttrans.observe", |exec| {
            measurement.observe(exec, &state, 0)
        })
        .map_err(|e| e.to_string())?;
        let traffic = raw_exec_counters() - before;
        assert_eq!(
            (
                traffic.upload_bytes,
                traffic.download_bytes,
                traffic.synchronizations
            ),
            (0, 0, 1)
        );
        let result = measurement.result(backend, &state)?;
        for (file, skip, re, im) in [
            (
                "zvo_out_001.dat",
                0,
                &[result.energy][..],
                &[result.energy_imag][..],
            ),
            (
                "zvo_cisajs_001.dat",
                4,
                &result.green_one,
                &result.green_one_imag,
            ),
            (
                "zvo_cisajscktalt_001.dat",
                8,
                &result.green_two,
                &result.green_two_imag,
            ),
        ] {
            let reference = std::fs::read_to_string(expected.join(file)).unwrap();
            assert_eq!(reference.lines().count(), re.len());
            for (row, ((&re, &im), line)) in re.iter().zip(im).zip(reference.lines()).enumerate() {
                let mut cols = line
                    .split_whitespace()
                    .skip(skip)
                    .map(|c| c.parse::<f64>().unwrap());
                let z = Complex64::new(cols.next().unwrap(), cols.next().unwrap());
                let error = (Complex64::new(re, im) - z).norm();
                // C rank updates vs complete 4x4 rebuilds, reduced across 64 samples.
                assert!(
                    error <= 2e-12 * (1.0 + z.norm()),
                    "{file} row {row}: error {error:e}"
                );
            }
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for complex normal OptTrans PhysCal rows"]
fn resident_physcal_complex_opttrans_matches_cpu_c_order() {
    let path = crate::opt::complex_tests::opttrans_input("physcal-normal-complex-opttrans");
    let model = Model::prepare_physcal(&path, &OptConfig::default(), None).unwrap();
    assert_eq!((model.nopt, model.nq), (3, 48));
    assert!(!model.fsz);
    assert_physcal_input("normal-complex-opttrans", &path);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for complex DH2 and DH4 PhysCal rows"]
fn resident_physcal_complex_dh_matches_cpu_c_order() {
    let path = crate::opt::complex_tests::dh_input("physcal-normal-complex-dh");
    let model = Model::prepare_physcal(&path, &OptConfig::default(), None).unwrap();
    assert_eq!((model.n2, model.n4), (2, 1));
    assert_physcal_input("normal-complex-dh", &path);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for BackFlow with DH projections"]
fn resident_backflow_dh_green_matches_cpu() {
    use crate::opt::fsz_complex_tests::ComplexFszCpu;

    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_dh_1117");
    let cfg = OptConfig {
        walkers: Some(32),
        warmup: Some(32),
        interval: Some(16),
        seed: Some(79),
        nsteps: 1,
        ..Default::default()
    };
    with_runtime(0, |backend| {
        for name in [
            "normal_real",
            "normal_complex",
            "general_real",
            "general_complex",
        ] {
            let path = base.join(format!("{name}.def"));
            let model = Model::prepare_physcal(&path, &cfg, Some(&path.with_extension("dat")))?;
            let operators = Operators::prepare(&model)?;
            assert!(operators.n_one > 0 && operators.n_two > 0);
            let mut state = State::prepare_with_derivatives(backend, model, &cfg, false)?;
            state.initialize(backend)?;
            let measurement = Measurement::prepare(backend, operators, &state, false)?;
            let m = &state.model;
            if m.fsz {
                let mut cpu = ComplexFszCpu::new(m, &m.parameters);
                assert_values(name, "DH", backend, &state, &measurement, &mut cpu);
            } else {
                let mut cpu = Cpu::new(m, &m.parameters);
                assert_values(name, "DH", backend, &state, &measurement, &mut cpu);
            }
        }
        Ok(())
    })
    .unwrap();
}
