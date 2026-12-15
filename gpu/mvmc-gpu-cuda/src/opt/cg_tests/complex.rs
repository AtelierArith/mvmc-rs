//! Reconstruct C SR samples from the two real device lanes. Real BackFlow
//! retains the same device storage but feeds a real operator to the CPU.
//! Use the production CPU accumulation and solver as the independent oracle.
use super::*;
use mvmc_core::observables::{
    calculate_oo_store, calculate_oo_store_real, finalize_oo_store, finalize_oo_store_real,
    StoreFinalization,
};
use mvmc_core::sr::cg::stochastic_opt_cg;
use num_complex::Complex64 as C;

type Prepared = (Vec<usize>, SampledSrOperator, Vec<f64>);

#[derive(Default)]
struct Reference {
    prepared: RefCell<Option<Prepared>>,
    statuses: RefCell<Vec<i64>>,
    solution: RefCell<Vec<f64>>,
}

impl CgObserver for Reference {
    fn prepared(&self, slots: &[usize], op: &SampledSrOperator, gradient: &[f64]) {
        let mut copy = SampledSrOperator::new(
            slots.len(),
            op.real_samples.len() / slots.len(),
            !op.imag_samples.is_empty(),
        );
        copy.mean.clone_from(&op.mean);
        copy.diagonal.clone_from(&op.diagonal);
        copy.real_samples.clone_from(&op.real_samples);
        copy.imag_samples.clone_from(&op.imag_samples);
        self.prepared
            .replace(Some((slots.to_vec(), copy, gradient.to_vec())));
    }

    fn finished(&self, result: &CgSolution) {
        self.statuses.borrow_mut().push(result.status);
        self.solution.borrow_mut().clone_from(&result.solution);
    }
}

pub(super) fn compare(name: &str, model: &Model, g: &Solve, samples: usize) {
    let np = model.sr_dimension();
    assert_eq!(np, 2 * model.np);
    assert_eq!(g.energy.len(), 2 * samples);
    let mut data = model.data.clone();
    data.modpara.nvmc_sample = samples as i64;
    let complex = mvmc_core::get_all_complex_flag(&data).unwrap();
    assert_eq!(!complex, model.real_backflow_cg());
    let mut state =
        mvmc_core::VmcOptimizationState::zeros(1, 1, 0, model.np, 1, samples, complex, model.fsz);
    let wc = g.weights.iter().sum();
    state.energy.wc = C::new(wc, 0.);
    let sr = &mut state.sr_opt;
    let options = StoreFinalization {
        sample_start: 0,
        diagonal_only: true,
        reweight: data.modpara.reweight == 1,
    };
    for s in 0..samples {
        if g.weights[s] == 0. {
            continue;
        }
        if !complex {
            // C converts to real by selecting Re O[2*i]. Neither the
            // artificial imaginary columns nor Im O enter the diagonal.
            sr.sr_opt_o_real[0] = 1.;
            for p in 0..model.np {
                sr.sr_opt_o_real[p + 1] = g.raw[s * np + 2 * p];
            }
            calculate_oo_store_real(
                &mut sr.sr_opt_ho_real,
                &mut sr.sr_opt_o_store_real,
                &sr.sr_opt_o_real,
                g.weights[s],
                g.energy[s],
                s,
                sr.sr_opt_size,
            );
            continue;
        }
        sr.sr_opt_o[0] = C::ONE;
        sr.sr_opt_o[1] = C::ZERO;
        // opt_energy_c stores -Im E so that the real dot gives Re(E O).
        let e = C::new(g.energy[s], -g.energy[s + samples]);
        for p in 0..np {
            sr.sr_opt_o[p + 2] = C::new(g.raw[s * np + p], g.raw[(s + samples) * np + p]);
        }
        calculate_oo_store(
            &mut sr.sr_opt_ho,
            &mut sr.sr_opt_o_store,
            &sr.sr_opt_o,
            g.weights[s],
            e,
            s,
            sr.sr_opt_size,
        );
    }
    let energy = if complex {
        finalize_oo_store(
            &mut sr.sr_opt_oo,
            &sr.sr_opt_o_store,
            sr.sr_opt_size,
            samples,
            options,
        );
        mvmc_core::average::weight_average_sr_opt(&mut state);
        state.sr_opt.sr_opt_ho[0].re
    } else {
        finalize_oo_store_real(
            &mut sr.sr_opt_oo_real,
            &sr.sr_opt_o_store_real,
            sr.sr_opt_size,
            samples,
            options,
        );
        mvmc_core::average::weight_average_sr_opt_real(&mut state, true);
        state.sr_opt.sr_opt_ho_real[0]
    };
    let reference = Rc::new(Reference::default());
    let guard = install_cg_observer(reference.clone()).unwrap();
    assert_eq!(stochastic_opt_cg(&mut data, &state, None).unwrap(), 0);
    drop(guard);
    let (mut slots, mut op, gradient) = reference.prepared.take().unwrap();
    let n = slots.len();
    if complex {
        assert!(
            slots.iter().any(|&p| p % 2 == 1),
            "{name}: no imaginary update"
        );
    } else {
        slots.iter_mut().for_each(|p| *p *= 2);
        assert!(op.imag_samples.is_empty());
        assert!(g.derivatives[samples * np..]
            .iter()
            .all(|v| v.abs() <= f64::MIN_POSITIVE));
        assert!(g.derivatives[..samples * np]
            .iter()
            .skip(1)
            .step_by(2)
            .all(|v| v.abs() <= f64::MIN_POSITIVE));
    }
    let active: Vec<_> = g
        .active
        .iter()
        .enumerate()
        .filter_map(|(p, &a)| (a != 0).then_some(p))
        .collect();
    assert_eq!(active, slots, "{name}: active components");
    let mp = &data.modpara;
    if mp.rescale_smat {
        assert_eq!(g.ist[7], 1, "{name}: rescaling");
    }
    if mp.nsr_opt_cg_max_iter == 0 {
        assert_eq!(g.ist[2] as usize, n);
        assert_eq!(g.trace.len(), (if complex { np } else { model.np }) + 1);
    }
    assert_eq!(g.info, [0, 0]);

    // Two products and a sum per entry plus normalization, projection
    // variance subtraction and Slater rescaling. Account for cancellation in
    // the gradient using |HO| + |H| |O| before centering.
    let eps = (4 * samples + 16) as f64 * EPS;
    assert!((g.mean[np] - energy).abs() <= eps * absmax(&g.energy));
    for (i, &p) in slots.iter().enumerate() {
        let scale = op.diagonal[i] + op.mean[i].powi(2);
        assert!((g.mean[p] - op.mean[i]).abs() <= eps * scale.sqrt());
        assert!((g.variance[p] - op.diagonal[i]).abs() <= eps * scale);
        let bound = 2. * mp.dsr_opt_step_dt * eps * (g.ho[p].abs() + (energy * op.mean[i]).abs());
        assert!(
            (g.gradient[p] - gradient[i]).abs() <= bound,
            "{name}: gradient {p}"
        );
        for s in 0..samples {
            let k = s * n + i;
            let v = C::new(
                g.derivatives[s * np + p],
                g.derivatives[(samples + s) * np + p],
            );
            let expected = C::new(
                op.real_samples[k],
                if complex { op.imag_samples[k] } else { 0. },
            );
            assert!(
                (v - expected).norm() <= eps * expected.norm(),
                "{name}: sample {s} component {p}"
            );
        }
    }

    let statuses = reference.statuses.take();
    let solution = reference.solution.take();
    let x: Vec<_> = slots.iter().map(|&p| g.x[p]).collect();
    let tolerance = if mp.nsr_opt_cg_max_iter == 1 {
        // Force the first iteration of each algorithm. No long-run
        // amplification yet. One operator application has two sampled
        // reductions and a centered subtraction, then the step-length dot.
        assert_eq!(statuses, [-2, -2]);
        assert_eq!((g.srinfo, g.fallback), (-2, -2));
        8. * (2 * samples + n) as f64 * EPS * norm(&solution)
    } else {
        let (cpu_steps, gpu_steps) = if mp.nsrcg_fallback {
            let limit_status = -(mp.nsr_opt_cg_max_iter + 1);
            assert_eq!(statuses.len(), 2);
            assert_eq!(statuses[0], limit_status);
            assert_eq!(i64::from(g.srinfo), limit_status);
            (statuses[1], g.fallback)
        } else {
            assert_eq!(statuses.len(), 1);
            assert_eq!(g.fallback, i32::MIN);
            (statuses[0], g.srinfo)
        };
        assert!(
            cpu_steps > 0 && gpu_steps > 0,
            "{name}: {statuses:?}, GPU {gpu_steps}"
        );
        let diag = mp.use_diag_scale ^ mp.nsrcg_fallback;
        let shift = mp.dsr_opt_sta_del;
        let inv_w = 1. / wc;
        let (lo, hi, _, max_precon) = spectrum(&mut op, variant_of(diag), inv_w, shift);
        let mut residual = |x: &[f64]| {
            let mut sx = vec![0.; n];
            op.apply(&mut sx, x, inv_w, shift);
            for (v, &b) in sx.iter_mut().zip(&gradient) {
                *v -= b;
            }
            norm(&sx)
        };
        let gpu = residual(&x);
        let cpu = residual(&solution);
        // Different reduction trees can change CG iteration counts. Bound
        // both true residuals by the stopping test plus recurrence drift as
        // in the real tests, with twice as many real sample rows.
        let eval = (2 * samples + n) as f64 * EPS * (2. * hi * norm(&solution) + norm(&gradient));
        let stop = n as f64 * mp.dsr_opt_cg_tol * if diag { max_precon.sqrt() } else { 1. };
        assert!(
            gpu <= stop + 8. * gpu_steps as f64 * eval,
            "{name}: GPU residual {gpu:e}"
        );
        assert!(
            cpu <= stop + 8. * cpu_steps as f64 * eval,
            "{name}: CPU residual {cpu:e}"
        );
        eprintln!(
            "{name} samples={samples} active={n} CPU/GPU iterations={}/{} residuals={cpu:e}/{gpu:e}",
            cpu_steps, gpu_steps,
        );
        // Covariance is positive semidefinite. The diagonal shift bounds
        // the smallest eigenvalue from below for these active components.
        (gpu + cpu + 2. * eval) / lo
    };
    let diff: Vec<_> = x.iter().zip(&solution).map(|(a, b)| a - b).collect();
    assert!(
        norm(&diff) <= tolerance,
        "{name}: increment error {} > {tolerance:e}",
        norm(&diff)
    );
    let updated: Vec<_> = mvmc_core::pack_parameters(&data)
        .unwrap()
        .into_iter()
        .flat_map(|z| [z.re, z.im])
        .collect();
    let device: Vec<_> = g.after.iter().zip(&g.x).map(|(p, x)| p + x).collect();
    within(name, &device, &updated, |p| {
        tolerance + eps * (g.after[p].abs() + g.x[p].abs())
    });
}

#[test]
#[ignore = "requires CUDA for complex SR-CG"]
fn resident_cg_complex_matches_cpu_c_order() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for name in ["hubbard_complex_L16", "hubbard_fsz_complex_L16"] {
        let recovery_limit = if name == "hubbard_complex_L16" {
            "NSROptCGMaxIter 50"
        } else {
            "NSROptCGMaxIter 110"
        };
        for (tag, windows, controls) in [
            ("plain", 1, &["NSROptCGMaxIter 1000", "NStore 0"][..]),
            ("diag", 3, &["NSRCG 2", "RescaleSmat 1"][..]),
            ("recover", 1, &[recovery_limit, "NSRCGFallback 1"][..]),
            (
                "fallback",
                1,
                &["NSROptCGMaxIter 1", "NSRCGFallback 1", "NSRCGAbortOnFail 0"][..],
            ),
        ] {
            let path = cg_input(name, tag, controls);
            let cfg = OptConfig {
                samples_per_walker: windows,
                ..config(64, 128)
            };
            let model = Model::prepare(&path, &cfg).unwrap();
            std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
            let mut state = State::prepare(&mut backend, model, &cfg).unwrap();
            state.initialize(&mut backend).unwrap();
            let solve = solve_once(&mut backend, &mut state, None);
            state.resident.check_status(&mut backend).unwrap();
            compare(&format!("{name}/{tag}"), &state.model, &solve, 64 * windows);
        }
    }
}
