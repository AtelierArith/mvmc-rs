//! Exercise the production SR update and gauge before the walker rebuild (#1392).
use super::rbm_tests::download;
use super::tests::close;
use super::*;
use num_complex::Complex64;
use tenferro_ext::raw_exec::raw_exec_counters;

fn check_gauge(complex: bool) {
    let config = OptConfig {
        nsteps: 1,
        walkers: Some(1),
        warmup: Some(0),
        interval: Some(0),
        seed: Some(79),
        initial_def: InitialDef::None,
        ..Default::default()
    };
    let input = if complex {
        complex_tests::opttrans_input("gauge-range")
    } else {
        opttrans_tests::input("hubbard_opttrans_L16")
    };
    let model = Model::prepare(&input, &config).unwrap();
    if complex {
        std::fs::remove_dir_all(input.parent().unwrap()).unwrap();
    }
    assert_eq!(model.complex, complex);
    assert!(model.nopt >= 2 && model.data.slater_params.len() >= 2);
    let mut data = model.data.clone();
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let state = State::prepare(&mut engine, model, &config).unwrap();
    let m = &state.model;
    let (slater, trans) = (data.slater_offset(), m.np - m.nopt);
    let lanes = |values: &[Complex64]| {
        values
            .iter()
            .flat_map(|z| [z.re, z.im].into_iter().take(m.lanes()))
            .collect::<Vec<_>>()
    };
    let z = Complex64::new;
    let control = if complex {
        (z(3., -4.), z(0.6, -0.8))
    } else {
        (z(-3., 0.), z(-1., 0.))
    };
    let zero = (Complex64::ZERO, Complex64::ZERO);
    let extreme = |x| {
        if complex {
            let k = std::f64::consts::FRAC_1_SQRT_2;
            (z(x, x), z(k, k))
        } else {
            (z(x, 0.), z(1., 0.))
        }
    };
    let large = extreme(3. / f64::MIN_POSITIVE);
    let tiny = extreme(f64::MIN_POSITIVE / 16.);
    // The second amplitude has the smallest representable magnitude.
    let least = extreme(2. * f64::MIN_POSITIVE * f64::EPSILON);
    with_raw_exec(&mut engine, "opt.gauge.range", |exec| {
        let module = crate::load_module(exec, SOURCE, KERNELS)?;
        let b = &state.buffers;
        for (s, t, increment) in [
            (control, control, f64::INFINITY),
            (control, control, f64::NAN),
            (control, control, 0.),
            (zero, zero, 0.),
            (zero, control, 0.),
            (control, zero, 0.),
            (large, tiny, 0.),
            (tiny, large, 0.),
            (least, least, 0.),
        ] {
            let mut input = vec![Complex64::ZERO; m.np];
            let mut expected = input.clone();
            for (offset, target, (value, unit)) in [(slater, 4., s), (trans, 1., t)] {
                input[offset] = value;
                input[offset + 1].re = -value.re / 2.;
                expected[offset] = unit * target;
                expected[offset + 1].re = -unit.re * target / 2.;
            }
            let mut rhs = vec![0.; m.sr_dimension()];
            rhs[slater * m.lanes()] = increment;
            // SAFETY: parameters and RHS span the SR dimension. The solve has two
            // status words and the resident failure flag is a single i32.
            unsafe {
                exec.upload(exec.ptr(&b.parameters)?, &lanes(&input))?;
                exec.upload(exec.ptr(&b.rhs)?, &rhs)?;
                exec.upload(exec.ptr(&b.info)?, &[0i32; 2])?;
                exec.upload(exec.ptr(&state.resident.error)?, &[0i32])?;
            }
            let before = raw_exec_counters();
            state.update_parameters(exec, &module)?;
            assert_eq!(raw_exec_counters(), before);
            let status = download::<i32>(exec, &state.resident.error, 1)?[0];
            if !increment.is_finite() {
                assert_eq!(
                    ResidentFailure::from_status(status),
                    Some(ResidentFailure::Parameters)
                );
                continue;
            }
            assert_eq!(status, 0);
            let params = download(exec, &b.parameters, m.sr_dimension())?;
            // The binary shifts are exact here. Allow rounding of hypot,
            // the division and the final multiplication on unit-scale inputs.
            let eps = f64::EPSILON;
            close(
                "Slater and OptTrans",
                &params,
                &lanes(&expected),
                0.,
                4. * eps,
            );
            data.opt_trans.copy_from_slice(&expected[trans..]);
            mvmc_core::qp::update_qp_weight_for(&mut data);
            let full = &data.qp_weights.as_ref().unwrap().qp_full_weight;
            let weights = download(exec, &state.resident.sampler.weights, m.nq * m.lanes())?;
            // A complex product adds two rounded terms which can cancel.
            close(
                "refreshed QP weights",
                &weights,
                &lanes(full),
                8. * eps,
                8. * eps,
            );
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for real Slater and OptTrans normalization"]
fn resident_opt_real_gauge_range() {
    check_gauge(false);
}

#[test]
#[ignore = "requires CUDA for complex Slater and OptTrans normalization"]
fn resident_opt_complex_gauge_range() {
    check_gauge(true);
}
