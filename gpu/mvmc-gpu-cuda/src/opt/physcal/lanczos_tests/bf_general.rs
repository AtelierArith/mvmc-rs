//! C 1.5.0 BackFlow first-step replay with explicit electron spin labels.
use super::*;

#[test]
#[ignore = "requires CUDA for fixed and free-spin BackFlow first-step measurements"]
fn lanczos_backflow_general_replays_c_samples() {
    let root = fsz::fixture().with_file_name("backflow_fsz_809");
    with_runtime(0, |backend| {
        for kind in ["real", "complex"] {
            for spin in ["fixed", "free"] {
                let tag = format!("{kind}_{spin}");
                let path = root.join(format!("namelist_{tag}_ls.def"));
                let restart = format!("initial_{kind}.dat");
                let dir = root.join(format!("expected_{tag}"));
                let ele = fsz::samples(&dir, spin == "free", 64);
                // Four walkers split each C support block across two windows.
                // The partial tile also splits the ordered transfer products.
                for walkers in [64, 4] {
                    let (state, mut m) =
                        corrected::prepare(backend, &path, &restart, walkers, 64 / walkers)?;
                    let model = &state.model;
                    assert!(model.fsz && !model.backflow.is_empty() && !model.repair.enabled);
                    assert_eq!(model.spin_free, spin == "free");
                    assert_eq!(
                        mvmc_core::get_all_complex_flag(&model.data)?,
                        kind == "complex"
                    );
                    let ls = m.lanczos.as_mut().unwrap();
                    assert!(ls.tile > 13);
                    ls.tile = 13;
                    fsz_reject::replay(backend, &state, &m, &ele);
                    fsz::check(m.result(backend, &state)?, &dir);
                }
            }
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for real BackFlow FSZ Lanczos imaginary-component checks"]
fn lanczos_backflow_general_checks_imaginary_second_power_before_reporting() {
    let root = fsz::fixture().with_file_name("backflow_fsz_809");
    let path = root.join("namelist_real_fixed_ls.def");
    let ele = fsz::samples(&root.join("expected_real_fixed"), false, 64);
    with_runtime(0, |backend| {
        for (phase, fatal) in [(2.5e-10, false), (7.5e-10, true)] {
            let (state, m) = corrected::prepare(backend, &path, "initial_real.dat", 64, 1)?;
            // Inject a small imaginary perturbation in the device coefficients
            // of this transfer-only fixture. H scales by (1+i*phase), H² by
            // its square. Both H phases pass the 1e-9 relative test, but
            // 2*7.5e-10 exceeds 1e-9 + 1e-10/|H²| when |H²| > 0.2.
            // C's mean H² is above 5, so at least one sample must fail.
            let mut coeff = state.model.energies.clone();
            assert_eq!(coeff.len(), 2 * state.model.data.transfer_terms.len());
            for pair in coeff.as_chunks_mut::<2>().0 {
                pair[1] = pair[0] * phase;
            }
            with_raw_exec(backend, "bf.general.phase", |exec| {
                // SAFETY: same FP64 count as the original model upload.
                unsafe { exec.upload(exec.ptr(&state.buffers.energies)?, &coeff) }
            })
            .unwrap();
            fsz_reject::replay(backend, &state, &m, &ele);
            if fatal {
                let error = m
                    .result_with_report(backend, &state, |_, _, _| {
                        panic!("invalid real vector emitted a support report")
                    })
                    .unwrap_err();
                assert!(
                    error.contains(
                        "BF-FSZ real Lanczos vector has a significant imaginary component"
                    ),
                    "{error}"
                );
            } else {
                let support = m.result(backend, &state)?.lanczos.unwrap().support;
                assert_eq!(support.status, SupportStatus::Pass);
                assert!(support.m02.im.abs() <= f64::EPSILON);
            }
        }
        Ok(())
    })
    .unwrap();
}
