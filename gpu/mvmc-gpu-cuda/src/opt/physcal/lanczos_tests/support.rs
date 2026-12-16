//! Supplied first-step powers isolate the CUDA block reduction from the sampler.
use super::*;

fn accumulate(engine: &mut CudaEngine, powers: &[f64]) -> Vec<f64> {
    let walkers = powers.len() / 2;
    with_raw_exec(engine, "lanczos.support", |exec| {
        let module = crate::load_module(exec, PHYS_SOURCE, PHYS_KERNELS)?;
        let input = exec.alloc_f64(powers.len())?;
        let output = exec.alloc_f64(lanczos::OUTPUT)?;
        let error = exec.alloc_bytes(4)?;
        // SAFETY: one thread per moment, two walker planes, one window and
        // 16 pairs of block sums after the 16 unweighted real moments.
        unsafe {
            exec.upload(exec.ptr(&input)?, powers)?;
            exec.upload(exec.ptr(&error)?, &[0_i32])?;
            exec.launch(
                module.function("ls_accumulate")?,
                (1, 1, 1),
                16,
                0,
                &[
                    Arg::P(exec.ptr(&output)?),
                    Arg::P(exec.ptr(&input)?),
                    Arg::I(walkers as i32),
                    Arg::I(0),
                    Arg::I(1),
                    Arg::P(exec.ptr(&error)?),
                    Arg::P(0),
                    Arg::I(0),
                ],
            )?;
        }
        assert_eq!(download::<i32>(exec, &error, 1)?, [0]);
        download(exec, &output, lanczos::OUTPUT)
    })
    .unwrap()
}

#[test]
#[ignore = "requires CUDA, production first-step moment and block reduction"]
fn lanczos_support_reports_all_c_outcomes_in_both_modes() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let fixture = include_str!("../../../../../../tests/fixtures/krylov_1147/order.tsv");
    for line in fixture.lines() {
        let fields: Vec<_> = line.split_whitespace().collect();
        let case = fields[0];
        let n: usize = fields[1].parse().unwrap();
        let mut powers = vec![1.; 2 * n];
        let mut rows = Vec::new();
        for i in 0..n {
            // All moments remain finite. Only the support audit squares
            // the residual of the first block's M11 near 2^600.
            powers[i] = match case {
                "invalid" if i < 8 => 2f64.powi(300),
                "invalid" => 0.,
                _ if i % 4 != 3 => 1.,
                _ => -1.,
            };
            powers[n + i] = match case {
                "mismatch" => 2.,
                "noisy" if i < 8 => 5.,
                _ => 1.,
            };
            rows.push(record_support_sample_real(&[1., powers[i], powers[n + i]], 1.).unwrap());
        }
        let cpu = analyze_support(&rows, false);
        let sums = accumulate(&mut engine, &powers);
        assert!(sums.iter().all(|x| x.is_finite()));
        let gpu = analyze_unit_support_blocks(
            n,
            [sums[10], sums[3]],
            sums[16..16 + 2 * (n / 8)].as_chunks::<2>().0,
        );
        for audit in [&cpu, &gpu] {
            assert_eq!(audit.status.name(), fields[2], "{case}");
            assert_eq!(audit.sample_count, fields[3].parse::<usize>().unwrap());
            assert_eq!(audit.block_count, fields[4].parse::<usize>().unwrap());
            for (actual, field) in [audit.m02.re, audit.m11.re, audit.standard_error2]
                .into_iter()
                .zip(&fields[5..])
            {
                let expected = field.parse::<f64>().unwrap();
                // Powers of two and at most 32 samples. Allow a rounding
                // step for division and one for the square root.
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else if expected.is_infinite() {
                    assert!(actual.is_infinite() && actual.is_sign_positive());
                } else {
                    assert!(
                        (actual - expected).abs() <= 2. * f64::EPSILON * expected.abs().max(1.)
                    );
                }
            }
        }
        for mode in [SupportMode::Strict, SupportMode::Experimental] {
            let mut reported = false;
            let result = lanczos::finish(4, mode, n, &sums, |index, text| {
                assert_eq!(index, 4);
                assert_eq!(
                    text.lines().next(),
                    format_support_diagnostic(1, mode, &cpu).lines().next()
                );
                reported = true;
                Ok(())
            });
            assert!(reported);
            if mode == SupportMode::Strict && cpu.status != SupportStatus::Pass {
                assert!(result
                    .unwrap_err()
                    .contains(&format!("support {}", cpu.status.name())));
            } else {
                let step = result.unwrap();
                assert_eq!(step.support.status, cpu.status);
                if case == "invalid" {
                    assert!(
                        step.estimate.energy.is_nan()
                            && step.estimate.alpha.is_nan()
                            && step.estimate.variance.is_nan()
                    );
                } else {
                    assert!(step.estimate.energy.is_finite());
                }
            }
        }
    }
}
