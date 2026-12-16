//! C independent H and H′ cancellation policy (#1165).
use super::*;
use std::{fs, path::Path};

#[test]
fn stabilized_independent_dispatch_checks_both_operators_before_expansion() {
    let mut data = half_filled_input("namelist_independent.def");
    // 120 masks per spin fit the compact sector cutoff. Each of the
    // 14,400 keys can have up to one triple per input string.
    data.modpara.nelec = 2;
    let mut diagonal = data.transfer_terms[0];
    diagonal.site2 = diagonal.site1;
    data.transfer_terms = vec![diagonal];
    let small = CanonicalLanczos::prepare(data.clone()).unwrap();
    assert!(!small.streamed);
    assert_eq!(small.keys, 120 * 120);
    for prime in [false, true] {
        let mut large = data.clone();
        if prime {
            large.ls_transfer_terms = vec![diagonal; 1700];
        } else {
            large.transfer_terms = vec![diagonal; 1700];
        }
        let model = CanonicalLanczos::prepare(large).unwrap();
        assert!(model.streamed);
        assert_eq!(model.keys, data.modpara.nvmc_sample as usize);
    }
}

#[test]
#[ignore = "requires CUDA for independent physical rows"]
fn stabilized_independent_cancellation_matches_c() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let mut unexpected = Vec::new();
    for name in [
        "near_scaled",
        "near_mixed",
        "clean",
        "hollow",
        "resolved",
        "same",
    ] {
        let dir = fixtures
            .join(if name.starts_with("near_") {
                "krylov_1167"
            } else {
                "krylov_1165"
            })
            .join(name);
        let restart = fixtures.join("lanczos2_809/real/zqp_opt.dat");
        let data = mvmc_core::ExpertInput::parse_namelist(dir.join("namelist.def"))
            .unwrap()
            .prepare_phys_cal(Some(&restart), None, &mvmc_core::SingleProcessReducer)
            .unwrap()
            .data;
        for limit in [64, 0] {
            let model = CanonicalLanczos::prepare_with_limit(data.clone(), limit).unwrap();
            let mut diag = Diagnostics {
                first_chain_energy: (name == "same").then(Vec::new),
                ..Diagnostics::default()
            };
            let outcome = model.execute(&mut engine, None, Some(&mut diag));
            if name.starts_with("near_") {
                let Some(err) = outcome.err() else {
                    unexpected.push((name, limit));
                    continue;
                };
                assert!(err.contains("nonfinite value"), "{name}: {err}");
                let trace = fs::read_to_string(dir.join("trace.tsv")).unwrap();
                let row: Vec<_> = trace.lines().last().unwrap().split_whitespace().collect();
                let expected = [1, 10, 11].map(|i| row[i].parse::<u64>().unwrap());
                let start = diag.trace.len() / 2;
                assert_eq!(
                    &diag.trace[start..start + 3],
                    &expected,
                    "{name}, limit={limit}"
                );
            } else {
                let report = outcome.unwrap();
                let expected =
                    report_fields(&fs::read_to_string(dir.join("zvo_pl_out_001.dat")).unwrap());
                if name == "same" {
                    // H = H′. Check every sample against the eigenvalue.
                    // Roundoff around -1 changes the normalized autocorrelation.
                    let actual = report_fields(&report.format_report());
                    check_numeric(name, &actual[..6], &expected[..6]);
                    check_numeric(name, &actual[8..], &expected[8..]);
                    let series = diag.first_chain_energy.unwrap();
                    check_numeric("eigenstate", &series, &[-1.; 256]);
                    let g = inefficiency(&series);
                    check_numeric("Geyer", &actual[6..8], &[g / 2., 256. / g]);
                    assert!(report.fit.residual < 1e-12);
                    assert_eq!(report.streamed_row_terms, Some(expected[11] as i64));
                } else {
                    check_independent_report(name, &report, &expected);
                }
            }
        }
    }
    assert!(unexpected.is_empty(), "unexpected success {unexpected:?}");
}

#[test]
#[ignore = "requires CUDA for independent merged basis rows"]
fn stabilized_independent_merged_basis_matches_c() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let restart = fixtures.join("lanczos2_809/real/zqp_opt.dat");
    let mut control = None;
    for name in ["clean", "split", "spectator", "zero", "directed"] {
        let dir = fixtures.join("krylov_1166").join(name);
        let data = mvmc_core::ExpertInput::parse_namelist(dir.join("namelist.def"))
            .unwrap()
            .prepare_phys_cal(Some(&restart), None, &mvmc_core::SingleProcessReducer)
            .unwrap()
            .data;
        let expected = report_fields(&fs::read_to_string(dir.join("zvo_pl_out_001.dat")).unwrap());
        let trace = fs::read_to_string(dir.join("trace.tsv")).unwrap();
        let last: Vec<_> = trace.lines().last().unwrap().split_whitespace().collect();
        let rng = [10, 11].map(|i| last[i].parse::<u64>().unwrap());
        let mut compact = None;
        for limit in [64, 0] {
            let model = CanonicalLanczos::prepare_with_limit(data.clone(), limit).unwrap();
            let mut diag = Diagnostics::default();
            let report = model.execute(&mut engine, None, Some(&mut diag)).unwrap();
            check_independent_report(name, &report, &expected);
            assert_eq!(&diag.trace[diag.trace.len() - 2..], &rng, "{name}");
            assert_eq!(
                compact.get_or_insert_with(|| diag.trace.clone()),
                &diag.trace
            );
            if name != "directed" {
                assert_eq!(
                    control.get_or_insert_with(|| diag.trace.clone()),
                    &diag.trace
                );
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA for exact physical cancellations"]
fn stabilized_independent_exact_zero_uses_equivalent_control() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    for name in ["compact", "balanced", "scaled", "mixed"] {
        let dir = fixtures.join("krylov_1167").join(name);
        let small = matches!(name, "compact" | "balanced");
        let (control, restart) = if small {
            (
                fixtures.join("krylov_1167/compact"),
                dir.join("initial.def"),
            )
        } else {
            (
                fixtures.join("krylov_1165/clean"),
                fixtures.join("lanczos2_809/real/zqp_opt.dat"),
            )
        };
        let data = mvmc_core::ExpertInput::parse_namelist(dir.join("namelist.def"))
            .unwrap()
            .prepare_phys_cal(Some(&restart), None, &mvmc_core::SingleProcessReducer)
            .unwrap()
            .data;
        let expected =
            report_fields(&fs::read_to_string(control.join("zvo_pl_out_001.dat")).unwrap());
        let count = fs::read_to_string(dir.join("terms.txt"))
            .unwrap()
            .trim()
            .parse::<i64>()
            .unwrap();
        let mut compact = None;
        for limit in [64, 0] {
            let model = CanonicalLanczos::prepare_with_limit(data.clone(), limit).unwrap();
            let mut diag = Diagnostics::default();
            let report = model.execute(&mut engine, None, Some(&mut diag)).unwrap();
            let actual = report_fields(&report.format_report());
            check_numeric(name, &actual[..11], &expected[..11]);
            assert_eq!(report.streamed_row_terms, Some(count));
            assert_eq!(
                compact.get_or_insert_with(|| diag.trace.clone()),
                &diag.trace
            );
        }
    }
}

// Scalar initial-positive-sequence check for the measured chain. The
// common covariance divisor cancels in the ratio.
fn inefficiency(x: &[f64]) -> f64 {
    if x.iter().all(|v| *v == x[0]) {
        return 1.;
    }
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let centered: Vec<_> = x.iter().map(|v| v - mean).collect();
    let cov = |lag| {
        centered
            .iter()
            .zip(centered.iter().skip(lag))
            .map(|(a, b)| a * b)
            .sum::<f64>()
    };
    let positive = (0..x.len())
        .step_by(2)
        .map(|k| cov(k) + cov(k + 1))
        .take_while(|p| *p > 0.)
        .sum::<f64>();
    (2. * positive / cov(0) - 1.).max(1.)
}
