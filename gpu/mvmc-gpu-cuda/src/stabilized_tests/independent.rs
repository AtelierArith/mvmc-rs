//! C independent H and H′ cancellation policy (#1165).
use super::*;
use std::{fs, path::Path};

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
            let mut diag = Diagnostics::default();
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
                    // H = H′, all sampleable states have E = -1. GPU energies
                    // are constant. C has ulp-scale fluctuations around -1.
                    let actual = report_fields(&report.format_report());
                    check_numeric(name, &actual[..6], &expected[..6]);
                    check_numeric(name, &actual[8..], &expected[8..]);
                    check_numeric("constant chain", &actual[6..8], &[0.5, 256.]);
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
