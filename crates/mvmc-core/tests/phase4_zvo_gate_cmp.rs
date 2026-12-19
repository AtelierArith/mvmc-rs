//! Phase 7 stretch: 10-step `zvo_out_001.dat` parity for `heisenberg_chain_cmp`.
//!
//! The complex driver exercises the rank-2 `update_m_all_two_complex_flat`
//! pathway as well as `green_func2`'s `conj(z/ip)` sign convention.

use std::fs;

mod support;
use support::{julia_mvmc_root, report_gate, GateStatus};

#[test]
#[ignore = "optional parity gate: MVMC_RS_PHASE4_CMP_ZVO required"]
fn heisenberg_chain_cmp_zvo_out_first10_matches_reference() {
    support::require_gate("phase4-cmp", "MVMC_RS_PHASE4_CMP_ZVO");
    let julia = julia_mvmc_root()
        .unwrap_or_else(|| support::missing_fixture("phase4-cmp", "Julia-mVMC checkout not found"));
    let namelist = julia
        .join("examples")
        .join("inputs")
        .join("heisenberg_chain_cmp")
        .join("namelist.def");
    // First ten optimization rows of C 1.4.0 on the same inputs
    // (tests/fixtures/c_integration_reference, c_toolbox/integration_reference).
    let reference = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../tests/fixtures/c_integration_reference/heisenberg_chain_cmp/zvo_out_first10.dat",
    );
    if !namelist.is_file() || !reference.is_file() {
        support::missing_fixture(
            "phase4-cmp",
            format!(
                "required input {} or reference {} is missing",
                namelist.display(),
                reference.display()
            ),
        );
    }

    let out_dir =
        std::env::temp_dir().join(format!("mvmc-core-phase4-gate-cmp-{}", std::process::id(),));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir).expect("create temp dir");
    mvmc_core::run_para_opt_from_namelist(
        &namelist,
        mvmc_core::RunConfig {
            nsmp: Some(10),
            seed: Some(1),
            output_dir: Some(out_dir.clone()),
            ..mvmc_core::RunConfig::new(10, "cmp")
        },
    )
    .expect("10-step cmp run completes");

    let got = fs::read_to_string(out_dir.join("zvo_out_001.dat")).expect("zvo_out_001.dat written");
    let expected = fs::read_to_string(reference).expect("reference readable");
    let got_rows = parse_rows(&got);
    let expected_rows = parse_rows(&expected);
    assert_eq!(got_rows.len(), 10);
    assert_eq!(expected_rows.len(), 10);
    for (row, (got_row, expected_row)) in got_rows.iter().zip(expected_rows.iter()).enumerate() {
        assert_eq!(got_row.len(), expected_row.len(), "row {row} width");
        for (col, (&g, &e)) in got_row.iter().zip(expected_row.iter()).enumerate() {
            let tol = 1.0e-10_f64.max(e.abs() * 1.0e-10);
            assert!(
                (g - e).abs() <= tol,
                "row {row} col {col}: got {g:.18e}, expected {e:.18e}, tol {tol:.3e}"
            );
        }
    }
    report_gate(
        "phase4-cmp-zvo",
        GateStatus::Pass,
        "10-step reference matched",
    );
}

fn parse_rows(content: &str) -> Vec<Vec<f64>> {
    content
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            line.split_whitespace()
                .map(|token| token.parse::<f64>().expect("numeric zvo token"))
                .collect::<Vec<_>>()
        })
        .collect()
}
