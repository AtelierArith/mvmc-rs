//! C v1.5.0 checks GC transfers twice, with different summation orders.
use mvmc_core::{
    lanczos::ClassicHamiltonian, validation, vmc_phys_cal, ExpertInput, PhysCalPreparation,
    SingleProcessReducer,
};
use mvmc_expert_parsers::{validate_grand_canonical, Spin, TransferTerm};
use std::path::Path;

#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical;

fn prepare(case: &str) -> PhysCalPreparation {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/gc_811")
        .join(case);
    ExpertInput::parse_namelist(root.join("namelist_pl.def"))
        .unwrap()
        .prepare_phys_cal(Some(&root.join("initial.def")), None, &SingleProcessReducer)
        .unwrap()
}

fn transfers(fields: &[&str]) -> Vec<TransferTerm> {
    fields[1..7]
        .iter()
        .enumerate()
        .map(|(k, v)| {
            let site1 = (k / 3) as i64;
            TransferTerm {
                site1,
                site2: 1 - site1,
                spin1: Spin::Up,
                spin2: Spin::Up,
                value: v.parse::<f64>().unwrap().into(),
            }
        })
        .collect()
}

const CASES: &str = include_str!("../../../tests/fixtures/krylov_1134/duplicates.tsv");

#[test]
fn gc_preserves_raw_and_compacted_hermiticity_checks() {
    for (case, column) in [("ap", 8), ("general", 9)] {
        let mut data = prepare(case).data;
        for line in CASES.lines() {
            let f: Vec<_> = line.split_whitespace().collect();
            data.transfer_terms = transfers(&f);
            let raw = f[7] == "1";
            let compact = f[column] != "reject";
            assert_eq!(validate_grand_canonical(&data).is_ok(), raw, "{line}");
            let model = ClassicHamiltonian::new(&data);
            assert_eq!(model.is_ok(), compact, "{line}");
            match validation::prepare_phys_cal(&data) {
                Ok(Some(mut model)) => {
                    assert!(raw && compact, "{line}");
                    model.swap_terms(&mut data);
                    assert_eq!(data.transfer_terms.len(), 2);
                    for t in &data.transfer_terms {
                        numerical::assert_close(
                            -t.value.re,
                            f[column].parse().unwrap(),
                            f64::EPSILON,
                            0.,
                            line,
                        );
                    }
                }
                Err(error) if !raw => assert!(
                    error.contains("requires a Hermitian Trans input"),
                    "{error}"
                ),
                Err(error) if !compact => {
                    assert!(error.contains("non-Hermitian stabilized Trans"), "{error}")
                }
                _ => panic!("unexpected GC validation result for {line}"),
            }
        }
        // Ordinary GC uses neither of these Krylov admission rules.
        data.modpara.lanczos_mode = 0;
        data.modpara.lanczos_estimator_mode = 0;
        assert!(validation::prepare_phys_cal(&data).unwrap().is_none());
    }
}

#[test]
fn gc_stabilized_runs_compacted_transfers_and_returns_original_input() {
    let mut prep = prepare("general");
    let terms = &mut prep.data.transfer_terms;
    terms.retain(|t| !(t.spin1 == Spin::Up && matches!((t.site1, t.site2), (0, 1) | (1, 0))));
    let both = CASES.lines().find(|l| l.starts_with("both\t")).unwrap();
    terms.extend(transfers(&both.split_whitespace().collect::<Vec<_>>()));
    let original = terms.clone();
    let result = vmc_phys_cal(prep).unwrap();
    assert_eq!(result.data.transfer_terms, original);
    let reference: Vec<f64> =
        include_str!("../../../tests/fixtures/gc_811/general/expected_pl/zvo_pl_out_001.dat")
            .lines()
            .last()
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
    let e = result.state.energy.etot;
    let variance = result.state.energy.etot2 - e * e;
    // Same one-step C fixture and 2e-12 bound as the GC stabilized replay.
    numerical::assert_values_close(
        [e.re, e.im, variance.re, variance.im],
        [reference[0], reference[4], reference[2], reference[5]],
        2e-12,
        0.,
        "GC duplicate transfer replay",
    );
}
