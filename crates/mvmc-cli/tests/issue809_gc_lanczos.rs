//! C v1.5.0 first-step stabilized GC estimator, with and without refinement.
//! See tests/fixtures/gc_811/README.md and tests/fixtures/gc_824/README.md for provenance.
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;
use numerical_comparison::{assert_close, assert_numeric_text};
use std::{fs, path::Path, process::Command};

fn run(case: &str, mode: &str) {
    let inputs = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(if case == "ap-accept" {
            "gc_824"
        } else {
            "gc_811"
        })
        .join(case);
    let expected = inputs.join(format!("expected_{mode}"));
    check(case, mode, &inputs, &inputs.join("initial.def"), &expected);
}

#[test]
fn coincident_diagonal_matches_c_reports() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    for case in ["ap", "general"] {
        let inputs = root.join("krylov_1138").join(case);
        let initial = root.join("gc_811").join(case).join("initial.def");
        check(case, "pl", &inputs, &initial, &inputs);
    }
}

fn check(case: &str, mode: &str, inputs: &Path, initial: &Path, expected: &Path) {
    let output = std::env::temp_dir().join(format!(
        "mvmc-809-gc-{case}-{mode}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    fs::create_dir(&output).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_mvmc"))
        .current_dir(&output)
        .arg("-e")
        .arg(inputs.join(format!("namelist_{mode}.def")))
        .arg(initial)
        .arg("--out-dir")
        .arg(&output)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .output()
        .unwrap();
    let msg = String::from_utf8_lossy(&result.stderr);
    if mode == "refine" && !cfg!(feature = "gc-refinement") {
        assert!(!result.status.success());
        assert!(msg.contains("GC numeric zero"), "{msg}");
        assert!(!output.join("zvo_pl_out_001.dat").exists());
        fs::remove_dir_all(output).unwrap();
        return;
    }
    assert!(result.status.success(), "{msg}");
    for file in ["zvo_pl_out_001.dat", "zvo_gc_pl_number_001.dat"] {
        let actual = fs::read_to_string(output.join(file)).unwrap();
        let reference = fs::read_to_string(expected.join(file)).unwrap();
        let a: Vec<_> = actual.lines().collect();
        let e: Vec<_> = reference.lines().collect();
        assert_eq!(a.len(), e.len());
        for (a, e) in a.into_iter().zip(e) {
            if e.starts_with("# c0_re=") {
                let coeff = |line: &str| {
                    line.split_whitespace()
                        .skip(1)
                        .map(|entry| {
                            let (key, value) = entry.split_once('=').unwrap();
                            (key.to_string(), value.parse::<f64>().unwrap())
                        })
                        .collect::<Vec<_>>()
                };
                let (a, e) = (coeff(a), coeff(e));
                assert_eq!(a.len(), 4);
                for ((name, v), (key, z)) in a.into_iter().zip(e) {
                    assert_eq!(name, key);
                    assert_close(v, z, 1e-13, 1e-13, key);
                }
            } else if e.starts_with("block ") {
                // Counts, N and N² are bounded integer sums on four sites.
                let block = |line: &str| {
                    line.strip_prefix("block ")
                        .unwrap()
                        .split_whitespace()
                        .map(|v| {
                            let x = v.parse::<f64>().unwrap();
                            assert!(x >= 0. && x.fract() == 0.);
                            x as usize
                        })
                        .collect::<Vec<_>>()
                };
                assert_eq!(block(a), block(e));
            } else {
                // 64 samples and 16 leave-one-block-out solves of a complex
                // two-dimensional GEVP with condition number below 18.
                assert_numeric_text(a, e, 1e-12, 1e-13, &[], file);
            }
        }
    }
    fs::remove_dir_all(output).unwrap();
}

#[test]
fn general_apbc_matches_c() {
    run("general", "pl");
}
#[test]
fn antiparallel_complex_transfer_matches_c() {
    run("ap", "pl");
}
#[test]
fn spin_one_diagonal_matches_c() {
    run("s1", "pl");
}
#[test]
fn spin_one_transfer_refines_or_fails_closed_as_in_c() {
    run("s1", "refine");
}

#[test]
fn antiparallel_cancelling_local_energy_refines_or_fails_closed_as_in_c() {
    run("ap-accept", "refine");
}
