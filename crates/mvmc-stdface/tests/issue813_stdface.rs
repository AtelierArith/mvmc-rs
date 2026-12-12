//! C 1.5.0 StdFace, pin b6ce424a. See tests/fixtures/stdface_813.
use mvmc_stdface::{stdface_main_bytes_in, StdFaceError};
use std::fs;
use std::path::{Path, PathBuf};

#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

struct Work(PathBuf);
impl Work {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mvmc-813-{}-{name}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/stdface_813")
}

#[test]
fn native_order_distance_cutoffs_and_short_sr_match_c() {
    let out = Work::new("native");
    let dir = fixture();
    let input = fs::read(dir.join("stan.in")).unwrap();
    stdface_main_bytes_in("stan.in", Some(&input), &dir, &out.0).unwrap();
    for name in [
        "modpara",
        "trans",
        "initial",
        "exchange",
        "hund",
        "pairhopp",
        "coulombintra",
        "coulombinter",
    ] {
        let file = format!("{name}.def");
        let actual = fs::read_to_string(out.0.join(&file)).unwrap();
        let expected = fs::read_to_string(dir.join("expected").join(&file)).unwrap();
        // At most a few products per term. Allow the last printed decimal
        // plus roundoff while keeping every integer index exact.
        numerical_comparison::assert_numeric_text(&actual, &expected, 1e-15, 2e-15, &[], name);
    }
}

#[test]
fn unused_3d_parameters_are_rejected_even_when_zero() {
    let out = Work::new("3d");
    for lattice in ["orthorhombic", "fcc", "pyrochlore"] {
        for model in ["SpinGC", "HubbardGC", "KondoGC"] {
            for key in ["t0''", "V2''", "J1''xy", "J'"] {
                if key == "J'" && model == "SpinGC" && lattice != "pyrochlore" {
                    continue;
                }
                let input = format!("lattice = \"{lattice}\"\nmodel = \"{model}\"\nL = 2\nW = 1\nHeight = 1\n{key} = 0\n");
                let err = stdface_main_bytes_in("stan.in", Some(input.as_bytes()), &out.0, &out.0)
                    .unwrap_err();
                assert_eq!(err.error, StdFaceError::Exit(-1));
                assert!(
                    err.log
                        .contains(&format!("{key} is SPECIFIED but will NOT be USED")),
                    "{input}\n{err:?}"
                );
            }
        }
    }
}

#[test]
fn malformed_wannier_inputs_report_file_line_and_cause() {
    let out = Work::new("bad");
    let dir = fixture();
    let input = fs::read(dir.join("stan.in")).unwrap();
    for file in ["geom", "hr", "ur", "jr", "dr"] {
        let file = format!("zvo_{file}.dat");
        fs::copy(dir.join(&file), out.0.join(&file)).unwrap();
    }
    let reject = |file: &str, contents: &str, problem: &str| {
        let file = format!("zvo_{file}.dat");
        fs::write(out.0.join(&file), contents).unwrap();
        let err = stdface_main_bytes_in("stan.in", Some(&input), &out.0, &out.0).unwrap_err();
        assert_eq!(err.error, StdFaceError::Exit(-1));
        assert!(
            err.stderr
                .contains(&format!("Wannier90 input {file}, line "))
                && err.stderr.contains(problem),
            "{err:?}"
        );
        fs::copy(dir.join(&file), out.0.join(&file)).unwrap();
    };
    reject("geom", "nan 0 0\n", "nonfinite lattice vector");
    reject(
        "geom",
        "1 0 0\n0 1 0\n0 0 1\n2147483647\n",
        "dimensions are too large",
    );
    reject(
        "geom",
        "1 0 0\n0 1 0\n0 0 1\n1\n0 inf 0",
        "nonfinite Wannier centre",
    );
    for file in ["hr", "ur", "jr", "dr"] {
        reject(file, "comment\n1\n1\n", "fewer orbitals");
        reject(file, "comment\n2\n1\n0\n", "degeneracy must be positive");
        reject(
            file,
            "comment\n2\n1\n1\n0 0 0 1 1 1\n",
            "expected a real value",
        );
        reject(
            file,
            "comment\n2\n1\n1\n0 0 0 1 1 1 0\n0 0 0 1 1 1 0",
            "duplicate orbital pair",
        );
        reject(
            file,
            "comment\n2\n1\n1\n0 0 0 1 1 1 0\n1 0 0 1 2 1 0",
            "inconsistent R",
        );
        let valid = fs::read_to_string(dir.join(format!("zvo_{file}.dat"))).unwrap();
        reject(file, &(valid + "0 0 0 1 1 1 0"), "extra matrix records");
    }
    let density = fs::read_to_string(dir.join("zvo_dr.dat")).unwrap();
    reject(
        "dr",
        &density.replace("-1 0 0 ", "-2147483647 0 0 "),
        "density R extent is too large",
    );
}
