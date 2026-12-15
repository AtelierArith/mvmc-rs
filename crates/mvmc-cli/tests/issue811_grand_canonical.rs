//! Independent GC PhysCal and dense SR outputs from mVMC 1.5.0.
//! See tests/fixtures/gc_811/README.md for the input and probe provenance.
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Work(PathBuf);

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(case: &str, opt: bool) {
    let inputs = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/gc_811")
        .join(case);
    let suffix = if opt { "_opt" } else { "" };
    let expected = inputs.join(format!("expected{suffix}"));
    let work =
        Work(std::env::temp_dir().join(format!("mvmc-811-{case}{suffix}-{}", std::process::id())));
    fs::create_dir(&work.0).unwrap();
    let output = work.0.join("output");
    let result = Command::new(env!("CARGO_BIN_EXE_mvmc"))
        .current_dir(&work.0)
        .arg("-e")
        .arg(inputs.join(format!("namelist{suffix}.def")))
        .arg(inputs.join("initial.def"))
        .arg("--out-dir")
        .arg(&output)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let compare = |file: &str, abs: f64, rel: f64| {
        let name = if opt && file == "zvo_out_001.dat" {
            "zvo_out.dat"
        } else {
            file
        };
        let path = output.join(name);
        let actual =
            fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let reference = fs::read_to_string(expected.join(file)).unwrap();
        numerical_comparison::assert_numeric_text(
            actual.trim(),
            reference.trim(),
            abs,
            rel,
            &[],
            file,
        );
    };
    // Number moments use integer occupations on 64 samples. Hamiltonian
    // and Green estimators include ratios of complex Pfaffians up to 8x8.
    compare("zvo_gc.dat", 1e-14, 1e-14);
    compare("zvo_out_001.dat", 1e-13, 1e-12);
    if opt {
        // One regularized dense SR step with 0.01 or 0.02 diagonal shift.
        compare("zqp_opt.dat", 1e-12, 1e-11);
    } else {
        compare("zvo_cisajs_001.dat", 1e-13, 1e-12);
        compare("zvo_cisajscktalt_001.dat", 1e-13, 1e-12);
        if case != "general" {
            compare("zvo_NBodyG_001.dat", 1e-13, 1e-12);
            compare("zvo_anomalousg_001.dat", 1e-13, 1e-12);
        }
    }
}

#[test]
fn gc_general_apbc_number_and_correlations_match_c() {
    run("general", false);
}

#[test]
fn gc_anti_parallel_number_and_anomalous_correlations_match_c() {
    run("ap", false);
}

#[test]
fn gc_general_apbc_dense_sr_matches_c() {
    run("general", true);
}

#[test]
fn gc_anti_parallel_dense_sr_matches_c() {
    run("ap", true);
}

#[test]
fn gc_spin_one_projection_matches_c() {
    run("s1", false);
}

#[test]
fn gc_spin_one_dense_sr_matches_c() {
    run("s1", true);
}

#[test]
fn explicit_opttrans_is_rejected_even_without_a_definition_file() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    for (path, reason) in [
        ("gc_811/general/namelist.def", "NGrandCanonical=1"),
        ("backflow_805/inputs/namelist.def", "normal BackFlow"),
        ("backflow_fsz_809/namelist_real_fixed_ls.def", "FSZ Lanczos"),
    ] {
        let path = root.join(path);
        mvmc_core::ExpertInput::parse(&path, false).unwrap();
        let err = mvmc_core::ExpertInput::parse(&path, true)
            .err()
            .expect("-o must be rejected");
        assert!(err.contains(reason) && err.contains("OptTrans"), "{err}");
    }
}

#[test]
fn gc_cli_seed_overrides_modpara_and_matches_c() {
    let inputs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gc_811/ap");
    for suffix in ["", "_pl"] {
        for seed in [42, -1] {
            let work = Work(std::env::temp_dir().join(format!(
                "mvmc-gc-seed{suffix}-{seed}-{}",
                std::process::id()
            )));
            fs::create_dir(&work.0).unwrap();
            for entry in fs::read_dir(&inputs).unwrap() {
                let file = entry.unwrap();
                if file.path().extension().is_some_and(|ext| ext == "def") {
                    fs::copy(file.path(), work.0.join(file.file_name())).unwrap();
                }
            }
            let path = work.0.join(format!("modpara{suffix}.def"));
            let text = fs::read_to_string(&path).unwrap();
            let line = text
                .lines()
                .find(|line| line.starts_with("RndSeed "))
                .unwrap();
            assert_eq!(line.split_whitespace().nth(1), Some("91807"));
            fs::write(path, text.replace(line, &format!("RndSeed {seed}"))).unwrap();

            let result = Command::new(env!("CARGO_BIN_EXE_mvmc"))
                .current_dir(&work.0)
                .arg("-e")
                .arg(format!("namelist{suffix}.def"))
                .args(["initial.def", "--seed", "91807", "--out-dir", "output"])
                .env("OPENBLAS_NUM_THREADS", "1")
                .env("OMP_NUM_THREADS", "1")
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "modpara{suffix}.def RndSeed {seed}: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            let compare = |file: &str, abs, rel| {
                let actual = fs::read_to_string(work.0.join("output").join(file)).unwrap();
                let expected =
                    fs::read_to_string(inputs.join(format!("expected{suffix}")).join(file))
                        .unwrap();
                numerical_comparison::assert_numeric_text(&actual, &expected, abs, rel, &[], file);
            };
            // Same 64-sample bounds as the ordinary GC and stabilized GEVP checks.
            if suffix == "_pl" {
                compare("zvo_pl_out_001.dat", 1e-12, 1e-13);
            } else {
                compare("zvo_out_001.dat", 1e-13, 1e-12);
                compare("zvo_gc.dat", 1e-14, 1e-14);
            }
        }
    }
}
