//! Full Expert runs against mVMC v1.5.0. See tests/fixtures/backflow_805/README.md.
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

struct Work(PathBuf);

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn check_samples(trace: &Path, expected: &Path) {
    let dump = fs::read_to_string(expected.join("state.txt")).unwrap();
    let fields: HashMap<_, Vec<_>> = dump
        .lines()
        .map(|line| {
            let mut words = line.split_whitespace();
            (words.next().unwrap(), words.collect())
        })
        .collect();
    for key in [
        "ele_idx",
        "ele_cfg",
        "ele_num",
        "ele_proj_cnt",
        "ele_spn",
        "counter",
        "draws",
        "next624",
    ] {
        let file = if key == "draws" { "draw-count" } else { key };
        let text = fs::read_to_string(trace.join(format!("sample-0/{file}.txt"))).unwrap();
        let mut actual: Vec<_> = text.split_whitespace().collect();
        if key == "counter" {
            actual.truncate(6); // C Counter_max excludes two reserved slots.
        }
        assert_eq!(actual, fields[key], "{key}");
    }
}

fn check(suffix: &str, parameters: &str, physcal: bool) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_805");
    let expected = root.join(format!("expected{suffix}"));
    let nbody = matches!(suffix, "_nbody_complex" | "_plain_complex");
    // Adding N-body observables and Hamiltonian terms leaves the sampler and other Green functions unchanged.
    let base = if suffix == "_nbody_complex" {
        root.join("expected_complex")
    } else {
        expected.clone()
    };
    let work = Work(std::env::temp_dir().join(format!("mvmc-805{suffix}-{}", std::process::id())));
    fs::create_dir(&work.0).unwrap();
    let output = work.0.join("output");
    let trace = work.0.join("trace");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mvmc"));
    command
        .current_dir(root.join("inputs"))
        .arg("-e")
        .arg(format!("namelist{suffix}.def"))
        .arg(parameters)
        .arg("--out-dir")
        .arg(&output)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1");
    if physcal {
        command.arg("--physcal-trace").arg(&trace);
    }
    let result = command.output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    if physcal {
        check_samples(&trace, &base);
    }
    let time = fs::read_to_string(output.join("zvo_time_001.dat")).unwrap();
    let counters = fs::read_to_string(base.join("time.txt")).unwrap();
    // Attempts and acceptance ratios as printed, excluding the wall clock.
    assert_eq!(
        time.lines()
            .skip(1)
            .flat_map(|line| line.split_whitespace().take(7))
            .collect::<Vec<_>>(),
        counters.split_whitespace().collect::<Vec<_>>()
    );
    let compare = |reference_dir: &Path, file: &str, absolute, relative| {
        let name = if !physcal && file == "zvo_out_001.dat" {
            "zvo_out.dat"
        } else {
            file
        };
        let actual = fs::read_to_string(output.join(name)).unwrap();
        let reference = fs::read_to_string(reference_dir.join(file)).unwrap();
        numerical_comparison::assert_numeric_text(
            actual.trim(),
            reference.trim(),
            absolute,
            relative,
            &[],
            file,
        );
    };
    // Four-particle Pfaffian ratios, followed by accumulation over 16 or 64 samples.
    compare(&expected, "zvo_out_001.dat", 1e-13, 1e-12);
    if physcal {
        compare(&base, "zvo_cisajs_001.dat", 1e-13, 1e-12);
        compare(&base, "zvo_cisajscktalt_001.dat", 1e-13, 1e-12);
        if nbody {
            compare(&expected, "zvo_NBodyG_001.dat", 1e-13, 1e-12);
        }
        if suffix.starts_with("_ls") {
            // The support header includes the verdict and the estimator quality.
            compare(&expected, "zvo_ls_support_001.dat", 1e-13, 1e-12);
            compare(&expected, "zvo_ls_qqqq_001.dat", 1e-13, 1e-12);
            compare(&expected, "zvo_ls_out_001.dat", 1e-13, 1e-12);
        }
    } else {
        // SR solves with a 1% diagonal shift, then orbital normalization.
        compare(&expected, "zqp_opt.dat", 1e-12, 1e-11);
        if suffix == "_opt_multi_complex" {
            compare(&expected, "zqp_bf_opt.dat", 1e-12, 1e-11);
            compare(&expected, "zqp_orbital_opt.dat", 1e-12, 1e-11);
        }
    }
}

#[test]
fn real_backflow_exchange_and_green_functions_match_c() {
    check("", "init.dat", true);
}

#[test]
fn complex_backflow_exchange_and_green_functions_match_c() {
    check("_complex", "complex.dat", true);
}

#[test]
fn real_backflow_sr_step_matches_c() {
    check("_opt", "init.dat", false);
}

#[test]
fn complex_backflow_sr_step_matches_c() {
    check("_opt_complex", "complex.dat", false);
}

#[test]
fn complex_backflow_antiperiodic_projection_matches_c() {
    check("_ap_complex", "complex.dat", true);
}

#[test]
fn complex_backflow_nbody_energy_and_ordered_correlations_match_c() {
    check("_nbody_complex", "complex.dat", true);
}

#[test]
fn complex_normal_nbody_energy_and_ordered_correlations_match_c() {
    check("_plain_complex", "plain.dat", true);
}

#[test]
fn complex_backflow_sr_window_and_parameter_blocks_match_c() {
    check("_opt_multi_complex", "complex.dat", false);
}

#[test]
fn real_backflow_lanczos_inconclusive_diagnostic_matches_c() {
    check("_ls", "init.dat", true);
}

#[test]
fn complex_backflow_reweighted_lanczos_matches_c() {
    check("_ls_complex", "complex.dat", true);
}
