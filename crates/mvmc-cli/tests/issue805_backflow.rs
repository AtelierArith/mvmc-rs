//! Full Expert runs against mVMC v1.5.0. See tests/fixtures/backflow_805/README.md.
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

use std::{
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

#[path = "../../../tests/support/c_sampler_state.rs"]
mod c_sampler_state;

fn check(suffix: &str, parameters: &str, physcal: bool) {
    check_path(suffix, parameters, physcal, "");
}

fn check_path(suffix: &str, parameters: &str, physcal: bool, flag: &str) {
    check_run(suffix, parameters, physcal, flag, None);
}

fn check_run(suffix: &str, parameters: &str, physcal: bool, flag: &str, drift: Option<bool>) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_805");
    let expected = root.join(format!("expected{suffix}"));
    let nbody = matches!(suffix, "_nbody_complex" | "_plain_complex");
    // Adding N-body observables and Hamiltonian terms leaves the sampler and other Green functions unchanged.
    let base = if suffix == "_nbody_complex" {
        root.join("expected_complex")
    } else {
        expected.clone()
    };
    let work = Work(std::env::temp_dir().join(format!(
        "mvmc-805{suffix}-{flag}-{drift:?}-{}",
        std::process::id()
    )));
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
        .env("MVMC_BF_FORCE_CANONICAL_NONFSZ", flag)
        .env_remove("MVMC_SAMPLER_REPAIR")
        .env_remove("MVMC_SAMPLER_DRIFT_LOG")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1");
    if let Some(enabled) = drift {
        command.env("MVMC_SAMPLER_DRIFT_LOG", if enabled { "1" } else { "0" });
    }
    if physcal {
        command.arg("--physcal-trace").arg(&trace);
    }
    let result = command.output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    if suffix.is_empty() || suffix == "_complex" {
        let stdout = String::from_utf8_lossy(&result.stdout);
        let expected = if flag == "1" {
            "canonical (reason=forced_canonical, force_canonical=1, APFlag=0)"
        } else {
            "legacy (reason=identity_all_positive, force_canonical=0, APFlag=0)"
        };
        assert!(stdout.contains(expected), "{stdout}");
    }
    if physcal {
        c_sampler_state::check_samples(&trace, &base.join("state.txt"));
    }
    if matches!(suffix, "" | "_complex" | "_ls" | "_ls_complex") {
        let enabled = drift.unwrap_or(suffix.starts_with("_ls"));
        let stdout = String::from_utf8_lossy(&result.stdout);
        let status = format!(
            "Sampler component repair: off; growth=1000; drift_log={}",
            u8::from(enabled)
        );
        assert!(stdout.contains(&status), "{stdout}");
        let name = "sampler_drift_r0000.dat";
        let path = work.0.join(name);
        assert!(!output.join(name).exists());
        if enabled {
            // Only Q.maxAbsDrift is floating point. Rebuilding the small
            // occupied block and subtracting two log weights loses a few ulps.
            numerical_comparison::assert_numeric_text(
                &fs::read_to_string(path).unwrap(),
                &fs::read_to_string(expected.join(name)).unwrap(),
                1e-13,
                0.0,
                &[],
                name,
            );
        } else {
            assert!(!path.exists());
        }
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

#[test]
fn backflow_drift_override_preserves_c_sampler_state_and_observables() {
    // The four default runs above check the opposite setting against the
    // same C saved configurations, counters, draws, next 624 words and outputs.
    for (suffix, params) in [("", "init.dat"), ("_complex", "complex.dat")] {
        check_run(suffix, params, true, "", Some(true));
        check_run(&format!("_ls{suffix}"), params, true, "", Some(false));
    }
}

// See tests/fixtures/nbody_fsz_809/README.md for the independent v1.5.0 runs.
#[test]
fn fsz_nbody_functions_and_energy_match_c_at_both_batch_sizes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/nbody_fsz_809");
    for kind in ["real", "complex", "backflow"] {
        let expected = root.join(format!("expected_{kind}"));
        let (parameters, state) = if kind == "backflow" {
            let bf = root.join("../backflow_fsz_809");
            (
                bf.join("initial_complex.dat"),
                bf.join("expected_complex_free/state.txt"),
            )
        } else {
            (
                root.join(format!("initial_{kind}.dat")),
                expected.join("state.txt"),
            )
        };
        for batch in ["1", "16"] {
            let work = Work(
                std::env::temp_dir()
                    .join(format!("mvmc-809-{kind}-{batch}-{}", std::process::id())),
            );
            fs::create_dir(&work.0).unwrap();
            let output = work.0.join("output");
            let trace = work.0.join("trace");
            let result = Command::new(env!("CARGO_BIN_EXE_mvmc"))
                .current_dir(&root)
                .arg("-e")
                .arg(format!("namelist_{kind}.def"))
                .arg(&parameters)
                .arg("--out-dir")
                .arg(&output)
                .arg("--physcal-trace")
                .arg(&trace)
                .env("OPENBLAS_NUM_THREADS", "1")
                .env("OMP_NUM_THREADS", "1")
                .env("MVMC_RS_MEASURE_BATCH", batch)
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            c_sampler_state::check_samples(&trace, &state);
            for file in ["zvo_out_001.dat", "zvo_NBodyG_001.dat"] {
                // Four-electron Pfaffian ratios accumulated over 64 samples.
                numerical_comparison::assert_numeric_text(
                    fs::read_to_string(output.join(file)).unwrap().trim(),
                    fs::read_to_string(expected.join(file)).unwrap().trim(),
                    1e-13,
                    1e-12,
                    &[],
                    format!("{kind} batch {batch} {file}"),
                );
            }
        }
    }
}

#[test]
fn canonical_override_preserves_c_samples_and_observables() {
    check_path("", "init.dat", true, "0");
    check_path("", "init.dat", true, "1");
    check_path("_complex", "complex.dat", true, "1");
}

#[test]
fn invalid_backflow_path_fails_before_output() {
    let work = Work(std::env::temp_dir().join(format!("mvmc-invalid-bf-{}", std::process::id())));
    fs::create_dir(&work.0).unwrap();
    let output = work.0.join("output");
    let result = Command::new(env!("CARGO_BIN_EXE_mvmc"))
        .current_dir(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_805/inputs"),
        )
        .args(["-e", "namelist.def", "init.dat", "--out-dir"])
        .arg(&output)
        .env("MVMC_BF_FORCE_CANONICAL_NONFSZ", "01")
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("BackFlow path flags require 0 or 1"));
    assert!(!output.exists());
}
