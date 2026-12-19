//! The sampler drift file of mVMC develop `98478590` (#743): `sampler_drift_rNNNN.dat`
//! with C's header and rows, written beside the output directory, and the
//! `Sampler component repair:` line.
//!
//! The input is `sq_l4_u4_sp_lanczos1` of `tests/fixtures/native_c_lanczos_repair`
//! (P/P 4 x 4 Hubbard U4 with SP, 32 QP components, `NExUpdatePath 1`): the repair is on
//! by default and fires naturally. `issue743_native_c_lanczos_repair.rs` compares the rows
//! with C's file; this test checks the file's structure and its own consistency.

use std::{fs, path::Path, process::Command};

use mvmc_core::sampling::repair::{drift_file_name, DRIFT_FILE_HEADER};

#[cfg(feature = "mpi")]
#[path = "support/mpi.rs"]
mod mpi;

fn fixture() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/native_c_lanczos_repair/_sources/pp_L4_U4_SP")
}

/// The scenario's inputs: `NLanczosMode=1,NDataQtySmp=2,NVMCSample=100,NVMCWarmUp=20`
/// and no Green functions (`scenarios.tsv`).
fn prepare(work: &Path) -> std::path::PathBuf {
    let inputs = work.join("in");
    fs::create_dir_all(&inputs).unwrap();
    for entry in fs::read_dir(fixture().join("inputs")).unwrap().flatten() {
        fs::copy(entry.path(), inputs.join(entry.file_name())).unwrap();
    }
    let modpara = fs::read_to_string(inputs.join("modpara.def")).unwrap();
    let modpara: String = modpara
        .lines()
        .map(|line| {
            let key = line.split_whitespace().next().unwrap_or("");
            match key {
                "NLanczosMode" => "NLanczosMode 1".to_owned(),
                "NDataQtySmp" => "NDataQtySmp 2".to_owned(),
                "NVMCSample" => "NVMCSample 100".to_owned(),
                "NVMCWarmUp" => "NVMCWarmUp 20".to_owned(),
                _ => line.to_owned(),
            }
        })
        .map(|line| line + "\n")
        .collect();
    fs::write(inputs.join("modpara.def"), modpara).unwrap();
    let namelist = fs::read_to_string(inputs.join("namelist.def")).unwrap();
    let namelist: String = namelist
        .lines()
        .filter(|line| !line.contains("OneBodyG") && !line.contains("TwoBodyG"))
        .map(|line| line.to_owned() + "\n")
        .collect();
    fs::write(inputs.join("namelist.def"), namelist).unwrap();
    inputs.join("namelist.def")
}

fn run(work: &Path, drift_log: Option<&str>) -> std::process::Output {
    prepare(work);
    run_prepared(work, Command::new(env!("CARGO_BIN_EXE_mvmc")), drift_log)
}

fn run_prepared(
    work: &Path,
    mut command: Command,
    drift_log: Option<&str>,
) -> std::process::Output {
    command
        .arg(work.join("in/namelist.def"))
        .arg("--physcal")
        .arg(fixture().join("zqp_opt.dat"))
        .args(["--seed", "1", "--mode", "real", "--out-dir"])
        .arg(work.join("out"))
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env_remove("MVMC_SAMPLER_REPAIR")
        .env_remove("MVMC_SAMPLER_DRIFT_LOG");
    if let Some(value) = drift_log {
        command.env("MVMC_SAMPLER_DRIFT_LOG", value);
    }
    command.output().unwrap()
}

fn work_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("issue743-drift-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn drift_file_has_c_header_rows_per_bin_and_a_final_total() {
    let work = work_dir("on");
    let result = run(&work, None);
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(
        stdout.contains("Sampler component repair: on; growth=1000; drift_log=1"),
        "{stdout}"
    );
    // Beside the output directory, as C writes it outside `output/`.
    let path = work.join(drift_file_name(0));
    assert!(!work.join("out").join(drift_file_name(0)).exists());
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.starts_with(DRIFT_FILE_HEADER), "{text}");
    let rows: Vec<Vec<&str>> = text
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split_whitespace().collect())
        .collect();
    // Without exceptions there are no E rows; each bin has Q, Z and R in that order.
    let kinds: Vec<&str> = rows
        .iter()
        .map(|row| row[0])
        .filter(|&k| k != "E")
        .collect();
    assert_eq!(kinds, ["Q", "Z", "R", "Q", "Z", "R", "F"], "{text}");
    let mut components = 0_u64;
    for row in rows.iter().filter(|row| row[0] == "Q") {
        assert_eq!(row.len(), 11, "{row:?}");
        // Every saved sample is measured once; the saved weights match the refactored
        // tables to rounding.
        assert_eq!(row[2], "100", "samples: {row:?}");
        assert_eq!(row[3], "0", "nonfinite: {row:?}");
        let max_drift: f64 = row[4].parse().unwrap();
        assert!(max_drift < 1e-6, "maxAbsDrift: {row:?}");
        assert_eq!(&row[5..8], ["0", "0", "0"], "gt counts: {row:?}");
        components += row[10].parse::<u64>().unwrap();
    }
    for row in rows.iter().filter(|row| row[0] == "Z") {
        assert_eq!(row.len(), 16, "{row:?}");
    }
    for row in rows.iter().filter(|row| row[0] == "R") {
        assert_eq!(row.len(), 6, "{row:?}");
    }
    let last = rows.last().unwrap();
    assert_eq!(&last[..2], ["F", "refreshTotal"]);
    // The SP state has small components: the repair fires (C did as well, phase 0.5).
    assert!(components > 0, "{text}");
    assert_eq!(last[2].parse::<u64>().unwrap(), components, "{text}");
    let _ = fs::remove_dir_all(work);
}

#[test]
fn drift_log_off_writes_no_file() {
    let work = work_dir("off");
    let result = run(&work, Some("0"));
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(String::from_utf8_lossy(&result.stdout)
        .contains("Sampler component repair: on; growth=1000; drift_log=0"));
    assert!(!work.join(drift_file_name(0)).exists());
    let _ = fs::remove_dir_all(work);
}

fn assert_drift_failure(work: &Path, result: std::process::Output, operation: &str) {
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success(), "{stderr}");
    assert_ne!(result.status.code(), Some(124), "MPI timeout: {stderr}");
    assert!(
        stderr.contains(&format!("{operation} drift summary")),
        "{stderr}"
    );
    // C 1.5.0 has not produced support or observable data when the
    // log fails. Some output files may already have been opened empty.
    for file in fs::read_dir(work.join("out")).unwrap().flatten() {
        if !file.file_name().to_string_lossy().contains("_time_") {
            assert_eq!(file.metadata().unwrap().len(), 0, "{file:?}");
        }
    }
}

#[test]
fn blocked_drift_path_stops_before_sampling() {
    let work = work_dir("blocked");
    fs::create_dir(work.join(drift_file_name(0))).unwrap();
    assert_drift_failure(&work, run(&work, None), "open");
    assert_eq!(
        fs::metadata(work.join("out/zvo_time_001.dat"))
            .unwrap()
            .len(),
        0
    );
    fs::remove_dir_all(work).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn first_bin_flush_error_precedes_support_failure() {
    let work = work_dir("full");
    prepare_short_bin(&work);
    std::os::unix::fs::symlink("/dev/full", work.join(drift_file_name(0))).unwrap();
    let result = run_prepared(&work, Command::new(env!("CARGO_BIN_EXE_mvmc")), None);
    assert_drift_failure(&work, result, "write");
    fs::remove_dir_all(work).unwrap();
}

fn prepare_short_bin(work: &Path) {
    prepare(work);
    let path = work.join("in/modpara.def");
    let text = fs::read_to_string(&path).unwrap();
    fs::write(path, text.replace("NVMCSample 100", "NVMCSample 8")).unwrap();
}

#[test]
fn support_failure_keeps_the_measured_bin_without_final_total() {
    let work = work_dir("support");
    prepare_short_bin(&work);
    let result = run_prepared(&work, Command::new(env!("CARGO_BIN_EXE_mvmc")), None);
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("support inconclusive"), "{stderr}");
    for suffix in ["out", "var", "ls_out", "ls_qqqq"] {
        let out = work.join("out");
        assert_eq!(
            fs::metadata(out.join(format!("zvo_{suffix}_001.dat")))
                .unwrap()
                .len(),
            0
        );
        assert!(!out.join(format!("zvo_{suffix}_002.dat")).exists());
    }
    let text = fs::read_to_string(work.join(drift_file_name(0))).unwrap();
    let rows: Vec<_> = text.lines().filter(|line| !line.starts_with('#')).collect();
    // C 1.5.0 vmccal.c SamplerRepairCloseBin runs before the support audit.
    assert_eq!(rows.len(), 3, "{text}");
    let q: Vec<_> = rows[0].split_whitespace().collect();
    assert_eq!(&q[..4], ["Q", "0", "8", "0"]);
    // C 1.5.0 serial, seed 1. The largest drift (~4.3e-9) is
    // below the first 1e-6 reporting threshold on both backends.
    assert!((0.0..1e-6).contains(&q[4].parse::<f64>().unwrap()));
    assert_eq!(&q[5..], ["0", "0", "0", "118", "34", "66"]);
    assert_eq!(rows[1], "Z 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0");
    assert_eq!(rows[2], "R 0 0 0 0 0");
    fs::remove_dir_all(work).unwrap();
}

#[cfg(feature = "mpi")]
#[test]
#[ignore = "requires a live MPI launcher; run explicitly in the MPI verification environment"]
fn drift_failure_on_nonroot_stops_the_group_before_output() {
    for operation in [
        "open",
        #[cfg(target_os = "linux")]
        "write",
    ] {
        let work = work_dir(&format!("mpi-{operation}"));
        prepare(&work);
        let path = work.join(drift_file_name(1));
        if operation == "open" {
            fs::create_dir(path).unwrap();
        } else {
            #[cfg(target_os = "linux")]
            std::os::unix::fs::symlink("/dev/full", path).unwrap();
        }
        let mut command = mpi::cli_command("60s");
        command.args(["-n", "2", env!("CARGO_BIN_EXE_mvmc")]);
        let result = run_prepared(&work, command, None);
        assert_drift_failure(&work, result, operation);
        fs::remove_dir_all(work).unwrap();
    }
}

/// C 1.5.0 fbe4d1da, Linux x86_64 MPICH, OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1.
/// Run `mpiexec -n 3 vmc.out -m 2 dirs.txt namelist.def zqp_opt.dat` and repeat
/// with four ranks in a fresh directory. Only group leaders change directory.
#[cfg(feature = "mpi")]
#[test]
#[ignore = "requires a live MPI launcher; run explicitly in the MPI verification environment"]
fn multidef_drift_files_are_named_after_the_world_rank() {
    for (world, short) in [(3_usize, false), (4, false), (4, true)] {
        let work = work_dir(&format!("multidef-{world}-{short}"));
        for dir in ["a", "b"] {
            if short {
                prepare_short_bin(&work.join(dir));
            } else {
                prepare(&work.join(dir));
            }
            // `prepare` writes `<dir>/in`; a group runs in its own directory.
            for entry in fs::read_dir(work.join(dir).join("in")).unwrap().flatten() {
                fs::copy(entry.path(), work.join(dir).join(entry.file_name())).unwrap();
            }
            fs::copy(
                fixture().join("zqp_opt.dat"),
                work.join(dir).join("zqp_opt.dat"),
            )
            .unwrap();
        }
        fs::write(work.join("dirs.txt"), "a\nb\n").unwrap();
        let output = mpi::cli_command("120s")
            .current_dir(&work)
            .args(["-n", &world.to_string(), env!("CARGO_BIN_EXE_mvmc")])
            .args(["-m", "2", "dirs.txt", "namelist.def", "zqp_opt.dat"])
            .env_remove("MVMC_SAMPLER_REPAIR")
            .env_remove("MVMC_SAMPLER_DRIFT_LOG")
            .output()
            .unwrap();
        assert!(
            output.status.success() != short,
            "{world} ranks: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        if short {
            assert_ne!(
                output.status.code(),
                Some(124),
                "MPI support audit timed out"
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(stderr.contains("support inconclusive"), "{stderr}");
        }
        if world == 4 {
            check_support_groups(&work, short);
        }
        let followers = if world == 3 { vec![1] } else { vec![1, 3] };
        for (dir, ranks) in [("a", vec![0]), ("b", vec![2]), (".", followers)] {
            let mut names: Vec<String> = fs::read_dir(work.join(dir))
                .unwrap()
                .flatten()
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .filter(|name| name.starts_with("sampler_drift_"))
                .collect();
            names.sort();
            let expected: Vec<String> = ranks.into_iter().map(drift_file_name).collect();
            assert_eq!(names, expected, "{world} ranks, group {dir}");
        }
        let _ = fs::remove_dir_all(work);
    }
}

#[cfg(feature = "mpi")]
fn check_support_groups(work: &Path, short: bool) {
    // C 1.5.0 fbe4d1da, MPICH 4.2.0. Two groups with two ranks
    // each. Only sixteen pooled samples in a short bin fail strict support.
    let (status, rows) = if short {
        ("inconclusive", "16")
    } else {
        ("pass", "200")
    };
    for group in ["a", "b"] {
        let out = work.join(group).join("output");
        let first = fs::read_to_string(out.join("zvo_ls_support_001.dat")).unwrap();
        assert!(
            first
                .lines()
                .next()
                .unwrap()
                .contains(&format!("mode=strict result={status} ")),
            "{first}"
        );
        assert_eq!(
            first.lines().nth(2).unwrap().split_whitespace().next(),
            Some(rows)
        );
        assert_eq!(out.join("zvo_ls_support_002.dat").exists(), !short);
    }
    if short {
        // Every rank closed the measured bin, then stopped before bin 2 and the final total.
        for (rank, dir) in ["a", ".", "b", "."].into_iter().enumerate() {
            let drift = fs::read_to_string(work.join(dir).join(drift_file_name(rank))).unwrap();
            let rows: Vec<_> = drift.lines().filter(|s| !s.starts_with('#')).collect();
            assert_eq!(rows.len(), 3, "{drift}");
            let q: Vec<_> = rows[0].split_whitespace().collect();
            assert_eq!(&q[..4], ["Q", "0", "8", "0"]);
            // Both C maxima are below 1e-9. Use C's first drift count threshold.
            assert!((0.0..1e-6).contains(&q[4].parse::<f64>().unwrap()));
            let counts = if rank % 2 == 0 {
                ["117", "20", "36"]
            } else {
                ["200", "44", "75"]
            };
            assert_eq!(&q[8..], counts);
        }
    }
}
