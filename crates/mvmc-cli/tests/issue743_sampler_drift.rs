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
    let namelist = prepare(work);
    let mut command = Command::new(env!("CARGO_BIN_EXE_mvmc"));
    command
        .arg(namelist)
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

/// MultiDef (`-m 2`) at 3 and 4 ranks: the drift files carry the `MPI_COMM_WORLD` rank, as
/// native C develop `98478590` does for the same inputs (ranks 0, 2 lead the groups at both
/// world sizes; it was run by hand, Linux aarch64, Open MPI 4.1.4). C leaves the files of
/// the other ranks in the launch directory, Rust writes them in the group's directory.
#[cfg(feature = "mpi")]
#[test]
#[ignore = "requires a live MPI launcher; run explicitly in the MPI verification environment"]
fn multidef_drift_files_are_named_after_the_world_rank() {
    for (world, a_ranks) in [(3_usize, 2_usize), (4, 2)] {
        let work = work_dir(&format!("multidef-{world}"));
        for dir in ["a", "b"] {
            prepare(&work.join(dir));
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
        let version = Command::new("mpirun").arg("--version").output().unwrap();
        let open_mpi = String::from_utf8_lossy(&version.stdout).contains("Open MPI")
            || String::from_utf8_lossy(&version.stdout).contains("OpenRTE");
        let mut command = Command::new("timeout");
        command.args(["--kill-after=5s", "120s", "mpirun"]);
        if open_mpi {
            command.arg("--oversubscribe");
        }
        let output = command
            .current_dir(&work)
            .args(["-n", &world.to_string(), env!("CARGO_BIN_EXE_mvmc")])
            .args(["-m", "2", "dirs.txt", "namelist.def", "zqp_opt.dat"])
            .env("OMPI_ALLOW_RUN_AS_ROOT", "1")
            .env("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", "1")
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env_remove("MVMC_SAMPLER_REPAIR")
            .env_remove("MVMC_SAMPLER_DRIFT_LOG")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{world} ranks: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        for (dir, ranks) in [("a", 0..a_ranks), ("b", a_ranks..world)] {
            let mut names: Vec<String> = fs::read_dir(work.join(dir))
                .unwrap()
                .flatten()
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .filter(|name| name.starts_with("sampler_drift_"))
                .collect();
            names.sort();
            let expected: Vec<String> = ranks.map(drift_file_name).collect();
            assert_eq!(names, expected, "{world} ranks, group {dir}");
        }
        let _ = fs::remove_dir_all(work);
    }
}
