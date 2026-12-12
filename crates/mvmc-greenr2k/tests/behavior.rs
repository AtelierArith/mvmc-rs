//! Behaviour that is not a plain parity check: error paths, the FullDiag branch
//! (which gfortran cannot run) and the command-line contract.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/greenr2k")
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn work_dir(case: &str, tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("greenr2k-{tag}-{case}"));
    let _ = fs::remove_dir_all(&dir);
    copy_dir(&fixtures().join(case).join("inputs"), &dir);
    dir
}

#[test]
fn missing_two_body_index_lists_it_and_stops() {
    let dir = work_dir("chain6_missing_index", "behavior");
    let mut stdout = Vec::new();
    let err = mvmc_greenr2k::run("namelist.def", "geometry.dat", &dir, &mut stdout).unwrap_err();
    assert!(matches!(err, mvmc_greenr2k::Error::MissingIndices));
    let expected =
        fs::read_to_string(fixtures().join("chain6_missing_index/expected/stdout.txt")).unwrap();
    // Signed zeros of the reciprocal vectors are not a contract (LAPACK prints -0.0).
    let unsigned = |text: &str| text.replace("-0.0000000000", " 0.0000000000");
    assert_eq!(
        unsigned(&String::from_utf8(stdout).unwrap()),
        unsigned(&expected)
    );
    assert!(!dir.join("kpath.gp").exists());
}

#[test]
fn missing_index_exit_status_and_diagnostic_match_fortran() {
    let expected = fixtures().join("chain6_missing_index/expected");
    let status: i32 = fs::read_to_string(expected.join("exit_code.txt"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert_ne!(status, 0);
    let dir = work_dir("chain6_missing_index", "cli");
    let out = Command::new(env!("CARGO_BIN_EXE_greenr2k"))
        .args(["namelist.def", "geometry.dat"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(status));
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        fs::read_to_string(expected.join("stderr.txt")).unwrap()
    );
}

#[test]
fn command_line_runs_in_the_current_directory() {
    let dir = work_dir("chain6_mvmc", "cli");
    let out = Command::new(env!("CARGO_BIN_EXE_greenr2k"))
        .args(["namelist.def", "geometry.dat"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(out.status.success());
    let expected = fs::read_to_string(fixtures().join("chain6_mvmc/expected/stdout.txt")).unwrap();
    assert_eq!(
        String::from_utf8(out.stdout).unwrap().lines().count(),
        expected.lines().count()
    );
    assert!(dir.join("output/zvo_corr.dat").exists());
    assert!(dir.join("kpath.gp").exists());
}

#[test]
fn usage_error_without_arguments() {
    let out = Command::new(env!("CARGO_BIN_EXE_greenr2k"))
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8(out.stderr).unwrap().starts_with("Usage:"));
}

#[test]
fn file_names_with_slashes_quotes_and_long_records_are_decoded_before_length_checks() {
    let dir = work_dir("chain6_mvmc", "long-record");
    fs::create_dir(dir.join("subdir")).unwrap();
    let long = format!("subdir/{}.def", "x".repeat(245));
    fs::rename(dir.join("greenone.def"), dir.join(&long)).unwrap();
    fs::rename(dir.join("greentwo.def"), dir.join("two's body.def")).unwrap();
    let pad = " ".repeat(600);
    let namelist = format!(
        "{pad}ModPara\t\"./modpara.def\"\nOneBodyG {long}\n{pad}TwoBodyG\t'two''s body.def'\n"
    );
    fs::write(dir.join("namelist.def"), namelist).unwrap();
    mvmc_greenr2k::run("namelist.def", "geometry.dat", &dir, &mut Vec::new()).unwrap();
    assert!(dir.join("output/zvo_corr.dat").is_file());
}

#[test]
fn output_dir_applies_to_full_diag_header_correlations_and_results() {
    let dir = work_dir("chain6_lobcg", "outputdir");
    let output = dir.join("path,one/data");
    fs::create_dir(dir.join("path,one")).unwrap();
    fs::rename(dir.join("output"), &output).unwrap();
    fs::write(dir.join("calcmod.def"), "CalcType 2\n").unwrap();
    fs::write(
        dir.join("modpara.def"),
        "Nsite\n6\nOutputDir path,one/data\nCDataFileHead zvo\n",
    )
    .unwrap();
    fs::write(
        output.join("CHECK_Memory.dat"),
        "\tMAX  DIMENSION\tidim_max = +002\t\n",
    )
    .unwrap();
    mvmc_greenr2k::run("namelist.def", "geometry.dat", &dir, &mut Vec::new()).unwrap();
    assert!(output.join("zvo_corr_eigen0.dat").is_file());
    assert!(output.join("zvo_corr_eigen1.dat.frmsf").is_file());
    assert!(dir.join("kpath.gp").is_file());
    assert!(!dir.join("output").exists());
}

fn assert_rejected(dir: &Path, message: &str) {
    let err = mvmc_greenr2k::run("namelist.def", "geometry.dat", dir, &mut Vec::new()).unwrap_err();
    assert!(err.to_string().contains(message), "{err}");
    assert!(!dir.join("kpath.gp").exists());
    assert!(!fs::read_dir(dir.join("output")).unwrap().any(|e| e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with("zvo_corr")));
}

#[test]
fn file_names_require_a_complete_value_on_the_same_record() {
    let dir = work_dir("chain6_mvmc", "bad-path");
    for (record, reason) in [
        ("OneBodyG\n greenone.def", "Missing value for file name."),
        ("OneBodyG 'greenone.def", "Invalid quoted file name."),
        ("OneBodyG 'greenone.def'junk", "Invalid quoted file name."),
        ("OneBodyG \"\"", "name of the OneBodyG file is empty"),
    ] {
        fs::write(
            dir.join("namelist.def"),
            format!("ModPara modpara.def\n{record}\nTwoBodyG greentwo.def\n"),
        )
        .unwrap();
        assert_rejected(&dir, reason);
    }
    let long = format!("subdir/{}", "x".repeat(250));
    for value in [long.clone(), format!("\"{long}\"")] {
        fs::write(dir.join("namelist.def"), format!("OneBodyG {value}\n")).unwrap();
        assert_rejected(&dir, "File name too long.");
    }
}

#[test]
fn missing_inputs_are_reported_without_creating_them() {
    let dir = work_dir("chain6_mvmc", "missing");
    let path = dir.join("greenone.def");
    fs::remove_file(&path).unwrap();
    assert_rejected(&dir, "Cannot open the OneBodyG file");
    assert!(!path.exists());
}

#[test]
fn full_diag_requires_one_positive_integer_on_the_first_record() {
    let dir = work_dir("chain6_lobcg", "bad-dimension");
    fs::write(dir.join("calcmod.def"), "CalcType 2\n").unwrap();
    let path = dir.join("output/CHECK_Memory.dat");
    for record in [
        "",
        "other=1",
        "MAX DIMENSION idim_max",
        "\nMAX DIMENSION idim_max=2",
    ] {
        fs::write(&path, record).unwrap();
        assert_rejected(&dir, "Cannot read idim_max");
    }
    for value in [
        "",
        "0",
        "-1",
        "/",
        ",",
        "+",
        "abc",
        "1.5",
        "1 2",
        "2147483648",
        &format!("1{}junk", " ".repeat(512)),
    ] {
        fs::write(&path, format!("MAX DIMENSION idim_max={value}\n")).unwrap();
        assert_rejected(&dir, "Cannot read idim_max");
    }
}
