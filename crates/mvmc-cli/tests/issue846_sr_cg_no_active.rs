//! Empty SR-CG active sets against the C 1.5.0 diagnostics.
#[cfg(feature = "mpi")]
#[path = "support/mpi.rs"]
mod mpi;

use std::fs;
use std::path::Path;
use std::process::Command;

fn check(case: &str, mut command: Command) {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/sr_cg_no_active_846");
    let run = std::env::temp_dir().join(format!("mvmc-846-{}-{case}", std::process::id()));
    fs::create_dir(&run).unwrap();
    for entry in fs::read_dir(fixture.join("inputs")).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), run.join(entry.file_name())).unwrap();
    }
    let edit = |name: &str, old: &str, new: &str| {
        let path = run.join(name);
        let source = fs::read_to_string(&path).unwrap();
        assert!(source.contains(old), "{name}: {old:?}");
        fs::write(path, source.replace(old, new)).unwrap();
    };
    if case != "plain" {
        edit("modpara.def", "NSRCG           1", "NSRCG 2");
    }
    if case == "diag-scale" {
        edit("orbitalidx.def", "ComplexType          0", "ComplexType 1");
    }
    if case.ends_with("cut") {
        edit(
            "modpara.def",
            "DSROptRedCut   0.0000000100",
            "DSROptRedCut 2.0",
        );
        let flags = run.join("gutzwilleridx.def");
        let source = fs::read_to_string(&flags).unwrap();
        let (body, last) = source.trim_end().rsplit_once('\n').unwrap();
        assert_eq!(last.split_whitespace().collect::<Vec<_>>(), ["1", "0"]);
        fs::write(flags, format!("{body}\n1 1\n")).unwrap();
    }
    let output = command
        .current_dir(&run)
        .args(["-e", "namelist.def", "initial.def", "--out-dir", "out"])
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{case}: {stderr}");
    let expected =
        |suffix| fs::read_to_string(fixture.join(format!("expected/{case}.{suffix}"))).unwrap();
    let warnings: Vec<_> = stderr
        .lines()
        .filter(|line| line.contains("SR-CG has no active"))
        .collect();
    assert_eq!(warnings, [expected("stderr").trim()]);

    let actual = fs::read_to_string(run.join("out/zvo_SRinfo.dat")).unwrap();
    let reference = expected("dat");
    let mut actual = actual.lines();
    let mut reference = reference.lines();
    assert_eq!(actual.next(), reference.next());
    let rows: Vec<_> = actual.collect();
    assert_eq!(rows.len(), 4);
    let reference: Vec<_> = reference.collect();
    assert_eq!(rows.len(), reference.len());
    for (row, expected) in rows.iter().zip(reference) {
        let row: Vec<_> = row.split_whitespace().collect();
        let expected: Vec<_> = expected.split_whitespace().collect();
        assert_eq!(row.len(), 9);
        assert_eq!(expected.len(), row.len());
        assert_eq!(row[..4], expected[..4]);
        assert_eq!(row[6..], ["0.00000e+00", "-1", "0"]);
        assert_eq!(row[6..], expected[6..]);
        for i in 4..6 {
            let actual = row[i].parse::<f64>().unwrap();
            let reference = expected[i].parse::<f64>().unwrap();
            // The diagnostic prints five digits after the decimal. Near zero,
            // the sampled subtraction of the squared mean amplifies roundoff.
            assert!(
                (actual - reference).abs() <= 2e-14 + 1e-5 * reference.abs(),
                "{case}: diagonal extremum {actual} vs C {reference}"
            );
        }
    }

    let history = fs::read_to_string(run.join("out/zvo_var_001.dat")).unwrap();
    assert_eq!(history.lines().count(), 4);
    let mut rows = history
        .lines()
        .map(|line| line.split_whitespace().skip(6).collect::<Vec<_>>());
    let initial = rows.next().unwrap();
    let c_parameters = fs::read_to_string(fixture.join("expected/parameters.dat")).unwrap();
    let c_parameters: Vec<_> = c_parameters.split_whitespace().collect();
    assert_eq!(initial.len(), c_parameters.len());
    let restart = fs::read_to_string(run.join("out/zqp_opt.dat")).unwrap();
    let final_parameters: Vec<_> = restart.split_whitespace().skip(6).collect();
    assert_eq!(final_parameters.len(), c_parameters.len());
    for values in [&initial, &final_parameters] {
        for (&rust, &c) in values.iter().zip(&c_parameters) {
            let rust = rust.parse::<f64>().unwrap();
            let c = c.parse::<f64>().unwrap();
            assert!(
                (rust - c).abs() <= 2e-14 * (1.0 + c.abs()),
                "{case}: parameter {rust} vs C {c}"
            );
        }
    }
    for row in rows {
        assert_eq!(row, initial, "{case}: serialized parameter history changed");
    }
    fs::remove_dir_all(run).unwrap();
}

#[test]
fn all_fixed_and_diagonal_cut_emit_c_sr_cg_diagnostics() {
    for case in ["plain", "diag-scale", "cut"] {
        check(case, Command::new(env!("CARGO_BIN_EXE_mvmc")));
    }
}

#[cfg(feature = "mpi")]
#[test]
#[ignore = "requires an external two-rank MPI launcher"]
fn empty_cg_under_mpi_has_one_warning_and_one_row_per_step() {
    let mut command = mpi::cli_command("60s");
    command.args(["-n", "2", env!("CARGO_BIN_EXE_mvmc")]);
    check("mpi-cut", command);
}
