//! Skipped SR-CG columns must contribute zero, including the weight row.
//! See tmisawa/Julia-mVMC#137 for the C 1.5.0 uninitialized column.
use std::{fs, path::Path, process::Command};

#[test]
fn skipped_reweighted_sample_does_not_remove_active_parameter() {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/reweight_1110/skipped");
    let run = std::env::temp_dir().join(format!("mvmc-1110-{}", std::process::id()));
    fs::create_dir(&run).unwrap();
    for entry in fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), run.join(entry.file_name())).unwrap();
    }
    let output = Command::new(env!("CARGO_BIN_EXE_mvmc"))
        .current_dir(&run)
        .args(["-e", "namelist.def", "initial.def", "--out-dir", "out"])
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let info = fs::read_to_string(run.join("out/zvo_SRinfo.dat")).unwrap();
    let slots: Vec<_> = info.lines().nth(1).unwrap().split_whitespace().collect();
    assert_eq!(&slots[..4], ["4", "1", "3", "0"]);
    let parameters = fs::read_to_string(run.join("out/zqp_opt.dat")).unwrap();
    let values: Vec<f64> = parameters
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    // Two equally weighted rows with (E,O)=(0,0),(1,1). Only one
    // scalar CG update, so allow rounding of the shift and division.
    assert!((values[0] - 0.5).abs() < 1e-14);
    assert!((values[9] + 0.02 / 1.01).abs() < 1e-14);
    fs::remove_dir_all(run).unwrap();
}
