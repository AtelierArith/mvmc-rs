//! Native v1.5.0 FSZ PhysCal cases documented in tests/fixtures/fsz_lanczos_809.
#[path = "../../../tests/support/c_sampler_state.rs"]
mod c_sampler_state;
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

use std::{fs, path::Path, process::Command};

fn check(kind: &str, spin: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/fsz_lanczos_809");
    let case = format!("{kind}_{spin}");
    let expected = root.join(format!("expected_{case}"));
    let work = std::env::temp_dir().join(format!("mvmc-fsz-lanczos-{case}-{}", std::process::id()));
    fs::create_dir(&work).unwrap();
    let output = work.join("output");
    let trace = work.join("trace");
    let result = Command::new(env!("CARGO_BIN_EXE_mvmc"))
        .current_dir(&root)
        .arg("-e")
        .arg(format!("namelist_{case}.def"))
        .arg(format!("initial_{kind}.dat"))
        .arg("--out-dir")
        .arg(&output)
        .arg("--physcal-trace")
        .arg(&trace)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{case}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    c_sampler_state::check_samples(&trace, &expected.join("state.txt"));
    // Four-particle amplitudes and up to four powers in the 64-sample moments.
    for file in [
        "zvo_out_001.dat",
        "zvo_cisajs_001.dat",
        "zvo_cisajscktalt_001.dat",
        "zvo_ls_support_001.dat",
        "zvo_ls_qqqq_001.dat",
        "zvo_ls_out_001.dat",
    ] {
        numerical_comparison::assert_numeric_text(
            fs::read_to_string(output.join(file)).unwrap().trim(),
            fs::read_to_string(expected.join(file)).unwrap().trim(),
            1e-13,
            1e-12,
            &[],
            format!("{case} {file}"),
        );
    }
    fs::remove_dir_all(work).unwrap();
}

#[test]
fn fsz_lanczos_real_fixed_sz_matches_c() {
    check("real", "fixed");
}

#[test]
fn fsz_lanczos_complex_spin_changing_transfer_matches_c() {
    check("complex", "free");
}

#[test]
fn fsz_lanczos_real_spin_changing_transfer_matches_c() {
    check("real", "free");
}
