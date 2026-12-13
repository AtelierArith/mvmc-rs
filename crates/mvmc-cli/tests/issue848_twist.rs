//! C mVMC 1.5.0 Lattice/Twist PhysCal parity.
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

use mvmc_core::run::{prepare_phys_cal_from_namelist, vmc_phys_cal};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn fixture(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/lattice_twist_848")
        .join(case)
}

fn check(case: &str, mode: &str) {
    let fixture = fixture(case);
    let work = std::env::temp_dir().join(format!("mvmc-twist-{case}-{}", std::process::id()));
    fs::create_dir(&work).unwrap();
    for entry in fs::read_dir(&fixture).unwrap() {
        let entry = entry.unwrap();
        if entry.path().extension().is_some_and(|ext| ext == "def") {
            fs::copy(entry.path(), work.join(entry.file_name())).unwrap();
        }
    }
    let lattice = work.join("lattice.def");
    let definitions = fs::read_to_string(&lattice).unwrap();
    // Expand the bounding box without changing the occupied coordinates.
    let mut lines = definitions.lines();
    let separator = lines.next().unwrap();
    lines.next().unwrap();
    let definitions = format!(
        "{separator}\nNLattice 4 1 1 2\n{}\n",
        lines.collect::<Vec<_>>().join("\n")
    );
    fs::write(lattice, definitions).unwrap();

    let run = Command::new(env!("CARGO_BIN_EXE_mvmc"))
        .current_dir(&work)
        .args(["-e", "namelist.def", "initial.def"])
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{case}: {stderr}");
    assert!(
        stderr.contains("lattice dimensions Nx*Ny*Nz*Norb = 8 do not match Nsite = 6"),
        "{case}: {stderr}"
    );
    for file in ["zvo_twist_001.dat", "zvo_NBodyG_001.dat"] {
        // The observed same-seed divergence on these 20-sample fixtures was
        // under 3e-16 in NBodyG. Allow trig, Pfaffian and summation roundoff.
        numerical_comparison::assert_numeric_text(
            fs::read_to_string(work.join("output").join(file))
                .unwrap()
                .trim_end(),
            fs::read_to_string(fixture.join("expected").join(file))
                .unwrap()
                .trim_end(),
            2e-13,
            2e-13,
            &[],
            format!("{case}/{file}"),
        );
    }
    let prepare = || {
        prepare_phys_cal_from_namelist(
            fixture.join("namelist.def"),
            fixture.join("initial.def"),
            mode,
            None,
        )
        .unwrap()
    };
    let with_twist = vmc_phys_cal(prepare()).unwrap();
    let mut plain = prepare();
    plain.data.twist.clear();
    let without_twist = vmc_phys_cal(plain).unwrap();
    assert_eq!(
        with_twist.final_rng.words_consumed(),
        without_twist.final_rng.words_consumed()
    );
    assert_eq!(
        with_twist.final_rng.state_snapshot(),
        without_twist.final_rng.state_snapshot()
    );
    fs::remove_dir_all(work).unwrap();
}

#[test]
fn normal_twist_matches_c_and_preserves_rng() {
    check("NBodyG_Compare", "cmp");
}

#[test]
fn fsz_twist_matches_c_and_preserves_rng() {
    check("NBodyG_fsz_Compare", "fsz");
}
