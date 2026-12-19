//! C mVMC 1.5.0 near-zero guide, see tests/fixtures/guide_809/README.md.
#[path = "../../../tests/support/c_sampler_state.rs"]
mod c_sampler_state;
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

use std::{fs, path::Path, process::Command};

#[test]
fn guided_first_step_matches_c_sampling_and_weighted_moments() {
    for batch in ["1", "16"] {
        check(batch, false);
    }
}

#[test]
fn guide_normalizes_even_when_all_importance_weights_are_tiny() {
    check("16", true);
}

fn check(batch: &str, tiny: bool) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809");
    let expected = fixture.join("expected");
    let work = std::env::temp_dir().join(format!("mvmc-809-guide-{tiny}-{}", std::process::id()));
    fs::create_dir(&work).unwrap();
    let output = work.join("output");
    let trace = work.join("trace");
    if tiny {
        for entry in fs::read_dir(&fixture).unwrap() {
            let entry = entry.unwrap();
            if entry.path().is_file() {
                fs::copy(entry.path(), work.join(entry.file_name())).unwrap();
            }
        }
        let path = work.join("modpara.def");
        let text = fs::read_to_string(&path).unwrap();
        fs::write(
            path,
            text.replace("DLanczosGuideEps 0.125", "DLanczosGuideEps 1e20"),
        )
        .unwrap();
    }
    let result = Command::new(env!("CARGO_BIN_EXE_mvmc"))
        .current_dir(if tiny { &work } else { &fixture })
        .args(["-e", "namelist.def", "zqp_opt.dat", "--out-dir"])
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
    if !tiny {
        c_sampler_state::check_samples(&trace, &expected.join("state.txt"));
    }
    // The wave function sums four signed projection terms. Its largest
    // A/|P| is about 70. Compare 256-sample moments and the first-step
    // solve with the same bounds as the projected #809 case.
    let names: &[&str] = if tiny {
        &["nzguide", "out"]
    } else {
        &["nzguide", "out", "ls_support", "ls_qqqq", "ls_out"]
    };
    for &name in names {
        let file = format!("zvo_{name}_001.dat");
        let reference = if tiny {
            format!("tiny_weights_{name}.dat")
        } else {
            file.clone()
        };
        numerical_comparison::assert_numeric_text(
            fs::read_to_string(output.join(&file)).unwrap().trim(),
            fs::read_to_string(expected.join(reference)).unwrap().trim(),
            if tiny && name == "nzguide" {
                0.0
            } else {
                2e-12
            },
            2e-12,
            match name {
                "nzguide" => &[1, 2, 3, 4],
                "ls_support" => &[0, 1],
                _ => &[],
            },
            name,
        );
    }
    fs::remove_dir_all(work).unwrap();
}

#[test]
fn strict_guide_keeps_only_the_binary_header_and_empty_results() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809");
    let work = std::env::temp_dir().join(format!("guide-1365-{}", std::process::id()));
    fs::create_dir(&work).unwrap();
    for entry in fs::read_dir(&fixture).unwrap() {
        let entry = entry.unwrap();
        if entry.path().is_file() {
            fs::copy(entry.path(), work.join(entry.file_name())).unwrap();
        }
    }
    let path = work.join("modpara.def");
    let text = fs::read_to_string(&path).unwrap();
    fs::write(
        path,
        text.replace("NVMCSample      256", "NVMCSample      31"),
    )
    .unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_mvmc"))
        .current_dir(&work)
        .args([
            "-b",
            "-e",
            "namelist.def",
            "zqp_opt.dat",
            "--out-dir",
            "output",
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        !result.status.success() && stderr.contains("support inconclusive"),
        "{stderr}"
    );
    let out = work.join("output");
    for suffix in ["nzguide", "ls_qqqq", "ls_out", "out"] {
        assert_eq!(
            fs::metadata(out.join(format!("zvo_{suffix}_001.dat")))
                .unwrap()
                .len(),
            0
        );
    }
    // C v1.5.0, guide_809, 31 samples: NPara=17, one record declared.
    assert_eq!(
        fs::read(out.join("zvo_varbin_001.dat")).unwrap(),
        [17_i32.to_ne_bytes(), 1_i32.to_ne_bytes()].concat()
    );
    assert!(!out.join("zvo_var_001.dat").exists());
    fs::remove_dir_all(work).unwrap();
}
