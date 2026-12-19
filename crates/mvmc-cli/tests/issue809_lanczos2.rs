//! v1.5.0 two-step Lanczos PhysCal. See tests/fixtures/lanczos2_809/README.md.
#[path = "../../../tests/support/c_sampler_state.rs"]
mod c_sampler_state;
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Work(PathBuf);

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Only basis_shift is numerical in the header. Keep version, order and labels exact.
fn moment(text: &str) -> (f64, String) {
    let (prefix, rest) = text.split_once("basis_shift=").unwrap();
    let (shift, fields) = rest.split_once(' ').unwrap();
    (
        shift.parse().unwrap(),
        format!("{prefix}basis_shift= {fields}"),
    )
}

fn check(case: &str, strict_mismatch: bool) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/lanczos2_809")
        .join(case);
    let expected = fixture.join("expected");
    let work = Work(std::env::temp_dir().join(format!(
        "mvmc-809-lanczos2-{case}-{strict_mismatch}-{}",
        std::process::id()
    )));
    fs::create_dir(&work.0).unwrap();
    let output = work.0.join("output");
    let trace = work.0.join("trace");
    let mut inputs = fixture;
    if strict_mismatch {
        for entry in fs::read_dir(&inputs).unwrap() {
            let entry = entry.unwrap();
            if entry.path().is_file() {
                fs::copy(entry.path(), work.0.join(entry.file_name())).unwrap();
            }
        }
        inputs = work.0.clone();
        let modpara = inputs.join("modpara.def");
        let text = fs::read_to_string(&modpara).unwrap();
        fs::write(
            modpara,
            text.replace("NLanczosSupportMode 1", "NLanczosSupportMode 0"),
        )
        .unwrap();
    }
    let result = Command::new(env!("CARGO_BIN_EXE_mvmc"))
        .current_dir(inputs)
        .args(["-e", "namelist.def", "zqp_opt.dat", "--out-dir"])
        .arg(&output)
        .arg("--physcal-trace")
        .arg(&trace)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.success(), !strict_mismatch, "{stderr}");
    if strict_mismatch {
        assert!(
            stderr.contains("power-Lanczos support mismatch"),
            "{stderr}"
        );
    } else {
        c_sampler_state::check_samples(&trace, &expected.join("state.txt"));
    }
    for name in ["zvo_ls_out_001.dat", "zvo_ls_qqqq_001.dat"] {
        assert!(
            !output.join(name).exists(),
            "unexpected first-step file {name}"
        );
    }
    let support = "zvo_ls_support_001.dat";
    // Up to 512 four-particle samples and 16 blocks, including third powers.
    numerical_comparison::assert_numeric_text(
        &fs::read_to_string(output.join(support)).unwrap(),
        &fs::read_to_string(expected.join(if strict_mismatch {
            "strict_support.dat"
        } else {
            support
        }))
        .unwrap(),
        2e-12,
        2e-12,
        &[0, 1],
        support,
    );
    if strict_mismatch {
        for suffix in ["out", "var", "ls2_out", "ls2_moment"] {
            assert_eq!(
                fs::metadata(output.join(format!("zvo_{suffix}_001.dat")))
                    .unwrap()
                    .len(),
                0
            );
        }
        return;
    }
    let file = "zvo_ls2_moment_001.dat";
    let (shift, actual) = moment(&fs::read_to_string(output.join(file)).unwrap());
    let (reference_shift, reference) = moment(&fs::read_to_string(expected.join(file)).unwrap());
    numerical_comparison::assert_close(shift, reference_shift, 1e-13, 1e-12, "basis shift");
    // The centered local powers reach degree six in each accumulated product.
    numerical_comparison::assert_numeric_text(&actual, &reference, 2e-12, 2e-12, &[], file);
    for (file, abs, rel) in [
        ("zvo_out_001.dat", 1e-13, 1e-12),
        // The 3x3 overlap matrices have condition numbers between 13 and 74.
        ("zvo_ls2_out_001.dat", 2e-11, 2e-11),
    ] {
        numerical_comparison::assert_numeric_text(
            &fs::read_to_string(output.join(file)).unwrap(),
            &fs::read_to_string(expected.join(file)).unwrap(),
            abs,
            rel,
            &[],
            file,
        );
    }
}

#[test]
fn step_two_real_hubbard_matches_c() {
    check("real", false);
}

#[test]
fn step_two_complex_peierls_hopping_matches_c() {
    check("complex", false);
}

#[test]
fn step_two_complex_momentum_projection_matches_c() {
    check("projected", false);
}

#[test]
fn step_two_exchange_reports_biased_diagnostic_in_experimental_mode() {
    check("spin", false);
}

#[test]
fn step_two_complex_exchange_matches_c() {
    check("spin_complex", false);
}

#[test]
fn step_two_exchange_fails_strict_support_audit() {
    check("spin", true);
}

#[test]
fn empty_hamiltonian_stops_at_second_solve_with_or_without_files() {
    // Replayed with C 1.5.0 fbe4d1da. A zero Hamiltonian passes support
    // but gives a vanishing diagonal for the shifted H|psi> vector.
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809");
    let work = Work(std::env::temp_dir().join(format!("mvmc-1337-{}", std::process::id())));
    fs::create_dir(&work.0).unwrap();
    for name in [
        "locspn.def",
        "gutzwilleridx.def",
        "orbitalidx.def",
        "qptransidx.def",
    ] {
        fs::copy(fixture.join(name), work.0.join(name)).unwrap();
    }
    fs::write(
        work.0.join("namelist.def"),
        "ModPara modpara.def\n\
         LocSpin locspn.def\n\
         Gutzwiller gutzwilleridx.def\n\
         Orbital orbitalidx.def\n\
         TransSym qptransidx.def\n",
    )
    .unwrap();
    let controls = fs::read_to_string(fixture.join("corrected/modpara.def")).unwrap();
    fs::write(
        work.0.join("modpara.def"),
        controls
            .replace("NLanczosMode 2", "NLanczosMode 1")
            .replace("NLanczosStep 1", "NLanczosStep 2")
            .replace("NDataQtySmp    1", "NDataQtySmp 2"),
    )
    .unwrap();
    let prepare = || {
        mvmc_core::prepare_phys_cal_from_namelist(
            work.0.join("namelist.def"),
            fixture.join("zqp_opt.dat"),
            "real",
            Some(2468),
        )
        .unwrap()
    };
    let output = work.0.join("output");
    let expected = "Error: Lanczos2 output failed: Lanczos2 shifted overlap has a \
                    non-positive diagonal (LAPACK info=0).";
    assert_eq!(mvmc_core::vmc_phys_cal(prepare()).unwrap_err(), expected);
    assert_eq!(
        mvmc_core::vmc_phys_cal_to_dir(prepare(), &output).unwrap_err(),
        expected
    );
    assert!(fs::read_to_string(output.join("zvo_ls_support_001.dat"))
        .unwrap()
        .contains("result=pass"));
    for suffix in ["out", "var", "ls2_out", "ls2_moment"] {
        let path = output.join(format!("zvo_{suffix}_001.dat"));
        assert_eq!(
            fs::metadata(path).unwrap().len() == 0,
            suffix.starts_with("ls2")
        );
    }
    assert!(fs::read_dir(&output).unwrap().all(|f| !f
        .unwrap()
        .file_name()
        .to_string_lossy()
        .ends_with("_002.dat")));
}
