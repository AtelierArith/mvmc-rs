//! v1.5.0 projected sectors. See tests/fixtures/projected_update_809/README.md.
#[path = "../../../tests/support/c_sampler_state.rs"]
mod c_sampler_state;
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

use std::fs;
use std::path::Path;
use std::process::Command;

fn check(case: &str, model: &str, namelist: &str, initial: &str) {
    let fixtures =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/projected_update_809");
    let expected = fixtures.join("expected").join(case);
    let work =
        std::env::temp_dir().join(format!("mvmc-809-projected-{case}-{}", std::process::id()));
    fs::create_dir(&work).unwrap();
    let output = work.join("output");
    let trace = work.join("trace");
    let run = Command::new(env!("CARGO_BIN_EXE_mvmc"))
        .current_dir(fixtures.join(model))
        .args(["-e", namelist, initial, "--out-dir"])
        .arg(&output)
        .arg("--physcal-trace")
        .arg(&trace)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{case}: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    c_sampler_state::check_samples(&trace, &expected.join("state.txt"));
    let mut files = vec!["zvo_out_001.dat"];
    if model == "fsz" {
        files.push("zvo_NBodyG_001.dat");
    } else {
        files.extend(["zvo_cisajs_001.dat", "zvo_cisajscktalt_001.dat"]);
        if case != "tj5full" {
            files.extend([
                "zvo_ls_cisajs_001.dat",
                "zvo_ls_cisajscktalt_001.dat",
                "zvo_ls_qqqq_001.dat",
                "zvo_ls_support_001.dat",
                "zvo_ls_out_001.dat",
            ]);
        }
    }
    for file in files {
        // Four sites and 64 samples. The largest Linux difference comes
        // from solving for alpha with fourth moments, about 1.7e-13.
        let bound = if file.starts_with("zvo_ls_") {
            2e-12
        } else {
            2e-13
        };
        numerical_comparison::assert_numeric_text(
            fs::read_to_string(output.join(file)).unwrap().trim_end(),
            fs::read_to_string(expected.join(file)).unwrap().trim_end(),
            bound,
            bound,
            &[],
            format!("{case}/{file}"),
        );
    }
    fs::remove_dir_all(work).unwrap();
}

#[test]
fn tj_hole_hopping_and_lanczos() {
    check("tj", "tj", "namelist.def", "initial.def");
}

#[test]
fn tj_exchange_and_complex_lanczos() {
    check(
        "tj5complex",
        "tj",
        "namelist_tj5complex.def",
        "initial_tj5complex.def",
    );
}

#[test]
fn tj_exchange_at_full_filling_consumes_capped_hop_draws() {
    check("tj5full", "tj", "namelist_tj5full.def", "initial.def");
}

#[test]
fn doublon_lanczos_preserves_pair_hops_and_projects_broken_pairs() {
    check("pair", "pair", "namelist.def", "initial.def");
    check(
        "paircomplex",
        "pair",
        "namelist_paircomplex.def",
        "initial_paircomplex.def",
    );
}

#[test]
fn tj_general_orbitals_with_fixed_and_free_spin() {
    check(
        "fsz_fixed",
        "fsz",
        "namelist_fsz_fixed.def",
        "initial_real.dat",
    );
    check("fsz_real", "fsz", "namelist_real.def", "initial_real.dat");
    check(
        "fsz_complex",
        "fsz",
        "namelist_complex.def",
        "initial_complex.dat",
    );
}

#[test]
fn projected_two_step_sr_matches_native_parameters() {
    for model in ["tj", "pair"] {
        let fixtures =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/projected_update_809");
        let expected = fixtures.join("expected").join(format!("{model}_opt"));
        let output =
            std::env::temp_dir().join(format!("mvmc-809-sr-{model}-{}", std::process::id()));
        let run = Command::new(env!("CARGO_BIN_EXE_mvmc"))
            .current_dir(fixtures.join(model))
            .args(["-e", "namelist_opt.def", "initial.def", "--out-dir"])
            .arg(&output)
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("OMP_NUM_THREADS", "1")
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{model}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        for (actual, reference, bound) in [
            ("zvo_out_001.dat", "zvo_out_001.dat", 2e-13),
            // The small diagonal shift amplifies rounding in the 16-variable pair solve.
            ("zqp_opt.dat", "zqp_opt.dat", 2e-12),
        ] {
            numerical_comparison::assert_numeric_text(
                fs::read_to_string(output.join(actual)).unwrap().trim_end(),
                fs::read_to_string(expected.join(reference))
                    .unwrap()
                    .trim_end(),
                bound,
                bound,
                &[],
                format!("{model}/{actual}"),
            );
        }
        fs::remove_dir_all(output).unwrap();
    }
}
