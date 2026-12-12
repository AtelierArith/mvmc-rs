//! Independent C v1.5.0 runs documented in tests/fixtures/backflow_opttrans_809/README.md.
#[path = "../../../tests/support/c_sampler_state.rs"]
mod c_sampler_state;
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

use std::{fs, path::Path, process::Command};

fn check(mode: &str) {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_opttrans_809");
    let expected = root.join("expected");
    let tag = mode;
    let work = std::env::temp_dir().join(format!("mvmc-809-optbf-{tag}-{}", std::process::id()));
    fs::create_dir(&work).unwrap();
    let output = work.join("output");
    let trace = work.join("trace");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mvmc"));
    command
        .current_dir(root)
        .arg("-e")
        .arg("-o")
        .arg(format!("namelist_{tag}.def"))
        .arg("initial.dat")
        .arg("--out-dir")
        .arg(&output)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1");
    if mode == "phys" {
        command.arg("--physcal-trace").arg(&trace);
    }
    let result = command.output().unwrap();
    assert!(
        result.status.success(),
        "{tag}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    if mode == "phys" {
        c_sampler_state::check_samples(&trace, &expected.join("state.txt"));
    }
    let time = fs::read_to_string(output.join("zvo_time_001.dat")).unwrap();
    let counters = fs::read_to_string(expected.join("time.txt")).unwrap();
    assert_eq!(
        time.lines()
            .skip(1)
            .flat_map(|line| line.split_whitespace().take(7))
            .collect::<Vec<_>>(),
        counters.split_whitespace().collect::<Vec<_>>(),
        "{tag}"
    );
    let compare = |file: &str, abs, rel| {
        let actual = match (mode, file) {
            ("opt", "zvo_out_001.dat") => "zvo_out.dat",
            _ => file,
        };
        numerical_comparison::assert_numeric_text(
            fs::read_to_string(output.join(actual)).unwrap().trim(),
            fs::read_to_string(expected.join(file)).unwrap().trim(),
            abs,
            rel,
            &[],
            format!("{tag} {file}"),
        );
    };
    // Same four-particle Pfaffian ratios and 64-sample accumulation as #805.
    compare("zvo_out_001.dat", 1e-13, 1e-12);
    if mode == "phys" {
        compare("zvo_cisajs_001.dat", 1e-13, 1e-12);
        compare("zvo_cisajscktalt_001.dat", 1e-13, 1e-12);
    } else {
        // One SR solve with 1% diagonal shift and orbital normalization.
        compare("zqp_opt.dat", 1e-12, 1e-11);
    }
    fs::remove_dir_all(work).unwrap();
}

#[test]
fn fsz_backflow_ap_opttrans_sr_matches_c() {
    check("opt");
}

#[test]
fn fsz_backflow_ap_opttrans_phys_matches_c() {
    check("phys");
}
