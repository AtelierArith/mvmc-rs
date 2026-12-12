#[path = "../../../tests/support/c_sampler_state.rs"]
mod c_sampler_state;

use std::{fs, path::Path, process::Command};

#[test]
fn weighted_spin_flips_match_c_and_respect_output_dir() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let work = std::env::temp_dir().join(format!("mvmc-weight-{}", std::process::id()));
    fs::create_dir_all(&work).unwrap();
    let input = fixtures.join("update_weight_809");
    for name in ["locspn.def", "updateweight.def"] {
        fs::copy(input.join(name), work.join(name)).unwrap();
    }
    for kind in ["real", "complex"] {
        let name = format!("namelist_{kind}.def");
        let text = fs::read_to_string(input.join(&name)).unwrap();
        fs::write(
            work.join(&name),
            text.replace(
                "../nbody_fsz_809",
                fixtures.join("nbody_fsz_809").to_str().unwrap(),
            ),
        )
        .unwrap();
        let params = fs::read_to_string(input.join("modpara.def")).unwrap();
        let trace = work.join(format!("trace-{kind}"));
        let run = |dir: &str| {
            fs::write(
                work.join("modpara.def"),
                format!("{params}OutputDir {dir}\n"),
            )
            .unwrap();
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_mvmc"));
            cmd.arg("-e")
                .arg(work.join(&name))
                .arg(fixtures.join(format!("nbody_fsz_809/initial_{kind}.dat")))
                .arg("--physcal-trace")
                .arg(&trace);
            if kind == "complex" {
                cmd.arg("--out-dir").arg(work.join("complex"));
            }
            cmd.output().unwrap()
        };
        assert!(!run("extra path").status.success());
        let result = run("real");
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let time = fs::read_to_string(work.join(kind).join("zvo_time_001.dat")).unwrap();
        assert!(time.starts_with(
            "00000  acc_hop acc_ex  acc_lsf n_hop    n_ex      n_lsf   acc_psf n_psf   : "
        ));
        c_sampler_state::check_samples(&trace, &input.join(format!("{kind}.txt")));
    }
    fs::remove_dir_all(work).unwrap();
}
