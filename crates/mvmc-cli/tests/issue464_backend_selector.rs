//! Issue #464: the accelerated backends need no startup selection. Production SR always runs on
//! tenferro (issue #775); measurement stages A and B have no selector (issues #778, #785).

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

fn setup(tag: &str) -> (PathBuf, PathBuf) {
    let root = std::env::temp_dir().join(format!("issue464-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let inputs = root.join("opt");
    fs::create_dir_all(&inputs).unwrap();
    let from = fixtures().join("issue347_varbin/opt_inputs");
    for entry in fs::read_dir(from).unwrap().flatten() {
        if entry.path().is_file() {
            fs::copy(entry.path(), inputs.join(entry.file_name())).unwrap();
        }
    }
    (root, inputs)
}

fn run_env(inputs: &Path, out: &Path) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mvmc"));
    cmd.arg(inputs.join("namelist.def"))
        .arg("--out-dir")
        .arg(out)
        .arg("--nsteps")
        .arg("2")
        .arg("--nsmp")
        .arg("1");
    cmd.output().unwrap()
}

#[test]
fn optimization_runs_on_the_tenferro_sr_backend() {
    let (root, inputs) = setup("tenferro");
    let out = root.join("out");
    let output = run_env(&inputs, &out);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(out.join("zqp_opt.dat").exists());
    let _ = fs::remove_dir_all(root);
}
