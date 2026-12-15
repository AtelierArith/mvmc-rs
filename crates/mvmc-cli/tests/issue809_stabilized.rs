//! C mVMC v1.5.0 stabilized and independent-operator checks.
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

struct Work(PathBuf);
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(case: &str, step: usize, independent: Option<&str>, file_seed: Option<i64>) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let base = fixtures.join("lanczos2_809").join(case);
    let oracle = fixtures.join("stabilized_809");
    let name = independent
        .map(String::from)
        .unwrap_or_else(|| format!("{case}{step}"));
    let work = Work(std::env::temp_dir().join(format!(
        "mvmc-pl-{name}-{file_seed:?}-{}",
        std::process::id()
    )));
    fs::create_dir(&work.0).unwrap();
    for entry in fs::read_dir(&base).unwrap() {
        let file = entry.unwrap();
        if file.path().is_file() {
            fs::copy(file.path(), work.0.join(file.file_name())).unwrap();
        }
    }
    let path = work.0.join("modpara.def");
    let mut text = String::new();
    for line in fs::read_to_string(&path).unwrap().lines() {
        if !line.starts_with("NLanczosStep") {
            text.push_str(line);
            text.push('\n');
        }
    }
    text.push_str(&format!("NLanczosStep {step}\nNLanczosEstimatorMode 1\n"));
    let mut command = Command::new(env!("CARGO_BIN_EXE_mvmc"));
    if let Some(seed) = file_seed {
        let line = text
            .lines()
            .find(|line| line.starts_with("RndSeed "))
            .unwrap();
        let original = line.split_whitespace().nth(1).unwrap();
        assert_ne!(original.parse::<i64>().unwrap(), seed);
        command.args(["--seed", original]);
        text = text.replace(line, &format!("RndSeed {seed}"));
    }
    fs::write(path, text).unwrap();
    if let Some(kind) = independent {
        fs::copy(oracle.join("interall.def"), work.0.join("interall.def")).unwrap();
        let file = if kind == "LsTrans" {
            "trans.def"
        } else {
            "interall.def"
        };
        let path = work.0.join("namelist.def");
        let list = fs::read_to_string(&path)
            .unwrap()
            .replace("CoulombIntra  coulombintra.def", "InterAll interall.def");
        fs::write(path, format!("{list}{kind} {file}\n")).unwrap();
    }
    let result = command
        .current_dir(&work.0)
        .args(["-e", "namelist.def", "zqp_opt.dat", "--out-dir", "output"])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(!work.0.join("output/zvo_out_001.dat").exists());
    let actual = fs::read_to_string(work.0.join("output/zvo_pl_out_001.dat")).unwrap();
    let expected = fs::read_to_string(oracle.join(format!("{name}.dat"))).unwrap();
    // 2x2 or 3x3 eigensystems, equilibrated condition <= 59, followed by
    // jackknife subtraction. Bound the residual itself independently.
    numerical_comparison::assert_numeric_text(&actual, &expected, 2e-12, 2e-13, &[8, 11], &name);
    assert!(
        actual
            .split_whitespace()
            .rev()
            .nth(usize::from(independent.is_some()))
            .unwrap()
            .parse::<f64>()
            .unwrap()
            < 1e-12
    );
}
#[test]
fn canonical_stabilized_both_orders() {
    for case in ["real", "complex", "projected", "spin"] {
        for step in 1..=2 {
            run(case, step, None, None);
        }
    }
}
#[test]
fn independent_lanczos_operator() {
    for kind in ["LsTrans", "LsInterAll"] {
        run("real", 1, Some(kind), None);
    }
}

#[test]
fn canonical_stabilized_cli_seed_overrides_modpara_and_matches_c() {
    for seed in [42, -1] {
        run("real", 2, None, Some(seed));
    }
}
