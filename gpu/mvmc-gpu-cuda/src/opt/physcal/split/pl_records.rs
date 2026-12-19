//! First-step C records after pooling two devices and three windows per bin.
use super::tests::{run_bins, values};
use super::*;
use crate::opt::tests::close;
use std::fs;

pub(super) fn controls(path: &Path, key: &str, value: usize) {
    let file = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&file).unwrap();
    let old = text
        .lines()
        .find(|s| s.split_whitespace().next() == Some(key))
        .unwrap();
    fs::write(file, text.replace(old, &format!("{key} {value}"))).unwrap();
}

#[test]
fn two_gpu_lanczos_split_scope() {
    let path = windows::lanczos_input("split-pl-scope");
    let config = OptConfig {
        walkers: Some(5),
        nsteps: 3,
        ..Default::default()
    };
    let model = Model::prepare_for_execution(
        mvmc_core::ExpertInput::parse_namelist(&path).unwrap(),
        &config,
        true,
        Some(&path.with_file_name("zqp_opt.dat")),
        true,
    )
    .unwrap();
    assert!(!model.repair.enabled && !model.repair.logging);
    assert_eq!(model.data.modpara.nsplit_size, 2);
    assert_eq!(validate(&model, &config).unwrap(), 5);
    let mut second = model.clone();
    second.data.modpara.lanczos_step = 2;
    assert_eq!(second.data.modpara.nex_update_path, 0);
    assert_eq!(validate(&second, &config).unwrap(), 5);
    for (mode, step) in [(3, 1), (2, 2)] {
        let mut changed = model.clone();
        let p = &mut changed.data.modpara;
        p.lanczos_mode = mode;
        p.lanczos_step = step;
        let err = validate(&changed, &config).unwrap_err();
        assert!(err.contains("Lanczos"), "{err}");
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

pub(super) fn support(dir: &Path, index: usize) -> (String, Vec<f64>) {
    let text = fs::read_to_string(dir.join(format!("zvo_ls_support_{index:03}.dat"))).unwrap();
    let mut lines = text.lines();
    let header = lines.next().unwrap().to_owned();
    assert!(lines
        .next()
        .unwrap()
        .starts_with("# sample_count block_count"));
    let row: Vec<f64> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert!(lines.next().is_none());
    assert_eq!(row.len(), 22);
    assert_eq!((row[0] as usize, row[1] as usize), (99, 12));
    assert!(row[13..].iter().all(|v| v.is_nan()));
    (header, row[..13].to_vec())
}

#[test]
#[ignore = "requires two matching CUDA devices for first-step indexed Lanczos"]
fn two_gpu_lanczos_indexed_records() {
    check_records(windows::lanczos_input("split-pl-records"), false);
}

#[test]
#[ignore = "requires two matching CUDA devices for complex first-step indexed Lanczos"]
fn two_gpu_lanczos_complex_indexed_records() {
    check_records(
        windows::complex_lanczos_input("split-pl-complex-records"),
        true,
    );
}

fn check_records(path: PathBuf, complex: bool) {
    // 12 support blocks cross the 16/17 walker partition and window boundaries.
    controls(&path, "NVMCSample", 99);
    let split = run_bins(&path, "split", 33, false).unwrap();
    let repeat = run_bins(&path, "repeat", 33, false).unwrap();
    controls(&path, "NSplitSize", 1);
    let model = Model::prepare_physcal(
        &path,
        &OptConfig::default(),
        Some(&path.with_file_name("zqp_opt.dat")),
    )
    .unwrap();
    assert!(!model.repair.enabled);
    assert_eq!(model.complex, complex);
    let single = run_bins(&path, "single", 33, false).unwrap();
    for dir in [&single, &split, &repeat] {
        assert_eq!(fs::read_dir(dir).unwrap().count(), 16);
    }
    for index in 1..=2 {
        for (suffix, count) in [
            ("out", 6),
            ("var", 57),
            ("cisajs", 54),
            ("cisajscktalt", 110),
            ("cisajscktaltex", 14),
            ("ls_qqqq", 16),
            ("ls_out", 3),
        ] {
            let actual = values(&split, suffix, index, count);
            // As in lanczos_tests::corrected, allow for two-hop contractions
            // and the changed summation order before the nonlinear fit.
            let tol = if suffix.starts_with("ls_") {
                5e-11
            } else {
                1e-12
            };
            close(
                suffix,
                &actual,
                &values(&single, suffix, index, count),
                tol,
                tol,
            );
            close(
                suffix,
                &actual,
                &values(&repeat, suffix, index, count),
                f64::EPSILON,
                f64::EPSILON,
            );
        }
        let (header, row) = support(&split, index);
        if complex {
            // QQQQ stores only the real part. The support report also
            // needs Im M02, whereas M11 is the mean squared modulus.
            assert!(row[5].abs() > 1e-8, "bin {index} lacks imaginary M02");
            close(
                "Im M11 and Im delta2",
                &[row[7], row[9]],
                &[0., row[5]],
                1e-14,
                1e-14,
            );
        }
        for (dir, tol) in [(&single, 5e-11), (&repeat, f64::EPSILON)] {
            let (expected, data) = support(dir, index);
            assert_eq!(header, expected);
            close("support", &row, &data, tol, tol);
        }
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two matching CUDA devices for first-step Lanczos failure output"]
fn two_gpu_lanczos_indexed_stops() {
    check_stops(windows::lanczos_input("split-pl-stop"));
}

#[test]
#[ignore = "requires two matching CUDA devices for complex first-step Lanczos failure output"]
fn two_gpu_lanczos_complex_indexed_stops() {
    check_stops(windows::complex_lanczos_input("split-pl-complex-stop"));
}

fn check_stops(path: PathBuf) {
    // Fifteen samples cannot supply enough blocks for strict support.
    controls(&path, "NLanczosSupportMode", 0);
    let err = run_bins(&path, "strict", 5, false).unwrap_err();
    assert!(
        err.contains("power-Lanczos support") && err.contains("samples=15."),
        "{err}"
    );
    let strict = path.with_file_name("strict");
    super::tests::strict_files(
        &strict,
        &[
            "ls_out",
            "ls_qqqq",
            "cisajs",
            "cisajscktalt",
            "cisajscktaltex",
        ],
    );
    assert!(strict.join("zvo_ls_support_001.dat").is_file());

    // H = -N gives a rank-one Krylov basis. The C alpha stop keeps the
    // ordinary bin, audit and empty LS files, and never starts bin two.
    controls(&path, "NLanczosSupportMode", 1);
    let names = fs::read_to_string(&path).unwrap();
    let names: String = names
        .lines()
        .filter(|l| !l.contains("CoulombIntra"))
        .map(|s| format!("{s}\n"))
        .collect();
    fs::write(&path, names).unwrap();
    let mut trans = String::from("====\nNTransfer 8\n====\n====\n====\n");
    for i in 0..4 {
        for s in 0..2 {
            trans.push_str(&format!("{i} {s} {i} {s} 1.0 0.0\n"));
        }
    }
    fs::write(path.with_file_name("trans.def"), trans).unwrap();
    let err = run_bins(&path, "singular", 5, false).unwrap_err();
    assert_eq!(err, mvmc_core::io::LANCZOS_ALPHA_FAILURE);
    let dir = path.with_file_name("singular");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 8);
    assert!(dir.join("zvo_ls_support_001.dat").is_file());
    close(
        "constant energy",
        &values(&dir, "out", 1, 6)[..1],
        &[-4.],
        4. * f64::EPSILON,
        0.,
    );
    for suffix in ["ls_out", "ls_qqqq"] {
        assert!(values(&dir, suffix, 1, 0).is_empty());
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

pub(super) fn reweighted(path: PathBuf) -> PathBuf {
    let file = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&file).unwrap();
    fs::write(file, format!("{text}\nreweight 1\n")).unwrap();
    let input = mvmc_core::ExpertInput::parse_namelist(&path).unwrap();
    assert_eq!(input.data().modpara.reweight, 1);
    path
}

#[test]
#[ignore = "requires two matching CUDA devices for reweighted Lanczos"]
fn two_gpu_lanczos_reweighted_indexed_records() {
    check_records(
        reweighted(windows::lanczos_input("split-pl-weighted")),
        false,
    );
    check_records(
        reweighted(windows::complex_lanczos_input("split-pl-complex-weighted")),
        true,
    );
}

#[test]
#[ignore = "requires two matching CUDA devices for reweighted Lanczos failure output"]
fn two_gpu_lanczos_reweighted_indexed_stops() {
    check_stops(reweighted(windows::lanczos_input("split-pl-weighted-stop")));
    check_stops(reweighted(windows::complex_lanczos_input(
        "split-pl-complex-weighted-stop",
    )));
}
