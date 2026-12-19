//! Second-step hopping with three signed planes, 16 + 17 walkers and three
//! windows per bin. Both the centering shift and the support blocks are global.
use super::pl_records::controls;
use super::tests::{run_bins, values};
use super::*;
use crate::numerical_comparison::{assert_close, assert_numeric_text};
use crate::opt::tests::close;
use std::fs;

pub(super) fn input(tag: &str, complex: bool) -> PathBuf {
    let path = if complex {
        windows::complex_lanczos_input(tag)
    } else {
        windows::lanczos_input(tag)
    };
    controls(&path, "NLanczosStep", 2);
    path
}

fn moment(text: &str) -> (f64, String) {
    let (prefix, rest) = text.split_once("basis_shift=").unwrap();
    let (shift, fields) = rest.split_once(' ').unwrap();
    (
        shift.parse().unwrap(),
        format!("{prefix}basis_shift= {fields}"),
    )
}

#[test]
#[ignore = "requires two matching CUDA devices for second-step hopping"]
fn two_gpu_lanczos_second_indexed_records() {
    for complex in [false, true] {
        let path = input("split-second-bins", complex);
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
        assert_eq!((model.complex, model.nq), (complex, 3));
        assert_eq!(model.data.modpara.lanczos_step, 2);
        let single = run_bins(&path, "single", 33, false).unwrap();
        for dir in [&single, &split, &repeat] {
            assert_eq!(fs::read_dir(dir).unwrap().count(), 16);
        }
        for index in 1..=2 {
            let read = |dir: &Path, suffix: &str| {
                fs::read_to_string(dir.join(format!("zvo_{suffix}_{index:03}.dat"))).unwrap()
            };
            for (dir, tol) in [(&single, 1e-12_f64), (&repeat, f64::EPSILON)] {
                for (suffix, n) in [
                    ("out", 6),
                    ("var", 57),
                    ("cisajs", 54),
                    ("cisajscktalt", 110),
                    ("cisajscktaltex", 14),
                ] {
                    close(
                        suffix,
                        &values(&split, suffix, index, n),
                        &values(dir, suffix, index, n),
                        tol,
                        tol,
                    );
                }
                // As in lanczos_tests::second, compare the degree-six Gram
                // entries separately from the nonlinear three-vector fit.
                let (shift, matrix) = moment(&read(&split, "ls2_moment"));
                let (basis, expected) = moment(&read(dir, "ls2_moment"));
                assert_close(shift, basis, tol, tol, "global shift");
                let gram = 2. * tol;
                assert_numeric_text(&matrix, &expected, gram, gram, &[], "centered Gram");
                let audit = read(&split, "ls_support");
                assert_eq!(
                    audit
                        .lines()
                        .nth(2)
                        .unwrap()
                        .split_whitespace()
                        .take(2)
                        .collect::<Vec<_>>(),
                    ["99", "12"]
                );
                assert_numeric_text(
                    &audit,
                    &read(dir, "ls_support"),
                    gram,
                    gram,
                    &[0, 1],
                    "support",
                );
                let fit = 20. * tol;
                assert_numeric_text(
                    &read(&split, "ls2_out"),
                    &read(dir, "ls2_out"),
                    fit,
                    fit,
                    &[12],
                    "fit",
                );
            }
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for strict second-step support"]
fn two_gpu_lanczos_second_strict_stop() {
    for complex in [false, true] {
        let path = input("split-second-stop", complex);
        controls(&path, "NLanczosSupportMode", 0);
        for (size, dir) in [(2, "split"), (1, "single")] {
            controls(&path, "NSplitSize", size);
            let error = run_bins(&path, dir, 5, false).unwrap_err();
            assert!(
                error.contains("power-Lanczos support") && error.contains("samples=15."),
                "{error}"
            );
            let out = path.with_file_name(dir);
            super::tests::strict_files(
                &out,
                &[
                    "ls2_out",
                    "ls2_moment",
                    "cisajs",
                    "cisajscktalt",
                    "cisajscktaltex",
                ],
            );
            let audit = fs::read_to_string(out.join("zvo_ls_support_001.dat")).unwrap();
            assert!(audit.starts_with("# mVMC power_lanczos_support v1 step=2 mode=strict"));
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
