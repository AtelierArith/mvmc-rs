//! One projection plane, two shards of 16 and 17 pure-spin configurations.
use super::pl_records::controls;
use super::tests::run_bins;
use super::*;
use crate::numerical_comparison::{assert_close, assert_numeric_text};
use crate::opt::physcal::lanczos_tests::second::{fixture, moment};
use crate::opt::scope_tests::edited_from;
use std::fs;

fn input(case: &str, tag: &str, samples: usize) -> PathBuf {
    let path = edited_from(&fixture(case).join("namelist.def"), tag, &[]);
    controls(&path, "NDataQtySmp", 2);
    controls(&path, "NVMCSample", samples);
    controls(&path, "NSplitSize", 2);
    path
}

#[test]
#[ignore = "requires two matching CUDA devices for single-plane exchange"]
fn two_gpu_lanczos_second_spin_indexed_records() {
    for case in ["spin", "spin_complex"] {
        let path = input(case, "single-plane-bins", 99);
        let split = run_bins(&path, "split", 33, false).unwrap();
        let repeat = run_bins(&path, "repeat", 33, false).unwrap();
        controls(&path, "NSplitSize", 1);
        let single = run_bins(&path, "single", 33, false).unwrap();
        for dir in [&split, &repeat, &single] {
            assert_eq!(fs::read_dir(dir).unwrap().count(), 10);
        }
        for index in 1..=2 {
            let read = |dir: &Path, suffix: &str| {
                fs::read_to_string(dir.join(format!("zvo_{suffix}_{index:03}.dat"))).unwrap()
            };
            // Use the same degree-six and generalized solver bounds as
            // the C replay, including exact support counts and solver flags.
            for (dir, tol) in [(&single, 1e-12_f64), (&repeat, f64::EPSILON)] {
                let (shift, actual) = moment(&read(&split, "ls2_moment"));
                let (basis, expected) = moment(&read(dir, "ls2_moment"));
                assert_close(shift, basis, tol, tol, "global spin shift");
                assert_numeric_text(&actual, &expected, 2. * tol, 2. * tol, &[], "spin Gram");
                for (suffix, bound, exact) in [
                    ("out", tol, &[][..]),
                    ("var", tol, &[][..]),
                    ("ls_support", 2. * tol, &[0, 1][..]),
                    ("ls2_out", 20. * tol, &[12][..]),
                ] {
                    assert_numeric_text(
                        &read(&split, suffix),
                        &read(dir, suffix),
                        bound,
                        bound,
                        exact,
                        suffix,
                    );
                }
            }
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for strict spin support"]
fn two_gpu_lanczos_second_spin_strict_stop() {
    for case in ["spin", "spin_complex"] {
        let path = input(case, "single-plane-stop", 15);
        controls(&path, "NLanczosSupportMode", 0);
        for (size, dir) in [(2, "split"), (1, "single")] {
            controls(&path, "NSplitSize", size);
            let error = run_bins(&path, dir, 5, false).unwrap_err();
            assert!(
                error.contains("power-Lanczos support") && error.contains("samples=15."),
                "{error}"
            );
            let out = path.with_file_name(dir);
            super::tests::strict_files(&out, &["ls2_out", "ls2_moment"]);
            let audit = fs::read_to_string(out.join("zvo_ls_support_001.dat")).unwrap();
            assert!(audit.starts_with(
                "# mVMC power_lanczos_support v1 step=2 mode=strict result=inconclusive"
            ));
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
