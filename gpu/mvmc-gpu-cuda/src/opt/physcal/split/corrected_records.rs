//! Corrected Green records from one fit across two uneven observation shards.
use super::pl_records::{controls, reweighted, support};
use super::tests::{run_bins, values};
use super::*;
use crate::opt::tests::close;
use std::fs;

fn check_corrected(path: &Path, complex: bool) {
    // Every bin crosses the 16/17 walker boundary in three windows.
    controls(path, "NLanczosMode", 2);
    controls(path, "NVMCSample", 99);
    let split = run_bins(path, "split", 33, false).unwrap();
    let repeat = run_bins(path, "repeat", 33, false).unwrap();
    controls(path, "NSplitSize", 1);
    let single = run_bins(path, "single", 33, false).unwrap();
    for dir in [&single, &split, &repeat] {
        assert_eq!(fs::read_dir(dir).unwrap().count(), 22);
    }
    for index in 1..=2 {
        let (header, row) = support(&split, index);
        // Match the independent two-hop bound in lanczos_tests::corrected.
        // Summation order changes before fitting alpha and contracting QGQ.
        for (dir, tol) in [(&single, 5e-11), (&repeat, f64::EPSILON)] {
            let (expected, data) = support(dir, index);
            assert_eq!(header, expected);
            close("support", &row, &data, tol, tol);
            for (suffix, count) in [("ls_qqqq", 16), ("ls_out", 3)] {
                close(
                    suffix,
                    &values(&split, suffix, index, count),
                    &values(dir, suffix, index, count),
                    tol,
                    tol,
                );
            }
        }
        let mut nonzero_imag = false;
        for (name, rows, width) in [
            ("cisajs", 9, 6),
            ("cisajscktalt", 11, 10),
            ("cisajscktaltex", 7, 2),
        ] {
            let suffix = format!("ls_{name}");
            let count = rows * width;
            let actual = values(&split, &suffix, index, count);
            let ordinary = values(&split, name, index, count);
            let mut changed = false;
            for (ls, raw) in actual.chunks_exact(width).zip(ordinary.chunks_exact(width)) {
                // Preserve the site/spin labels in C input order.
                assert_eq!(&ls[..width - 2], &raw[..width - 2]);
                changed |= (ls[width - 2] - raw[width - 2]).abs() > 1e-8;
                nonzero_imag |= ls[width - 1].abs() > 1e-8;
                if !complex {
                    assert_eq!(ls[width - 1], 0.);
                }
            }
            assert!(changed, "{suffix} bin {index} has no Lanczos correction");
            for (dir, tol) in [(&single, 5e-11), (&repeat, f64::EPSILON)] {
                close(
                    &suffix,
                    &actual,
                    &values(dir, &suffix, index, count),
                    tol,
                    tol,
                );
            }
        }
        assert_eq!(nonzero_imag, complex);
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two matching CUDA devices for corrected first-step Greens"]
fn two_gpu_lanczos_corrected_real_records() {
    check_corrected(&windows::lanczos_input("split-pl-real-greens"), false);
}

#[test]
#[ignore = "requires two matching CUDA devices for complex corrected first-step Greens"]
fn two_gpu_lanczos_corrected_complex_records() {
    check_corrected(
        &windows::complex_lanczos_input("split-pl-complex-greens"),
        true,
    );
}

#[test]
#[ignore = "requires two matching CUDA devices for reweighted corrected first-step Greens"]
fn two_gpu_lanczos_reweighted_corrected_records() {
    check_corrected(
        &reweighted(windows::lanczos_input("split-pl-weighted-greens")),
        false,
    );
    check_corrected(
        &reweighted(windows::complex_lanczos_input(
            "split-pl-complex-weighted-greens",
        )),
        true,
    );
}
