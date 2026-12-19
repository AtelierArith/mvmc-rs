//! Guided first-step output after pooling two uneven sample ranges.
use super::pl_records::{controls, support};
use super::tests::{run_bins, values};
use super::*;
use crate::opt::{scope_tests::edited_from, tests::close};
use std::fs;

fn fixture(tag: &str, samples: usize, mode: usize) -> PathBuf {
    let input =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/namelist.def");
    let path = edited_from(&input, tag, &[]);
    controls(&path, "NSplitSize", 2);
    controls(&path, "NDataQtySmp", 2);
    controls(&path, "NVMCSample", samples);
    controls(&path, "NLanczosSupportMode", mode);
    path
}

#[test]
#[ignore = "requires two matching CUDA devices for guided first-step Lanczos"]
fn two_gpu_lanczos_guided_indexed_records() {
    // Three windows of 16 + 17 walkers, with the second bin continuing
    // the chain and starting a fresh set of extrema and support blocks.
    let path = fixture("split-guide-records", 99, 1);
    let split = run_bins(&path, "split", 33, false).unwrap();
    let repeat = run_bins(&path, "repeat", 33, false).unwrap();
    controls(&path, "NSplitSize", 1);
    let single = run_bins(&path, "single", 33, false).unwrap();
    for dir in [&split, &repeat, &single] {
        assert_eq!(fs::read_dir(dir).unwrap().count(), 12);
    }

    for index in 1..=2 {
        let guide = values(&split, "nzguide", index, 9);
        assert_eq!(guide[1] as usize, 99);
        assert!((1..99).contains(&(guide[2] as usize)));
        assert_eq!((guide[3] as usize, guide[4] as usize), (0, 0));
        assert!(guide[7] > 0. && guide[7] < 1. && guide[8] > 1.);
        let (header, row) = support(&split, index);
        // The support and guide accumulators reduce the same nonzero
        // weights, in different groups of at most 99 samples.
        close(
            "weight and effective count",
            &row[2..4],
            &[guide[5], guide[5] * guide[5] / guide[6]],
            0.,
            1e-12,
        );
        for (dir, tol) in [(&single, 5e-11), (&repeat, f64::EPSILON)] {
            let (other, data) = support(dir, index);
            assert_eq!(header, other);
            close("support", &row, &data, tol, tol);
            let diagnostic = values(dir, "nzguide", index, 9);
            for j in 1..=4 {
                assert_eq!(guide[j] as usize, diagnostic[j] as usize);
            }
            // As in the guide replay, each weight includes log/exp and
            // cancellation across four projection planes.
            close("nzguide", &guide, &diagnostic, 0., tol.min(2e-12));
            for (suffix, count) in [("out", 6), ("var", 57), ("ls_qqqq", 16), ("ls_out", 3)] {
                // Same two-hop endpoint and nonlinear fit bound as the
                // ordinary first-step indexed records.
                let bound = if suffix.starts_with("ls_") {
                    tol
                } else {
                    tol.min(1e-12)
                };
                close(
                    suffix,
                    &values(&split, suffix, index, count),
                    &values(dir, suffix, index, count),
                    bound,
                    bound,
                );
            }
        }
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two matching CUDA devices for guided strict support"]
fn two_gpu_lanczos_guided_strict_stop() {
    // Fifteen samples cannot form four support blocks. Neither the guide
    // diagnostics nor ordinary records may be emitted after the strict stop.
    let path = fixture("split-guide-strict", 15, 0);
    for (ranks, name) in [(2, "split"), (1, "single")] {
        controls(&path, "NSplitSize", ranks);
        let error = run_bins(&path, name, 5, false).unwrap_err();
        assert!(
            error.contains("power-Lanczos support") && error.contains("samples=15."),
            "{error}"
        );
        let dir = path.with_file_name(name);
        super::tests::strict_files(&dir, &["ls_out", "ls_qqqq", "nzguide"]);
        let report = fs::read_to_string(dir.join("zvo_ls_support_001.dat")).unwrap();
        assert!(
            report.contains("mode=strict result=inconclusive"),
            "{report}"
        );
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
