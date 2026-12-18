//! Signed BackFlow projections, 16 + 17 walkers and three windows per bin.
use super::pl_records::{controls, reweighted, support};
use super::tests::{run_bins, values};
use super::*;
use crate::opt::tests::close;
use std::fs;

pub(super) fn input(tag: &str, name: &str, restart: &str, weighted: bool) -> PathBuf {
    let path = bf_records::input(tag, name, restart);
    fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/backflow_805/inputs/rangebf_ap.def"),
        path.with_file_name("rangebf.def"),
    )
    .unwrap();
    for (key, value) in [("NSplitSize", 2), ("NLanczosMode", 1), ("NVMCSample", 99)] {
        controls(&path, key, value);
    }
    let file = path.with_file_name("modpara.def");
    let mut raw = String::new();
    for line in fs::read_to_string(&file).unwrap().lines() {
        raw.push_str(if line.starts_with("NMPTrans") {
            "NMPTrans -2"
        } else {
            line
        });
        raw.push('\n');
    }
    raw.push_str("NLanczosSupportMode 1\n");
    fs::write(file, raw).unwrap();
    fs::write(
        path.with_file_name("qptransidx.def"),
        "====\nNQPTrans 2\n====\n====\n====\n0 1.0 0.0\n1 0.375 0.0\n\
         0 0 0 1\n0 1 1 1\n0 2 2 1\n0 3 3 1\n1 0 1 1\n1 1 2 1\n1 2 3 1\n1 3 0 -1\n",
    )
    .unwrap();
    if weighted {
        reweighted(path)
    } else {
        path
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for first-step BackFlow"]
fn two_gpu_lanczos_backflow_indexed_records() {
    for &(name, restart) in &bf_records::CASES[..4] {
        let general = name.contains("general");
        for weighted in [false, true] {
            if weighted && general {
                continue;
            }
            let path = input("pl-records", name, restart, weighted);
            let split = run_bins(&path, "split", 33, false).unwrap();
            let repeat = run_bins(&path, "repeat", 33, false).unwrap();
            controls(&path, "NSplitSize", 1);
            let model = Model::prepare_physcal(
                &path,
                &OptConfig::default(),
                Some(&path.with_file_name("zqp_opt.dat")),
            )
            .unwrap();
            assert_eq!(model.fsz, general);
            assert!(model.data.backflow.is_some() && model.n2 > 0 && model.n4 > 0);
            assert_eq!(
                mvmc_core::get_all_complex_flag(&model.data).unwrap(),
                name.contains("complex")
            );
            assert_eq!(model.nq, 2);
            assert!(model.data.qp_trans_entries[1].site_sign.contains(&-1));
            let single = run_bins(&path, "single", 33, false).unwrap();
            // Normal BackFlow can also log drift on a single device.
            for dir in [&split, &repeat] {
                assert_eq!(fs::read_dir(dir).unwrap().count(), 14);
            }
            for index in 1..=2 {
                let (header, row) = support(&split, index);
                for (dir, tol) in [(&single, 5e-11), (&repeat, f64::EPSILON)] {
                    // Use the same bounds as the ordinary first step for
                    // two-hop products and the nonlinear fit after pooling.
                    let (expected, data) = support(dir, index);
                    assert_eq!(header, expected);
                    close("BackFlow support", &row, &data, tol, tol);
                    for (suffix, count) in [
                        ("out", 6),
                        ("var", 3 * (model.np + 2)),
                        ("cisajs", 6 * model.data.green_one_terms.len()),
                        ("cisajscktalt", 10 * model.data.green_two_terms.len()),
                        ("ls_qqqq", 16),
                        ("ls_out", 3),
                    ] {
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
    }
}
