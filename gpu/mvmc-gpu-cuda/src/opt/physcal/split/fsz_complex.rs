//! FSZ indexed outputs, including complex signed OptTrans sectors.
use super::*;
use crate::opt::{fsz_tests::opttrans_input, tests::close};
use std::fs;

fn input(tag: &str) -> PathBuf {
    let path = opttrans_input(tag, true);
    let file = path.with_file_name("modpara.def");
    let raw = fs::read_to_string(&file).unwrap();
    fs::write(
        file,
        raw.replace("NVMCCalMode    0", "NVMCCalMode    1")
            .replace("NDataQtySmp    1", "NDataQtySmp    2")
            .replace("NVMCSample     64", "NVMCSample     27"),
    )
    .unwrap();
    path
}

#[test]
fn two_gpu_fsz_complex_signed_input() {
    let path = input("split-fsz-complex-layout");
    let m = Model::prepare_physcal(&path, &OptConfig::default(), None).unwrap();
    assert!(m.fsz && m.complex && m.spin_free);
    assert_eq!((m.nq, m.nopt), (6, 3));
    assert_eq!(m.data.modpara.nvmc_sample, 27);
    assert!(m.data.opt_trans.iter().all(|z| z.im != 0.));
    assert_eq!(m.data.qp_opt_trans_sgn[1][0], -1);
    assert_eq!(m.data.qp_opt_trans_sgn[2][6], -1);
    assert!(m.data.modpara.nmp_trans < 0);
    assert!(m.data.qp_trans_entries[1].site_sign.contains(&-1));
    assert!(!m.data.green_two_ex_terms.is_empty());
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two matching CUDA devices for complex FSZ"]
fn two_gpu_fsz_complex_signed_both_tapes_and_indexed_bins() {
    let path = input("split-fsz-complex-signed");
    for supplied in [true, false] {
        super::fsz::compare(&path, supplied);
    }
    check_indexed(&path, 9);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

pub(super) fn check_indexed(path: &Path, walkers: usize) {
    check_records(path, walkers, None);
}

pub(super) fn check_records(path: &Path, walkers: usize, restart: Option<&Path>) -> bool {
    let model = Model::prepare_physcal(path, &OptConfig::default(), restart).unwrap();
    let data = &model.data;
    assert_eq!(data.modpara.nvmc_sample as usize, 3 * walkers);
    let files = [
        ("out", 6),
        ("var", 3 * (model.np + 2)),
        ("cisajs", 6 * data.green_one_terms.len()),
        ("cisajscktalt", 10 * data.green_two_terms.len()),
        ("cisajscktaltex", 2 * data.green_two_ex_terms.len()),
    ];
    let run = |name: &str, ranks| {
        let output = path.with_file_name(name);
        fs::create_dir(&output).unwrap();
        let config = PhysCalConfig {
            walkers: Some(walkers),
            seed: Some(79),
            warmup: Some(0),
            interval: Some(13),
            initial_def: InitialDef::None,
            opt_para: restart.map(Path::to_path_buf),
            ..Default::default()
        };
        let input = mvmc_core::ExpertInput::parse_namelist(path).unwrap();
        assert_eq!(input.data().modpara.nsplit_size, ranks);
        let count = run_gpu_phys_cal_bins(input, config, &output, false).unwrap();
        assert_eq!(count, 2);
        assert_eq!(
            fs::read_dir(&output).unwrap().count(),
            2 * files.iter().filter(|(_, n)| *n > 0).count()
        );
        output
    };
    let single = run("single", 1);
    let file = path.with_file_name("modpara.def");
    let raw = fs::read_to_string(&file).unwrap();
    let split = raw
        .lines()
        .map(|line| {
            if line.split_whitespace().next() == Some("NSplitSize") {
                "NSplitSize 2"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&file, split + "\n").unwrap();
    let partitioned = run("partitioned", 2);
    let repeat = run("repeat", 2);
    fs::write(file, raw).unwrap();
    let mut imaginary = false;
    for index in 1..=2 {
        for (suffix, count) in files {
            if count == 0 {
                continue;
            }
            let name = format!("zvo_{suffix}_{index:03}.dat");
            let read = |dir: &Path| {
                let values: Vec<f64> = fs::read_to_string(dir.join(&name))
                    .unwrap()
                    .split_whitespace()
                    .map(|s| s.parse().unwrap())
                    .collect();
                assert_eq!(values.len(), count, "{name}");
                values
            };
            let actual = read(&partitioned);
            if suffix == "out" {
                imaginary |= actual[1].abs() > 1e-10;
            }
            if matches!(suffix, "cisajs" | "cisajscktalt") {
                let stride = if suffix == "cisajs" { 6 } else { 10 };
                imaginary |= actual
                    .chunks_exact(stride)
                    .any(|row| row[stride - 1].abs() > 1e-10);
            }
            // The detached split observer refactors all planes, while the
            // single-device observer can use the incremental inverse.
            close(&name, &actual, &read(&single), 1e-12, 1e-12);
            close(&name, &actual, &read(&repeat), f64::EPSILON, f64::EPSILON);
            if suffix == "out" && !model.spin_free {
                // C CalculateSz records n_up - n_down, i.e. twice the spin.
                let sz = data.modpara.two_sz as f64;
                close(
                    "fixed spin moments",
                    &actual[4..],
                    &[sz, sz * sz],
                    1e-14,
                    1e-14,
                );
            }
        }
    }
    imaginary
}
