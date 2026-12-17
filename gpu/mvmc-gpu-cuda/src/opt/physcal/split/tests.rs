use super::*;
use crate::opt::{physcal::lanczos_tests::corrected::four_electron_input, tests::close};
use std::fs;

fn run_bins(
    path: &Path,
    dir: &str,
    ranks: usize,
    update: usize,
    walkers: usize,
) -> Result<PathBuf, String> {
    let file = path.with_file_name("modpara.def");
    let mut input = fs::read_to_string(&file).unwrap();
    for (key, value) in [
        ("NLanczosMode", 0),
        ("NSplitSize", ranks),
        ("NVMCSample", 17),
        ("NDataQtySmp", 2),
        ("NExUpdatePath", update),
    ] {
        input = input
            .lines()
            .map(|line| {
                if line.split_whitespace().next() == Some(key) {
                    format!("{key} {value}\n")
                } else {
                    format!("{line}\n")
                }
            })
            .collect();
    }
    fs::write(file, input).unwrap();
    let out = path.with_file_name(dir);
    fs::create_dir(&out).unwrap();
    let config = PhysCalConfig {
        walkers: Some(walkers),
        seed: Some(79),
        warmup: Some(24),
        interval: Some(6),
        opt_para: Some(path.with_file_name("zqp_opt.dat")),
        ..Default::default()
    };
    assert_eq!(
        run_gpu_phys_cal_bins(
            mvmc_core::ExpertInput::parse_namelist(path).unwrap(),
            config,
            &out,
            false
        )?,
        2
    );
    Ok(out)
}

#[test]
#[ignore = "requires two CUDA devices"]
fn two_gpu_bins_match_single_and_repeat() {
    for update in [0, 1] {
        let path = four_electron_input(&format!("split-bins-{update}"));
        assert!(run_bins(&path, "invalid", 2, update, 1)
            .unwrap_err()
            .contains("walkers"));
        let single = run_bins(&path, "single", 1, update, 17).unwrap();
        let split = run_bins(&path, "split", 2, update, 17).unwrap();
        let repeat = run_bins(&path, "repeat", 2, update, 17).unwrap();
        let names = |dir: &Path| {
            let mut names: Vec<_> = fs::read_dir(dir)
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .collect();
            names.sort();
            names
        };
        let files = names(&single);
        assert!(files.len() >= 6, "{files:?}");
        assert_eq!(names(&split), files);
        assert_eq!(names(&repeat), files);
        for file in files {
            let read = |dir: &Path| {
                fs::read_to_string(dir.join(&file))
                    .unwrap()
                    .split_whitespace()
                    .map(|v| v.parse::<f64>().unwrap())
                    .collect::<Vec<_>>()
            };
            let values = read(&split);
            // Four-electron full refactor vs incremental inverses and two partial sums.
            close(
                file.to_str().unwrap(),
                &values,
                &read(&single),
                1e-12,
                1e-12,
            );
            close(
                file.to_str().unwrap(),
                &values,
                &read(&repeat),
                1e-14,
                1e-14,
            );
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
