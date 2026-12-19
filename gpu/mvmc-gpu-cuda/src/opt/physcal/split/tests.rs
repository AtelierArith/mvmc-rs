//! Indexed C records for a continuous two-device PhysCal ensemble (#1248).
use super::*;
use crate::opt::{physcal::lanczos_tests::corrected::four_electron_input, tests::close};
use std::fs;

const WALKERS: usize = 17;
const BINS: usize = 2;
const PARAMETERS: usize = 17; // one Gutzwiller parameter and 16 orbital entries

pub(super) fn input(tag: &str, windows: usize, update: usize, gauss: usize) -> PathBuf {
    let path = four_electron_input(tag);
    let file = path.with_file_name("modpara.def");
    let mut input = fs::read_to_string(&file).unwrap();
    for (key, value) in [
        ("NLanczosMode", 0),
        ("NSplitSize", 2),
        ("NVMCSample", WALKERS * windows),
        ("NDataQtySmp", BINS),
        ("NExUpdatePath", update),
        ("NSPGaussLeg", gauss),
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
    path
}

fn add_spinjastrow(path: &Path) {
    let names = fs::read_to_string(path).unwrap();
    fs::write(
        path,
        format!("{}\nSpinJastrow spinjastrow.def\n", names.trim_end()),
    )
    .unwrap();
    fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/spinjastrow_820/spinjastrow.def"),
        path.with_file_name("spinjastrow.def"),
    )
    .unwrap();
    let restart = path.with_file_name("zqp_opt.dat");
    let content = fs::read_to_string(&restart).unwrap();
    let mut fields: Vec<_> = content.split_whitespace().collect();
    assert_eq!(fields.len(), 3 * (PARAMETERS + 2));
    // Two energy triples and one Gutzwiller triple precede SpinJastrow.
    fields.splice(9..9, ["0.25", "0", "0"]);
    fs::write(restart, fields.join(" ") + "\n").unwrap();
}

pub(super) fn run_bins(
    path: &Path,
    dir: &str,
    walkers: usize,
    binary: bool,
) -> Result<PathBuf, String> {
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
            binary
        )?,
        BINS
    );
    Ok(out)
}

#[test]
fn two_gpu_bins_reject_invalid_walkers() {
    let path = input("split-invalid-walkers", 3, 0, 1);
    for walkers in [0, 1, 2] {
        let out = format!("invalid-{walkers}");
        let error = run_bins(&path, &out, walkers, false).unwrap_err();
        assert!(error.contains("walkers"), "{error}");
        assert!(fs::read_dir(path.with_file_name(out))
            .unwrap()
            .next()
            .is_none());
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

pub(super) fn values(dir: &Path, suffix: &str, index: usize, count: usize) -> Vec<f64> {
    let file = dir.join(format!("zvo_{suffix}_{index:03}.dat"));
    let data: Vec<_> = fs::read_to_string(&file)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse::<f64>().unwrap())
        .collect();
    assert_eq!(data.len(), count, "{file:?}");
    data
}

fn check_varbin(dir: &Path, index: usize, text: &[f64]) {
    // C 1.5.0 writes (NPara, 1), then one native-endian complex vector.
    // The text record starts with the energy and second-moment triples.
    let bytes = fs::read(dir.join(format!("zvo_varbin_{index:03}.dat"))).unwrap();
    let parameters = (text.len() - 6) / 3;
    assert_eq!(bytes.len(), 8 + 16 * parameters);
    assert_eq!(
        i32::from_ne_bytes(bytes[..4].try_into().unwrap()),
        parameters as i32
    );
    assert_eq!(i32::from_ne_bytes(bytes[4..8].try_into().unwrap()), 1);
    let data: Vec<_> = bytes[8..]
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(f64::from_ne_bytes)
        .collect();
    let expected: Vec<_> = text[6..]
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|&[re, im, _]| [re, im])
        .collect();
    close("binary parameter pairs", &data, &expected, 1e-14, 1e-14);
}

fn compare(single: &Path, split: &Path, repeat: &Path, spinjastrow: bool) {
    // Each index has out, var or varbin, and the three Green families.
    for dir in [single, split, repeat] {
        assert_eq!(fs::read_dir(dir).unwrap().count(), 5 * BINS, "{dir:?}");
    }
    let mut energies = Vec::new();
    for index in 1..=BINS {
        let text = values(
            split,
            "var",
            index,
            3 * (PARAMETERS + 2 + usize::from(spinjastrow)),
        );
        if spinjastrow {
            close(
                "SpinJastrow restart",
                &text[9..12],
                &[0.25, 0., 0.],
                1e-14,
                1e-14,
            );
        }
        close(
            "text restart",
            &text,
            &values(single, "var", index, text.len()),
            1e-12,
            1e-12,
        );
        check_varbin(repeat, index, &text);
        for (suffix, count) in [
            ("out", 6),
            ("cisajs", 9 * 6),
            ("cisajscktalt", 11 * 10),
            ("cisajscktaltex", 7 * 2),
        ] {
            let actual = values(split, suffix, index, count);
            // Four-electron full refactors vs incremental inverses and
            // separately accumulated means from 8 and 9 walkers per window.
            close(
                suffix,
                &actual,
                &values(single, suffix, index, count),
                1e-12,
                1e-12,
            );
            close(
                suffix,
                &actual,
                &values(repeat, suffix, index, count),
                1e-14,
                1e-14,
            );
            if suffix == "out" {
                close(
                    "energy and second moment",
                    &actual[..3],
                    &[text[0], text[1], text[3]],
                    1e-14,
                    1e-14,
                );
                energies.push(actual[0]);
            }
        }
    }
    // Reinitializing from the seed for every bin would repeat bin one.
    assert!((energies[1] - energies[0]).abs() > 1e-10, "{energies:?}");
}

#[test]
#[ignore = "requires two CUDA devices"]
fn two_gpu_bins_match_single_and_repeat() {
    for update in [0, 1] {
        // Both spin projection and SpinJastrow request a live refresh
        // after every window. Ordinary translations carry the inverses.
        for (windows, gauss, spinjastrow) in
            [(1, 1, false), (3, 1, false), (3, 2, false), (3, 1, true)]
        {
            let path = input(
                &format!("split-bins-{update}-{windows}-{gauss}-{spinjastrow}"),
                windows,
                update,
                gauss,
            );
            if spinjastrow {
                add_spinjastrow(&path);
            }
            let split = run_bins(&path, "split", WALKERS, false).unwrap();
            let repeat = run_bins(&path, "repeat", WALKERS, true).unwrap();
            let file = path.with_file_name("modpara.def");
            let text = fs::read_to_string(&file).unwrap();
            assert!(text.contains("NSplitSize 2"));
            fs::write(file, text.replace("NSplitSize 2", "NSplitSize 1")).unwrap();
            let single = run_bins(&path, "single", WALKERS, false).unwrap();
            compare(&single, &split, &repeat, spinjastrow);
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
    }
}

/// InitFilePhysCal creates all requested files before the strict audit.
pub(super) fn strict_files(dir: &Path, extras: &[&str]) {
    assert_eq!(fs::read_dir(dir).unwrap().count(), 3 + extras.len());
    assert!(dir.join("zvo_ls_support_001.dat").is_file());
    for suffix in ["out", "var"].into_iter().chain(extras.iter().copied()) {
        let file = dir.join(format!("zvo_{suffix}_001.dat"));
        assert_eq!(fs::metadata(&file).unwrap().len(), 0, "{file:?}");
    }
}
