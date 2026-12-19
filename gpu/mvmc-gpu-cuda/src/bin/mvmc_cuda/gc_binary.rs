//! CUDA command-line comparisons with mVMC 1.5.0 native -b output.
use super::{opt, physcal};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn input(split: usize, bins: i32) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gc_811/ap");
    let dir = std::env::temp_dir().join(format!("gc-binary-{split}-{bins}-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for entry in fs::read_dir(root).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().is_some_and(|e| e == "def") {
            fs::copy(&p, dir.join(p.file_name().unwrap())).unwrap();
        }
    }
    for file in ["modpara_opt.def", "modpara.def"] {
        let path = dir.join(file);
        let mut text = fs::read_to_string(&path)
            .unwrap()
            .replace("NSplitSize     1", &format!("NSplitSize     {split}"));
        if file == "modpara.def" {
            text = text
                .replace("NDataIdxStart  1", "NDataIdxStart  7")
                .replace("NDataQtySmp    1", &format!("NDataQtySmp    {bins}"));
        } else {
            text = text
                .replace("NSROptItrStep 1", "NSROptItrStep 3")
                .replace("NSROptItrSmp 1", "NSROptItrSmp 2");
        }
        fs::write(path, text).unwrap();
    }
    dir
}

#[test]
fn gc_binary_validates_empty_bins_without_cuda() {
    let dir = input(1, 0);
    let out = dir.join("out");
    let args = [
        dir.join("namelist.def").into(),
        dir.join("initial.def").into(),
        out.clone().into(),
        "-b".into(),
        "--gc-c-replay".into(),
    ];
    physcal::run(&args).unwrap();
    fs::remove_file(dir.join("initial.def")).unwrap();
    assert!(physcal::run(&args).is_err());
    assert!(!out.exists());
    fs::remove_dir_all(dir).unwrap();
}

fn check(file: &Path, idx: usize, steps: i32) {
    let actual = fs::read(file).unwrap();
    let expected = fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../tests/fixtures/gc_1358/zvo_varbin_{idx:03}.dat"
    )))
    .unwrap();
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.len(), 8 + 19 * 16 * steps as usize);
    assert_eq!(i32::from_ne_bytes(actual[..4].try_into().unwrap()), 19);
    assert_eq!(i32::from_ne_bytes(actual[4..8].try_into().unwrap()), steps);
    for (a, b) in actual[8..]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(expected[8..].as_chunks::<8>().0)
    {
        let x = f64::from_ne_bytes(*a);
        let y = f64::from_le_bytes(*b);
        // The #822 three-step SR bounds include propagation through the
        // regularized solve. Fixed parameters only undergo normalization.
        let eps = if steps == 1 {
            4. * f64::EPSILON * y.abs()
        } else {
            1e-12 + 1e-11 * y.abs()
        };
        assert!((x - y).abs() <= eps, "{file:?}: {x} vs {y}");
    }
}

fn series(split: usize) {
    let dir = input(split, 2);
    let opt_dir = dir.join("opt");
    opt::run(&[
        dir.join("namelist_opt.def").into(),
        opt_dir.clone().into(),
        "--gc-c-replay".into(),
        "-b".into(),
    ])
    .unwrap();
    check(&opt_dir.join("zvo_varbin_001.dat"), 1, 3);
    assert!(!opt_dir.join("zvo_var.dat").exists());
    assert!(opt_dir.join("zqp_opt.dat").exists());
    let phys_dir = dir.join("phys");
    physcal::run(&[
        dir.join("namelist.def").into(),
        dir.join("initial.def").into(),
        phys_dir.clone().into(),
        "--gc-c-replay".into(),
        "-b".into(),
    ])
    .unwrap();
    for idx in [7, 8] {
        check(&phys_dir.join(format!("zvo_varbin_{idx:03}.dat")), 7, 1);
        assert!(!phys_dir.join(format!("zvo_var_{idx:03}.dat")).exists());
        assert!(phys_dir.join(format!("zvo_out_{idx:03}.dat")).exists());
    }
    for (path, count) in [(opt_dir, 3), (phys_dir, 2)] {
        assert_eq!(
            fs::read_to_string(path.join("zvo_gc.dat"))
                .unwrap()
                .lines()
                .count(),
            count
        );
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires CUDA"]
fn gc_binary_series_matches_native_c() {
    series(1);
}

#[cfg(feature = "two-gpu-tests")]
#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_gc_binary_series_matches_native_c() {
    series(2);
}
