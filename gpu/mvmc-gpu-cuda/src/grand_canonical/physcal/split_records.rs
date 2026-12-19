//! One coherent GC ensemble, including when only one walker replays the C tape.
use super::*;
use crate::numerical_comparison::assert_numeric_text;
use std::fs;

fn compare(actual: &str, reference: &str, file: &str) {
    // The #811 and #951 bounds cover integer particle moments and ratios
    // involving complex Pfaffians of up to eight occupied spin orbitals.
    let (abs, rel) = if file == "zvo_gc.dat" {
        (1e-14, 1e-14)
    } else {
        (1e-13, 1e-12)
    };
    assert_numeric_text(actual.trim(), reference.trim(), abs, rel, &[], file);
}

fn check(case: &str, sampling: GcSampling, weighted: bool, samples: usize) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let root = fixtures.join(case);
    let initial = if case == "gc_822/projected" {
        fixtures.join("gc_811/general")
    } else {
        root.clone()
    }
    .join("initial.def");
    let work = std::env::temp_dir().join(format!("gc-grouped-{weighted}-{}", std::process::id()));
    fs::create_dir(&work).unwrap();
    // Flatten the projected fixture's references to its sibling directories.
    let list = work.join("namelist.def");
    let names = fs::read_to_string(root.join("namelist.def")).unwrap();
    for line in names.lines() {
        let name = Path::new(line.split_whitespace().nth(1).unwrap());
        fs::copy(root.join(name), work.join(name.file_name().unwrap())).unwrap();
    }
    fs::write(
        &list,
        names
            .replace("../../gc_811/general/", "")
            .replace("../../gc_811/ap/", ""),
    )
    .unwrap();
    let ap = case == "gc_811/ap";
    let start = if ap { 7 } else { 1 };
    let controls = fs::read_to_string(root.join("modpara.def")).unwrap();
    let mut text = String::new();
    for line in controls.lines() {
        let key = line.split_whitespace().next().unwrap_or("");
        if !matches!(
            key,
            "NDataQtySmp" | "NDataIdxStart" | "NVMCSample" | "NSplitSize" | "reweight"
        ) {
            text.push_str(line);
            text.push('\n');
        }
    }
    for (split, dir) in [(1, "single"), (2, "split"), (2, "repeat")] {
        fs::write(work.join("modpara.def"), format!(
            "{text}NDataQtySmp 2\nNDataIdxStart {start}\nNVMCSample {samples}\nNSplitSize {split}\nreweight {}\n",
            i32::from(weighted)
        )).unwrap();
        let input = mvmc_core::ExpertInput::parse_namelist(&list).unwrap();
        assert_eq!(input.data().modpara.nsplit_size, split);
        assert_eq!(input.data().modpara.reweight, i64::from(weighted));
        run_gc_physcal_input(
            input,
            &initial,
            GcOutput {
                directory: &work.join(dir),
                binary: false,
            },
            sampling,
            0,
        )
        .unwrap();
    }
    let mut files = vec!["zvo_gc.dat".to_owned()];
    for idx in start..start + 2 {
        let mut stems = vec!["out", "var", "cisajs", "cisajscktalt"];
        if case != "gc_811/general" {
            stems.push("anomalousg");
        }
        if ap || case == "gc_811/s1" {
            stems.push("NBodyG");
        }
        files.extend(
            stems
                .into_iter()
                .map(|stem| format!("zvo_{stem}_{idx:03}.dat")),
        );
    }
    for dir in ["single", "split", "repeat"] {
        assert_eq!(fs::read_dir(work.join(dir)).unwrap().count(), files.len());
    }
    for file in files {
        let read = |dir: &str| fs::read_to_string(work.join(dir).join(&file)).unwrap();
        let actual = read("split");
        compare(&actual, &read("single"), &file);
        compare(&actual, &read("repeat"), &file);
        if file == "zvo_gc.dat" {
            assert_eq!(actual.lines().count(), 2);
        }
        if matches!(sampling, GcSampling::CReplay) && !weighted {
            if ap {
                compare(
                    &actual,
                    &fs::read_to_string(fixtures.join("gc_951").join(&file)).unwrap(),
                    &file,
                );
            } else if file == "zvo_gc.dat"
                || (file.ends_with("_001.dat") && !file.contains("_var_"))
            {
                let reference = fs::read_to_string(root.join("expected").join(&file)).unwrap();
                let first = if file == "zvo_gc.dat" {
                    actual.lines().next().unwrap()
                } else {
                    &actual
                };
                compare(first, &reference, &file);
            }
        }
    }
    fs::remove_dir_all(work).unwrap();
}

#[test]
#[ignore = "requires two matching CUDA devices for GC SFMT replay"]
fn two_gpu_gc_physcal_c_replay_records() {
    for case in [
        "gc_811/general",
        "gc_811/ap",
        "gc_822/projected",
        "gc_811/s1",
    ] {
        check(case, GcSampling::CReplay, false, 64);
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for GC XORWOW"]
fn two_gpu_gc_physcal_odd_weighted_records() {
    for case in [
        "gc_811/general",
        "gc_811/ap",
        "gc_822/projected",
        "gc_811/s1",
    ] {
        check(case, GcSampling::Xorwow { walkers: 5 }, true, 15);
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for an empty measurement shard"]
fn two_gpu_gc_physcal_empty_shard() {
    check(
        "gc_822/projected",
        GcSampling::Xorwow { walkers: 1 },
        true,
        1,
    );
}
