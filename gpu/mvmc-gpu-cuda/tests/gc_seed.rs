//! Exercise the public clock-seed announcement and its use in a fresh process.
use std::{fs, path::Path, process::Command};

#[test]
#[ignore = "requires CUDA"]
fn gc_cli_replays_the_announced_seed() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gc_811/general");
    let dir = std::env::temp_dir().join(format!("gc-seed-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for entry in fs::read_dir(fixture).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "def") {
            let text = fs::read_to_string(&path).unwrap();
            fs::write(
                dir.join(path.file_name().unwrap()),
                text.replace("RndSeed        123456789", "RndSeed -1"),
            )
            .unwrap();
        }
    }

    for opt in [false, true] {
        for replay in [false, true] {
            let run = |name: &str, seed: Option<u32>| {
                let out = dir.join(format!("{opt}-{replay}-{name}"));
                let mut cmd = Command::new(env!("CARGO_BIN_EXE_mvmc-cuda"));
                cmd.current_dir(&dir);
                if opt {
                    cmd.args(["resident-opt", "namelist_opt.def"]).arg(&out);
                } else {
                    cmd.args(["resident-physcal", "namelist.def", "initial.def"])
                        .arg(&out);
                }
                if replay {
                    cmd.arg("--gc-c-replay");
                } else {
                    cmd.args(["--walkers", "8"]);
                }
                if let Some(value) = seed {
                    cmd.arg("--seed").arg(value.to_string());
                }
                let result = cmd.output().unwrap();
                assert!(
                    result.status.success(),
                    "{}",
                    String::from_utf8_lossy(&result.stderr)
                );
                let stdout = String::from_utf8(result.stdout).unwrap();
                let mut seeds = stdout
                    .lines()
                    .filter_map(|line| line.trim().strip_prefix("remark: Seed = "));
                let resolved = seed.unwrap_or_else(|| seeds.next().unwrap().parse().unwrap());
                assert!(seeds.next().is_none());
                if opt {
                    let settings = fs::read_to_string(out.join("sampling.txt")).unwrap();
                    assert!(settings.lines().any(|l| l == format!("seed {resolved}")));
                }
                let file = if opt {
                    "zvo_out.dat"
                } else {
                    "zvo_out_001.dat"
                };
                let fields = fs::read_to_string(out.join(file))
                    .unwrap()
                    .split_whitespace()
                    .map(|v| v.parse::<f64>().unwrap())
                    .collect::<Vec<_>>();
                (resolved, fields)
            };
            let (seed, expected) = run("clock", None);
            let (_, actual) = run("fixed", Some(seed));
            assert_eq!(expected.len(), 6);
            assert_eq!(actual.len(), expected.len());
            for (x, y) in actual.iter().zip(expected) {
                // Same GC reduction bounds as the C-replay CLI checks.
                assert!((x - y).abs() <= 1e-13 + 1e-12 * y.abs(), "{x} vs {y}");
            }
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
