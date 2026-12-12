//! Command-line cases adapted from mVMC v1.5.0 (fbe4d1da)
//! test/python/runtest_respack2wan90.py.
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Work(PathBuf);
impl Work {
    fn new(case: &str) -> Self {
        let path = std::env::temp_dir().join(format!("mvmc-813-{}-{case}", std::process::id()));
        fs::create_dir(&path).unwrap();
        for dir in ["dir-wan", "dir-intW", "dir-intJ", "dir-wfn"] {
            fs::create_dir(path.join(dir)).unwrap();
        }
        let w = Self(path);
        w.write("dir-wfn/dat.lattice", "2 0 0\n0 2 0\n0 0 2\n");
        w.write("dir-wan/dat.wan-center", "header\nheader\n0 0 0\n1 0 0\n");
        w
    }

    fn write(&self, file: &str, text: &str) {
        fs::write(self.0.join(file), text).unwrap();
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_respack2wan90"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap()
    }
    fn read(&self, file: &str) -> String {
        fs::read_to_string(self.0.join(file)).unwrap()
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const MATRIX: [(&str, &str, i32); 3] = [
    ("dir-wan/dat.h_mat_r", "hr", 1),
    ("dir-intW/dat.Wmat", "ur", 2),
    ("dir-intJ/dat.Jmat", "jr", 3),
];

#[test]
fn all_three_matrices_keep_last_translation_at_every_upstream_ending() {
    let w = Work::new("endings");
    for (k, ending) in ["\n\n", "\n", "", "\n \t\n\n"].iter().enumerate() {
        let seed = format!("probe{k}");
        for (file, _, scale) in MATRIX {
            let mut content = "header\nheader\nheader\n".to_string();
            for x in 0..=1 {
                if x == 1 {
                    content.push_str("\n\n");
                }
                content.push_str(&format!("{x} 0 0"));
                for i in 1..=2 {
                    for j in 1..=2 {
                        let re = scale * (100 * x + 10 * i + j);
                        let im = scale * (i - j);
                        content.push_str(&format!("\n{i} {j} {re} {im}"));
                    }
                }
            }
            w.write(file, &(content + ending));
        }
        let out = w.run(&[&seed]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        for (_, suffix, scale) in MATRIX {
            let text = w.read(&format!("{seed}_{suffix}.dat"));
            let mut lines = text.lines();
            assert_eq!(lines.next(), Some("Converted from RESPACK"));
            assert_eq!(lines.next(), Some("2"));
            assert_eq!(lines.next(), Some("2"));
            assert_eq!(lines.next(), Some("    1    1"));
            for x in 0..=1 {
                for j in 1..=2 {
                    for i in 1..=2 {
                        let line = lines.next().unwrap();
                        assert_eq!(line.len(), 49);
                        let mut row = line.split_whitespace();
                        for v in [x, 0, 0, i, j] {
                            assert_eq!(row.next().unwrap().parse::<i32>().unwrap(), v);
                        }
                        for v in [scale * (100 * x + 10 * i + j), scale * (i - j)] {
                            let z = row.next().unwrap().parse::<f64>().unwrap();
                            assert!((z - f64::from(v)).abs() <= 5e-7);
                        }
                    }
                }
            }
            assert!(lines.next().is_none());
        }
        let geom = w.read(&format!("{seed}_geom.dat"));
        let values: Vec<_> = geom
            .split_whitespace()
            .map(|s| s.parse::<f64>().unwrap())
            .collect();
        assert_eq!(values.len(), 16);
        let lattice = 1.058354498;
        for (v, target) in values.iter().zip([
            lattice, 0., 0., 0., lattice, 0., 0., 0., lattice, 2., 0., 0., 0., 0.5, 0., 0.,
        ]) {
            assert!((v - target).abs() <= 5e-7);
        }
    }
}

#[test]
fn default_seed_wraps_degeneracies_and_solves_skew_lattice() {
    let w = Work::new("skew");
    w.write("dir-wfn/dat.lattice", "2 1 0\n0 2 1\n0 0 2\n");
    w.write("dir-wan/dat.wan-center", "header\nheader\n1 1 0\n");
    let mut content = "header\nheader\nheader\n".to_string();
    for i in 0..16 {
        content.push_str(&format!("\n \t\n{i} 0 0\n1 1 1 0\n"));
    }
    for (file, _, _) in MATRIX {
        w.write(file, &content);
    }
    assert!(w.run(&[]).status.success());
    let matrix = w.read("zvo_hr.dat");
    let lines: Vec<_> = matrix.lines().collect();
    assert_eq!(lines[3], "    1".repeat(15));
    assert_eq!(lines[4], "    1");
    assert_eq!(lines.len(), 21);
    let geom = w.read("zvo_geom.dat");
    let values: Vec<_> = geom
        .lines()
        .last()
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse::<f64>().unwrap())
        .collect();
    assert_eq!(values.len(), 3);
    for (v, target) in values.iter().zip([0.5, 0.25, -0.125]) {
        assert!((v - target).abs() <= 5e-7);
    }
    w.write("dir-wfn/dat.lattice", "2 1 0\n2 1 0\n0 0 2\n");
    assert!(!w.run(&[]).status.success());
}

#[test]
fn rejects_empty_incomplete_or_duplicate_matrix_blocks() {
    let w = Work::new("invalid");
    assert!(!w.run(&["a", "b"]).status.success());
    for rows in [
        "",
        "0 0 0\n1 1 1 0\n1 2 2 0",
        "0 0 0\n1 1 1 0\n1 1 2 0\n2 1 3 0\n2 2 4 0",
    ] {
        w.write("dir-wan/dat.h_mat_r", &format!("a\nb\nc\n{rows}"));
        let out = w.run(&[]);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("dat.h_mat_r"));
        assert!(!w.0.join("zvo_hr.dat").exists());
    }
}
