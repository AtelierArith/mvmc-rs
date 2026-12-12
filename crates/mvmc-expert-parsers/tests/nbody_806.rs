//! C 1.5.0 ParseNBody{G,InterAll}TermLine and variable-length records.
use mvmc_expert_parsers::{parse_expert_mode_files, ExpertModeData};
use std::fs;
use std::path::PathBuf;

struct Inputs(PathBuf);

impl Inputs {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mvmc-nbody-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn parse(&self, namelist: &str) -> Result<ExpertModeData, String> {
        let path = self.0.join("namelist.def");
        fs::write(&path, namelist).unwrap();
        parse_expert_mode_files(path).map_err(|e| e.to_string())
    }

    fn write(&self, name: &str, count: &str, rows: &str) {
        fs::write(
            self.0.join(format!("{name}.def")),
            format!("===\nN{name} {count}\n===\n===\n===\n{rows}"),
        )
        .unwrap();
    }
}
impl Drop for Inputs {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn preserves_order_multiplicity_long_lines_and_coefficients() {
    let files = Inputs::new("valid");
    let row = "3 2 1 1 1 0 0 0 0 2 1 1 1";
    let long = " 1 0 1 0".repeat(64);
    files.write(
        "NBodyG",
        "3",
        &format!("  # comment\n\n{row}\n64{long}\n1 3 1 2 1"),
    );
    files.write("NBodyInterAll", "1", &format!("{row} -1e-2 0x1p-3\n"));
    let data = files
        .parse("NBodyInterAll NBodyInterAll.def\nnbodyg NBodyG.def\n")
        .unwrap();
    assert_eq!(data.n_body_g.len(), 3);
    assert_eq!(data.n_body_g[0], [[2, 1, 1, 1], [0, 0, 0, 0], [2, 1, 1, 1]]);
    assert_eq!(data.n_body_g[1], vec![[1, 0, 1, 0]; 64]);
    assert_eq!(data.n_body_g[2], [[3, 1, 2, 1]]);
    assert_eq!(data.n_body_inter_all.len(), 1);
    let (factors, z) = &data.n_body_inter_all[0];
    assert_eq!(factors, &data.n_body_g[0]);
    assert!((z.re + 0.01).abs() <= f64::EPSILON);
    assert!((z.im - 0.125).abs() <= f64::EPSILON);
}

#[test]
fn rejects_invalid_counts_factors_and_coefficients_before_execution() {
    let files = Inputs::new("invalid");
    for family in ["NBodyG", "NBodyInterAll"] {
        let key = format!("{family} {family}.def\n");
        assert!(files.parse(&key).unwrap_err().contains(family));
        files.write(family, "0", "\n # empty\n");
        files.parse(&key).unwrap();
        assert!(files
            .parse(&key.repeat(2))
            .unwrap_err()
            .contains("duplicate"));
        let suffix = if family == "NBodyG" { "" } else { " 0.25 0.0" };
        for (count, row) in [
            ("-1", ""),
            ("1 0", "1 0 0 0 0"),
            ("2", "1 0 0 0 0"),
            ("0", "1 0 0 0 0"),
            ("1", "0"),
            ("1", "536870912"),
            ("1", "1 0 1 0"),
            ("1", "1 0 1 0 1 #"),
            ("1", "1 0 0 -1 0"),
            ("1", "1 16 0 0 0"),
            ("1", "1 0 2 0 2"),
            ("1", "2 0 1 0 0 0 0 0 1"),
            ("1", "1 0 0 0 0 1"),
        ] {
            files.write(family, count, &format!("{row}{suffix}\n"));
            assert!(
                files.parse(&key).unwrap_err().contains(family),
                "{family} {row}"
            );
        }
    }
    for suffix in [
        "0", "1 1 #", "nan 0", "1 inf", "1e999 0", "0 1e-999", "0 0.1x",
    ] {
        files.write("NBodyInterAll", "1", &format!("1 0 1 1 1 {suffix}\n"));
        assert!(
            files.parse("NBodyInterAll NBodyInterAll.def\n").is_err(),
            "{suffix}"
        );
    }
}
