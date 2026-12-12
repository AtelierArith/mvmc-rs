//! mVMC v1.5.0 update_weight.c and test/update_weight_unit.c.
use mvmc_expert_parsers::{parse_expert_mode_files, validate_update_weights, ExpertModeData};
use std::fs;
use std::path::{Path, PathBuf};

struct Inputs(PathBuf);

impl Inputs {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("update-weight-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let general = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/c_orbital_inputs/general_heisenberg_six.def");
        fs::copy(general, dir.join("orbital.def")).unwrap();
        fs::write(dir.join("modpara.def"),
            "-\nModel_Parameters 0\n-\nVMC_Cal_Parameters\n-\nCDataFileHead zvo\nCParaFileHead zqp\n-\nNsite 6\nNcond 0\n2Sz -1\nNExUpdatePath 2\n").unwrap();
        fs::write(
            dir.join("locspin.def"),
            "=\nNLocalSpin 6\n=\n=\n=\n0 1\n1 1\n2 1\n3 1\n4 1\n5 1\n",
        )
        .unwrap();
        fs::write(dir.join("namelist.def"),
            "InUpdateWeight weights.def\nModPara modpara.def\nOrbitalGeneral orbital.def\nLocSpin locspin.def\n").unwrap();
        Self(dir)
    }
    fn parse(&self, count: &str, rows: &str) -> Result<ExpertModeData, String> {
        fs::write(
            self.0.join("weights.def"),
            format!("=\nNUpdateWeight {count}\n=\n=\n=\n{rows}"),
        )
        .unwrap();
        parse_expert_mode_files(self.0.join("namelist.def")).map_err(|e| e.to_string())
    }
}
impl Drop for Inputs {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn named_probabilities_normalize_after_general_orbitals_and_ncond_are_resolved() {
    let input = Inputs::new("valid");
    let mut data = input
        .parse(
            "3",
            " # comment\nPairSpinFlip 1\n\nExchange 2\nLocalSpinFlip 1\n",
        )
        .unwrap();
    assert_eq!(data.modpara.nelec, 3);
    for (actual, expected) in data
        .update_weights
        .unwrap()
        .into_iter()
        .zip([0.5, 0.25, 0.25])
    {
        assert!((actual - expected).abs() < 1e-15);
    }
    data.locspin_terms[1].spin_value = 0;
    assert!(validate_update_weights(&data)
        .unwrap_err()
        .contains("LocSpin"));
    data.update_weights = Some([0.5, 0.5, 0.0]);
    validate_update_weights(&data).unwrap();
    data.modpara.two_sz = 0;
    assert!(validate_update_weights(&data)
        .unwrap_err()
        .contains("LocalSpinFlip"));
    data.update_weights = Some([0.5, 0.0, 0.5]);
    assert!(validate_update_weights(&data)
        .unwrap_err()
        .contains("PairSpinFlip"));
    data.update_weights = input.parse("1", "Exchange 4.0").unwrap().update_weights;
    data.i_flg_orbital_general = 0;
    validate_update_weights(&data).unwrap();
    for (actual, expected) in data
        .update_weights
        .unwrap()
        .into_iter()
        .zip([1.0, 0.0, 0.0])
    {
        assert!((actual - expected).abs() < 1e-15);
    }
    data.modpara.nex_update_path = 1;
    assert!(validate_update_weights(&data)
        .unwrap_err()
        .contains("NExUpdatePath=2"));
}

#[test]
fn invalid_update_weight_definitions_fail_during_expert_assembly() {
    let input = Inputs::new("invalid");
    let namelist = input.0.join("namelist.def");
    assert!(parse_expert_mode_files(&namelist)
        .unwrap_err()
        .to_string()
        .contains("InUpdateWeight"));
    for (count, rows) in [
        ("0", ""),
        ("4", ""),
        ("1 extra", "Exchange 1"),
        ("2", "Exchange 1"),
        ("1", "Exchange 1\nLocalSpinFlip 0"),
        ("2", "Exchange 1\nExchange 2"),
        ("1", "exchange 1"),
        ("1", "Unknown 0.1"),
        ("1", "Exchange -1"),
        ("1", "Exchange NaN"),
        ("1", "Exchange inf"),
        ("1", "Exchange 0"),
        ("1", "Exchange 1 # inline"),
        ("2", "Exchange 1e308\nLocalSpinFlip 1e308"),
    ] {
        assert!(
            input
                .parse(count, rows)
                .unwrap_err()
                .contains("InUpdateWeight"),
            "{rows}"
        );
    }
    fs::write(
        &namelist,
        "InUpdateWeight weights.def\ninupdateweight duplicate.def\n",
    )
    .unwrap();
    assert!(parse_expert_mode_files(&namelist)
        .unwrap_err()
        .to_string()
        .contains("duplicate keyword"));
}
