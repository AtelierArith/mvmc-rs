//! C v1.5.0 backflow.c BFValidateSettings and BFValidateSeamTransforms.
use mvmc_expert_parsers::{
    parse_expert_mode_files_with_opt_trans, parsers::opttrans::parse_opttrans_content,
    validate_backflow, ExpertModeData,
};
use std::path::Path;

fn parse(enabled: bool) -> ExpertModeData {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/backflow_opttrans_809/namelist_opt.def");
    parse_expert_mode_files_with_opt_trans(path, enabled).unwrap()
}

#[test]
fn enabled_opttrans_follows_backflow_and_slater_flags() {
    let data = parse(true);
    assert_eq!(data.count_backflow_parameters(), 10);
    assert_eq!(data.count_opt_trans_parameters(), 1);
    assert_eq!(&data.optimization_flags[2 * (10 + 28)..], &[1, 0]);
    let disabled = parse(false);
    assert_eq!(disabled.count_opt_trans_parameters(), 0);
    assert_eq!(disabled.optimization_flags, data.optimization_flags[..76]);
}

#[test]
fn backflow_opttrans_supports_only_fsz_one_sector_without_lanczos() {
    let mut data = parse(true);
    data.i_flg_orbital_general = 0;
    assert!(validate_backflow(&data).unwrap_err().contains("OptTrans"));
    let mut data = parse(true);
    data.n_qp_opt_trans = 2;
    assert!(validate_backflow(&data)
        .unwrap_err()
        .contains("NQPOptTrans"));
    let mut data = parse(true);
    data.modpara.vmc_calc_mode = 1;
    data.modpara.lanczos_mode = 1;
    assert!(validate_backflow(&data).is_err());
}

#[test]
fn only_the_composed_mapping_must_preserve_backflow_shells_and_seams() {
    let mut data = parse(true);
    data.qp_opt_trans_sgn[0][3] = 1;
    assert!(validate_backflow(&data).unwrap_err().contains("seam"));
    // Swap two destinations of Opt and the corresponding sources of both
    // fixed transforms. This preserves MP(Opt(i)) but breaks each factor.
    let mut data = parse(true);
    data.qp_opt_trans[0].swap(0, 1);
    assert!(validate_backflow(&data).unwrap_err().contains("seam"));
    for mp in &mut data.qp_trans_entries {
        mp.site_map.swap(1, 2);
        mp.site_sign.swap(1, 2);
    }
    validate_backflow(&data).unwrap();
    data.qp_opt_trans[0][0] = -1;
    assert!(validate_backflow(&data).is_err());
}

#[test]
fn projection_reader_requires_complete_permutations_and_ap_signs() {
    let input = "==\nNQPOptTrans 1\n==\n==\n==\n0 0.75\n0 0 1\n0 1 0 -1\n";
    let parse = |s: &str| parse_opttrans_content(s, 2, 1, "opt.def");
    let parsed = parse(input).unwrap();
    assert_eq!(parsed.site_signs, vec![vec![1, 1]]);
    assert!(parse_opttrans_content(input, 2, -1, "opt.def").is_err());
    for (old, new) in [
        ("NQPOptTrans 1", "NQPOptTrans 1.0"),
        ("NQPOptTrans", "NQPTrans"),
        ("0.75", "NaN"),
        ("0.75", "0.75 0.0"),
        ("0 0 1", "0 0 0"),
        ("0 0 1", "0 1 1"),
        ("-1", "0"),
        ("-1", "-1 extra"),
        ("-1", "-1\n"),
    ] {
        assert!(parse(&input.replace(old, new)).is_err(), "{new}");
    }
}
