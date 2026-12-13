//! Expert reader changes in C mVMC 1.5.0 readdef.c.
use mvmc_expert_parsers::parsers::{
    modpara::parse_modpara_content,
    orbital::{parse_orbital_content, OrbitalKind},
};

#[test]
fn antiperiodic_general_flags_are_indexed_and_unique() {
    let parse = |flags: &str| {
        parse_orbital_content(
            &format!("===\nNOrbitalIdx 2\nComplexType 0\n===\n===\n0 0 0 1 0 -1\n{flags}"),
            1,
            OrbitalKind::GeneralAntiperiodic,
        )
    };
    let section = parse("1 0\n0 1\n \t\n").unwrap();
    assert_eq!(section.opt_flags[&0], 1);
    assert_eq!(section.opt_flags[&1], 0);
    assert_eq!(section.terms[0].sign, -1);
    for invalid in [
        "1 0\n1 1",
        "0 0\n2 1",
        "0 0\n1 2",
        "0 0 1 1",
        "0 0\n1 1\n0 0",
        "0 0\n1 1 # comment",
        "0 0\n\n1 1",
    ] {
        assert!(parse(invalid).is_err(), "{invalid}");
    }
}

#[test]
fn output_prefix_reserves_space_for_suffix_and_nul_for_each_head() {
    let dir = "あ".repeat(60);
    let parse = |data: &str, params: &str| {
        parse_modpara_content(&format!(
            "===\nModel_Parameters 0\n===\nVMC_Cal_Parameters\n===\nCDataFileHead {data}\nCParaFileHead {params}\n===\nNsite 2\nNe 1\nOutputDir {dir}\n"
        ))
    };
    assert_eq!(parse("0123456789", "0123456789").unwrap().output_dir, dir);
    for args in [("01234567890", "zqp"), ("zvo", "01234567890")] {
        assert!(parse(args.0, args.1)
            .unwrap_err()
            .to_string()
            .contains("191"));
    }
}

#[test]
fn nmp_trans_requires_one_signed_integer_in_both_ensembles() {
    let parse = |value: &str, gc: i32| {
        parse_modpara_content(&format!(
            "===\nModel_Parameters 0\n===\nVMC_Cal_Parameters\n===\nCDataFileHead zvo\nCParaFileHead zqp\n===\nNsite 2\nNe 1\nNMPTrans {value}\nNGrandCanonical {gc}\n"
        ))
    };
    for value in ["1.0", "-1.5", "1 #tail", "1e0", "-2147483648", "2147483648"] {
        for gc in [0, 1] {
            let error = parse(value, gc).unwrap_err();
            assert!(error.to_string().contains("NMPTrans"), "{value}: {error}");
        }
    }
    assert_eq!(parse("+2", 0).unwrap().nmp_trans, 2);
    assert_eq!(parse("-2", 0).unwrap().nmp_trans, -2);
}
