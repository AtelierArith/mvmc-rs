//! C 1.5.0 checks for real RBM and global dispatch from a complex RBM section.
use mvmc_core::{run_para_opt_from_namelist_observed, InitialDef, RunConfig, SingleProcessReducer};
use std::{fs, path::PathBuf};

#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/rbm_818")
}

#[test]
fn real_and_mixed_rbm_match_c_sampling_and_dense_sr() {
    for (case, mode) in [
        ("charge-normal", "real"),
        ("spin-normal", "real"),
        ("general-exchange", "real"),
        ("general-mixed", "cmp"),
    ] {
        let source = fixture().join(case);
        let output =
            std::env::temp_dir().join(format!("mvmc-rbm-818-{}-{case}", std::process::id()));
        let mut config = RunConfig::new(1, mode);
        config.initial_def = InitialDef::None;
        config.output_dir = Some(output.clone());
        let (_, state, mut rng) = run_para_opt_from_namelist_observed(
            source.join("namelist.def"),
            config,
            &SingleProcessReducer,
        )
        .unwrap_or_else(|error| panic!("{case}: {error}"));
        let dump = fs::read_to_string(source.join("state.txt")).unwrap();
        let expected = |prefix: &str| -> Vec<i64> {
            dump.lines()
                .find_map(|line| line.strip_prefix(prefix))
                .unwrap()
                .split_whitespace()
                .map(|word| word.parse().unwrap())
                .collect()
        };
        let ec = &state.electron_config;
        assert_eq!(
            ec.ele_idx,
            expected("ele_idx "),
            "{case} saved configurations"
        );
        assert_eq!(ec.counter[..6], expected("counter "), "{case} counters");
        assert_eq!(
            rng.words_consumed(),
            expected("draws ")[0] as u128,
            "{case} draw count"
        );
        let next: Vec<_> = (0..624).map(|_| i64::from(rng.gen_rand32())).collect();
        assert_eq!(next, expected("next624 "), "{case} SFMT state");

        // Same configurations and draws, with rounding in complex logarithms,
        // Pfaffian updates, and the amplified differences in the one-step SR solve.
        for (actual, reference, abs, rel) in [
            ("zvo_out_001.dat", "energy.dat", 5e-13, 1e-13),
            (
                "zqp_opt.dat",
                "restart.dat",
                if case == "spin-normal" { 2e-9 } else { 5e-10 },
                2e-11,
            ),
        ] {
            numerical_comparison::assert_numeric_text(
                &fs::read_to_string(output.join(actual)).unwrap(),
                &fs::read_to_string(source.join(reference)).unwrap(),
                abs,
                rel,
                &[],
                format!("{case} {actual}"),
            );
        }
        fs::remove_dir_all(output).unwrap();
    }
}

#[test]
fn c150_excludes_real_rbm_from_lanczos_and_spin_only_updates() {
    let source = fixture().join("charge-normal/namelist.def");
    let mut data = mvmc_expert_parsers::parse_expert_mode_files(source).unwrap();
    data.modpara.vmc_calc_mode = 1;
    data.modpara.lanczos_mode = 1;
    assert_eq!(
        mvmc_core::validation::validate_phys_cal(&data).unwrap_err(),
        "real-valued RBM does not support Lanczos mode"
    );
    data.modpara.vmc_calc_mode = 0;
    data.modpara.lanczos_mode = 0;
    data.modpara.nex_update_path = 2;
    assert_eq!(
        mvmc_core::validation::validate_para_opt(&data).unwrap_err(),
        "real-valued RBM does not support NExUpdatePath=2"
    );
}
