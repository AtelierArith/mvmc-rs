//! C v1.5.0 readdef.c rejects impossible projected sectors before initialization.
use mvmc_core::ExpertModeData;
use mvmc_expert_parsers::validate_projected_updates;

#[test]
fn projected_update_filling_and_model_restrictions() {
    for (path, ne, reason) in [
        (4, 2, "2*Ne < Nsite"),
        (5, 3, "2*Ne <= Nsite"),
        (6, 0, "Ne > 0"),
        (6, 4, "Ne < Nsite"),
    ] {
        let mut data = ExpertModeData::new();
        data.modpara.nex_update_path = path;
        data.modpara.nsite = 4;
        data.modpara.nmp_trans = 1;
        data.modpara.nelec = ne;
        for error in [
            validate_projected_updates(&data).unwrap_err(),
            mvmc_core::validation::validate_para_opt(&data).unwrap_err(),
            mvmc_core::validation::validate_phys_cal(&data).unwrap_err(),
        ] {
            assert!(error.contains(reason), "{path}: {error}");
        }
        data.modpara.nelec = 1;
        validate_projected_updates(&data).unwrap();
        data.modpara.nlocspin = 1;
        assert!(validate_projected_updates(&data)
            .unwrap_err()
            .contains("NLocalSpin"));
        data.modpara.nlocspin = 0;
        data.i_flg_orbital_general = 1;
        assert_eq!(validate_projected_updates(&data).is_ok(), path != 6);
    }
}

#[test]
fn projected_updates_reject_backflow_and_declared_rbm_sections() {
    let input = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/backflow_805/inputs/namelist.def");
    let model = mvmc_expert_parsers::parse_expert_mode_files(input).unwrap();
    for path in 4..=6 {
        let mut data = model.clone();
        data.modpara.nex_update_path = path;
        data.modpara.nelec = 1;
        assert!(validate_projected_updates(&data)
            .unwrap_err()
            .contains("BackFlow"));
        data.backflow = None;
        data.namelist
            .push(("ChargeRBM_HiddenLayer".into(), "rbm.def".into()));
        assert!(validate_projected_updates(&data)
            .unwrap_err()
            .contains("RBM"));
    }
}
