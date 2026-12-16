//! C 1.5.0 lanczos2_contract.c and readdef.c near-zero guide admission.
use mvmc_core::validation::validate_phys_cal;
use mvmc_expert_parsers::{
    Backflow, ExchangeTerm, ExpertModeData, InterAllTerm, PairHopTerm, Spin, TransferTerm,
};

fn second_step(path: i64) -> ExpertModeData {
    let mut data = ExpertModeData::new();
    let p = &mut data.modpara;
    p.vmc_calc_mode = 1;
    p.lanczos_mode = 1;
    p.lanczos_step = 2;
    p.nex_update_path = path;
    p.nsite = 4;
    p.nelec = 2;
    p.nlocspin = if path == 2 { 4 } else { 0 };
    p.two_sz = 0;
    p.nmp_trans = 1;
    data.n_qp_trans = 2;
    data
}

fn hop() -> TransferTerm {
    TransferTerm {
        site1: 0,
        site2: 1,
        spin1: Spin::Up,
        spin2: Spin::Up,
        value: 1.0.into(),
    }
}

fn exchange() -> ExchangeTerm {
    ExchangeTerm {
        site1: 0,
        site2: 1,
        value: 1.0,
    }
}

fn add_backflow(d: &mut ExpertModeData) {
    d.backflow = Some(Backflow {
        force_canonical_nonfsz: false,
        ranges: Vec::new(),
        n_range_idx: 1,
        params: vec![1.0.into()],
        opt_flags: vec![1, 0],
    });
}

#[test]
fn second_step_accepts_projected_hopping_and_single_sector_spin_models() {
    let mut electronic = second_step(0);
    electronic.modpara.nmp_trans = -2;
    electronic.modpara.nsp_gauss_leg = 4;
    electronic.transfer_terms.push(hop());
    validate_phys_cal(&electronic).unwrap();
    let mut spin = second_step(2);
    spin.modpara.nmp_trans = -1;
    validate_phys_cal(&spin).unwrap();
    spin.exchange_terms.push(exchange());
    validate_phys_cal(&spin).unwrap();
    spin.modpara.lanczos_step = 1;
    spin.modpara.nmp_trans = 2;
    validate_phys_cal(&spin).unwrap();
}

#[test]
fn second_step_rejects_mixed_spin_transfer_and_extra_projection_sectors() {
    let reject = |expected: &str, change: fn(&mut ExpertModeData)| {
        let mut data = second_step(2);
        change(&mut data);
        let error = validate_phys_cal(&data).unwrap_err();
        assert!(error.contains(expected), "{error}");
    };
    reject("NLocalSpin=Nsite=2*Ne", |d| d.modpara.nlocspin = 3);
    reject("NLocalSpin=Nsite=2*Ne", |d| d.modpara.nsite = 5);
    reject("NLocalSpin=Nsite=2*Ne", |d| d.modpara.nelec = i64::MAX);
    reject("NTransfer=0", |d| d.transfer_terms.push(hop()));
    reject("NQPFull=1", |d| d.modpara.nmp_trans = -2);
    reject("NQPFull=1", |d| d.modpara.nsp_gauss_leg = 2);
    reject("NQPFull=1", |d| d.n_qp_opt_trans = 2);
}

#[test]
fn second_step_checks_every_capability_for_programmatic_inputs() {
    let reject = |expected: &str, change: fn(&mut ExpertModeData)| {
        let mut data = second_step(0);
        change(&mut data);
        let error = validate_phys_cal(&data).unwrap_err();
        assert!(
            error.contains("NLanczosStep") && error.contains(expected),
            "{error}"
        );
    };
    reject("must be 1 or 2", |d| d.modpara.lanczos_step = 3);
    reject("NLanczosMode=1", |d| d.modpara.lanczos_mode = 2);
    reject("NVMCCalMode=1", |d| d.modpara.vmc_calc_mode = 0);
    reject("reweight", |d| d.modpara.reweight = 2);
    reject("NExUpdatePath", |d| d.modpara.nex_update_path = 1);
    reject("orbital-general", |d| d.i_flg_orbital_general = 1);
    reject("BackFlow", add_backflow);
    reject("RBM", |d| d.rbm_section_widths[0] = 1);
    reject("PairHopping", |d| {
        d.pair_hop_terms.push(PairHopTerm {
            site1: 0,
            site2: 1,
            value: 1.0,
        })
    });
    reject("Exchange", |d| d.exchange_terms.push(exchange()));
    reject("InterAll", |d| {
        d.inter_all_terms.push(InterAllTerm {
            site0: 0,
            spin0: 0,
            site1: 0,
            spin1: 0,
            site2: 1,
            spin2: 1,
            site3: 1,
            spin3: 1,
            value: 1.0.into(),
            is_complex: false,
        })
    });
    reject("NBodyInterAll", |d| {
        d.n_body_inter_all.push((vec![[0; 4]], 1.0.into()))
    });
    reject("NBodyG", |d| d.n_body_g.push(vec![[0; 4]]));
    reject("spin-conserving Transfer", |d| {
        d.transfer_terms.push(TransferTerm {
            spin2: Spin::Down,
            ..hop()
        })
    });
}

#[test]
fn near_zero_guide_requires_first_step_real_normal_orbitals() {
    let mut base = second_step(0);
    base.modpara.lanczos_step = 1;
    base.modpara.lanczos_guide_eps = 0.125;
    validate_phys_cal(&base).unwrap();
    let reject = |change: fn(&mut ExpertModeData)| {
        let mut data = base.clone();
        change(&mut data);
        let error = validate_phys_cal(&data).unwrap_err();
        assert!(error.contains("DLanczosGuideEps"), "{error}");
    };
    reject(|d| d.modpara.lanczos_step = 2);
    reject(|d| d.modpara.lanczos_estimator_mode = 1);
    reject(|d| d.modpara.reweight = 2);
    reject(|d| d.i_flg_orbital_general = 1);
    reject(|d| d.complex_flags = vec![1]);
    reject(|d| d.rbm_section_widths[0] = 1);
    reject(add_backflow);
}

#[test]
fn independent_operator_has_a_separate_real_first_step_contract() {
    let mut d = second_step(0);
    d.modpara.lanczos_step = 1;
    d.modpara.lanczos_estimator_mode = 1;
    d.transfer_terms.push(hop());
    d.namelist.push(("LsTrans".into(), "ls.def".into()));
    assert!(validate_phys_cal(&d).unwrap_err().contains("LsTrans"));
    d.ls_transfer_terms.push(hop());
    assert!(validate_phys_cal(&d).unwrap_err().contains("non-Hermitian"));
    d.transfer_terms.push(TransferTerm {
        site1: 1,
        site2: 0,
        ..hop()
    });
    // C validates only physical Trans here. The LsTrans stays one-way.
    validate_phys_cal(&d).unwrap();
    for invalid in [
        TransferTerm { site1: 4, ..hop() },
        TransferTerm {
            spin1: Spin::Down,
            ..hop()
        },
        TransferTerm {
            value: num_complex::Complex64::I,
            ..hop()
        },
    ] {
        d.ls_transfer_terms[0] = invalid;
        assert!(validate_phys_cal(&d).unwrap_err().contains("LsTrans"));
    }
    d.ls_transfer_terms[0] = hop();
    d.modpara.lanczos_step = 2;
    assert!(validate_phys_cal(&d).unwrap_err().contains("LsTrans"));
}

#[test]
fn independent_lanczos_checks_physical_terms_even_when_pauli_blocked() {
    let mut d = second_step(0);
    d.modpara.lanczos_step = 1;
    d.modpara.lanczos_estimator_mode = 1;
    d.ls_transfer_terms.push(hop());
    d.transfer_terms.push(hop());
    d.transfer_terms.push(TransferTerm {
        site1: 1,
        site2: 0,
        ..hop()
    });
    // (c†_0↑ c_1↑)^2 annihilates every state. The C reader still checks its coefficient.
    let blocked = InterAllTerm {
        site0: 0,
        spin0: 0,
        site1: 1,
        spin1: 0,
        site2: 0,
        spin2: 0,
        site3: 1,
        spin3: 0,
        value: 1.0.into(),
        is_complex: false,
    };
    d.inter_all_terms.push(blocked);
    validate_phys_cal(&d).unwrap();

    for invalid in [
        f64::NAN.into(),
        f64::INFINITY.into(),
        num_complex::Complex64::I,
    ] {
        d.inter_all_terms[0].value = invalid;
        let err = validate_phys_cal(&d).unwrap_err();
        assert!(err.contains("InterAll row 0"), "{err}");
        d.inter_all_terms[0] = blocked;
        d.transfer_terms[0].value = invalid;
        let err = validate_phys_cal(&d).unwrap_err();
        assert!(err.contains("Trans row 0"), "{err}");
        d.transfer_terms[0] = hop();
    }

    d.transfer_terms[0].site2 = d.modpara.nsite;
    assert!(validate_phys_cal(&d).unwrap_err().contains("Trans row 0"));
    d.transfer_terms[0] = hop();
    d.inter_all_terms[0].spin3 = 1;
    assert!(validate_phys_cal(&d)
        .unwrap_err()
        .contains("InterAll row 0"));
}

#[test]
fn stabilized_first_step_allows_multiple_pure_spin_projection_sectors() {
    let mut d = second_step(2);
    d.modpara.lanczos_step = 1;
    d.modpara.lanczos_estimator_mode = 1;
    d.modpara.nmp_trans = 2;
    d.exchange_terms.push(exchange());
    validate_phys_cal(&d).unwrap();
    d.transfer_terms.push(hop());
    assert!(validate_phys_cal(&d)
        .unwrap_err()
        .contains("NLanczosEstimatorMode=1"));
}

#[test]
fn stabilized_first_step_applies_the_canonical_update_contract_only_to_the_estimator() {
    for path in [0, 1, 2, 4, 5, 6] {
        let mut data = second_step(path);
        data.modpara.lanczos_step = 1;
        if path == 4 {
            data.modpara.nelec = 1;
        }
        validate_phys_cal(&data).unwrap();
        data.modpara.lanczos_estimator_mode = 1;
        let result = validate_phys_cal(&data);
        if matches!(path, 0 | 2) {
            result.unwrap();
        } else {
            let error = result.unwrap_err();
            assert!(
                error.contains("NExUpdatePath") && error.contains("NLanczosStep=1"),
                "{error}"
            );
        }
    }
}

#[test]
fn stabilized_first_step_requires_zero_reweight() {
    for path in [0, 2] {
        let mut data = second_step(path);
        data.modpara.lanczos_step = 1;
        for reweight in [0, 1, 2, -1] {
            data.modpara.reweight = reweight;
            data.modpara.lanczos_estimator_mode = 1;
            let result = validate_phys_cal(&data);
            if reweight == 0 {
                result.unwrap();
            } else {
                assert!(result.unwrap_err().contains("reweight"));
            }
            // Ordinary first-step PhysCal only treats the value 1 as enabled.
            data.modpara.lanczos_estimator_mode = 0;
            validate_phys_cal(&data).unwrap();
        }
    }
}
