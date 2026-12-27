use super::*;
use mvmc_expert_parsers::{
    GreenOneTerm, GreenTwoExTerm, GreenTwoTerm, GutzwillerTerm, JastrowTerm, OrbitalTerm, Spin,
};

#[test]
fn opttrans_state_reserves_active_width_after_projection_rbm_and_slater() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/opttrans/namelist_layout.def");
    let mut data = parse_expert_mode_files(path).unwrap();
    let base = data.projection_layout().n_proj + data.count_rbm_parameters() + n_slater(&data);
    for width in [0, 1, 2, 3] {
        data.opt_trans.resize(width, Complex64::new(1.0, 0.0));
        let state = state_from_data(&data).unwrap();
        assert_eq!(state.sr_opt.sr_opt_size, 1 + base + width);
        assert_eq!(
            state.slater_matrix.pf_m.len(),
            data.modpara.nsp_gauss_leg.max(1) as usize
                * data.modpara.nmp_trans.unsigned_abs().max(1) as usize
                * data.n_qp_opt_trans.max(1) as usize
        );
    }
}

#[test]
fn rbm_state_places_all_nine_blocks_between_projection_and_slater() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/rbm/namelist_all.def");
    let data = crate::historical_orbital_model::historical_kernel_model(path).unwrap();
    assert_eq!(state_from_data(&data).unwrap().sr_opt.sr_opt_size, 37);
}

#[test]
fn public_runner_rejects_archived_sparse_rbm_definitions_before_output() {
    // These archived Julia inputs are used by test-only programmatic
    // models, not accepted native C definitions. Never manufacture the
    // missing declared flag pairs to turn them into C parity inputs.
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    for (index, relative) in [
        "rbm/run_rbm_general_cmp/namelist.def",
        "opttrans/run_opt_dh24_rbm_cmp/namelist.def",
    ]
    .iter()
    .enumerate()
    {
        let output = std::env::temp_dir().join(format!(
            "mvmc-rejected-sparse-rbm-{}-{index}",
            std::process::id()
        ));
        assert!(!output.exists());
        let mut config = RunConfig::new(1, "cmp");
        config.nsmp = Some(1);
        config.seed = Some(12395);
        config.output_dir = Some(output.clone());
        let error = run_para_opt_from_namelist(fixtures.join(relative), config)
            .expect_err("incomplete native RBM definitions must not execute");
        assert!(
            error.contains(
                "RBM requires complete spatial mappings and exactly the declared flag pairs"
            ),
            "{relative}: {error}"
        );
        assert!(!output.exists(), "rejection must precede output setup");
    }
}

fn data() -> ExpertModeData {
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 2;
    data.modpara.nelec = 1;
    data.modpara.nmp_trans = 1;
    data.modpara.nvmc_sample = 1;
    data.modpara.n_orbital_idx = 1;
    data.slater_params = vec![Complex64::new(1.0, 0.0)];
    data.orbital_terms.push(OrbitalTerm {
        site1: 0,
        site2: 1,
        idx: 0,
        is_complex: false,
        sign: 1,
    });
    data
}

fn reject_unmeasured_direct_switch(complex: bool) {
    let mut data = data();
    data.modpara.vmc_calc_mode = 0;
    data.modpara.nsrcg = 1;
    data.modpara.dsr_opt_red_cut = 0.;
    data.modpara.n_orbital_idx = if complex { 1 } else { 2 };
    data.orbital_terms[0].is_complex = complex;
    data.slater_params
        .resize(data.modpara.n_orbital_idx as usize, Complex64::ONE);
    let mut state = state_from_data(&data).unwrap();
    let moments = state.sr_opt.clone();
    let parameters = data.slater_params.clone();
    let flags = data.optimization_flags.clone();

    // Changing the solver alone cannot recover the missing cross moments.
    data.modpara.nsrcg = 0;
    let solve = if complex {
        crate::sr::stochastic_opt_complex
    } else {
        crate::sr::stochastic_opt_real
    };
    assert_eq!(solve(&mut data, &mut state), 1);
    assert_eq!(data.slater_params, parameters);
    assert_eq!(data.optimization_flags, flags);
    assert_eq!(state.sr_opt, moments);
}

#[test]
fn real_direct_sr_rejects_compact_cg_moments() {
    reject_unmeasured_direct_switch(false);
}

#[test]
fn complex_direct_sr_rejects_compact_cg_moments() {
    reject_unmeasured_direct_switch(true);
}

#[test]
fn sampled_runner_allocates_two_moment_columns_including_worker_scratch() {
    use crate::sr::accumulator::SrAccumulator;

    for complex in [false, true] {
        for (mode, nsrcg, nstore, sampled) in [
            (0, 0, 0, false),
            (0, 0, 1, false),
            (0, 1, 0, true),
            (0, 1, 1, true),
            (1, 1, 1, false),
        ] {
            let mut data = data();
            data.modpara.vmc_calc_mode = mode;
            data.modpara.nsrcg = nsrcg;
            data.modpara.nstore_o = nstore;
            data.modpara.n_orbital_idx = 127;
            data.modpara.nvmc_sample = 3;
            data.orbital_terms[0].is_complex = complex;
            let sr = state_from_data(&data).unwrap().sr_opt;
            let local = SrAccumulator::zeros_like(&sr);
            // Direct OO keeps two spare columns. CG only needs the two
            // moment columns. The derivative scratch is always complex.
            for b in [&sr, &local.buffers] {
                let d = 128;
                assert_eq!(b.sr_opt_size, d);
                assert_eq!(
                    b.sr_opt_oo.len(),
                    if !complex {
                        0
                    } else if sampled {
                        4 * d
                    } else {
                        2 * d * (2 * d + 2)
                    }
                );
                assert_eq!(b.sr_opt_ho.len(), if complex { 2 * d } else { 0 });
                assert_eq!(b.sr_opt_o.len(), 2 * d);
                assert_eq!(b.sr_opt_o_store.len(), if complex { 6 * d } else { 0 });
                let width = if complex { 0 } else { d };
                assert_eq!(
                    b.sr_opt_oo_real.len(),
                    if sampled {
                        2 * width
                    } else {
                        width * (width + 2)
                    }
                );
                assert_eq!(b.sr_opt_ho_real.len(), width);
                assert_eq!(b.sr_opt_o_real.len(), width);
                assert_eq!(b.sr_opt_o_store_real.len(), 3 * width);
            }
        }
    }
}

#[test]
fn sampler_and_measurement_exchange_padded_planes_without_reordering() {
    // Only literal storage and copies are compared exactly (#190, #754).
    // Use asymmetric tags so neither skew symmetry nor equal QPs hide a swap.
    let mut state = VmcOptimizationState::zeros(5, 2, 0, 0, 3, 2, false, true);
    let mut batch = crate::measurement_batch::MeasurementBatchWorkspace::default();
    batch.configure(4, 3, 2, false);
    batch.configure(4, 3, 2, true);
    let tables = &mut state.slater_matrix;
    let real_ptr = tables.inv_m_real.as_slice().as_ptr();
    let complex_ptr = tables.inv_m.as_slice().as_ptr();
    let pf_ptr = tables.pf_m_real.as_ptr();
    let complex_pf_ptr = tables.pf_m.as_ptr();
    let tags = [0x8000_0000_0000_0000, 1, 0x7ff8_0000_0000_0754];
    for (qp, bits) in tags.into_iter().enumerate() {
        tables.inv_m_real.set(qp, 1, 3, f64::from_bits(bits));
        tables.inv_m_real.set(qp, 3, 1, 7.5);
        tables.inv_m_real.set_pad_slot(qp, -2.5);
        tables.pf_m_real[qp] = f64::from_bits(bits);
    }
    sync_real_fsz_shadow(&mut state.slater_matrix);
    for slot in [1, 0, 1] {
        for complex in [false, true] {
            swap_batch_tables(
                &mut state,
                &mut batch.real,
                &mut batch.complex,
                slot,
                complex,
            );
        }
        let real = &batch.real[slot];
        let complex = &batch.complex[slot];
        assert_eq!(real.inv.as_slice().as_ptr(), real_ptr);
        assert_eq!(complex.inv.as_slice().as_ptr(), complex_ptr);
        assert_eq!(real.pf.as_ptr(), pf_ptr);
        assert_eq!(complex.pf.as_ptr(), complex_pf_ptr);
        for (qp, bits) in tags.into_iter().enumerate() {
            let offset = 17 * qp + 1 + 4 * 3;
            assert_eq!(real.inv.as_slice()[offset].to_bits(), bits);
            assert_eq!(complex.inv.as_slice()[offset].re.to_bits(), bits);
            assert_eq!(complex.inv.get(qp, 3, 1), Complex64::new(7.5, 0.0));
            assert_eq!(complex.inv.pad_slot(qp), Complex64::new(-2.5, 0.0));
            assert_eq!(real.pf[qp].to_bits(), bits);
            assert_eq!(complex.pf[qp].re.to_bits(), bits);
        }
        for complex in [true, false] {
            swap_batch_tables(
                &mut state,
                &mut batch.real,
                &mut batch.complex,
                slot,
                complex,
            );
        }
    }
}

#[test]
fn real_fsz_shadow_copies_inverse_pads_and_preserves_unmatched_tail() {
    let mut state = VmcOptimizationState::zeros(2, 1, 0, 0, 1, 1, false, true);
    state.slater_matrix.inv_m_real.as_mut_slice().fill(3.0);
    state.slater_matrix.pf_m_real.fill(5.0);
    let tail = Complex64::new(7.0, -9.0);
    state.slater_matrix.pf_m.push(tail);
    sync_real_fsz_shadow(&mut state.slater_matrix);
    assert!(state
        .slater_matrix
        .inv_m
        .as_slice()
        .iter()
        .all(|&value| value == Complex64::new(3.0, 0.0)));
    assert_eq!(state.slater_matrix.pf_m[0], Complex64::new(5.0, 0.0));
    assert_eq!(state.slater_matrix.pf_m.last(), Some(&tail));
}

#[test]
fn real_fsz_observation_refresh_populates_real_shadow() {
    let mut data = data();
    data.modpara.nsite = 2;
    data.modpara.nelec = 1;
    let mut state = VmcOptimizationState::zeros(2, 1, 0, 0, 1, 1, false, true);
    state
        .slater_matrix
        .slater_elm
        .set(0, 0, 3, Complex64::new(1.0, 0.0));
    state
        .slater_matrix
        .slater_elm
        .set(0, 3, 0, Complex64::new(-1.0, 0.0));
    let pool = ThreadedPfaPackWorkspace::new(2, 1);
    refresh_fsz_observation_matrix(
        &data,
        &mut state.slater_matrix,
        false,
        &[0, 1],
        &[0, 1],
        &pool,
    )
    .unwrap();
    assert_ne!(state.slater_matrix.pf_m_real[0], 0.0);
    assert_eq!(state.slater_matrix.pf_m[0].im, 0.0);
    assert_eq!(
        state.slater_matrix.pf_m[0].re,
        state.slater_matrix.pf_m_real[0]
    );
    assert!(state
        .slater_matrix
        .inv_m_real
        .qp_matrix_slice(0)
        .iter()
        .any(|value| *value != 0.0));
}

// Julia test_unit_types.jl checks that complex SROptData has no real
// buffers. Exercise the actual runner allocation for each factor family.
#[test]
fn complex_gutzwiller_with_real_orbitals_allocates_complex_state() {
    let mut data = data();
    data.gutzwiller_terms.push(GutzwillerTerm {
        site: 0,
        value: Complex64::new(0.0, 0.0),
        is_complex: true,
    });
    let state = state_from_data(&data).unwrap();
    assert!(state.sr_opt.sr_opt_oo_real.is_empty());
    assert_eq!(state.slater_matrix.slater_elm_real.n_qp_full(), 0);
}

#[test]
fn complex_jastrow_with_real_orbitals_allocates_complex_state() {
    let mut data = data();
    data.jastrow_terms.push(JastrowTerm {
        site1: 0,
        site2: 1,
        value: Complex64::new(0.0, 0.0),
        is_complex: true,
    });
    assert!(state_from_data(&data)
        .unwrap()
        .sr_opt
        .sr_opt_oo_real
        .is_empty());
}

#[test]
fn imaginary_loaded_parameter_does_not_change_c_header_mode() {
    let mut data = data();
    data.slater_params[data.orbital_terms[0].idx as usize].im = 0.5;
    let state = state_from_data(&data).unwrap();
    // C's AllComplexFlag is decided from definition headers before
    // loading values; an imaginary overlay cannot change the buffers.
    assert!(!state.sr_opt.sr_opt_oo_real.is_empty());
}

#[test]
fn all_real_parameters_allocate_real_state() {
    assert!(!state_from_data(&data())
        .unwrap()
        .sr_opt
        .sr_opt_oo_real
        .is_empty());
}

#[test]
fn physcal_state_allocates_green_measurement_buffers() {
    let mut data = data();
    data.modpara.vmc_calc_mode = 1;
    data.green_one_terms.push(GreenOneTerm {
        site1: 0,
        spin1: Spin::Up,
        site2: 1,
        spin2: Spin::Up,
    });
    data.green_two_terms.push(GreenTwoTerm {
        site1: 0,
        spin1: Spin::Up,
        site2: 1,
        spin2: Spin::Up,
        site3: 1,
        spin3: Spin::Down,
        site4: 0,
        spin4: Spin::Down,
    });
    data.green_two_ex_terms.push(GreenTwoExTerm {
        site1: 0,
        spin1: Spin::Up,
        site2: 1,
        spin2: Spin::Up,
        site3: 1,
        spin3: Spin::Down,
        site4: 0,
        spin4: Spin::Down,
    });
    let state = state_from_data(&data).unwrap();
    let phys = state.phys_quantities.expect("PhysCal buffers");
    assert_eq!(phys.local_cis_ajs.len(), 1);
    assert_eq!(phys.phys_cis_ajs_ckt_alt.len(), 1);
    assert_eq!(phys.local_cis_ajs_ckt_alt_dc.len(), 1);
}

#[test]
fn physcal_preparation_loads_fixed_parameters_before_rng_consumption() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../extern/Julia-mVMC/test/integration/reference/heisenberg_chain_real/physcal_ref",
    );
    // Decode the reference record independently of the production loader:
    // six summary fields, two projection triples, then twelve Slater triples.
    let fields: Vec<f64> = fs::read_to_string(root.join("zqp_opt.dat"))
        .unwrap()
        .split_whitespace()
        .map(|field| field.parse().unwrap())
        .collect();
    assert_eq!(fields.len(), 6 + 3 * 14);
    let raw_slater: Vec<f64> = fields[12..]
        .as_chunks::<3>()
        .0
        .iter()
        .map(|triple| {
            assert_eq!(triple[1], 0.0);
            triple[0]
        })
        .collect();
    let max = raw_slater
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    let expected_slater: Vec<f64> = raw_slater.iter().map(|value| value * (4.0 / max)).collect();
    let prepared = prepare_phys_cal_from_namelist(
        root.join("inputs/namelist.def"),
        root.join("zqp_opt.dat"),
        "real",
        Some(11272),
    )
    .expect("fixed PhysCal preparation");
    assert_eq!(prepared.n_para_consumed, 14);
    assert_eq!(prepared.data.modpara.vmc_calc_mode, 1);
    assert_eq!(
        prepared.data.projection_parameters(),
        vec![
            Complex64::new(fields[6], fields[7]),
            Complex64::new(fields[9], fields[10])
        ]
    );
    let actual_slater: Vec<f64> = prepared
        .data
        .slater_params
        .iter()
        .map(|value| {
            assert_eq!(value.im, 0.0);
            value.re
        })
        .collect();
    // One positive rescaling of the independently decoded fixed values.
    crate::numerical_comparison::assert_values_close(
        actual_slater,
        expected_slater,
        32.0 * f64::EPSILON,
        32.0 * f64::EPSILON,
        "fixed PhysCal Slater normalization",
    );
    let mut actual_rng = prepared.rng;
    let mut expected_rng = Sfmt19937Rng::new(11272);
    for _ in 0..624 {
        assert_eq!(actual_rng.gen_rand32(), expected_rng.gen_rand32());
    }
}

#[test]
fn physcal_iteration_keeps_fixed_parameters_unchanged() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../extern/Julia-mVMC/test/integration/reference/heisenberg_chain_real/physcal_ref",
    );
    let mut preparation = prepare_phys_cal_from_namelist(
        root.join("inputs/namelist.def"),
        root.join("zqp_opt.dat"),
        "real",
        Some(11272),
    )
    .unwrap();
    preparation.data.modpara.n_data_qty_smp = 1;
    let before = preparation.data.slater_params.clone();
    let projection_before = preparation.data.projection_parameters();
    let result = vmc_phys_cal(preparation).unwrap();
    assert_eq!(result.iterations, 1);
    assert_eq!(result.data.slater_params, before);
    assert_eq!(result.data.projection_parameters(), projection_before);
}

#[test]
fn zero_translation_count_is_rejected_before_mutation_rng_or_output() {
    let mut data = data();
    data.modpara.nmp_trans = 0;
    data.modpara.nsp_gauss_leg = 3;
    let mut state = state_from_data(&data).unwrap();
    assert_eq!(state.slater_matrix.slater_elm.n_qp_full(), 0);
    assert_eq!(state.slater_matrix.slater_elm_real.n_qp_full(), 0);
    let parameters = data.slater_params.clone();
    let mut rng = Sfmt19937Rng::new(1);
    let mut expected_rng = rng.clone();
    let dir = std::env::temp_dir().join(format!("mvmc-c-zero-count-{}", std::process::id()));
    assert!(!dir.exists());
    let err = vmc_para_opt(
        &mut data,
        &mut state,
        &mut rng,
        Some(&dir),
        &SingleProcessReducer,
        OptimizationOptions::default(),
    )
    .unwrap_err();
    assert!(err.contains("NMPTrans"), "{err}");
    assert_eq!(data.modpara.nmp_trans, 0);
    assert_eq!(data.slater_params, parameters);
    for _ in 0..624 {
        assert_eq!(rng.gen_rand32(), expected_rng.gen_rand32());
    }
    assert!(!dir.exists());
}

#[test]
fn pure_general_and_ap_parallel_runs_have_identical_chain_and_updates() {
    let namelist = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../extern/Julia-mVMC/examples/inputs/heisenberg_chain_fsz/namelist.def");
    let template = parse_expert_mode_files(namelist).unwrap();
    let run = |pure_general| {
        let mut data = template.clone();
        data.modpara.nsr_opt_itr_step = 1;
        data.modpara.nsr_opt_itr_smp = 1;
        if pure_general {
            let nsite = data.modpara.nsite;
            let ap = data.n_orbital_anti_parallel;
            for term in &mut data.orbital_terms {
                if term.idx < ap {
                    term.site2 += nsite;
                } else if (term.idx - ap) % 2 == 1 {
                    term.site1 += nsite;
                    term.site2 += nsite;
                }
            }
            data.i_flg_orbital_anti_parallel = 0;
            data.i_flg_orbital_parallel = 0;
            data.orbital_idx_matrix = None;
            data.orbital_sgn_matrix = None;
        }
        let mut rng = Sfmt19937Rng::new(1);
        init_parameter(&mut data, &mut rng).unwrap();
        sync_modified_parameter(&mut data, true);
        init_qp_weight(&mut data);
        let mut state = state_from_data(&data).unwrap();
        let output = std::env::temp_dir().join(format!(
            "mvmc-general-trajectory-{}-{pure_general}",
            std::process::id()
        ));
        vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            Some(&output),
            &SingleProcessReducer,
            OptimizationOptions::default(),
        )
        .unwrap();
        fs::remove_dir_all(output).unwrap();
        let words: Vec<_> = (0..624).map(|_| rng.gen_rand32()).collect();
        let values: Vec<_> = data
            .orbital_terms
            .iter()
            .map(|term| data.slater_params[term.idx as usize])
            .collect();
        (state, words, values)
    };
    let (general_state, general_words, general_values) = run(true);
    let (ap_state, ap_words, ap_values) = run(false);
    assert_eq!(general_values, ap_values);
    assert_eq!(
        general_state.electron_config.ele_idx,
        ap_state.electron_config.ele_idx
    );
    assert_eq!(
        general_state.electron_config.ele_spn,
        ap_state.electron_config.ele_spn
    );
    assert_eq!(general_state.energy.etot, ap_state.energy.etot);
    assert_eq!(general_words, ap_words);
}

#[test]
fn explicit_zero_complex_flags_override_imaginary_values() {
    let mut data = data();
    data.slater_params[data.orbital_terms[0].idx as usize].im = 0.5;
    data.complex_flags = vec![0, 0];
    assert!(!state_from_data(&data)
        .unwrap()
        .sr_opt
        .sr_opt_oo_real
        .is_empty());
}

#[test]
fn explicit_nonzero_complex_flags_select_complex_state() {
    let mut data = data();
    data.complex_flags = vec![0, -1];
    assert!(state_from_data(&data)
        .unwrap()
        .sr_opt
        .sr_opt_oo_real
        .is_empty());
}

#[test]
fn loaded_signed_cancellation_reaches_state_and_explicit_override_remains_distinct() {
    let mut data = data();
    data.doublon_holon_2site_complex = true;
    data.doublon_holon_4site_complex = true;
    data.native_complex_headers.insert("DH2".to_string(), 1);
    data.native_complex_headers.insert("DH4".to_string(), -1);
    data.native_complex_declarations
        .insert("DH2".to_string(), true);
    data.native_complex_declarations
        .insert("DH4".to_string(), true);
    assert_eq!(get_all_complex_flag(&data), Ok(false));
    assert!(!state_from_data(&data)
        .unwrap()
        .sr_opt
        .sr_opt_oo_real
        .is_empty());
    data.complex_flags = vec![1];
    assert_eq!(get_all_complex_flag(&data), Ok(true));
    assert!(state_from_data(&data)
        .unwrap()
        .sr_opt
        .sr_opt_oo_real
        .is_empty());
}

#[test]
fn gc_rejects_real_override_before_allocating_sr_buffers() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/gc_811/s1/namelist_opt.def");
    let mut data = parse_expert_mode_files(path).unwrap();
    crate::validation::validate_para_opt(&data).unwrap();
    data.complex_flags = vec![0];
    let error = crate::validation::validate_para_opt(&data).unwrap_err();
    assert!(
        error.contains("NGrandCanonical=1 requires complex"),
        "{error}"
    );
    assert!(state_from_data(&data).is_err());
}

#[test]
fn stale_loaded_declaration_is_an_error_in_validation_and_state_construction() {
    let mut data = data();
    data.native_complex_headers.insert("DH2".to_string(), 0);
    data.native_complex_declarations
        .insert("DH2".to_string(), false);
    data.doublon_holon_2site_complex = true;
    assert!(get_all_complex_flag(&data).is_err());
    assert!(state_from_data(&data).is_err());
    assert!(crate::validation::validate_para_opt(&data).is_err());
    assert!(crate::validation::validate_phys_cal(&data).is_err());
}

#[test]
fn modpara_flag_does_not_override_runtime_factor_inference() {
    let mut data = data();
    data.modpara.complex_flag = 1;
    assert!(!state_from_data(&data)
        .unwrap()
        .sr_opt
        .sr_opt_oo_real
        .is_empty());
}

#[test]
fn imaginary_projection_values_do_not_change_c_header_mode() {
    for gutzwiller in [true, false] {
        let mut data = data();
        if gutzwiller {
            data.gutzwiller_terms.push(GutzwillerTerm {
                site: 0,
                value: Complex64::new(0.0, 0.5),
                is_complex: false,
            });
        } else {
            data.jastrow_terms.push(JastrowTerm {
                site1: 0,
                site2: 1,
                value: Complex64::new(0.0, 0.5),
                is_complex: false,
            });
        }
        let state = state_from_data(&data).unwrap();
        assert!(!state.sr_opt.sr_opt_oo_real.is_empty());
        assert!(!state.sr_opt.sr_opt_ho_real.is_empty());
        assert!(!state.sr_opt.sr_opt_o_real.is_empty());
        assert!(!state.sr_opt.sr_opt_o_store_real.is_empty());
    }
}
