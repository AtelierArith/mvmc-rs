use super::*;

#[test]
fn diagonal_hamiltonian_doublon_count() {
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 2;
    data.coulomb_intra_terms = vec![
        mvmc_expert_parsers::CoulombIntraTerm {
            site: 0,
            value: 4.0,
        },
        mvmc_expert_parsers::CoulombIntraTerm {
            site: 1,
            value: 2.0,
        },
    ];
    // Up = [1, 0], Down = [1, 1] -> site 0 doublon, site 1 single.
    let ele_num = vec![1, 0, 1, 1];
    let e = calculate_hamiltonian_diagonal(&ele_num, &data);
    assert!((e.re - 4.0).abs() < 1e-15);
    assert!(e.im.abs() < 1e-15);
}

#[test]
fn complex_sr_scales_weight_before_products_like_native_c() {
    let fixture = include_str!("../../../../tests/fixtures/sr_direct/c_weighted_oo.txt");
    let lines: Vec<_> = fixture
        .lines()
        .filter(|line| !line.starts_with('#'))
        .collect();
    let parse = |line: &str| -> Vec<Complex64> {
        let values: Vec<_> = line
            .split_whitespace()
            .map(|v| f64::from_bits(u64::from_str_radix(v, 16).unwrap()))
            .collect();
        values
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| Complex64::new(v[0], v[1]))
            .collect()
    };
    assert_eq!(lines.len(), 12);
    for (case, rows) in lines.as_chunks::<4>().0.iter().enumerate() {
        let weight = parse(rows[0])[0].re;
        let input = parse(rows[1]);
        let mut oo = vec![Complex64::default(); 16];
        let mut ho = vec![Complex64::default(); 4];
        calculate_oo(&mut oo, &mut ho, &input, weight, Complex64::default(), 2);
        let components = |v: Vec<Complex64>| v.into_iter().flat_map(|z| [z.re, z.im]);
        // Three products/additions per component; zero absolute allowance
        // also rejects the old underflowed zero and overflowed infinity.
        crate::numerical_comparison::assert_values_close(
            components(oo),
            components(parse(rows[2])),
            0.0,
            32.0 * f64::EPSILON,
            format!("native C weighted OO case {case}"),
        );
        crate::numerical_comparison::assert_values_close(
            components(ho),
            components(parse(rows[3])),
            0.0,
            32.0 * f64::EPSILON,
            format!("native C weighted HO case {case}"),
        );
    }
}

#[test]
fn transfer_cache_rebuilds_when_coefficients_change() {
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 2;
    data.modpara.nelec = 1;
    data.transfer_terms.push(mvmc_expert_parsers::TransferTerm {
        site1: 0,
        spin1: Spin::Up,
        site2: 1,
        spin2: Spin::Up,
        value: Complex64::new(1.0, 0.0),
    });
    let mut state = VmcOptimizationState::zeros(2, 1, 0, 0, 1, 1, false, false);
    refresh_transfer_cache(&data, &mut state);
    let first = state.transfer_cache.signature;
    assert_eq!(state.transfer_cache.terms.len(), 1);
    assert!(state.transfer_cache.all_real);
    data.transfer_terms[0].value.re = 2.0;
    refresh_transfer_cache(&data, &mut state);
    assert_ne!(state.transfer_cache.signature, first);
    assert_eq!(state.transfer_cache.terms[0].value.re, 2.0);
}

#[test]
fn real_transfer_cache_eligibility_matches_julia_fast_path_requirements() {
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 2;
    data.modpara.nelec = 1;
    data.transfer_terms.push(mvmc_expert_parsers::TransferTerm {
        site1: 0,
        spin1: Spin::Up,
        site2: 1,
        spin2: Spin::Up,
        value: Complex64::new(1.0, 0.0),
    });
    let mut state = VmcOptimizationState::zeros(2, 1, 0, 0, 1, 1, false, false);
    refresh_transfer_cache(&data, &mut state);
    assert!(state.transfer_cache.all_real);
    assert!(state.transfer_cache.direct_projection_eligible);

    data.charge_rbm_phys_layer_terms
        .push(mvmc_expert_parsers::ChargeRBMPhysLayerTerm {
            site: 0,
            idx: 0,
            value: Complex64::new(0.25, 0.0),
            is_complex: false,
        });
    refresh_transfer_cache(&data, &mut state);
    assert!(!state.transfer_cache.direct_projection_eligible);
    data.charge_rbm_phys_layer_terms.clear();

    let before_mapping = state.transfer_cache.signature;
    data.gutzwiller_idx = vec![0, 1];
    refresh_transfer_cache(&data, &mut state);
    assert_ne!(state.transfer_cache.signature, before_mapping);
    let before_width = state.transfer_cache.signature;
    data.n_gutzwiller_idx = 1;
    refresh_transfer_cache(&data, &mut state);
    assert_ne!(state.transfer_cache.signature, before_width);

    data.doublon_holon_2site_indices
        .push(mvmc_expert_parsers::DoublonHolon2SiteIndex {
            neighbors: vec![[1, 1], [0, 0]],
        });
    refresh_transfer_cache(&data, &mut state);
    assert!(!state.transfer_cache.direct_projection_eligible);
    data.doublon_holon_2site_indices.clear();

    data.complex_flags = vec![1];
    // A changed mode needs matching buffers, not reuse of a real state's
    // cached mode. Check the direct caller boundary before reconstruction.
    let old_state = format!("{state:?}");
    assert!(state.validate_declared_mode(&data).is_err());
    assert_eq!(format!("{state:?}"), old_state);
    state = VmcOptimizationState::zeros(2, 1, 0, 0, 1, 1, true, false);
    state.validate_declared_mode(&data).unwrap();
    refresh_transfer_cache(&data, &mut state);
    assert!(!state.transfer_cache.all_real);
}

/// The flattened Gutzwiller/Jastrow tables must give exactly the indexed lookups'
/// ratio, including unused and out-of-range indices (value 0), for every hop.
#[test]
fn direct_projection_tables_match_indexed_lookups_bitwise() {
    let n = 5;
    let mut data = ExpertModeData::new();
    data.modpara.nsite = n as i64;
    data.modpara.nelec = 2;
    data.gutzwiller_idx = vec![0, 1, -1, 1, 7];
    data.n_gutzwiller_idx = 2;
    data.gutzwiller_terms = [0.3125, -0.7]
        .into_iter()
        .map(|v| mvmc_expert_parsers::GutzwillerTerm {
            site: 0,
            value: Complex64::new(v, 0.0),
            is_complex: false,
        })
        .collect();
    data.n_jastrow_idx = 3;
    data.jastrow_idx = mvmc_expert_parsers::IndexTable::from_rows(
        (0..n)
            .map(|a| (0..n).map(|b| ((a * 3 + b * 5) % 5) as i64 - 1).collect())
            .collect(),
    );
    data.jastrow_terms = [0.1, -0.45, 0.8]
        .into_iter()
        .map(|v| mvmc_expert_parsers::JastrowTerm {
            site1: 0,
            site2: 1,
            value: Complex64::new(v, 0.0),
            is_complex: false,
        })
        .collect();
    let tables = build_direct_projection_tables(&data).expect("eligible model");
    let gutz = |site: usize| {
        let index = data.gutzwiller_idx[site];
        if index < 0 || index as usize >= 2 {
            0.0
        } else {
            data.gutzwiller_terms[index as usize].value.re
        }
    };
    let jastrow = |a: usize, b: usize| {
        if a == b {
            return 0.0;
        }
        let index = data.jastrow_idx[(a.min(b), a.max(b))];
        if index < 0 || index as usize >= 3 {
            0.0
        } else {
            data.jastrow_terms[index as usize].value.re
        }
    };
    let occupations = [[1, 0, 1, 0, 0], [0, 1, 1, 0, 1]];
    let ele_num: Vec<i64> = occupations.concat();
    for source in 0..n {
        for dest in 0..n {
            if source == dest {
                continue;
            }
            let charge = |site: usize| ele_num[site] + ele_num[n + site] - 1;
            let mut z = 0.0;
            z -= gutz(source) * (ele_num[source] + ele_num[n + source]) as f64;
            z += gutz(dest) * (ele_num[dest] * ele_num[n + dest]) as f64;
            z += jastrow(source, dest) * (charge(source) - charge(dest) + 1) as f64;
            for site in 0..n {
                if site != source && site != dest {
                    z += (jastrow(dest, site) - jastrow(source, site)) * charge(site) as f64;
                }
            }
            let expected = c_exp(z);
            let actual = calh1_direct_projection_ratio(source, dest, &ele_num, &tables);
            assert_eq!(actual.to_bits(), expected.to_bits(), "hop {source}->{dest}");
        }
    }
    // The no-copy moved-occupation ratio equals the ratio on explicitly moved occupations.
    for spin in 0..2 {
        for source in 0..n {
            for dest in 0..n {
                if source == dest
                    || ele_num[source + spin * n] == 0
                    || ele_num[dest + spin * n] == 1
                {
                    continue;
                }
                let mut moved = ele_num.clone();
                moved[source + spin * n] = 0;
                moved[dest + spin * n] = 1;
                let expected = calh1_direct_projection_ratio(source, dest, &moved, &tables);
                let actual =
                    calh1_direct_projection_ratio_moved(source, dest, spin, &ele_num, &tables);
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "spin {spin} hop {source}->{dest}"
                );
            }
        }
    }
    // Inconsistent indices fall back to the generic ratio.
    data.jastrow_idx = mvmc_expert_parsers::IndexTable::filled(n - 1, 0);
    assert!(build_direct_projection_tables(&data).is_none());
}

#[test]
fn transfer_local_energy_reuses_workspace_capacity() {
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 2;
    data.modpara.nelec = 1;
    let mut state = VmcOptimizationState::zeros(2, 1, 0, 0, 1, 1, false, false);
    state.slater_matrix.pf_m_real[0] = 1.0;
    let idx = [0_i64, 0];
    let cfg = [0_i64, -1, -1, -1];
    let num = [1_i64, 0, 0, 0];
    let counts: [i64; 0] = [];
    // The generic Green kernel (used by the parallel/complex/non-direct paths) keeps
    // its workspace in the state; the serial real CalH1 fast path needs none.
    let mut scratch = std::mem::take(&mut state.transfer_scratch);
    let run = |state: &mut VmcOptimizationState, scratch: &mut GreenScratch| {
        green_func1_timed_with_scratch(
            1,
            0,
            0,
            0,
            Complex64::new(1.0, 0.0),
            &data,
            state,
            &idx,
            &cfg,
            &num,
            &counts,
            scratch,
            &mut CTimer::<false>::new(),
        )
    };
    let _ = run(&mut state, &mut scratch);
    let first_capacity = (
        scratch.ele_idx.capacity(),
        scratch.ele_num.capacity(),
        scratch.new_pf_real.capacity(),
    );
    assert!(first_capacity.0 >= idx.len());
    assert!(first_capacity.1 >= num.len());
    assert!(first_capacity.2 >= 1);
    let _ = run(&mut state, &mut scratch);
    assert_eq!(
        first_capacity,
        (
            scratch.ele_idx.capacity(),
            scratch.ele_num.capacity(),
            scratch.new_pf_real.capacity(),
        )
    );
}

#[test]
fn lanczos_pair_hop_applies_down_then_up_like_julia() {
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 2;
    data.modpara.nelec = 1;
    let idx = [0_i64, 0];
    let cfg = [0_i64, -1, 0, -1];
    let num = [1_i64, 0, 1, 0];
    let proj: [i64; 0] = [];
    let (moved_idx, moved_cfg, moved_num, moved_proj) =
        lanczos_apply_pair_hop(&idx, &cfg, &num, &proj, 1, 0, &data)
            .expect("occupied source pair can hop to an empty destination");
    assert_eq!(moved_idx, [1, 1]);
    assert_eq!(moved_cfg, [-1, 0, -1, 0]);
    assert_eq!(moved_num, [0, 1, 0, 1]);
    assert!(moved_proj.is_empty());
}

#[test]
fn lanczos_exchange_applies_each_spin_channel_in_julia_order() {
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 2;
    data.modpara.nelec = 1;
    // Up at site 1 and down at site 0 exchange positions.
    let idx = [1_i64, 0];
    let cfg = [-1_i64, 0, 0, -1];
    let num = [0_i64, 1, 1, 0];
    let proj: [i64; 0] = [];
    let moved = lanczos_apply_two_body(&idx, &cfg, &num, &proj, 0, 1, 1, 0, 0, 1, &data)
        .expect("exchange move should be valid");
    assert_eq!(moved.0, [0, 1]);
    assert_eq!(moved.1, [0, -1, -1, 0]);
    assert_eq!(moved.2, [1, 0, 0, 1]);
    assert!(moved.3.is_empty());
}

#[test]
fn real_transfer_fast_green_matches_generic_and_local_energy() {
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 2;
    data.modpara.nelec = 1;
    data.transfer_terms.push(mvmc_expert_parsers::TransferTerm {
        site1: 1,
        spin1: Spin::Up,
        site2: 0,
        spin2: Spin::Up,
        value: Complex64::new(0.75, 0.0),
    });
    let mut state = VmcOptimizationState::zeros(2, 1, 0, 0, 1, 1, false, false);
    state.slater_matrix.pf_m_real[0] = 1.0;
    // The one-electron real quotient is nonzero and deterministic:
    // inv row 0 contracts with the moved Slater row to give -1.
    state.slater_matrix.inv_m_real.as_mut_slice()[0] = 1.0;
    state.slater_matrix.slater_elm_real.set(0, 1, 0, 1.0);
    let idx = [0_i64, 0];
    let cfg = [0_i64, -1, -1, -1];
    let num = [1_i64, 0, 0, 0];
    let counts: [i64; 0] = [];
    let ip = Complex64::new(1.0, 0.0);

    let generic = green_func1(1, 0, 0, 0, ip, &data, &state, &idx, &cfg, &num, &counts);
    refresh_transfer_cache(&data, &mut state);
    let mut timer = CTimer::<false>::new();
    let fast = green_func1_timed(
        1, 0, 0, 0, ip, &data, &mut state, &idx, &cfg, &num, &counts, &mut timer,
    );
    crate::numerical_comparison::assert_close(
        fast.re,
        generic.re,
        64.0 * f64::EPSILON,
        64.0 * f64::EPSILON,
        "fast/generic Green",
    );
    assert_eq!(fast.im, generic.im);

    let independent = calh1_real_fast_green(0, ip.re, &data, &state, &cfg, &idx, &num);
    crate::numerical_comparison::assert_close(
        independent,
        generic.re,
        64.0 * f64::EPSILON,
        64.0 * f64::EPSILON,
        "independent fast/generic Green",
    );

    let energy = calculate_local_energy(ip, &data, &mut state, &idx, &cfg, &num, &counts);
    assert_eq!(energy.re, -data.transfer_terms[0].value.re * generic.re);
    assert_eq!(energy.im, 0.0);
}

#[test]
fn set_projection_diff_writes_real_block() {
    let mut buf = vec![Complex64::new(0.0, 0.0); 8];
    let proj = vec![3_i64, -2_i64, 5_i64];
    set_projection_diff(&mut buf, &proj, 3);
    assert_eq!(buf[0], Complex64::new(1.0, 0.0));
    assert_eq!(buf[1], Complex64::new(0.0, 0.0));
    assert_eq!(buf[2], Complex64::new(3.0, 0.0));
    assert_eq!(buf[4], Complex64::new(-2.0, 0.0));
    assert_eq!(buf[6], Complex64::new(5.0, 0.0));
}

#[test]
fn finalize_oo_store_follows_c_orientation() {
    let mut sr_opt_oo = vec![Complex64::new(0.0, 0.0); 4];
    let sr_opt_o_store = vec![Complex64::new(1.0, 2.0), Complex64::new(-3.0, 4.0)];

    finalize_oo_store(
        &mut sr_opt_oo,
        &sr_opt_o_store,
        1,
        1,
        StoreFinalization::default(),
    );

    // O = [1+2i, -3+4i]. C (`calculateOO_Store`, ZGEMM 'N','C') stores column-major
    // OO[i + j n] = O[i] conj(O[j]): OO[1] = (-3+4i)(1-2i) = 5+10i, OO[2] = its conjugate.
    assert_eq!(sr_opt_oo[0], Complex64::new(5.0, 0.0));
    assert_eq!(sr_opt_oo[1], Complex64::new(5.0, 10.0));
    assert_eq!(sr_opt_oo[2], Complex64::new(5.0, -10.0));
    assert_eq!(sr_opt_oo[3], Complex64::new(25.0, 0.0));
}

#[test]
fn two_body_gex_accumulates_same_sample_conjugated_products() {
    let values = [
        Complex64::new(1.0, 2.0),
        Complex64::new(-0.5, 0.25),
        Complex64::new(2.0, -1.0),
    ];
    let mut accumulator = vec![Complex64::new(0.0, 0.0); 2];
    accumulate_two_body_gex_sample(
        &mut accumulator,
        &values,
        &[(0, 1), (2, 0)],
        Complex64::new(0.5, -0.25),
    );
    assert_eq!(
        accumulator,
        vec![Complex64::new(-0.3125, -0.625), Complex64::new(-1.25, -2.5),]
    );
}

/// The rank-one / rank-two table moves of the Lanczos terms (C `UpdateMAll`/`UpdateMAllTwo`)
/// agree with a full recomputation of the moved configuration to roundoff (issue #478).
#[test]
fn lanczos_rank_updates_match_full_recomputation() {
    let (n_site, n_elec, n_qp) = (6usize, 3usize, 2usize);
    let n2 = 2 * n_site;
    let n_size = 2 * n_elec;
    let mut state = VmcOptimizationState::zeros(n_site, n_elec, 0, 0, n_qp, 0, false, false);
    let mut seed = 12345_u64;
    let mut rand = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    for qp in 0..n_qp {
        for i in 0..n2 {
            for j in (i + 1)..n2 {
                let v = rand();
                state.slater_matrix.slater_elm_real.set(qp, i, j, v);
                state.slater_matrix.slater_elm_real.set(qp, j, i, -v);
            }
        }
    }
    let pool = crate::state::ThreadedPfaPackWorkspace::new(n_size, 1);
    let recompute = |tables: &mut crate::state::SlaterMatrixData, idx: &[i64]| {
        crate::pfaffian::calc_m_all_real(
            idx,
            &tables.slater_elm_real,
            &mut tables.inv_m_real,
            &mut tables.pf_m_real,
            0,
            n_qp,
            n_site,
            n_elec,
            &pool,
        )
        .unwrap();
    };
    let base_idx: Vec<i64> = vec![0, 2, 4, 1, 3, 5];
    recompute(&mut state.slater_matrix, &base_idx);
    let base = state.slater_matrix.clone();
    // (moved configuration, spin of C's second hop): one up hop, one down hop, both
    // (up first), both (down first).
    let cases: Vec<(Vec<i64>, u8)> = vec![
        (vec![0, 2, 5, 1, 3, 5], 0),
        (vec![0, 2, 4, 1, 3, 0], 1),
        (vec![0, 2, 5, 1, 3, 0], 1),
        (vec![0, 3, 4, 1, 2, 5], 0),
    ];
    for (moved_idx, second_spin) in cases {
        let mut task = VmcOptimizationState::zeros(n_site, n_elec, 0, 0, n_qp, 0, false, false);
        task.slater_matrix = base.clone();
        assert!(lanczos_move_tables(
            &mut task,
            &base_idx,
            &moved_idx,
            second_spin,
            false,
            n_site,
            n_elec,
            n_qp,
            &pool,
        ));
        let mut full = base.clone();
        recompute(&mut full, &moved_idx);
        for qp in 0..n_qp {
            let (a, b) = (task.slater_matrix.pf_m_real[qp], full.pf_m_real[qp]);
            assert!((a - b).abs() <= 1e-10 * b.abs().max(1e-3), "pf {a} vs {b}");
            let ia = task.slater_matrix.inv_m_real.qp_matrix_slice(qp);
            let ib = full.inv_m_real.qp_matrix_slice(qp);
            for (x, y) in ia.iter().zip(ib) {
                assert!((x - y).abs() <= 1e-8 * (1.0 + y.abs()), "inv {x} vs {y}");
            }
        }
    }
}

#[test]
fn non_store_complex_gram_preserves_reserved_columns_across_tiles() {
    // 130 rows need two tiles and leave a short second tile.
    let n = 130;
    let mut input = vec![Complex64::default(); n];
    input[2] = Complex64::new(1., 2.);
    input[n - 1] = Complex64::new(-3., 1.);
    let seed = Complex64::new(0.25, -0.5);
    let mut oo = vec![seed; n * n + 1];
    let mut ho = vec![seed; n];
    for weight in [0.25, 0.5] {
        calculate_oo(&mut oo, &mut ho, &input, weight, Complex64::ONE, n / 2);
    }
    // Dyadic values. Bound two additions and the complex product.
    let close = |x: Complex64, y: Complex64| {
        assert!((x - y).norm() <= 8. * f64::EPSILON * y.norm().max(1.));
    };
    close(oo[2], seed + Complex64::new(0.75, 1.5));
    close(ho[2], oo[2]);
    for &z in &oo[n..2 * n] {
        close(z, seed);
    }
    // (1+2i)(-3-i) = -1-7i, with total weight 3/4.
    close(oo[2 + n * (n - 1)], seed + Complex64::new(-0.75, -5.25));
    close(oo[n - 1 + n * 2], seed + Complex64::new(-0.75, 5.25));
    close(oo[n * n - 1], seed + Complex64::new(7.5, 0.));
    close(oo[n * n], seed);
}

#[test]
fn backflow_lanczos_nodes_distinguish_legacy_products_and_canonical_rebuilds() {
    use mvmc_expert_parsers::{parse_expert_mode_files, QPTransEntry};

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/backflow_805/inputs/namelist_ls.def");
    let mut model = parse_expert_mode_files(path).unwrap();
    model.coulomb_intra_terms.clear();
    model
        .transfer_terms
        .retain(|t| t.spin1 == Spin::Up && matches!((t.site1, t.site2), (2, 1) | (1, 2)));
    assert_eq!(model.transfer_terms.len(), 2);
    // Unit onsite pairing with eta=1. The only outer hop 1 -> 2
    // breaks a doublon, leaving the reverse hop as the sole H² term.
    model.slater_params = vec![Complex64::ZERO; 16];
    for i in 0..4 {
        model.slater_params[5 * i] = Complex64::ONE;
    }
    let bf = model.backflow.as_mut().unwrap();
    bf.params.fill(Complex64::ZERO);
    bf.params[0] = Complex64::ONE;

    for all_complex in [false, true] {
        let mut data = model.clone();
        let h2 = |data: &mut ExpertModeData| {
            crate::qp::init_qp_weight(data);
            let mut state = VmcOptimizationState::zeros(
                4,
                2,
                0,
                26,
                data.qp_trans_entries.len(),
                1,
                all_complex,
                false,
            );
            let idx = &[0, 1, 0, 1];
            let cfg = &[0, 1, -1, -1, 0, 1, -1, -1];
            let num = &[1, 1, 0, 0, 1, 1, 0, 0];
            let ip = crate::backflow::occupied_overlap(data, idx, num, all_complex, true).unwrap();
            assert!(ip.norm() > 0.0);
            calculate_lanczos_h2_transfer(
                Complex64::ZERO,
                ip,
                data,
                &mut state,
                idx,
                cfg,
                num,
                &[],
                all_complex,
            )
        };
        // C lslocgrn_bf.c expands the nodal product only on the legacy path.
        assert!((h2(&mut data).unwrap() - Complex64::ONE).norm() < 1e-14);
        data.backflow.as_mut().unwrap().force_canonical_nonfsz = true;
        assert!(h2(&mut data).is_none());
        data.backflow.as_mut().unwrap().force_canonical_nonfsz = false;
        data.modpara.nmp_trans = 2;
        data.para_qp_trans = vec![Complex64::ONE; 2];
        data.qp_trans_entries.push(QPTransEntry {
            weight: Complex64::ONE,
            site_map: vec![1, 2, 3, 0],
            site_sign: vec![1; 4],
        });
        assert!(h2(&mut data).is_none());
        // Now both candidate blocks are invertible, but cancel exactly.
        // C's inner hop divides by zero only if the reverse term exists.
        data.slater_params[9] = Complex64::ONE;
        data.slater_params[14] = -Complex64::ONE;
        assert!(!h2(&mut data).unwrap().is_finite());
        data.transfer_terms.retain(|t| t.site1 == 2);
        assert!(h2(&mut data).unwrap().norm() < 1e-14);
    }
}

#[test]
fn rbm_measurement_uses_selected_fields_and_rightmost_hop_first() {
    let num = [1, 0, 1, 0, 0, 1, 0, 1];
    for complex in [false, true] {
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 4;
        data.modpara.nneuron_charge = 1;
        let large = Complex64::new(2.0_f64.powi(54), 0.);
        let delta = Complex64::new(0.5, if complex { 0.125 } else { 0. });
        for (site, value) in [Complex64::ZERO, large, large, delta]
            .into_iter()
            .enumerate()
        {
            data.charge_rbm_phys_hidden_terms
                .push(mvmc_expert_parsers::ChargeRBMPhysHiddenTerm {
                    site1: site as i64,
                    site2: 0,
                    idx: site as i64,
                    value,
                    is_complex: complex,
                });
        }
        let mut state = VmcOptimizationState::zeros(4, 2, 0, 4, 1, 2, complex, false);
        let mut scratch = Vec::new();
        // Identical occupations can have distinct histories. Inject a visible
        // difference to detect a rebuild or selection by occupation alone.
        let fields = [Complex64::new(0.25, 0.), Complex64::new(0.75, 0.)];
        for (sample, field) in fields.into_iter().enumerate() {
            state
                .electron_config
                .ele_num_slice_mut(sample)
                .copy_from_slice(&num);
            state.electron_config.save_rbm(sample, &[field]);
        }
        for sample in [1, 0] {
            state.electron_config.rbm_sample = Some(sample);
            let old = fields[sample];
            // (old + 2^54) - 2^54 rounds to zero before adding delta.
            // Reversing the two hops instead loses delta as well.
            for (hops, moved) in [
                (&[(0, 3, 0)][..], old + delta),
                (&[(0, 1, 0), (2, 3, 0)][..], delta),
            ] {
                let got = with_rbm_hops(1., &num, &data, &state, hops, &mut scratch);
                let expected = moved.cosh() / old.cosh();
                // The stable exponential and principal log round independently.
                crate::numerical_comparison::assert_close(
                    (got - expected).norm(),
                    0.,
                    4e-15,
                    0.,
                    "RBM measurement",
                );
            }
        }
        state.electron_config.rbm_sample = None;
        let standalone = with_rbm_hops(1., &num, &data, &state, &[(0, 3, 0)], &mut scratch);
        crate::numerical_comparison::assert_close(
            (standalone - delta.cosh()).norm(),
            0.,
            4e-15,
            0.,
            "standalone RBM",
        );
    }
}

#[test]
fn rbm_transfer_cancels_diagonal_before_sr() {
    // Unit pairing before and after moving the up spin, one QP with
    // weight 49 or 49i, and a neutral RBM factor. The C transfer routines divide
    // the equal overlaps directly. Multiplying by a rounded reciprocal instead
    // yields 1 - 2^-53 and leaves one unit of spurious local energy.
    let scale = 2.0_f64.powi(53);
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 2;
    data.modpara.nelec = 1;
    data.modpara.nsp_gauss_leg = 1;
    data.modpara.nmp_trans = 1;
    data.modpara.nneuron_charge = 1;
    data.charge_rbm_hidden_layer_terms
        .push(mvmc_expert_parsers::ChargeRBMHiddenLayerTerm {
            site: 0,
            idx: 0,
            value: Complex64::ZERO,
            is_complex: false,
        });
    data.coulomb_intra_terms
        .push(mvmc_expert_parsers::CoulombIntraTerm {
            site: 0,
            value: scale,
        });
    data.transfer_terms.push(mvmc_expert_parsers::TransferTerm {
        site1: 1,
        spin1: Spin::Up,
        site2: 0,
        spin2: Spin::Up,
        value: Complex64::new(scale, 0.),
    });
    for complex in [false, true] {
        let ip = if complex {
            49. * Complex64::I
        } else {
            49. * Complex64::ONE
        };
        data.para_qp_trans = vec![ip];
        crate::qp::init_qp_weight(&mut data);
        let mut state = VmcOptimizationState::zeros(2, 1, 0, 1, 1, 1, complex, false);
        let tables = &mut state.slater_matrix;
        if complex {
            tables.pf_m[0] = Complex64::ONE;
            tables.inv_m.qp_matrix_slice_mut(0).copy_from_slice(&[
                Complex64::ZERO,
                -Complex64::ONE,
                Complex64::ONE,
                Complex64::ZERO,
            ]);
            tables.slater_elm.set(0, 1, 2, Complex64::ONE);
        } else {
            tables.pf_m_real[0] = 1.;
            tables
                .inv_m_real
                .qp_matrix_slice_mut(0)
                .copy_from_slice(&[0., -1., 1., 0.]);
            tables.slater_elm_real.set(0, 1, 2, 1.);
        }
        let e = calculate_local_energy(
            ip,
            &data,
            &mut state,
            &[0, 0],
            &[0, -1, 0, -1],
            &[1, 0, 1, 0],
            &[],
        );
        crate::numerical_comparison::assert_close(
            e.norm(),
            0.,
            f64::EPSILON,
            0.,
            format!("transfer cancellation for {ip}"),
        );
    }
}
