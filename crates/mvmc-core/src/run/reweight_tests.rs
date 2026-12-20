//! C 1.5.0 nonuniform reweight checks (#1110). The C probe changes two saved
//! weights after sampling. C inputs and GDB commands are in reweight_1110.
use super::*;

fn fixtures() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

fn reference(row: usize) -> Vec<f64> {
    include_str!("../../../../tests/fixtures/reweight_1110/observations.txt")
        .lines()
        .nth(row)
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect()
}

fn close(got: f64, want: f64) {
    // At most 64 samples and ten electrons. Allow the accumulated Pfaffian
    // update and logarithm roundoff, including cancellation in mixed RBM E.
    assert!(
        (got - want).abs() <= 5e-13 + 1e-13 * want.abs(),
        "{got} vs {want}"
    );
}

fn compare_chain(
    a: &VmcOptimizationState,
    b: &VmcOptimizationState,
    r: &Sfmt19937Rng,
    s: &Sfmt19937Rng,
) {
    assert_eq!(a.gc.samples, b.gc.samples);
    assert_eq!(a.electron_config.ele_idx, b.electron_config.ele_idx);
    assert_eq!(a.electron_config.ele_spn, b.electron_config.ele_spn);
    assert_eq!(a.electron_config.counter, b.electron_config.counter);
    assert_eq!(r.words_consumed(), s.words_consumed());
    assert_eq!(r.state_snapshot(), s.state_snapshot());
}

fn remeasure(data: &ExpertModeData, state: &mut VmcOptimizationState) -> Result<(), String> {
    clear_phys_quantity(state);
    if data.modpara.grand_canonical {
        crate::gc::measure(data, state, &SingleProcessReducer)?;
    } else {
        accumulate_observables(
            data,
            state,
            state.all_complex,
            data.i_flg_orbital_general != 0,
            &mut CTimer::<false>::new(),
            &SingleProcessReducer,
            &mut crate::sampling::repair::SamplerRepair::disabled(),
        );
    }
    Ok(())
}

fn check_shifted(data: &ExpertModeData, state: &mut VmcOptimizationState, row: usize) {
    let expected = reference(row);
    let logs = &mut state.electron_config.sampled_log_weight;
    for (&got, &want) in logs[..4].iter().zip(&expected[..4]) {
        close(got, want);
    }
    logs[0] += std::f64::consts::LN_2 * 2.;
    logs[1] -= std::f64::consts::LN_2;
    remeasure(data, state).unwrap();
    reduce_accumulators(
        state,
        &SingleProcessReducer,
        state.all_complex,
        SrStorage::for_run(data),
    );
    weight_average_we(state);
    let e = &state.energy;
    close(e.wc.re, data.modpara.nvmc_sample as f64 + 0.25);
    for (got, &want) in [e.etot.re, e.etot.im, e.etot2.re, e.sztot.re, e.sztot2.re]
        .into_iter()
        .zip(&expected[4..])
    {
        close(got, want);
    }
    if data.modpara.vmc_calc_mode == 1 {
        if !data.modpara.grand_canonical {
            normalize_physcal_green(state, true, state.all_complex);
        }
        let phys = state.phys_quantities.as_ref().unwrap();
        let g = if data.modpara.grand_canonical {
            phys.phys_cis_ajs[0]
        } else {
            phys.phys_n_body_g[0]
        };
        close(g.re, expected[9]);
    }
}

#[test]
fn reweight_rbm_matches_c_and_skips_nonfinite_samples_before_cg() {
    for (row, case, mode) in [(0, "charge-normal", "real"), (1, "general-mixed", "cmp")] {
        let mut config = RunConfig::new(1, mode);
        config.initial_def = InitialDef::None;
        let run = |reweight| {
            let mut input = ExpertInput::parse_namelist(
                fixtures().join("rbm_818").join(case).join("namelist.def"),
            )
            .unwrap();
            input.data.modpara.reweight = reweight;
            input.data.modpara.nsrcg = 1;
            let (mut data, _, mut rng) = prepare_para_opt(
                Ok(input),
                &config,
                &SingleProcessReducer,
                &mut CTimer::<false>::new(),
            )
            .unwrap();
            sync_modified(&mut data, &SingleProcessReducer);
            init_qp_weight(&mut data);
            let mut state = state_from_data(&data).unwrap();
            let output = fresh_output_directory().unwrap();
            vmc_para_opt(
                &mut data,
                &mut state,
                &mut rng,
                Some(&output),
                &SingleProcessReducer,
                OptimizationOptions {
                    skip_sr: true,
                    ..Default::default()
                },
            )
            .unwrap();
            std::fs::remove_dir_all(output).unwrap();
            (data, state, rng)
        };
        let (_, off, old_rng) = run(0);
        let (mut data, mut state, rng) = run(1);
        compare_chain(&off, &state, &old_rng, &rng);
        check_shifted(&data, &mut state, row);
        state.electron_config.sampled_log_weight[1] = f64::NEG_INFINITY;
        remeasure(&data, &mut state).unwrap();
        let weight = 40.25 - 2.;
        close(state.energy.wc.re, weight);
        let sr = state.sr_opt.clone();
        let n = sr.sr_opt_size;
        if state.all_complex {
            close(sr.sr_opt_oo[0].re, weight);
            close(sr.sr_opt_oo[2 * n].re, weight);
            close(sr.sr_opt_o_store[0].re, 0.5);
            assert!(sr.sr_opt_o_store[2 * n..4 * n]
                .iter()
                .all(|&z| z == Complex64::ZERO));
        } else {
            close(sr.sr_opt_oo_real[0], weight);
            close(sr.sr_opt_oo_real[n], weight);
            close(sr.sr_opt_o_store_real[0], 0.5);
            assert!(sr.sr_opt_o_store_real[n..2 * n].iter().all(|&v| v == 0.));
        }
        // Cross-check the weighted CG rows against both tenferro dense paths
        // (incremental outer products and stored Gram). The skipped row must
        // contribute zero even if the previous measurement filled its slot.
        data.modpara.nsrcg = 0;
        for store in [0, 1] {
            // Both paths must support switching directly from compact CG storage.
            state.sr_opt = sr.clone();
            data.modpara.nstore_o = store;
            remeasure(&data, &mut state).unwrap();
            let dense = &state.sr_opt;
            if state.all_complex {
                for i in 0..2 * n {
                    close(dense.sr_opt_oo[i].re, sr.sr_opt_oo[i].re);
                    close(dense.sr_opt_oo[i].im, sr.sr_opt_oo[i].im);
                    close(
                        dense.sr_opt_oo[i * (2 * n + 1)].re,
                        sr.sr_opt_oo[2 * n + i].re,
                    );
                    close(dense.sr_opt_ho[i].re, sr.sr_opt_ho[i].re);
                    close(dense.sr_opt_ho[i].im, sr.sr_opt_ho[i].im);
                }
            } else {
                for i in 0..n {
                    close(dense.sr_opt_oo_real[i], sr.sr_opt_oo_real[i]);
                    close(dense.sr_opt_oo_real[i * (n + 1)], sr.sr_opt_oo_real[n + i]);
                    close(dense.sr_opt_ho_real[i], sr.sr_opt_ho_real[i]);
                }
            }
        }
    }
}

#[test]
fn gc_direct_remeasures_samples_with_reused_compact_sr_storage() {
    let input = ExpertInput::parse_namelist(fixtures().join("gc_811/ap/namelist_opt.def")).unwrap();
    let (mut data, _, mut rng) = prepare_para_opt(
        Ok(input),
        &RunConfig::new(1, "cmp"),
        &SingleProcessReducer,
        &mut CTimer::<false>::new(),
    )
    .unwrap();
    sync_modified(&mut data, &SingleProcessReducer);
    init_qp_weight(&mut data);
    let mut state = state_from_data(&data).unwrap();
    update_slater_elm(&mut data, &mut state);
    crate::gc::sample(&data, &mut state, &mut rng).unwrap();
    let n = state.sr_opt.sr_opt_size;
    let samples = state.gc.samples.len();
    assert!(state.all_complex && data.modpara.grand_canonical && n > 1);
    for store in [0, 1] {
        // GC always uses direct SR, even if the supplied workspace was
        // originally allocated for canonical CG of the same width.
        state.sr_opt = SROptData::with_storage(n, samples, true, SrStorage::Sampled);
        data.modpara.nstore_o = store;
        remeasure(&data, &mut state).unwrap();
        assert_eq!(state.sr_opt.sr_opt_oo.len(), 2 * n * (2 * n + 2));
        close(state.sr_opt.sr_opt_oo[0].re, samples as f64);
        close(state.sr_opt.sr_opt_ho[0].re, state.energy.etot.re);
        close(state.sr_opt.sr_opt_ho[0].im, state.energy.etot.im);
    }
}

#[test]
fn reweight_fsz_and_gc_match_c_weighted_green_and_energy() {
    for (row, case, namelist, initial) in [
        (
            2,
            "projected_update_809/fsz",
            "namelist_real.def",
            "initial_real.dat",
        ),
        (
            3,
            "projected_update_809/fsz",
            "namelist_complex.def",
            "initial_complex.dat",
        ),
        (4, "gc_952", "namelist.def", "initial.def"),
    ] {
        let base = fixtures().join(case);
        let run = |reweight| {
            let mut prep = prepare_phys_cal_from_namelist(
                base.join(namelist),
                base.join(initial),
                "fsz",
                None,
            )
            .unwrap();
            prep.data.modpara.reweight = reweight;
            vmc_phys_cal(prep).unwrap()
        };
        let off = run(0);
        let mut on = run(1);
        compare_chain(&off.state, &on.state, &off.final_rng, &on.final_rng);
        check_shifted(&on.data, &mut on.state, row);
        if on.data.modpara.grand_canonical {
            let expected = reference(row);
            close(on.state.gc.number[0], expected[10]);
            close(on.state.gc.number[1], expected[11]);
            on.state.electron_config.sampled_log_weight[1] = f64::NEG_INFINITY;
            assert!(remeasure(&on.data, &mut on.state)
                .unwrap_err()
                .contains("nonfinite GC reweight factor"));
        }
    }
}
