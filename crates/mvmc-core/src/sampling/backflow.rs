//! BackFlow sampler (C 1.5.0 backflow_vmc.c).
//! A proposal changes the pairing of unmoved electrons too. Evaluate the
//! occupied matrix on the proposed configuration before committing any part.
use super::candidate::{
    get_update_type, make_candidate_exchange, make_candidate_hopping, make_candidate_hopping_fsz,
    make_candidate_local_spin_flip_conduction, UpdateType,
};
use super::driver::{trace, SampleStats};
use super::initial::make_initial_sample;
use super::normal_initial::preflight_normal_sampler;
use super::projection::{init_loc_spn, log_proj_ratio, make_proj_cnt, update_ele_config};
use super::rng::SamplingRng;
use crate::backflow::overlap;
use crate::state::VmcOptimizationState;
use mvmc_expert_parsers::ExpertModeData;

pub(crate) fn sample(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    rng: &mut impl SamplingRng,
) -> Result<SampleStats, String> {
    if data.orbital_idx_matrix.is_none()
        || data.orbital_sgn_matrix.is_none()
        || data.qp_weights.is_none()
    {
        return Err("BackFlow requires prepared orbital indices and QP weights".into());
    }
    init_loc_spn(&mut state.workspace.loc_spn, data);
    let loc = &state.workspace.loc_spn;
    // Each rank computes every sector. Ranks sharing a chain use the same RNG.
    let shape = preflight_normal_sampler(data, state, loc, |n| 0..n, !state.all_complex, Ok)
        .map_err(|e| e.to_string())?;
    let (ns, ne) = (shape.n_site, shape.n_elec);
    let c = &mut state.electron_config;
    let mut burn = c.counter[9] != 0;
    if burn {
        c.restore_burn();
    }
    let mut idx = c.tmp_ele_idx.clone();
    let mut cfg = c.tmp_ele_cfg.clone();
    let mut num = c.tmp_ele_num.clone();
    let mut proj = c.tmp_ele_proj_cnt.clone();
    let fsz = data.i_flg_orbital_general != 0;
    let mut spins = c.tmp_ele_spn.clone();
    let checked_overlap = |idx: &[i64], num: &[i64], spins: &[i64]| {
        if fsz {
            crate::backflow::fsz::evaluate(data, idx, num, spins, true, None)
        } else {
            crate::backflow::occupied_overlap(data, idx, num, state.all_complex, true)
        }
    };
    let mut attempts = 0;
    let mut old = loop {
        if !burn {
            if attempts == 100 {
                return Err("BackFlow initialization failed after 100 attempts".into());
            }
            attempts += 1;
            if fsz {
                super::initial::generate_initial_fsz_configuration(
                    &mut idx, &mut cfg, &mut num, &mut proj, &mut spins, data, loc, rng,
                )
            } else {
                make_initial_sample(&mut idx, &mut cfg, &mut num, &mut proj, data, loc, rng)
            }
            .map_err(|_| "BackFlow electron placement failed")?;
        }
        if let Ok(z) = checked_overlap(&idx, &num, &spins) {
            let log = z.norm().ln();
            if log.is_finite() {
                break log;
            }
        }
        burn = false;
    };
    let steps = if burn {
        shape.n_out_burn
    } else {
        shape.n_out_warm
    };
    if data.modpara.reweight == 1 {
        c.sampled_log_weight.resize(shape.n_vmc_sample, 0.0);
    }
    c.counter.fill(0);
    for step in 0..steps {
        for _ in 0..shape.n_in_step {
            let (counter, mi, ri, rj, spin, to, second) = if fsz {
                let sz = data.modpara.two_sz;
                if sz != -1 || trace::draw_real2(rng) < 0.5 {
                    c.counter[0] += 1;
                    let h =
                        make_candidate_hopping_fsz(&idx, &cfg, &spins, loc, ns, 2 * ne, sz, rng);
                    if h.reject {
                        continue;
                    }
                    (0, h.mi, h.ri, h.rj, h.spin, h.spin_to, None)
                } else {
                    c.counter[4] += 1;
                    let h = make_candidate_local_spin_flip_conduction(
                        &idx,
                        &cfg,
                        &spins,
                        loc,
                        ns,
                        2 * ne,
                        rng,
                    );
                    if h.reject {
                        continue;
                    }
                    (4, h.mi, h.ri, h.rj, h.spin, h.spin_to, None)
                }
            } else {
                match get_update_type(data.modpara.nex_update_path, 0, 0, rng) {
                    UpdateType::Hopping => {
                        c.counter[0] += 1;
                        let h = make_candidate_hopping(&idx, &cfg, ns, ne, loc, rng);
                        if h.reject {
                            continue;
                        }
                        (0, h.mi, h.ri, h.rj, h.spin, h.spin, None)
                    }
                    UpdateType::Exchange => {
                        c.counter[2] += 1;
                        let h = make_candidate_exchange(&idx, &cfg, ns, ne, &num, rng);
                        if h.reject {
                            continue;
                        }
                        (
                            2,
                            h.mi,
                            h.ri,
                            h.rj,
                            h.spin,
                            h.spin,
                            Some((h.mj, h.spin_other)),
                        )
                    }
                    _ => return Err("invalid BackFlow update path".into()),
                }
            };
            let (pi, pc, pn, pp) = (
                &mut c.tmp_ele_idx,
                &mut c.tmp_ele_cfg,
                &mut c.tmp_ele_num,
                &mut c.tmp_ele_proj_cnt,
            );
            pi.copy_from_slice(&idx);
            pc.copy_from_slice(&cfg);
            pn.copy_from_slice(&num);
            let ps = &mut c.tmp_ele_spn;
            if fsz {
                ps.copy_from_slice(&spins);
                super::driver::update_ele_config_fsz(mi, ri, rj, spin, to, pi, pc, pn, ps, ns);
            } else {
                update_ele_config(mi, ri, rj, spin, pi, pc, pn, ns, ne);
            }
            if let Some((mj, t)) = second {
                update_ele_config(mj, rj, ri, t, pi, pc, pn, ns, ne);
            }
            make_proj_cnt(pp, pn, data);
            let new = if fsz {
                crate::backflow::fsz::overlap(data, pi, pn, ps)
            } else {
                overlap(data, pi, pn, state.all_complex)
            }
            .norm()
            .ln();
            let delta = log_proj_ratio(pp, &proj, data);
            // BFLogAcceptance consumes a draw even for a node.
            let u = trace::draw_real2(rng);
            if log_acceptance(delta, new, old, u)? {
                // A nonzero projected sum can conceal a singular component.
                // Only commit after all sector inverses have been prepared.
                checked_overlap(pi, pn, ps).map_err(|err| {
                    format!("BackFlow accepted proposal factorization failed: {err:?}")
                })?;
                std::mem::swap(&mut spins, ps);
                std::mem::swap(&mut idx, pi);
                std::mem::swap(&mut cfg, pc);
                std::mem::swap(&mut num, pn);
                std::mem::swap(&mut proj, pp);
                old = new;
                c.counter[counter + 1] += 1;
            }
        }
        if step >= steps - shape.n_vmc_sample {
            let s = step - (steps - shape.n_vmc_sample);
            if data.modpara.reweight == 1 {
                c.sampled_log_weight[s] =
                    2.0 * (super::projection::log_proj_val(&proj, data) + old);
            }
            if fsz {
                c.ele_spn_slice_mut(s).copy_from_slice(&spins);
            }
            c.ele_idx_slice_mut(s).copy_from_slice(&idx);
            c.ele_cfg_slice_mut(s).copy_from_slice(&cfg);
            c.ele_num_slice_mut(s).copy_from_slice(&num);
            c.ele_proj_cnt_slice_mut(s).copy_from_slice(&proj);
        }
    }
    c.tmp_ele_spn = spins;
    c.tmp_ele_idx = idx;
    c.tmp_ele_cfg = cfg;
    c.tmp_ele_num = num;
    c.tmp_ele_proj_cnt = proj;
    c.save_burn();
    c.counter[9] = 1;
    let accepted = (c.counter[1] + c.counter[3] + c.counter[5]) as usize;
    trace::checkpoint(state, rng);
    Ok(SampleStats {
        accepted,
        saved: shape.n_vmc_sample,
    })
}

// C v1.5.0 BFLogAcceptance uses long double. Keep the rounding residual of
// the first addition when old nearly cancels the sum. Scaling by a power of
// two leaves room for three finite values even near DBL_MAX.
fn log_acceptance(projection: f64, new: f64, old: f64, u: f64) -> Result<bool, String> {
    if !projection.is_finite()
        || !old.is_finite()
        || !(0.0..1.0).contains(&u)
        || !(new.is_finite() || new == f64::NEG_INFINITY)
    {
        return Err("non-finite BackFlow proposal or invalid acceptance draw".into());
    }
    if new == f64::NEG_INFINITY {
        return Ok(false);
    }
    if u == 0.0 {
        return Ok(true);
    }
    let a = projection * 0.25;
    let b = new * 0.25;
    let sum = a + b;
    let part = sum - a;
    let residual = (a - (sum - part)) + (b - part);
    Ok(u.ln() * 0.125 < (sum - old * 0.25) + residual)
}

#[test]
fn backflow_log_acceptance_matches_c_boundaries() {
    // Upstream test/backflow_acceptance_unit.c, v1.5.0.
    let m = f64::MAX;
    for (p, n, o, u, accept) in [
        (0., 500., 0., 0.999, true),
        (0., -500., 0., 0.001, false),
        (0., -500., 0., 0., true),
        (0., f64::NEG_INFINITY, 0., 0., false),
        (0., 0., 0., 0.999, true),
        (0., -0.5, 0., 0.1, true),
        (0., -0.5, 0., 0.9, false),
        (m, m, -m, 0.5, true),
        (-m, -m, m, 0.5, false),
    ] {
        assert_eq!(log_acceptance(p, n, o, u), Ok(accept));
    }
    for (p, n, o, u) in [
        (f64::NAN, 0., 0., 0.5),
        (0., f64::NAN, 0., 0.5),
        (0., f64::INFINITY, 0., 0.5),
        (0., 0., f64::NEG_INFINITY, 0.5),
        (0., 0., 0., f64::NAN),
        (0., 0., 0., -0.1),
        (0., 0., 0., 1.),
    ] {
        assert!(log_acceptance(p, n, o, u).is_err());
    }
}
