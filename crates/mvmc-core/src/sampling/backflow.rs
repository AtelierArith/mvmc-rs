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
use crate::backflow::{self, Evaluation, ProposalBlocks};
use crate::reducer::Reducer;
use crate::state::VmcOptimizationState;
use mvmc_expert_parsers::ExpertModeData;
use qd::Quad;

pub(crate) fn sample(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    rng: &mut impl SamplingRng,
    reducer: &(impl Reducer + ?Sized),
) -> Result<SampleStats, String> {
    if data.orbital_idx_matrix.is_none()
        || data.orbital_sgn_matrix.is_none()
        || data.qp_weights.is_none()
    {
        return Err("BackFlow requires prepared orbital indices and QP weights".into());
    }
    init_loc_spn(&mut state.workspace.loc_spn, data);
    let loc = &state.workspace.loc_spn;
    let shape = preflight_normal_sampler(
        data,
        state,
        loc,
        |n| reducer.sampling_qp_range(n),
        !state.all_complex,
        |info| reducer.sampling_max_info(info),
    )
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
    let trial = backflow::trial_mode(data);
    let evaluate =
        |idx: &[i64], num: &[i64], spins: &[i64], mode, blocks: Option<&ProposalBlocks>| {
            let sectors = shape.qp_range.clone();
            let local = if fsz {
                backflow::fsz::evaluate_range(
                    data,
                    idx,
                    num,
                    spins,
                    mode == Evaluation::Prepare,
                    None,
                    sectors,
                    blocks,
                )
            } else {
                backflow::occupied_range(data, idx, num, state.all_complex, mode, sectors, blocks)
            };
            // A failed rank contributes only its status. The status still takes
            // precedence over the overlap on every rank, including empty ranks.
            let mut values = match local {
                Ok(ip) => [0., ip.re, ip.im],
                Err(_) => [1., 0., 0.],
            };
            let len = if state.all_complex || fsz { 3 } else { 2 };
            reducer.sampling_sum_f64(&mut values[..len]);
            if values[0] != 0. {
                return Err(match local {
                    Err(err) => format!("BackFlow {mode:?} factorization failed: {err:?}"),
                    Ok(_) => format!("BackFlow {mode:?} factorization failed on another rank"),
                });
            }
            let ip = num_complex::Complex64::new(values[1], values[2]);
            // C clog keeps a finite log when both components are finite but
            // their Euclidean norm exceeds DBL_MAX.
            let magnitude = ip.norm();
            if magnitude.is_infinite() && ip.is_finite() {
                Ok((ip * 0.5).norm().ln() + std::f64::consts::LN_2)
            } else {
                Ok(magnitude.ln())
            }
        };
    let mut attempts = 0;
    let mut old = loop {
        if !burn {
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
        let initial = evaluate(&idx, &num, &spins, Evaluation::Prepare, None);
        // C checks exhaustion after the 101st completed placement, before INFO.
        if attempts > 100 {
            return Err("BackFlow initialization failed after 101 attempts".into());
        }
        match initial {
            Ok(log) if log.is_finite() => break log,
            Err(_) if !burn => continue,
            _ if fsz => burn = false,
            // A burn state is already committed. Retry the same state once.
            Err(_) => {
                let log = evaluate(&idx, &num, &spins, Evaluation::Prepare, None)?;
                if log.is_finite() {
                    break log;
                }
                return Err("invalid BackFlow burn amplitude".into());
            }
            Ok(_) => return Err("invalid BackFlow initial amplitude".into()),
        }
    };
    let steps = if burn {
        shape.n_out_burn
    } else {
        shape.n_out_warm
    };
    // C retains the sampling amplitude for normal BackFlow measurement
    // diagnostics even when the estimator uses a fixed unit weight.
    let save_weight = data.modpara.reweight == 1 || (!fsz && data.modpara.vmc_calc_mode == 1);
    if save_weight {
        c.sampled_log_weight.resize(shape.n_vmc_sample, 0.0);
    }
    c.counter.fill(0);
    let mut blocks = ProposalBlocks::default();
    for step in 0..steps {
        for _ in 0..shape.n_in_step {
            let (counter, mi, ri, rj, spin, to, second) = if fsz {
                let sz = data.modpara.two_sz;
                if sz != -1 || trace::draw_real2(rng) < 0.5 {
                    c.counter[0] += 1;
                    let h = make_candidate_hopping_fsz(
                        false,
                        &idx,
                        &cfg,
                        &spins,
                        loc,
                        ns,
                        2 * ne,
                        sz,
                        rng,
                    );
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
                        let h = make_candidate_hopping(false, &idx, &cfg, ns, ne, loc, rng);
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
            let delta = log_proj_ratio(pp, &proj, data);
            blocks.rebuild(
                data,
                pi,
                pn,
                fsz.then_some(ps.as_slice()),
                shape.qp_range.clone(),
            );
            let candidate = |mode| evaluate(pi, pn, ps, mode, Some(&blocks));
            let accepted = if fsz {
                // vmcmake_fsz.c rejects a failed proposal or a non-finite
                // exponential but consumes the acceptance draw in either case.
                let log = candidate(Evaluation::Skew).unwrap_or(f64::NAN);
                let w = (2.0 * (delta + (log - old))).exp();
                let u = trace::draw_real2(rng);
                if w.is_finite() && w > u {
                    candidate(Evaluation::Prepare)?;
                    Some(log)
                } else {
                    None
                }
            } else {
                transaction(trial, candidate, delta, old, || trace::draw_real2(rng))?
            };
            if let Some(new) = accepted {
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
            if save_weight {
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

/// Normal BackFlow, C BFTransactionProposal and BFTransactionAccept.
/// No provisional state or counter escapes before the prepared LU value
/// passes the final decision with the same draw.
fn transaction(
    trial: Evaluation,
    mut evaluate: impl FnMut(Evaluation) -> Result<f64, String>,
    projection: f64,
    old: f64,
    draw: impl FnOnce() -> f64,
) -> Result<Option<f64>, String> {
    use Evaluation::{Prepare, Skew};
    let mut log = evaluate(trial).or_else(|_| evaluate(Skew))?;
    if !log.is_finite() && log != f64::NEG_INFINITY {
        log = evaluate(Skew)?;
        if !log.is_finite() && log != f64::NEG_INFINITY {
            return Err("non-finite recovered BackFlow log amplitude".into());
        }
    }
    let u = draw();
    if !log_acceptance(projection, log, old, u)? {
        return Ok(None);
    }
    let prepared = match evaluate(Prepare) {
        Ok(value) => value,
        Err(_) => {
            let recovered = evaluate(Skew)?;
            if !log_acceptance(projection, recovered, old, u)? {
                return Ok(None);
            }
            evaluate(Prepare)?
        }
    };
    Ok(log_acceptance(projection, prepared, old, u)?.then_some(prepared))
}

/// Round a normalized high/low pair to the Linux x86_64 C reference's
/// 64 significant bits. Below an exact power of two the spacing halves.
fn extended(Quad(hi, lo): Quad) -> Quad {
    let bits = hi.abs().to_bits();
    let boundary = bits & ((1 << 52) - 1) == 0 && hi.is_sign_positive() != lo.is_sign_positive();
    let exponent = (bits >> 52).saturating_sub(63 + u64::from(boundary));
    if exponent == 0 {
        return Quad(hi, lo);
    }
    let spacing = f64::from_bits(exponent << 52);
    Quad::from_f64(hi) + Quad::from_f64((lo / spacing).round_ties_even() * spacing)
}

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
    // C evaluates 2L*(projection + new - old) in that order.
    // Scale both sides by 1/8 to keep even three DBL_MAX terms finite.
    let q = |x| Quad::from_f64(x * 0.25);
    let ratio = extended(extended(q(projection).add_accurate(q(new))).sub_accurate(q(old)));
    // The 32-bit SFMT uniform is either zero (handled above) or >= 2^-32.
    // Compute the extra log digits only within rounding distance of a tie.
    let log = u.ln() * 0.125;
    if (log - ratio.0).abs() > 2.0 * f64::EPSILON * log.abs() {
        return Ok(log < ratio.0);
    }
    Ok(extended(Quad::from_f64(u).ln() * Quad::from_f64(0.125)) < ratio)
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

#[cfg(test)]
#[path = "../../../../tests/support/backflow_weak_trial.rs"]
mod weak_trial;

#[cfg(test)]
mod transaction_tests {
    use super::*;
    use Evaluation::*;

    #[test]
    fn backflow_two_sector_first_hop_rejects_the_c_order_weak_trial() {
        use weak_trial::{two_sectors, H, HOP, NEW, OLD};

        let data = two_sectors();
        crate::validation::validate_phys_cal(&data).unwrap();
        assert_eq!(backflow::trial_mode(&data), Skew);
        let overlap = |idx: &[i64], num: &[i64], mode, expected: f64| {
            let ip = backflow::occupied_range(&data, idx, num, false, mode, 0..2, None).unwrap();
            // The skew overlap is one ulp of the individual sector terms.
            // A relative bound on the remainder distinguishes it from zero.
            assert!(
                (ip - expected).norm() <= 8. * f64::EPSILON * expected.abs(),
                "{mode:?}: {ip}"
            );
        };
        overlap(&OLD, &[1, 1, 0, 0, 1, 0, 1, 0], Prepare, -2. * H);
        let num = [1, 1, 0, 0, 0, 0, 1, 1];
        // Upper ZSKPFA leaves -2h(3+h) in sector zero. With +6h the
        // trial ratio squared is h². A premature LU would instead give 9/4.
        overlap(&NEW, &num, Skew, -2. * H * H);
        overlap(&NEW, &num, Prepare, 3. * H);

        // Fixed-file PhysCal initializes a clone before placing the electrons.
        let mut rng = sfmt19937::Sfmt19937Rng::new(data.modpara.rnd_seed as u32);
        mvmc_expert_parsers::utils::parameter_init::init_parameter(&mut data.clone(), &mut rng)
            .unwrap();
        assert_eq!(rng.words_consumed(), 16);
        let mut state = crate::run::state_from_data(&data).unwrap();
        trace::start();
        let result = sample(&data, &mut state, &mut rng, &crate::SingleProcessReducer);
        let events = trace::finish();
        let stats = result.unwrap();
        let words: Vec<_> = events
            .iter()
            .filter(|e| e[0] == 9)
            .map(|e| e[1] as u32)
            .collect();
        assert_eq!(
            words.first_chunk::<4>().unwrap().map(|x| i64::from(x % 4)),
            OLD
        );
        assert_eq!(&words[4..8], &HOP);
        assert_eq!(
            events.iter().find(|e| e[0] == 1).unwrap(),
            &[1, 1, 0, 3, 1, 0]
        );
        // A full NVMCInterval=1 includes three further rejected proposals.
        assert_eq!((stats.accepted, stats.saved), (0, 1));
        assert_eq!(&state.electron_config.counter[..2], &[4, 0]);
        assert_eq!(state.electron_config.ele_idx, OLD);
        assert_eq!(rng.words_consumed(), 40);
        let mut next = [0];
        rng.dump_rand32(&mut next);
        assert_eq!(next, [4_137_087_003]);
    }

    #[test]
    fn prepared_log_reverses_a_near_node_decision_with_the_original_draw() {
        let rows: Vec<_> =
            include_str!("../../../../tests/fixtures/backflow_nodes_809/decisions.txt")
                .lines()
                .map(|line| {
                    let mut cols = line.split_whitespace();
                    let [p, n, o, u] =
                        std::array::from_fn(|_| cols.next().unwrap().parse::<f64>().unwrap());
                    let accepted = cols.next().unwrap() == "1";
                    assert_eq!(log_acceptance(p, n, o, u), Ok(accepted), "{line}");
                    (p, n, o, u)
                })
                .collect();
        assert_eq!(rows.len(), 6);
        let (projection, trial, old, u) = rows[0];
        let mut stages = vec![];
        let result = transaction(
            Skew,
            |mode| {
                stages.push(mode);
                Ok(if mode == Skew { trial } else { rows[1].1 })
            },
            projection,
            old,
            || u,
        );
        assert!(matches!(result, Ok(None)));
        assert_eq!(stages, [Skew, Prepare]);
    }

    #[test]
    fn retries_do_not_resample_and_unresolved_states_fail() {
        // Exercise C runtest_bf_failure.py proposal, accept_reject,
        // accept_lu,full_inverse and proposal,full_pf transactions.
        let run = |outcomes: &[(Evaluation, Option<f64>)], expected_draws| {
            let mut calls = outcomes.iter();
            let mut draws = 0;
            let result = transaction(
                Determinant,
                |mode| {
                    let (expected, result) = calls.next().unwrap();
                    assert_eq!(*expected, mode);
                    result.ok_or_else(|| "factorization failed".into())
                },
                0.,
                0.,
                || {
                    draws += 1;
                    0.5
                },
            );
            assert_eq!(draws, expected_draws);
            assert!(calls.next().is_none());
            result
        };
        let ok = Some(0.);
        let bad = Some(f64::NAN);
        let zero = Some(f64::NEG_INFINITY);
        assert!(matches!(
            run(&[(Determinant, None), (Skew, ok), (Prepare, ok)], 1),
            Ok(Some(_))
        ));
        assert!(matches!(
            run(&[(Determinant, bad), (Skew, zero)], 1),
            Ok(None)
        ));
        assert!(run(&[(Determinant, bad), (Skew, bad)], 0).is_err());
        assert!(run(&[(Determinant, None), (Skew, None)], 0).is_err());
        assert!(matches!(
            run(&[(Determinant, ok), (Prepare, None), (Skew, Some(-1.))], 1),
            Ok(None)
        ));
        assert!(run(
            &[
                (Determinant, ok),
                (Prepare, None),
                (Skew, ok),
                (Prepare, None)
            ],
            1
        )
        .is_err());
        assert!(matches!(
            run(
                &[
                    (Determinant, ok),
                    (Prepare, None),
                    (Skew, ok),
                    (Prepare, ok)
                ],
                1
            ),
            Ok(Some(_))
        ));
    }
}
