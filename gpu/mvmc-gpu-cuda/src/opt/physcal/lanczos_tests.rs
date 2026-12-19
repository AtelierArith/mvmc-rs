mod bf_general;
mod bf_nodes;
mod bf_normal;
pub(super) mod complex_dh;
pub(super) mod corrected;
mod fsz;
mod fsz_reject;
pub(super) mod fsz_singular;
mod fsz_tape;
mod guide;
mod local;
mod repair_tape;
pub(super) mod second;
mod sector;
mod sector_tape;
mod spin_complex;
mod support;

use super::*;
use crate::opt::{
    complex_tests::download,
    dh_tests::{arrays, tape, Cpu},
    scope_tests::{edited, edited_from},
};
use mvmc_core::lanczos::support::*;
use std::fs;
use tenferro_ext::raw_exec::raw_exec_counters;

fn add_intersite(path: &Path) -> PathBuf {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/intersite");
    for file in ["coulombinter.def", "hund.def"] {
        fs::copy(root.join(file), path.with_file_name(file)).unwrap();
    }
    let list = fs::read_to_string(path).unwrap();
    fs::write(
        path,
        format!("{list}\nCoulombInter coulombinter.def\nHund hund.def\n"),
    )
    .unwrap();
    root
}

fn input(sp: bool) -> PathBuf {
    if sp {
        edited(
            "ls-sp",
            &[
                ("modpara.def", "NVMCCalMode    0", "NVMCCalMode    1"),
                ("modpara.def", "NLanczosMode   0", "NLanczosMode   1"),
                ("modpara.def", "", "\nNLanczosSupportMode 1\n"),
            ],
        )
    } else {
        let name = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/lanczos2_809/real/namelist.def");
        edited_from(
            &name,
            "ls-np",
            &[(
                "modpara.def",
                "NLanczosStep    2",
                "NLanczosStep    1\nNLanczosSupportMode 1",
            )],
        )
    }
}

// Laplace expansion, independent of both the device inverse and the
// rank-two Green formulas. Electron labels keep the antisymmetry sign.
fn amplitude(cpu: &Cpu, cfg: &[i32]) -> f64 {
    let ns = cpu.data.modpara.nsite as usize;
    let ne = cfg.len() / 2;
    let (_, _, num) = arrays(cfg, ns, ne);
    let proj = mvmc_core::sampling::log_proj_val(&cpu.counts(&num), &cpu.data).exp();
    proj * overlap(cpu, cfg)
}

fn overlap(cpu: &Cpu, cfg: &[i32]) -> f64 {
    let ns = cpu.data.modpara.nsite as usize;
    let ne = cfg.len() / 2;
    let sites: Vec<_> = cfg
        .iter()
        .enumerate()
        .map(|(j, &r)| r as usize + ns * (j / ne))
        .collect();
    fn pf(cpu: &Cpu, q: usize, sites: &[usize]) -> f64 {
        if sites.is_empty() {
            return 1.;
        }
        (1..sites.len())
            .map(|j| {
                let mut minor = sites[1..].to_vec();
                let col = minor.remove(j - 1);
                let a = cpu
                    .state
                    .slater_matrix
                    .slater_elm_real
                    .get(q, sites[0], col);
                (if j % 2 == 1 { a } else { -a }) * pf(cpu, q, &minor)
            })
            .sum()
    }
    cpu.data
        .qp_weights
        .as_ref()
        .unwrap()
        .qp_full_weight
        .iter()
        .enumerate()
        .map(|(q, w)| w.re * pf(cpu, q, &sites))
        .sum::<f64>()
}

pub(super) fn power(cpu: &Cpu, cfg: &[i32], order: usize) -> f64 {
    if order == 0 {
        return amplitude(cpu, cfg);
    }
    let ne = cfg.len() / 2;
    let (_, _, num) = arrays(cfg, cpu.data.modpara.nsite as usize, ne);
    let diagonal = mvmc_core::observables::calculate_hamiltonian_diagonal(&num, &cpu.data);
    let mut value = diagonal.re * power(cpu, cfg, order - 1);
    // Apply products right-to-left to electron slots. Keeping each electron
    // in its slot lets the Pfaffian supply the sign even if two same-spin
    // moves exchange labels. Number operators still require an occupied site.
    let endpoint = |ops: &[(i64, i64, u8)]| {
        let mut moved = cfg.to_vec();
        for &(dst, src, spin) in ops.iter().rev() {
            let base = ne * spin as usize;
            let row = &mut moved[base..base + ne];
            let Some(i) = row.iter().position(|&x| x == src as i32) else {
                return 0.;
            };
            if dst != src && row.contains(&(dst as i32)) {
                return 0.;
            }
            row[i] = dst as i32;
        }
        // Project only after the complete operator (including both
        // halves of an exchange) and before the next Hamiltonian.
        let (up, down) = moved.split_at(ne);
        match cpu.data.modpara.nex_update_path {
            4 | 5 if up.iter().any(|r| down.contains(r)) => return 0.,
            6 if up.iter().any(|r| !down.contains(r)) => return 0.,
            _ => {}
        }
        power(cpu, &moved, order - 1)
    };
    for t in &cpu.data.transfer_terms {
        value -= t.value.re * endpoint(&[(t.site1, t.site2, t.spin1.as_code())]);
    }
    // PairHop input rows have already been expanded to both directions.
    for t in &cpu.data.pair_hop_terms {
        value += t.value * endpoint(&[(t.site1, t.site2, 0), (t.site1, t.site2, 1)]);
    }
    for t in &cpu.data.exchange_terms {
        for spin in 0..2 {
            value += t.value * endpoint(&[(t.site1, t.site2, spin), (t.site2, t.site1, 1 - spin)]);
        }
    }
    for t in &cpu.data.inter_all_terms {
        value += t.value.re
            * endpoint(&[
                (t.site0, t.site1, t.spin0 as u8),
                (t.site2, t.site3, t.spin2 as u8),
            ]);
    }
    value
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ReplayInteraction {
    Onsite,
    Intersite,
    Combined,
    Projected,
    PairOnly,
}

fn pair_only(path: &Path) {
    let list = fs::read_to_string(path).unwrap();
    let mut lines: Vec<_> = list
        .lines()
        .filter(|line| {
            !matches!(
                line.split_whitespace().next(),
                Some("Trans" | "CoulombIntra")
            )
        })
        .collect();
    lines.push("PairHop pairhop.def");
    fs::write(path, lines.join("\n") + "\n").unwrap();
    // Every doublon-hole pair can hop on this four-site input.
    let terms = concat!(
        "======================\nNPairHop 6\n======================\nPairHop\n======================\n",
        "0 1 0.25\n0 2 -0.125\n0 3 0.1875\n1 2 0.3125\n1 3 -0.25\n2 3 0.0625\n",
    );
    fs::write(path.with_file_name("pairhop.def"), terms).unwrap();
}

fn check_projected_sample(
    backend: &mut CudaEngine,
    state: &State,
    cpu: &Cpu,
    cfg: &[i32],
    logip: &[f64],
) {
    use crate::opt::tests::close;
    let m = &state.model;
    corrected::check_projection(m);
    assert_eq!(m.data.modpara.lanczos_mode, 1);
    assert_eq!(m.data.modpara.nex_update_path, 1);
    let (weights, overlaps) = with_raw_exec(backend, "ls.projected.check", |exec| {
        Ok((
            download::<f64>(exec, &state.resident.sampler.weights, m.nq)?,
            download::<f64>(exec, &state.buffers.overlaps, logip.len())?,
        ))
    })
    .unwrap();
    // Cpu::new calls unpack_parameters, which refreshes the cached full
    // weights. Independently form their sector-major products from the
    // restart tail. Each side rounds just one real multiplication.
    let qp = cpu.data.qp_weights.as_ref().unwrap();
    let full: Vec<_> = qp.qp_full_weight.iter().map(|z| z.re).collect();
    let restart = [1., -0.21875, 0.3125]; // projected/corrected/zqp_opt.dat, max modulus one
    close(
        "OptTrans restart",
        &m.parameters[m.np - m.nopt..],
        &restart,
        0.,
        f64::EPSILON,
    );
    let expected: Vec<_> = restart
        .iter()
        .flat_map(|&c| qp.qp_fix_weight.iter().map(move |v| c * v.re))
        .collect();
    close("CPU OptTrans weights", &full, &expected, 0., f64::EPSILON);
    close(
        "GPU OptTrans weights",
        &weights,
        &expected,
        0.,
        f64::EPSILON,
    );

    let ips: Vec<_> = cfg
        .chunks_exact(2 * m.ne)
        .map(|row| overlap(cpu, row))
        .collect();
    // Compare both the repaired sampler cache after 12 proposals and
    // the signed overlap refactored at measurement, before the DH factor.
    let logs: Vec<_> = ips.iter().map(|z| z.abs().ln()).collect();
    close("repaired log overlap", logip, &logs, 2e-12, 2e-12);
    close("OptTrans overlap", &overlaps, &ips, 1e-12, 5e-11);
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_hubbard_matches_full_endpoint_recomputation() {
    use ReplayInteraction::*;
    with_runtime(0, |backend| {
        for (sp, repair, interaction) in [
            (false, false, Onsite),
            (true, false, Onsite),
            (false, true, Onsite),
            (true, true, Onsite),
            (false, false, Intersite),
            (true, true, Intersite),
            (false, false, Combined),
            (true, true, Combined),
            (false, false, PairOnly),
            (true, true, Projected),
        ] {
            let (path, params) = if interaction == Projected {
                let (path, params) = corrected::projected_input("ls-projected-tape");
                let file = path.with_file_name("modpara.def");
                let text = fs::read_to_string(&file).unwrap();
                fs::write(file, text.replace("NLanczosMode 2", "NLanczosMode 1")).unwrap();
                (path, Some(params))
            } else {
                let path = input(sp);
                let params = (!sp).then(|| path.with_file_name("zqp_opt.dat"));
                (path, params)
            };
            match interaction {
                Onsite | Projected => {}
                Intersite => {
                    add_intersite(&path);
                }
                Combined => {
                    corrected::add_double_hops(&path);
                }
                PairOnly => pair_only(&path),
            }
            if repair {
                let file = path.with_file_name("modpara.def");
                let input = fs::read_to_string(&file).unwrap();
                fs::write(file, input.replace("NExUpdatePath  0", "NExUpdatePath  1")).unwrap();
            }
            let w = 8;
            let sampling = OptConfig {
                walkers: Some(w),
                warmup: Some(0),
                interval: Some(12),
                nsteps: 1,
                seed: Some(79),
                ..Default::default()
            };
            let model = Model::prepare_physcal(&path, &sampling, params.as_deref())?;
            assert_eq!(model.repair.enabled, repair);
            if interaction == PairOnly {
                assert!(model.data.transfer_terms.is_empty());
                assert!(model.data.coulomb_intra_terms.is_empty());
                assert_eq!(model.data.pair_hop_terms.len(), 12);
            }
            let mut cpu = Cpu::new(&model, &model.parameters);
            let ops = Operators::prepare(&model)?;
            let mut state = State::prepare_with_derivatives(backend, model, &sampling, false)?;
            state.resident.delayed_updates = false;
            state.initialize(backend)?;
            let initial = state.resident.snapshot(backend)?.ele;
            let words = tape(w, 12);
            let (expected_cfg, accepted, margin) = crate::opt::dh_tests::replay_with(
                &mut cpu,
                &state.model,
                &initial,
                &words,
                w,
                12,
                |cpu, e| overlap(cpu, e),
            );
            assert!(margin > 1e-9);
            state.resident.advance_with_tape(backend, &words)?;
            let snapshot = state.resident.snapshot(backend)?;
            let cfg = snapshot.ele;
            assert_eq!(cfg, expected_cfg, "sp={sp} repair={repair}");
            assert_eq!(state.resident.accepted(backend)?, accepted);
            let mut m = Measurement::prepare(backend, ops, &state, false)?;
            // Force multiple tiles and a short final tile in the small C fixtures.
            let tile = &mut m.lanczos.as_mut().unwrap().tile;
            *tile = (*tile).min(53);
            let ls = m.lanczos.as_ref().unwrap();
            let before = raw_exec_counters();
            with_raw_exec(backend, "ls.observe", |exec| m.observe(exec, &state, 0)).unwrap();
            let traffic = raw_exec_counters() - before;
            assert_eq!(traffic.upload_calls, 0);
            assert_eq!(traffic.download_calls, 0);
            assert_eq!(traffic.synchronizations, 1);
            if interaction == Projected {
                check_projected_sample(backend, &state, &cpu, &cfg, &snapshot.logip);
            }
            let (powers, sums) = with_raw_exec(backend, "ls.check", |exec| {
                Ok((
                    download::<f64>(exec, &ls.powers, 2 * w)?,
                    download::<f64>(exec, &m.means, m.output_len)?,
                ))
            })
            .map_err(|e| e.to_string())?;
            if interaction == PairOnly {
                // Require a nontrivial H² measurement with no Transfer terms.
                assert!(powers.as_chunks::<2>().0.iter().any(|h| h[1].abs() > 1e-12));
            }
            check_endpoint_powers(
                &cpu,
                &cfg,
                &powers,
                &sums[m.lanczos_offset..],
                &format!("{interaction:?} sp={sp}"),
            );
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
        Ok(())
    })
    .unwrap();
}

fn check_endpoint_powers(cpu: &Cpu, cfg: &[i32], powers: &[f64], sums: &[f64], case: &str) {
    let w = powers.len() / 2;
    assert_eq!(cfg.len(), 2 * w * cpu.data.modpara.nelec as usize);
    assert!(sums.len() >= 16);
    let mut expected = [Complex64::ZERO; 16];
    for (walker, row) in cfg
        .chunks_exact(2 * cpu.data.modpara.nelec as usize)
        .enumerate()
    {
        let ip = amplitude(cpu, row);
        let a = power(cpu, row, 1) / ip;
        let b = power(cpu, row, 2) / ip;
        // Up to six electrons and twelve QP planes. H² can now
        // move four electrons. Keep the original Pfaffian bound.
        for (x, y) in [(powers[2 * walker], a), (powers[2 * walker + 1], b)] {
            assert!(
                (x - y).abs() <= 2e-11 * y.abs().max(1.),
                "{case} {row:?} got {x} expected {y}"
            );
        }
        mvmc_core::lanczos::accumulate_lanczos_qqqq(&mut expected, 1., a.into(), b.into(), false)
            .unwrap();
    }
    for (x, y) in sums.iter().zip(expected) {
        assert!((x - y.re).abs() <= 5e-11 * y.re.abs().max(1.), "{x} vs {y}");
    }
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_local_spin_supplied_tape_and_full_endpoints() {
    use crate::opt::localspin_tests::assert_local_spins;
    const W: usize = 16;
    // Draw the five words of each proposal explicitly on the replay stream.
    // The other stream draws internally, including for illegal proposals.
    fn words(backend: &mut CudaEngine, state: &mut State) -> Vec<u32> {
        with_raw_exec(backend, "ls.local.rng", |exec| {
            let mut buf = exec.alloc_bytes(4 * 5 * W)?;
            state.resident.rng.fill_u32(exec, &mut buf, 5 * W)?;
            download(exec, &buf, 5 * W)
        })
        .unwrap()
    }
    with_runtime(0, |backend| {
        for (case, path_id, nlocal) in [("spin", 2, 4), ("kondo", 1, 2)] {
            let source = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/guide_809/local")
                .join(case)
                .join("corrected/namelist.def");
            let path = edited_from(
                &source,
                &format!("ls-local-{case}"),
                &[("modpara.def", "NLanczosMode 2", "NLanczosMode 1")],
            );
            let config = OptConfig {
                walkers: Some(W),
                warmup: Some(0),
                interval: Some(1),
                nsteps: 1,
                seed: Some(79),
                ..Default::default()
            };
            let prepare = |backend: &mut CudaEngine| -> Result<State, String> {
                let model = Model::prepare_physcal(
                    &path,
                    &config,
                    Some(&path.with_file_name("zqp_opt.dat")),
                )?;
                let mut state = State::prepare_with_derivatives(backend, model, &config, false)?;
                state.resident.delayed_updates = false;
                state.initialize(backend)?;
                Ok(state)
            };
            let mut replay = prepare(backend)?;
            let mut live = prepare(backend)?;
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
            assert_eq!(replay.model.data.modpara.nex_update_path, path_id);
            assert_eq!(replay.model.repair.enabled, path_id == 1);
            assert_eq!(replay.model.localspins.iter().sum::<i32>(), nlocal);
            let mut cpu = Cpu::new(&replay.model, &replay.model.parameters);
            let mut cfg = replay.resident.snapshot(backend)?.ele;
            assert_eq!(cfg, live.resident.snapshot(backend)?.ele);
            assert_local_spins(&replay.model, &cfg);
            let mut moves = [0usize; 3];
            for step in 0..16 {
                let tape = words(backend, &mut replay);
                let (expected, accepted, margin) = crate::opt::dh_tests::replay_with(
                    &mut cpu,
                    &replay.model,
                    &cfg,
                    &tape,
                    W,
                    1,
                    |cpu, e| overlap(cpu, e),
                );
                assert!(margin > 1e-9, "{case} step {step} margin {margin}");
                replay.resident.advance_with_tape(backend, &tape)?;
                live.resident.advance(backend)?;
                for state in [&mut replay, &mut live] {
                    let got = state.resident.snapshot(backend)?.ele;
                    assert_local_spins(&state.model, &got);
                    assert_eq!(got, expected, "{case} step {step}");
                    assert_eq!(
                        state.resident.accepted(backend)?,
                        accepted,
                        "{case} step {step}"
                    );
                }
                let n = 2 * replay.model.ne;
                for (before, after) in cfg.chunks_exact(n).zip(expected.chunks_exact(n)) {
                    let changed = before.iter().zip(after).filter(|(x, y)| x != y).count();
                    moves[changed] += 1;
                }
                cfg = expected;
            }
            assert_eq!(words(backend, &mut replay), words(backend, &mut live));
            // Count changed electron slots. Spin-only walkers exchange two
            // opposite spins. Kondo walkers can also hop between mobile sites.
            assert!(moves[2] > 0, "{case} no accepted exchanges");
            assert_eq!(moves[1] > 0, path_id == 1, "{case} {moves:?}");
            let ops = Operators::prepare(&replay.model)?;
            let m = Measurement::prepare(backend, ops, &replay, false)?;
            let ls = m.lanczos.as_ref().unwrap();
            let before = raw_exec_counters();
            with_raw_exec(backend, "ls.local.observe", |exec| {
                m.observe(exec, &replay, 0)
            })
            .unwrap();
            let traffic = raw_exec_counters() - before;
            assert_eq!(
                (
                    traffic.upload_calls,
                    traffic.download_calls,
                    traffic.synchronizations
                ),
                (0, 0, 1)
            );
            replay.resident.check_status(backend)?;
            let (powers, sums) = with_raw_exec(backend, "ls.local.powers", |exec| {
                Ok((
                    download::<f64>(exec, &ls.powers, 2 * W)?,
                    download::<f64>(exec, &m.means, m.output_len)?,
                ))
            })
            .unwrap();
            check_endpoint_powers(&cpu, &cfg, &powers, &sums[m.lanczos_offset..], case);
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_hubbard_keeps_windows_resident() {
    let path = input(false);
    let run = || {
        let start = std::time::Instant::now();
        let before = raw_exec_counters();
        let result = run_gpu_phys_cal_from_namelist(
            &path,
            PhysCalConfig {
                walkers: Some(32),
                nsamples: Some(20),
                warmup: Some(24),
                interval: Some(6),
                seed: Some(79),
                opt_para: Some(path.with_file_name("zqp_opt.dat")),
                ..Default::default()
            },
        )
        .unwrap();
        let traffic = raw_exec_counters() - before;
        eprintln!("Lanczos 32 x 20 {:?} {traffic:?}", start.elapsed());
        let first = result.lanczos.unwrap();
        assert_eq!(first.support.sample_count, 640);
        assert!(first.estimate.energy.is_finite());
        (first, traffic.download_calls)
    };
    let (a, na) = run();
    let (b, nb) = run();
    assert_eq!(na, nb);
    for (x, y) in a.moments.iter().zip(b.moments) {
        assert!((x - y).abs() <= 1e-13 * y.abs().max(1.));
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn lanczos_device_blocks_preserve_support_decisions() {
    for n in [31, 32, 39, 129, 257] {
        for offset in [0., 1.] {
            let mut sums = [0.; lanczos::OUTPUT];
            let mut rows = Vec::new();
            let blocks = (n / 8).min(16);
            for i in 0..n {
                let h1 = (i % 5) as f64;
                let h2 = h1 * h1 + offset;
                rows.push(record_support_sample_real(&[1., h1, h2], 1.).unwrap());
                let j = 16 + 2 * (i * blocks / n);
                sums[j] += h2;
                sums[j + 1] += h1 * h1;
                sums[10] += h2;
                sums[3] += h1 * h1;
            }
            let cpu = analyze_support(&rows, false);
            let gpu = analyze_unit_support_blocks(
                n,
                [sums[10], sums[3]],
                sums[16..16 + 2 * blocks].as_chunks::<2>().0,
            );
            assert_eq!(cpu.status, gpu.status);
            assert_eq!(cpu.block_count, gpu.block_count);
            if n >= 32 {
                assert!((cpu.score2 - gpu.score2).abs() <= 1e-12 * cpu.score2.max(1.));
            }
            let strict = lanczos::finish(0, SupportMode::Strict, n, &sums, |_, _| Ok(()));
            assert_eq!(strict.is_err(), cpu.status != SupportStatus::Pass);
        }
    }
}

#[test]
fn lanczos_both_c_alpha_failures_stop_after_reporting_support() {
    use mvmc_core::lanczos::{lanczos_energy, LanczosEnergyError};
    // See neg_support and norm_support in the C 1.5.0 krylov_1151 probe.
    for (h1, h2, h3, h4, kind) in [
        (0., -1., 0., 4., LanczosEnergyError::SingularEquation),
        (1., 1., 2., 4., LanczosEnergyError::SingularEquation),
        (
            1.,
            1.0000000009313226,
            1.0000000027939657,
            4.,
            LanczosEnergyError::NegativeDiscriminant,
        ),
        (
            2f64.powi(50),
            2f64.powi(101),
            0.,
            2f64.powi(202),
            LanczosEnergyError::NormTooSmall,
        ),
    ] {
        let mut sums = [0.; lanczos::OUTPUT];
        sums[2] = 32. * h1;
        sums[3] = 32. * h2;
        sums[10] = 32. * h2;
        sums[11] = 32. * h3;
        sums[15] = 32. * h4;
        sums[16..24].fill(8. * h2);
        let q: [Complex64; 16] = std::array::from_fn(|j| Complex64::from(sums[j] / 32.));
        assert_eq!(lanczos_energy(&q, 32), Err(kind));
        for mode in [SupportMode::Strict, SupportMode::Experimental] {
            let mut reported = false;
            let failure = lanczos::finish(3, mode, 32, &sums, |index, _| {
                assert_eq!(index, 3);
                reported = true;
                Ok(())
            })
            .unwrap_err();
            assert!(reported);
            assert_eq!(failure, mvmc_core::io::LANCZOS_ALPHA_FAILURE);
        }
    }
}

#[test]
fn lanczos_zero_mean_solves_after_passing_support() {
    // Repeat the C zero_mean moments for four complete support blocks.
    let mut sums = [0.; lanczos::OUTPUT + lanczos::COMPLEX_OUTPUT];
    for j in [0, 3, 10, 15] {
        sums[j] = 32.;
    }
    sums[16..24].fill(8.);
    for step in [
        lanczos::finish(0, SupportMode::Strict, 32, &sums, |_, _| Ok(())),
        lanczos::finish_complex(0, SupportMode::Strict, 32, &sums, None, |_, _, _| Ok(())),
    ] {
        let estimate = step.unwrap().estimate;
        assert!((estimate.energy + 1.).abs() <= f64::EPSILON);
        assert!((estimate.alpha + 1.).abs() <= f64::EPSILON);
        assert!(estimate.variance.abs() <= f64::EPSILON);
    }
}

#[test]
fn lanczos_weighted_rank_check_uses_valid_count() {
    // C 1.5.0 solve.tsv uses identical moments on opposite sides of the rank cutoff.
    let mut sums = [0.; lanczos::OUTPUT + lanczos::WEIGHTED_OUTPUT + lanczos::COMPLEX_OUTPUT];
    let weight = 16.;
    for (h1, h2, h3, h4, pass, fail) in [
        (
            0.00390625,
            1.525878906250022e-05,
            2f64.powi(-24),
            2f64.powi(-32),
            16,
            17,
        ),
        (1., 1.000000000003638, 1., 3., 2048, 4096),
    ] {
        sums[2] = weight * h1;
        sums[3] = weight * h2;
        sums[11] = weight * h3;
        sums[15] = weight * h4;
        for n in [pass, fail] {
            // Split one unit weight in half at n=17. In the large bins
            // alternate weights 0.5 and 1.5 times the mean in every block.
            let squares = match n {
                16 => 16.,
                17 => 15.5,
                _ => 1.25 * weight * weight / n as f64,
            };
            sums[lanczos::OUTPUT + 8..lanczos::OUTPUT + 11]
                .copy_from_slice(&[n as f64, weight, squares]);
            let blocks = (n / 8).min(lanczos::WEIGHTED_OUTPUT - 11);
            for b in 0..blocks {
                sums[17 + 2 * b] = sums[3] / blocks as f64;
                sums[lanczos::OUTPUT + 11 + b] = weight / blocks as f64;
            }
            let mode = SupportMode::Experimental;
            for result in [
                lanczos::finish_weighted(0, mode, 0., weight, &sums, |_, _, _| Ok(())),
                lanczos::finish_complex(0, mode, 8192, &sums, Some(weight), |_, _, _| Ok(())),
            ] {
                if n == pass {
                    assert_eq!(result.unwrap().support.sample_count, n);
                } else {
                    assert_eq!(result.unwrap_err(), mvmc_core::io::LANCZOS_ALPHA_FAILURE);
                }
            }
        }
    }
}

#[test]
fn lanczos_second_step_accepts_exchange_only_in_the_single_sector_spin_model() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/lanczos2_809");
    Model::prepare_physcal(&path.join("real/namelist.def"), &OptConfig::default(), None).unwrap();
    let spin = path.join("spin/namelist.def");
    let model = Model::prepare_physcal(&spin, &OptConfig::default(), None).unwrap();
    assert_eq!((model.ns, model.ne, model.nq), (4, 2, 1));
    let projected = edited_from(
        &spin,
        "ls2-spin-qp",
        &[("modpara.def", "NSPGaussLeg    1", "NSPGaussLeg    2")],
    );
    let error = Model::prepare_physcal(&projected, &OptConfig::default(), None)
        .err()
        .unwrap();
    fs::remove_dir_all(projected.parent().unwrap()).unwrap();
    assert!(error.contains("NQPFull=1"), "{error}");
    let mobile = edited_from(
        &path.join("real/namelist.def"),
        "ls2-mobile-exchange",
        &[("namelist.def", "", "\nExchange exchange.def\n")],
    );
    fs::copy(
        spin.with_file_name("exchange.def"),
        mobile.with_file_name("exchange.def"),
    )
    .unwrap();
    let error = Model::prepare_physcal(&mobile, &OptConfig::default(), None)
        .err()
        .unwrap();
    fs::remove_dir_all(mobile.parent().unwrap()).unwrap();
    assert!(error.contains("does not support Exchange"), "{error}");
}

#[test]
fn lanczos_accepts_pair_hop_exchange_and_inter_all_before_allocation() {
    let path = edited_from(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/lanczos2_809/real/namelist.def"),
        "ls-pair-accept",
        &[("modpara.def", "NLanczosStep    2", "NLanczosStep    1")],
    );
    corrected::add_double_hops(&path);
    let model = Model::prepare_physcal(
        &path,
        &OptConfig::default(),
        Some(&path.with_file_name("zqp_opt.dat")),
    )
    .unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
    let data = &model.data;
    assert!(!data.transfer_terms.is_empty());
    assert!(!data.coulomb_inter_terms.is_empty());
    assert!(!data.hund_terms.is_empty());
    assert_eq!(data.pair_hop_terms.len(), 2);
    assert_eq!(data.exchange_terms.len(), 1);
    assert!(!data.inter_all_terms.is_empty());
    Operators::prepare(&model).unwrap();
}
