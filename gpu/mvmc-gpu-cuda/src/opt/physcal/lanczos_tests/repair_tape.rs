//! #1149. One packet at a time exposes each decision before the next
//! accepted proposal overwrites the component mask.
use super::*;
use crate::opt::tests::close;
use mvmc_core::sampling::repair::{repair_kappa, RepairSettings, SamplerRepair};

const WALKERS: usize = 32;
const STEPS: usize = 12;

fn direct(cpu: &mut Cpu, row: &[i32]) -> f64 {
    cpu.factor(&row.iter().map(|&i| i64::from(i)).collect::<Vec<_>>())
}

fn components(cpu: &mut Cpu, row: &[i32]) -> Vec<f64> {
    direct(cpu, row);
    cpu.state.slater_matrix.pf_m_real.clone()
}

// The CPU uses direct factorizations rather than the device rank updates.
// The fixtures stay away from all three thousandfold decision boundaries.
fn check_history(
    cpu: &mut Cpu,
    repair: &mut SamplerRepair,
    old: &[i32],
    new: &[i32],
    window: &mut i32,
    actual: &[f64],
) {
    let nq = repair.n_qp();
    if old != new {
        let before = components(cpu, old);
        let mut after = components(cpu, new);
        let mut x = vec![0.; nq];
        let mut y = vec![0.; nq];
        repair_kappa(&before, &mut x);
        repair_kappa(&after, &mut y);
        let mut rebuilt = vec![false; nq];
        for q in 0..nq {
            let tests = [repair.reference()[q], x[q], repair.floor()[q].min(x[q])];
            let mut mask = 0;
            for (bit, k) in tests.into_iter().enumerate() {
                let gap = y[q] - 1000. * k;
                assert!(gap.abs() > 1e-8, "q={q} close to rule {bit}");
                if gap > 0. {
                    mask |= 1 << bit;
                }
            }
            let got = actual[3 * nq + q];
            assert!(
                got.is_finite() && got.fract() == 0. && got as i32 == mask,
                "q={q} mask {got} vs {mask}"
            );
            rebuilt[q] = mask != 0;
        }
        repair.accept_pre(&before, &after);
        repair
            .accept_post(&mut after, |q, _| {
                assert!(rebuilt[q]);
                rebuilt[q] = false;
                Ok(0)
            })
            .unwrap();
        assert!(!rebuilt.contains(&true));
        *window += 1;
        if i64::from(*window) > cpu.data.modpara.nsite {
            *window = 0;
            repair.recompute(&after);
        }
    }
    // At most six carried rank updates for the small fixtures. The
    // single-plane wide geometry has normalized magnitude one.
    close(
        "repair reference",
        &actual[..nq],
        repair.reference(),
        2e-11,
        0.,
    );
    close(
        "repair minimum",
        &actual[nq..2 * nq],
        repair.floor(),
        2e-11,
        0.,
    );
}

fn check_measurement(
    backend: &mut CudaEngine,
    state: &State,
    cpu: &mut Cpu,
    cfg: &[i32],
    wide: bool,
) -> Result<(), String> {
    let ops = Operators::prepare(&state.model)?;
    let m = Measurement::prepare(backend, ops, state, false)?;
    let ls = m.lanczos.as_ref().unwrap();
    let start = raw_exec_counters();
    with_raw_exec(backend, "ls.tape.observe", |exec| m.observe(exec, state, 0)).unwrap();
    let traffic = raw_exec_counters() - start;
    assert_eq!(
        (
            traffic.upload_calls,
            traffic.download_calls,
            traffic.synchronizations
        ),
        (0, 0, 1)
    );
    let (powers, sums) = with_raw_exec(backend, "ls.tape.check", |exec| {
        Ok((
            download::<f64>(exec, &ls.powers, 2 * WALKERS)?,
            download::<f64>(exec, &m.means, m.output_len)?,
        ))
    })
    .unwrap();
    let actual = &sums[m.lanczos_offset..];
    let mut moments = [Complex64::ZERO; 16];
    let mut blocks = [0.; 8];
    for (w, row) in cfg.chunks_exact(2 * state.model.ne).enumerate() {
        let (a, b) = if wide {
            wide_powers(cpu, row)
        } else {
            let ip = amplitude(cpu, row);
            (power(cpu, row, 1) / ip, power(cpu, row, 2) / ip)
        };
        // Same endpoint bounds as the Hubbard tape. The wide input has
        // just one bond and its reverse and never chains rank updates.
        close(
            "walker h1,h2",
            &[powers[w], powers[w + WALKERS]],
            &[a, b],
            2e-11,
            2e-11,
        );
        mvmc_core::lanczos::accumulate_lanczos_qqqq(&mut moments, 1., a.into(), b.into(), false)
            .unwrap();
        let block = 2 * (w / 8);
        blocks[block] += b;
        blocks[block + 1] += a * a;
    }
    // Products through fourth order and ordered sums of 32 samples.
    close("QQQQ", &actual[..16], &moments.map(|z| z.re), 5e-11, 5e-11);
    close("M02/M11 blocks", &actual[16..24], &blocks, 5e-11, 5e-11);
    Ok(())
}

fn replay(
    backend: &mut CudaEngine,
    path: &Path,
    params: Option<&Path>,
    wide: bool,
) -> Result<(), String> {
    let config = OptConfig {
        walkers: Some(WALKERS),
        warmup: Some(0),
        interval: Some(1),
        nsteps: 1,
        seed: Some(79),
        ..Default::default()
    };
    let words = tape(WALKERS, if wide { 1 } else { STEPS });
    let mut baseline = None;
    for enabled in [false, true] {
        let mut model = Model::prepare_physcal(path, &config, params)?;
        assert_eq!(model.data.modpara.nex_update_path, 1);
        model.repair = RepairSettings {
            enabled,
            logging: false,
        };
        let mut cpu = Cpu::new(&model, &model.parameters);
        let mut state = State::prepare_with_derivatives(backend, model, &config, false)?;
        state.resident.delayed_updates = false;
        state.initialize(backend)?;
        let geom = state.resident.sampler.geom;
        if wide {
            assert_eq!((geom.n, geom.nqp), (64, 1));
            assert!(geom.block().min(128) as usize / geom.qp_groups() > 32);
        }
        let mut cfg = state.resident.snapshot(backend)?.ele;
        assert_eq!(&cfg, baseline.get_or_insert_with(|| cfg.clone()));
        let mut histories = cfg
            .chunks_exact(geom.n)
            .map(|row| {
                let mut r = SamplerRepair::new(state.model.repair, geom.nqp).unwrap();
                if enabled {
                    r.recompute(&components(&mut cpu, row));
                }
                r
            })
            .collect::<Vec<_>>();
        let mut windows = [0; WALKERS];
        for packet in words.as_chunks::<{ 5 * WALKERS }>().0 {
            let (next, accepted, margin) = crate::opt::dh_tests::replay_with(
                &mut cpu,
                &state.model,
                &cfg,
                packet,
                WALKERS,
                1,
                // A rejected small-system endpoint may have a zero pivot.
                |cpu, row| {
                    if wide {
                        direct(cpu, row)
                    } else {
                        overlap(cpu, row)
                    }
                },
            );
            assert!(margin > 1e-9);
            state.resident.advance_with_tape(backend, packet)?;
            let snap = state.resident.snapshot(backend)?;
            assert_eq!(snap.ele, next);
            assert_eq!(state.resident.accepted(backend)?, accepted);
            if enabled {
                let stride = 4 * geom.nqp;
                let buf = state.resident.history.as_ref().unwrap();
                let actual = with_raw_exec(backend, "ls.tape.history", |exec| {
                    download::<f64>(exec, buf, 8 + stride * WALKERS)
                })
                .unwrap();
                for (w, row) in actual[8..].chunks_exact(stride).enumerate() {
                    let range = w * geom.n..(w + 1) * geom.n;
                    check_history(
                        &mut cpu,
                        &mut histories[w],
                        &cfg[range.clone()],
                        &next[range],
                        &mut windows[w],
                        row,
                    );
                }
                assert_eq!(snap.aw, windows);
            }
            cfg = next;
        }
        if enabled && geom.nqp > 1 {
            let refreshed: u64 = histories.iter().map(SamplerRepair::refresh_total).sum();
            eprintln!("SP component refreshes: {refreshed}");
            assert!(refreshed > 0, "no SP refresh");
        }
        if wide {
            // Ensure the off-diagonal T and T² terms contribute.
            assert!(cfg.chunks_exact(geom.n).any(|row| row[..geom.ne]
                .iter()
                .filter(|&&site| site < 2)
                .count()
                == 1));
        }
        check_measurement(backend, &state, &mut cpu, &cfg, wide)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA, first-step NP and SP sampler history and support anchors"]
fn lanczos_repair_tape_matches_cpu() {
    with_runtime(0, |backend| {
        for sp in [false, true] {
            let path = input(sp);
            let file = path.with_file_name("modpara.def");
            let text = fs::read_to_string(&file).unwrap();
            fs::write(file, text.replace("NExUpdatePath  0", "NExUpdatePath  1")).unwrap();
            let params = (!sp).then(|| path.with_file_name("zqp_opt.dat"));
            replay(backend, &path, params.as_deref(), false)?;
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
        Ok(())
    })
    .unwrap();
}

// With one Hermitian up-spin bond (t=1), T^2 returns to the source
// exactly when the occupations differ. Factor only the two endpoints.
fn wide_powers(cpu: &mut Cpu, row: &[i32]) -> (f64, f64) {
    fn endpoint(cpu: &mut Cpu, row: &[i32]) -> (f64, f64) {
        let (_, _, num) = arrays(row, 64, 32);
        let d = mvmc_core::observables::calculate_hamiltonian_diagonal(&num, &cpu.data).re;
        let p = mvmc_core::sampling::log_proj_val(&cpu.counts(&num), &cpu.data);
        (d, direct(cpu, row) * p.exp())
    }
    let (d, psi) = endpoint(cpu, row);
    let mut other = row.to_vec();
    let mut occupied = other[..32].iter_mut().filter(|site| **site < 2);
    if let (Some(site), None) = (occupied.next(), occupied.next()) {
        *site ^= 1;
        let (e, phi) = endpoint(cpu, &other);
        (d - phi / psi, d * d + 1. - (d + e) * phi / psi)
    } else {
        (d, d * d)
    }
}

#[test]
#[ignore = "requires CUDA, two warps per QP group"]
fn lanczos_repair_tape_multiwarp_measurement() {
    let base = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmark/hubbard_chain/inputs/hubbard_chain_L64/namelist.def");
    let path = edited_from(
        &base,
        "ls-wide-repair",
        &[
            ("modpara.def", "NVMCCalMode    0", "NVMCCalMode    1"),
            ("modpara.def", "NLanczosMode   0", "NLanczosMode   1"),
            ("modpara.def", "NSPGaussLeg    8", "NSPGaussLeg    1"),
            ("modpara.def", "NExUpdatePath  0", "NExUpdatePath  1"),
        ],
    );
    let trans = path.with_file_name("trans.def");
    let text = fs::read_to_string(&trans).unwrap();
    let rows = text.lines().take(7).collect::<Vec<_>>().join("\n");
    fs::write(
        trans,
        rows.replace("NTransfer     256", "NTransfer       2") + "\n",
    )
    .unwrap();
    with_runtime(0, |backend| replay(backend, &path, None, true)).unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for logged sampler results"]
fn lanczos_repair_logging_keeps_tape_and_batches_counters() {
    let path = input(false);
    let file = path.with_file_name("modpara.def");
    fs::write(
        &file,
        fs::read_to_string(&file)
            .unwrap()
            .replace("NExUpdatePath  0", "NExUpdatePath  1"),
    )
    .unwrap();
    let config = OptConfig {
        walkers: Some(WALKERS),
        warmup: Some(8),
        interval: Some(2),
        nsteps: 20,
        seed: Some(79),
        ..Default::default()
    };
    with_runtime(0, |backend| {
        let mut run = |logging| {
            let mut model =
                Model::prepare_physcal(&path, &config, Some(&path.with_file_name("zqp_opt.dat")))?;
            assert!(model.repair.enabled);
            model.repair.logging = logging;
            let operators = Operators::prepare(&model)?;
            let mut state = State::prepare_with_derivatives(backend, model, &config, false)?;
            state.initialize(backend)?;
            let mut measurement = Measurement::prepare(backend, operators, &state, false)?;
            let before = raw_exec_counters();
            measurement.run(backend, &mut state)?;
            corrected::resident_only(raw_exec_counters() - before);
            let expected = if logging {
                // An integer with a NaN bit pattern must survive the combined
                // transfer without any floating-point conversion or checks.
                let sentinel = [u64::MAX, 1, 2, 3, 4, 5, 6, 7];
                with_raw_exec(backend, "test.drift.inject", |exec| {
                    let history = state.resident.history.as_ref().unwrap();
                    // SAFETY: the first 64 bytes are bin counters. The array
                    // survives until the test scope synchronizes.
                    unsafe { exec.upload(exec.ptr(history)?, &sentinel) }
                })
                .map_err(|e| e.to_string())?;
                Some(sentinel)
            } else {
                None
            };
            let before = raw_exec_counters();
            let result = measurement.result(backend, &state)?;
            let traffic = raw_exec_counters() - before;
            eprintln!("logging={logging} {traffic:?}");
            assert_eq!(
                (
                    traffic.upload_calls,
                    traffic.download_calls,
                    traffic.synchronizations
                ),
                (0, 2, 3)
            );
            assert_eq!(
                traffic.download_bytes,
                4 + 8 * measurement.output_len as u64 + if logging { 64 } else { 0 }
            );
            assert_eq!(result.sampler_drift, expected);
            let snapshot = state.resident.snapshot(backend)?;
            let next = with_raw_exec(backend, "test.drift.next", |exec| {
                let mut tape = exec.alloc_bytes(16 * 4)?;
                state.resident.rng.fill_u32(exec, &mut tape, 16)?;
                download::<u32>(exec, &tape, 16)
            })
            .map_err(|e| e.to_string())?;
            Ok::<_, String>((snapshot.ele, next, result.lanczos.unwrap().moments))
        };
        let (cfg, rng, moments) = run(false)?;
        let (logged_cfg, logged_rng, logged_moments) = run(true)?;
        assert_eq!(cfg, logged_cfg);
        assert_eq!(rng, logged_rng);
        close("logging", &moments, &logged_moments, 1e-13, 1e-13);
        Ok(())
    })
    .unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
