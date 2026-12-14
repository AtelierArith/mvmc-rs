//! Replay each projected proposal from the same complete XORWOW packet as
//! the device, using the C-order CPU candidate routines and full Pfaffians.
use super::*;
use mvmc_core::sampling::{self, rng::SamplingRng, UpdateType};

struct Packet<'a> {
    words: &'a [u32],
    used: usize,
}

impl SamplingRng for Packet<'_> {
    fn gen_rand32(&mut self) -> u32 {
        let word = self.words[self.used];
        self.used += 1;
        word
    }
    fn words_consumed(&self) -> u128 {
        self.used as u128
    }
    fn dump_rand32(&self, out: &mut [u32]) {
        out.copy_from_slice(&self.words[self.used..self.used + out.len()]);
    }
}

fn candidate(path: i64, row: &mut [i32], rng: &mut Packet<'_>) -> bool {
    let ne = row.len() / 2;
    let (idx, cfg, num) = arrays(row, 4, ne);
    match sampling::get_update_type(path, 0, 0, rng) {
        UpdateType::SpinHopping => {
            let h = sampling::make_candidate_hopping(true, &idx, &cfg, 4, ne, &[0; 4], rng);
            if h.reject {
                return false;
            }
            row[h.mi + ne * h.spin as usize] = h.rj as i32;
        }
        UpdateType::Exchange => {
            let h = sampling::make_candidate_exchange(&idx, &cfg, 4, ne, &num, rng);
            assert!(!h.reject);
            row.swap(
                h.mi + ne * h.spin as usize,
                h.mj + ne * h.spin_other as usize,
            );
        }
        UpdateType::PairHopping => {
            // makeCandidate_pairhopping selects the up slot only, then
            // looks up the down partner. The last capped draw always fails.
            let up = rng.gen_rand32() as usize % ne;
            let down = ne + usize::try_from(cfg[4 + row[up] as usize]).unwrap();
            for attempt in 0..=17 {
                let to = (rng.gen_rand32() % 4) as i32;
                if attempt == 17 {
                    return false;
                }
                if !row.contains(&to) {
                    row[up] = to;
                    row[down] = to;
                    break;
                }
            }
        }
        _ => unreachable!(),
    }
    true
}

// Two or four electrons. A global Pfaffian sign cancels from both
// magnitudes. Sum the absolute terms before imposing the guide floor.
fn guide(cpu: &Cpu, row: &[i32]) -> (f64, f64, bool) {
    let ne = row.len() / 2;
    let (_, _, num) = arrays(row, 4, ne);
    let proj = sampling::log_proj_val(&cpu.counts(&num), &cpu.data);
    let site = |i: usize| row[i] as usize + 4 * (i / ne);
    let mut p = 0.;
    let mut a = 0.;
    for (q, w) in cpu
        .data
        .qp_weights
        .as_ref()
        .unwrap()
        .qp_full_weight
        .iter()
        .enumerate()
    {
        let m = |i, j| {
            cpu.state
                .slater_matrix
                .slater_elm_real
                .get(q, site(i), site(j))
        };
        let pf = match ne {
            1 => m(0, 1),
            2 => m(0, 1) * m(2, 3) - m(0, 2) * m(1, 3) + m(0, 3) * m(1, 2),
            _ => unreachable!(),
        };
        p += w.re * pf;
        a += (w.re * pf).abs();
    }
    let floor = cpu.data.modpara.lanczos_guide_eps.sqrt() * a;
    (p.abs().max(floor).ln(), proj, p.abs() < floor)
}

pub(super) fn draw(backend: &mut CudaEngine, state: &mut State, len: usize) -> Vec<u32> {
    with_raw_exec(backend, "ls.sector.rng", |exec| {
        let mut buf = exec.alloc_bytes(4 * len)?;
        state.resident.rng.fill_u32(exec, &mut buf, len)?;
        download(exec, &buf, len)
    })
    .unwrap()
}

#[test]
#[ignore = "CUDA projected guided paths and XORWOW continuation"]
fn lanczos_sector_tape_matches_every_guided_move() {
    const W: usize = 32;
    with_runtime(0, |backend| {
        // One selector on path 5, no spin coin on path 6, and room for
        // Nsite²+2 destination attempts even when every move is blocked.
        for (path, ne, width) in [(4, 1, 21), (5, 2, 22), (6, 2, 20)] {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
                "../../tests/fixtures/guide_809/sector/{path}/guided"
            ));
            let cfg = OptConfig {
                walkers: Some(W),
                warmup: Some(0),
                interval: Some(1),
                nsteps: 1,
                seed: Some(891),
                ..Default::default()
            };
            let prepare = |backend: &mut CudaEngine| -> Result<State, String> {
                let model = Model::prepare_physcal(
                    &dir.join("namelist.def"),
                    &cfg,
                    Some(&dir.join("zqp_opt.dat")),
                )?;
                assert_eq!((model.projected_path, model.ns, model.ne), (path, 4, ne));
                assert!(model.data.modpara.lanczos_guide_eps > 0.);
                let mut state = State::prepare_with_derivatives(backend, model, &cfg, false)?;
                state.resident.delayed_updates = false;
                state.initialize(backend)?;
                Ok(state)
            };
            let mut replay = prepare(backend)?;
            let mut live = prepare(backend)?;
            let cpu = Cpu::new(&replay.model, &replay.model.parameters);
            let mut current = replay.resident.snapshot(backend)?.ele;
            assert_eq!(current, live.resident.snapshot(backend)?.ele);
            if path == 6 {
                // Only two of 256 C samples hit the floor. Include that
                // pair explicitly, with reversed down slots to test lookup.
                current[..4].copy_from_slice(&[0, 3, 3, 0]);
                assert!(guide(&cpu, &current[..4]).2);
                for state in [&replay, &live] {
                    crate::opt::physcal::projected_tests::upload_saved_samples(
                        backend, state, &current,
                    );
                }
            }
            let mut floored = 0;
            let mut moves = 0;
            let mut capped = 0;
            for step in 0..24 {
                let words = draw(backend, &mut replay, W * width);
                let mut accepted = vec![0; W];
                let mut logs = Vec::with_capacity(W);
                for (w, row) in current.chunks_exact_mut(2 * ne).enumerate() {
                    let (up, down) = row.split_at(ne);
                    assert!(up.iter().all(|site| down.contains(site) == (path == 6)));
                    let mut rng = Packet {
                        words: &words[w * width..(w + 1) * width],
                        used: 0,
                    };
                    let mut proposed = row.to_vec();
                    let (old, proj, hit) = guide(&cpu, row);
                    floored += usize::from(hit);
                    let mut log = old;
                    if candidate(path.into(), &mut proposed, &mut rng) {
                        let (next, trial, _) = guide(&cpu, &proposed);
                        let ratio = (2. * ((trial - proj) + (next - old))).exp();
                        let u = rng.genrand_real2();
                        assert!(
                            (ratio - u).abs() > 1e-9,
                            "path {path} step {step} walker {w}"
                        );
                        if ratio.is_finite() && ratio > u {
                            row.copy_from_slice(&proposed);
                            accepted[w] = 1;
                            log = next;
                            moves += 1;
                        }
                    } else {
                        assert_eq!(rng.used, width - 1);
                        capped += 1;
                    }
                    logs.push(log);
                }
                replay.resident.advance_with_tape(backend, &words)?;
                live.resident.advance(backend)?;
                for state in [&mut replay, &mut live] {
                    let got = state.resident.snapshot(backend)?;
                    assert_eq!(got.ele, current, "path {path} step {step}");
                    assert_eq!(
                        state.resident.accepted(backend)?,
                        accepted,
                        "path {path} step {step}"
                    );
                    // Four planes, two-pair Pfaffians and rank updates up to
                    // the next refactor. Same log bound as the guide replay.
                    crate::opt::tests::close("sector log guide", &got.logip, &logs, 2e-12, 2e-12);
                }
            }
            assert!(
                moves > 0 && floored > 0,
                "path {path}: moves={moves}, floored={floored}"
            );
            if path == 5 {
                assert!(capped > 0);
            }
            assert_eq!(draw(backend, &mut live, 64), draw(backend, &mut replay, 64));
        }
        Ok(())
    })
    .unwrap();
}

// The unguided XORWOW run misses two spin configurations. Reproduce the
// strict stop from the actual packets and direct powers, independently
// of the device ratio, block reduction and the C saved SFMT sample.
#[test]
#[ignore = "CUDA full-filling t-J support audit"]
fn lanczos_sector_full_filling_strict_stop_matches_packet_replay() {
    with_runtime(0, |backend| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/guide_809/sector/5/corrected");
        let config = OptConfig {
            nsteps: 1,
            ..Default::default()
        };
        let prepare = |backend: &mut CudaEngine| -> Result<State, String> {
            let model = Model::prepare_physcal(
                &dir.join("namelist.def"),
                &config,
                Some(&dir.join("zqp_opt.dat")),
            )?;
            let mut state = State::prepare_with_derivatives(backend, model, &config, false)?;
            state.resident.delayed_updates = false;
            state.initialize(backend)?;
            Ok(state)
        };
        let mut live = prepare(backend)?;
        let mut replay = prepare(backend)?;
        let cpu = Cpu::new(&live.model, &live.model.parameters);
        let mut cfg = replay.resident.snapshot(backend)?.ele;
        let w = cfg.len() / 4;
        assert_eq!((w, live.warmup, live.interval), (256, 128, 4));
        for n in [live.warmup, live.interval] {
            let words = draw(backend, &mut replay, n * w * 22);
            for step in words.chunks_exact(w * 22) {
                for (row, packet) in cfg
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(step.as_chunks::<22>().0)
                {
                    let mut rng = Packet {
                        words: packet,
                        used: 0,
                    };
                    let mut proposed = *row;
                    if !candidate(5, &mut proposed, &mut rng) {
                        continue;
                    }
                    let ratio = (amplitude(&cpu, &proposed) / amplitude(&cpu, row)).powi(2);
                    let u = rng.genrand_real2();
                    assert!((ratio - u).abs() > 1e-9);
                    if u < ratio {
                        *row = proposed;
                    }
                }
            }
        }
        let mut m = Measurement::prepare(backend, Operators::prepare(&live.model)?, &live, false)?;
        m.run(backend, &mut live)?;
        assert_eq!(live.resident.snapshot(backend)?.ele, cfg);
        assert_eq!(draw(backend, &mut live, 64), draw(backend, &mut replay, 64));
        let mut counts = [0; 16];
        let rows: Vec<_> = cfg
            .as_chunks::<4>()
            .0
            .iter()
            .map(|row| {
                counts[(1 << row[0]) + (1 << row[1])] += 1;
                let ip = amplitude(&cpu, row);
                record_support_sample_real(
                    &[1., power(&cpu, row, 1) / ip, power(&cpu, row, 2) / ip],
                    1.,
                )
                .unwrap()
            })
            .collect();
        // Neither alternating spin pattern occurs in the replay.
        assert_eq!((counts[0b0101], counts[0b1010]), (0, 0));
        let support = analyze_support(&rows, false);
        assert_eq!(support.status, SupportStatus::Mismatch);
        let (powers, sums) = with_raw_exec(backend, "sector.strict", |exec| {
            Ok((
                download::<f64>(exec, &m.lanczos.as_ref().unwrap().powers, 2 * w)?,
                download::<f64>(exec, &m.means, m.output_len)?,
            ))
        })
        .unwrap();
        check_endpoint_powers(&cpu, &cfg, &powers, &sums[m.lanczos_offset..], "full t-J");
        let err = m.result(backend, &live).expect_err("strict support stop");
        assert!(err.contains("support mismatch"), "{err}");
        Ok(())
    })
    .unwrap();
}
