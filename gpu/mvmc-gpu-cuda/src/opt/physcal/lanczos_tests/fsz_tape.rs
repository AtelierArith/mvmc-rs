//! FSZ proposals with explicit spin-orbital labels and independent absolute
//! endpoint evaluation, including paths through a zero of the trial state.
use super::*;
use crate::opt::fsz_tests as reference;

struct Exact(reference::Cpu);

impl Exact {
    // One unit-weight plane, four electrons. The explicit Pfaffian expansion
    // keeps electron slots in order, so no extra permutation sign is needed.
    fn pf(&self, row: &[i32]) -> f64 {
        let m = |i: usize, j: usize| {
            self.0
                .state
                .slater_matrix
                .slater_elm_real
                .get(0, row[i] as usize, row[j] as usize)
        };
        m(0, 1) * m(2, 3) - m(0, 2) * m(1, 3) + m(0, 3) * m(1, 2)
    }

    fn power(&self, row: &[i32], order: usize) -> f64 {
        if order == 0 {
            return self.pf(row);
        }
        let data = &self.0.data;
        let (_, _, _, num) = reference::arrays(row, 4);
        let diagonal = mvmc_core::observables::calculate_hamiltonian_diagonal(&num, data).re;
        let mut sum = diagonal * self.power(row, order - 1);
        for t in &data.transfer_terms {
            let from = t.site2 as i32 + 4 * i32::from(t.spin2.as_code());
            let to = t.site1 as i32 + 4 * i32::from(t.spin1.as_code());
            let Some(slot) = row.iter().position(|&site| site == from) else {
                continue;
            };
            if from != to && row.contains(&to) {
                continue;
            }
            let mut next: [i32; 4] = row.try_into().unwrap();
            next[slot] = to;
            sum -= t.value.re * self.power(&next, order - 1);
        }
        sum
    }
}

impl reference::FszOverlap for Exact {
    fn data(&self) -> &mvmc_core::ExpertModeData {
        &self.0.data
    }
    fn log_overlap(&mut self, cfg: &[i32]) -> (f64, bool) {
        let p = self.pf(cfg);
        ((p.abs() + 1e-100).ln(), p.is_finite() && p != 0.)
    }
}

fn words(backend: &mut CudaEngine, state: &mut State, n: usize) -> Vec<u32> {
    with_raw_exec(backend, "ls.fsz.rng", |exec| {
        let mut buffer = exec.alloc_bytes(4 * n)?;
        state.resident.rng.fill_u32(exec, &mut buffer, n)?;
        download(exec, &buffer, n)
    })
    .unwrap()
}

#[test]
#[ignore = "requires CUDA for FSZ first-step replay and endpoint powers"]
fn lanczos_fsz_tape_and_full_endpoints() {
    const W: usize = 16;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/fsz_lanczos_809");
    with_runtime(0, |backend| {
        for (case, free) in [("fixed", false), ("free", true)] {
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
                    &root.join(format!("namelist_real_{case}.def")),
                    &config,
                    Some(&root.join("initial_real.dat")),
                )?;
                assert!(model.fsz && !model.complex && !model.repair.enabled);
                assert_eq!(
                    (model.spin_free, model.ns, model.ne, model.nq, model.nproj),
                    (free, 4, 2, 1, 0)
                );
                assert_eq!(
                    model.data.transfer_terms.iter().any(|t| t.spin1 != t.spin2),
                    free
                );
                let mut state = State::prepare_with_derivatives(backend, model, &config, false)?;
                state.resident.delayed_updates = false;
                state.initialize(backend)?;
                Ok(state)
            };
            let mut replay = prepare(backend)?;
            let mut live = prepare(backend)?;
            let mut cpu = Exact(reference::Cpu::new(&replay.model, &replay.model.parameters));
            let mut cfg = replay.resident.snapshot(backend)?.ele;
            assert_eq!(cfg, live.resident.snapshot(backend)?.ele);
            let mut spin_moves = 0;
            for step in 0..16 {
                // One stream draws explicitly and replays the packet, the
                // other consumes it internally including rejected moves.
                let tape = words(backend, &mut replay, 5 * W);
                let expected = reference::replay(&mut cpu, &replay.model, &cfg, &tape, W, 1);
                assert!(
                    expected.margin > 1e-9,
                    "{case} step {step} margin {}",
                    expected.margin
                );
                spin_moves += expected.spin_moves;
                replay.resident.advance_with_tape(backend, &tape)?;
                live.resident.advance(backend)?;
                for state in [&mut replay, &mut live] {
                    let sample = state.resident.snapshot(backend)?;
                    assert_eq!(sample.ele, expected.cfg, "{case} step {step}");
                    assert_eq!(
                        state.resident.accepted(backend)?,
                        expected.accepted,
                        "{case} step {step}"
                    );
                }
                cfg = expected.cfg;
            }
            assert_eq!(spin_moves > 0, free);
            assert_eq!(
                words(backend, &mut replay, 64),
                words(backend, &mut live, 64)
            );

            let ops = Operators::prepare(&replay.model)?;
            let mut m = Measurement::prepare(backend, ops, &replay, false)?;
            let ls = m.lanczos.as_mut().unwrap();
            ls.tile = ls.tile.min(53);
            let before = raw_exec_counters();
            with_raw_exec(backend, "ls.fsz.observe", |exec| {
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
            let powers = with_raw_exec(backend, "ls.fsz.powers", |exec| {
                download::<f64>(exec, &m.lanczos.as_ref().unwrap().powers, 2 * W)
            })
            .unwrap();
            for (walker, row) in cfg.as_chunks::<4>().0.iter().enumerate() {
                let ip = cpu.pf(row);
                for k in 1..=2 {
                    let actual = powers[(k - 1) * W + walker];
                    let expected = cpu.power(row, k) / ip;
                    // Same bound as the canonical Laplace endpoint test.
                    // Up to 20² two-hop paths and a single four-slot plane.
                    assert!(
                        (actual - expected).abs() <= 2e-11 * expected.abs().max(1.),
                        "{case} {row:?} H^{k}: {actual} vs {expected}"
                    );
                }
            }
        }
        Ok(())
    })
    .unwrap();
}
