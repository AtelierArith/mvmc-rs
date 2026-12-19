//! Exchange-only complex spin chain, with an independent four-site endpoint expansion.
use super::*;
use crate::opt::complex_tests::{complex, replay, Cpu as ComplexCpu};

// Expand on the ket with fixed electron labels. The two spin-conserving
// pairs on a bond move the up and down electrons into each other's sites.
// Only the endpoints contribute an amplitude, so intermediate nodes are legal.
fn endpoint(cpu: &ComplexCpu, cfg: [i32; 4], order: usize) -> Complex64 {
    if order == 0 {
        // This fixture has one identity sector and no projection factors.
        // For up, up, down, down the Pfaffian is -det(up/down pairing).
        let pair = |i: i32, j: i32| {
            cpu.state
                .slater_matrix
                .slater_elm
                .get(0, i as usize, 4 + j as usize)
        };
        let [a, b, c, d] = cfg;
        return pair(a, d) * pair(b, c) - pair(a, c) * pair(b, d);
    }
    let (_, _, num) = arrays(&cfg, 4, 2);
    let diagonal = mvmc_core::observables::calculate_hamiltonian_diagonal(&num, &cpu.data);
    let mut value = diagonal * endpoint(cpu, cfg, order - 1);
    for bond in &cpu.data.exchange_terms {
        let i = cfg
            .iter()
            .position(|&r| i64::from(r) == bond.site1)
            .unwrap();
        let j = cfg
            .iter()
            .position(|&r| i64::from(r) == bond.site2)
            .unwrap();
        if i / 2 != j / 2 {
            let mut moved = cfg;
            moved.swap(i, j);
            value += bond.value * endpoint(cpu, moved, order - 1);
        }
    }
    value
}

#[test]
#[ignore = "requires CUDA for complex second-step exchange"]
fn lanczos_second_spin_complex_replays_exchange_packets_and_endpoint_powers() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/lanczos2_809/spin_complex/namelist.def");
    const W: usize = 32;
    with_runtime(0, |backend| {
        let (mut live, mut measurement) = corrected::prepare(backend, &path, "zqp_opt.dat", W, 1)?;
        let (mut source, _) = corrected::prepare(backend, &path, "zqp_opt.dat", W, 1)?;
        assert!(live.model.complex);
        assert_eq!((live.model.nq, live.model.nproj), (1, 0));
        assert_eq!(live.model.localspins, vec![1; 4]);
        let mut cpu = ComplexCpu::new(&live.model, &live.model.parameters);
        let mut plain = ComplexCpu::real_weights(&live.model, &live.model.parameters);
        let mut cfg = source.resident.snapshot(backend)?.ele;
        for hops in [live.warmup, live.interval] {
            let tape = sector_tape::draw(backend, &mut source, W * hops * 5);
            let replayed = replay(&mut cpu, &mut plain, &live.model, &cfg, &tape, W, hops);
            assert!(replayed.margin > 1e-10);
            assert!(replayed.accepted.iter().any(|&n| n > 0));
            with_raw_exec(backend, "ls2.spin.packet", |exec| {
                live.resident.enqueue_random(exec, hops)
            })
            .unwrap();
            assert_eq!(live.resident.snapshot(backend)?.ele, replayed.cfg);
            assert_eq!(live.resident.accepted(backend)?, replayed.accepted);
            cfg = replayed.cfg;
        }
        measurement.lanczos.as_mut().unwrap().tile = 37;
        let before = raw_exec_counters();
        with_raw_exec(backend, "ls2.spin.measure", |exec| {
            measurement.observe(exec, &live, 0)
        })
        .unwrap();
        corrected::resident_only(raw_exec_counters() - before);
        assert_eq!(
            sector_tape::draw(backend, &mut live, 64),
            sector_tape::draw(backend, &mut source, 64)
        );
        let powers = complex(
            &with_raw_exec(backend, "ls2.spin.powers", |exec| {
                download::<f64>(exec, &measurement.lanczos.as_ref().unwrap().powers, 6 * W)
            })
            .unwrap(),
        );
        for (w, row) in cfg.as_chunks::<4>().0.iter().enumerate() {
            let mut sites = *row;
            sites.sort_unstable();
            assert_eq!(sites, [0, 1, 2, 3]);
            let ip = endpoint(&cpu, *row, 0);
            for k in 1..=3 {
                // Real exchange and Hund coefficients. Conjugate the
                // endpoint ratio once as in C GreenFuncN, including H³.
                let expected = (endpoint(&cpu, *row, k) / ip).conj();
                let got = powers[3 * w + (k - 1)];
                // Same four-site contraction budget as the real replay.
                assert!(
                    (got - expected).norm() <= 2e-11 * expected.norm().max(1.),
                    "walker {w} H^{k}: {got} vs {expected}"
                );
            }
        }
        assert!(powers
            .as_chunks::<3>()
            .0
            .iter()
            .any(|h| h[2].im.abs() > 1e-5));
        Ok(())
    })
    .unwrap();
}
