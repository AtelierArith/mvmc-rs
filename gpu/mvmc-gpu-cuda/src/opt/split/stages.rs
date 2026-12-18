//! Supplied packets isolate the two partitions from cuRAND and SR feedback.
use super::*;
use crate::opt::{
    complex_tests::download,
    dh_tests::{replay_with, tape, Cpu},
    localspin_tests::assert_local_spins,
    rbm_tests,
    tests::close,
};

mod complex;
mod fsz;
mod one_plane;

struct Products {
    weights: Vec<f64>,
    total: f64,
    o: Vec<f64>,
    e: Vec<f64>,
    gram: Vec<f64>,
    ho: Vec<f64>,
    means: Vec<f64>,
    active: Vec<bool>,
}

struct Trace {
    packets: Vec<u32>,
    labels: Vec<i32>,
    accepted: Vec<i32>,
    next: Vec<u32>,
    parameters: Vec<f64>,
    products: Option<Products>,
    theta: Vec<f64>,
    refreshed: Vec<f64>,
}

fn hidden_fields(engine: &mut CudaEngine, state: &State) -> Vec<f64> {
    if state.model.nneuron == 0 {
        Vec::new()
    } else {
        rbm_tests::device_theta(engine, state)
    }
}

// Target a singly occupied local site on every walker. On path 1 use
// alternate walkers to attempt forbidden hops. Otherwise exchange with a
// singly occupied opposite-spin partner at u=0. Both sectors have ne slots.
fn local_packets(m: &Model, initial: &[i32], words: &mut [u32]) {
    let ne = m.ne;
    for (w, labels) in initial.chunks_exact(2 * ne).enumerate() {
        let i = labels
            .iter()
            .position(|&r| m.localspins[r as usize] == 1)
            .unwrap();
        let spin = i / ne;
        let same = &labels[spin * ne..][..ne];
        let partner = labels[(1 - spin) * ne..][..ne]
            .iter()
            .position(|r| !same.contains(r))
            .unwrap();
        let forbidden = m.data.modpara.nex_update_path == 1 && w % 2 == 0;
        words[5 * w..][..5].copy_from_slice(&[
            (i % ne) as u32,
            (spin as u32) << 31,
            partner as u32,
            if forbidden { u32::MAX } else { 0 },
            0,
        ]);
    }
}

// One up and one down on four sites. Include both an occupied retry
// followed by a legal destination, and an empty destination only beyond
// the C retry cap. Set u=0 at the actual decision word for valid moves.
fn projected_packets(path: i32, initial: &[i32], words: &mut [u32]) -> (Vec<i32>, Vec<i32>) {
    let (start, width) = match path {
        4 => (2, 21),
        5 => (3, 22),
        6 => (1, 20),
        _ => unreachable!(),
    };
    assert_eq!(words.len(), initial.len() / 2 * width);
    let mut labels = initial.to_vec();
    let mut counts = Vec::new();
    for (w, (row, packet)) in labels
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(words.chunks_exact_mut(width))
        .enumerate()
    {
        let spin = w % 2;
        let empty = (0..4).find(|r| !row.contains(r)).unwrap();
        packet.fill(0);
        if path == 5 && w % 3 == 0 {
            packet[2] = (spin as u32) << 31;
            row.swap(0, 1);
            counts.push(1);
            continue;
        }
        if path == 5 {
            packet[0] = u32::MAX;
        }
        if path != 6 {
            packet[start - 1] = (spin as u32) << 31;
        }
        if w % 3 == 1 {
            packet[start..width - 2].fill(row[0] as u32);
            packet[width - 2] = empty as u32;
            counts.push(0);
        } else {
            packet[start] = row[0] as u32;
            packet[start + 1] = empty as u32;
            if path == 6 {
                row.fill(empty);
            } else {
                row[spin] = empty;
            }
            counts.push(1);
        }
    }
    (labels, counts)
}

fn replay(
    model: Model,
    cfg: &OptConfig,
    rank: usize,
    links: Option<Links>,
    supplied: bool,
) -> Trace {
    let walkers = cfg.walkers.unwrap();
    let mut engine = CudaEngine::open(partition::devices(cfg).unwrap()[rank]).unwrap();
    let mut worker = Worker::new(&mut engine, model, cfg, rank, walkers).unwrap();
    let windows = cfg.samples_per_walker;
    let samples = walkers * windows;
    let hops = worker.live.interval;
    let projected = worker.live.model.projected_path;
    let width = worker.live.resident.tape().1;
    let length = samples * hops * width;
    let mut words = tape(length.div_ceil(5), 1);
    words.truncate(length);
    let expected_move = (projected != 0 && supplied && windows == 1).then(|| {
        let initial = worker.live.resident.snapshot(&mut engine).unwrap().ele;
        tests::assert_projected(&worker.live.model, &initial);
        projected_packets(projected, &initial, &mut words)
    });
    let general = worker.live.model.fsz;
    let local = !general && worker.live.model.localspins.contains(&1);
    let initial = ((local || worker.live.model.nrbm > 0) && (supplied || windows == 1))
        .then(|| worker.live.resident.snapshot(&mut engine).unwrap().ele);
    if let Some(before) = initial.as_deref().filter(|_| local) {
        assert_local_spins(&worker.live.model, before);
        if supplied {
            local_packets(&worker.live.model, before, &mut words);
        }
    }
    let mut general_cpu =
        (general && links.is_none()).then(|| fsz::Reference::new(&mut engine, &mut worker.live));
    let mut cpu = (!general && worker.live.model.complex && links.is_none())
        .then(|| complex::Reference::new(&mut engine, &mut worker.live));
    let mut real_cpu =
        (worker.live.model.nq == 1 && !general && !worker.live.model.complex && links.is_none())
            .then(|| one_plane::Reference::new(&mut engine, &mut worker.live));
    let parameters = if let Some(links) = links {
        let (sampling, gather) = worker
            .observe(
                &mut engine,
                links.sampling,
                links.observations,
                0,
                supplied.then_some(words.as_slice()),
            )
            .unwrap();
        if worker.live.model.nq == 1 {
            assert_eq!(sampling, ExchangeMetrics::default());
        } else {
            assert_eq!(sampling.exchanges, (hops * windows) as u64);
        }
        assert_eq!(gather.exchanges, windows as u64);
        Some(links.parameters)
    } else {
        let live = &mut worker.live;
        let detached = tests::detached(&mut engine, live);
        for (window, chunk) in words.chunks_exact(walkers * hops * width).enumerate() {
            if supplied {
                live.resident.advance_with_tape(&mut engine, chunk).unwrap();
            } else {
                live.resident.advance(&mut engine).unwrap();
            }
            if let Some(cpu) = &mut cpu {
                cpu.window(&mut engine, live);
            }
            if let Some(cpu) = &mut real_cpu {
                cpu.window(&mut engine, live);
            }
            if let Some(cpu) = &mut general_cpu {
                cpu.window(&mut engine, live);
            }
            with_raw_exec(&mut engine, "split.baseline.window", |exec| {
                tests::observe_window(exec, live, &detached, window * walkers)
            })
            .unwrap();
        }
        with_raw_exec(&mut engine, "split.baseline", |exec| {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            live.direct_means(exec, &module)
        })
        .unwrap();
        None
    };
    let live = &mut worker.live;
    let labels = live.resident.snapshot(&mut engine).unwrap().ele;
    let accepted = live.resident.accepted(&mut engine).unwrap();
    let packets = if projected != 0 || live.model.complex || general || live.model.nq == 1 {
        if projected != 0 {
            tests::assert_projected(&live.model, &labels);
        }
        if let Some((expected, counts)) = expected_move {
            assert_eq!(labels, expected);
            assert_eq!(accepted, counts);
        }
        // These tiny intervals fit in one tape allocation. Inspect the
        // entire final window, including unused candidate retry words.
        let len = walkers * hops * width;
        let (buffer, _) = live.resident.tape();
        assert!(len * 4 <= buffer.byte_len());
        let last = with_raw_exec(&mut engine, "split.projected.packets", |exec| {
            download::<u32>(exec, buffer, len)
        })
        .unwrap();
        if supplied {
            assert_eq!(last, words[length - len..]);
        }
        last
    } else {
        Vec::new()
    };
    let theta = hidden_fields(&mut engine, live);
    if local {
        assert_local_spins(&live.model, &labels);
    }
    if let Some(initial) = initial {
        // One generated interval leaves its packet intact. For multiple
        // supplied windows the concatenated tape replays the whole chain.
        let packets = if supplied {
            words
        } else {
            with_raw_exec(&mut engine, "split.generated", |exec| {
                download::<u32>(exec, &live.resident.sampler.tape, walkers * hops * 5)
            })
            .unwrap()
        };
        let m = &live.model;
        let mut cpu = Cpu::new(m, &m.parameters);
        if local {
            let (expected, counts, _) = replay_with(
                &mut cpu,
                m,
                &initial,
                &packets,
                walkers,
                hops * windows,
                |cpu, e| cpu.factor(&e.iter().map(|&r| i64::from(r)).collect::<Vec<_>>()),
            );
            assert_eq!(labels, expected);
            if windows == 1 {
                assert_eq!(accepted, counts);
                if supplied {
                    assert_eq!(hops, 1);
                    let n = 2 * m.ne;
                    for (w, (before, after)) in initial
                        .chunks_exact(n)
                        .zip(labels.chunks_exact(n))
                        .enumerate()
                    {
                        if m.data.modpara.nex_update_path == 1 && w % 2 == 0 {
                            assert_eq!(accepted[w], 0);
                            assert_eq!(before, after);
                        } else {
                            assert_eq!(accepted[w], 1);
                            assert!(before
                                .iter()
                                .zip(after)
                                .any(|(&a, &b)| a != b && m.localspins[a as usize] == 1));
                        }
                    }
                }
            }
        } else {
            let expected =
                rbm_tests::replay(&mut cpu, m, &initial, &packets, walkers, hops * windows);
            assert_eq!(labels, expected.cfg);
            if windows == 1 {
                assert_eq!(accepted, expected.accepted);
            } else if supplied {
                assert!(expected.flips > 0, "RBM did not affect any proposal");
            }
            if m.nneuron > 0 {
                rbm_tests::assert_theta_close(
                    "sampled theta",
                    m,
                    &m.parameters[m.nproj..m.nproj + m.nrbm],
                    &theta,
                    &expected.theta,
                    &rbm_tests::accepted_moves(&expected.accepted),
                );
            }
        }
    }
    let np = live.model.sr_dimension();
    let lanes = live.model.lanes();
    let mut products = None;
    if rank == 0 {
        live.tensor_products(&mut engine).unwrap();
        let b = &live.buffers;
        products = Some(
            with_raw_exec(&mut engine, "split.products", |exec| {
                if !live.tenferro_products {
                    live.direct_raw_products(exec)?;
                }
                Ok(Products {
                    weights: if let Some(r) = &b.reweight {
                        download(exec, &r.weights, samples)?
                    } else {
                        Vec::new()
                    },
                    total: if let Some(r) = &b.reweight {
                        download::<f64>(exec, &r.total, 1)?[0]
                    } else {
                        samples as f64
                    },
                    o: download(exec, &b.derivatives, samples * np * lanes)?,
                    e: download(exec, &b.local_energy, samples * lanes)?,
                    gram: download(exec, &b.gram, np * np)?,
                    ho: download(exec, &b.ho, np)?,
                    means: download(exec, &b.mean, np + 1)?,
                    active: Vec::new(),
                })
            })
            .unwrap(),
        );
        if !live.tenferro_products {
            // finish_direct recomputes these same raw products on fallback.
            eprintln!("using raw products because the tenferro contraction is unavailable");
        }
    }
    if let Some(link) = parameters {
        assert_eq!(worker.update(&mut engine, link, 0).unwrap().exchanges, 1);
    } else {
        with_raw_exec(&mut engine, "split.single.solve", |exec| {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            worker.live.finish_direct(exec, &module, 0)
        })
        .unwrap();
    }
    let live = &mut worker.live;
    let (next, parameters, weights) = with_raw_exec(&mut engine, "split.after", |exec| {
        let b = &live.buffers;
        let parameters = download::<f64>(exec, &b.parameters, np)?;
        assert_eq!(download::<i32>(exec, &live.resident.error, 1)?, [0]);
        if let Some(p) = &mut products {
            let x = download::<f64>(exec, &b.rhs, np)?;
            if live.model.data.backflow.is_some() && live.model.n2 > 0 {
                crate::opt::backflow_tests::check_dh_update(
                    "split BackFlow",
                    &live.model,
                    &x,
                    &parameters,
                );
            }
            if let Some(cpu) = &cpu {
                cpu.check(&live.model, p, &x);
            }
            if let Some(cpu) = &real_cpu {
                cpu.check(p);
            }
            if let Some(cpu) = &general_cpu {
                cpu.check(&live.model, p, &x);
            }
            let variance = download::<f64>(exec, &b.variance, np)?;
            let cutoff = download::<f64>(exec, &b.cutoff, 1)?[0];
            let mp = &live.model.data.modpara;
            let n = p.total;
            let cov = |i: usize, j: usize| p.gram[j * np + i] / n - p.means[i] * p.means[j];
            let threshold =
                (0..np).map(|i| cov(i, i).abs()).fold(0., f64::max) * mp.dsr_opt_red_cut;
            for (i, &v) in variance.iter().enumerate() {
                let enabled = live.model.flags[i] != 0;
                let actual = enabled && v > cutoff;
                assert_eq!(actual, enabled && cov(i, i) > threshold);
                p.active.push(actual);
            }
            assert!(p.active.iter().any(|&a| a));
            for i in 0..np {
                if !p.active[i] {
                    assert!(x[i].abs() <= f64::EPSILON);
                    continue;
                }
                let rhs = -2. * mp.dsr_opt_step_dt * (p.ho[i] / n - p.means[np] * p.means[i]);
                let mut residual = -rhs;
                let mut scale = rhs.abs();
                for (j, &value) in x.iter().enumerate() {
                    if p.active[j] {
                        let term =
                            cov(i, j) * value * if i == j { 1. + mp.dsr_opt_sta_del } else { 1. };
                        residual += term;
                        scale += term.abs();
                    }
                }
                // Componentwise backward error for the regularized Cholesky solve.
                assert!(
                    residual.abs() <= 64. * np as f64 * f64::EPSILON * scale.max(1.),
                    "row {i} residual {residual}"
                );
            }
        }
        let mut buf = exec.alloc_bytes(256)?;
        live.resident.rng.fill_u32(exec, &mut buf, 64)?;
        Ok((
            download::<u32>(exec, &buf, 64)?,
            parameters,
            download::<f64>(exec, &live.resident.sampler.weights, live.model.nq * lanes)?,
        ))
    })
    .unwrap();
    let refreshed = hidden_fields(&mut engine, live);
    if let Some(rbm) = &live.resident.rbm {
        let m = &live.model;
        let updated = &parameters[m.nproj..m.nproj + m.nrbm];
        let replica = with_raw_exec(&mut engine, "split.rbm.weights", |exec| {
            download::<f64>(exec, &rbm.weights, m.nrbm)
        })
        .unwrap();
        close("published RBM weights", &replica, updated, 1e-14, 1e-14);
        assert!(
            updated
                .iter()
                .zip(&m.parameters[m.nproj..])
                .any(|(a, b)| (a - b).abs() > 1e-9),
            "first SR step left RBM unchanged"
        );
        if m.nneuron > 0 {
            let mut cpu = Cpu::new(m, &parameters);
            let fresh: Vec<_> = labels
                .chunks_exact(2 * m.ne)
                .flat_map(|row| cpu.evaluate(row).theta)
                .collect();
            rbm_tests::assert_theta_close(
                "post-update MakeRBMCnt",
                m,
                updated,
                &refreshed,
                &fresh,
                &vec![0; walkers],
            );
        }
    }
    if let Some(p) = products.as_ref().filter(|_| local || projected != 0) {
        let m = &live.model;
        let mut cpu = Cpu::new(m, &m.parameters);
        // The final full-plane columns use the live labels before the SR
        // update. Compare the signed planes with fresh CPU factors.
        for (w, row) in labels.chunks_exact(2 * m.ne).enumerate() {
            let sample = samples - walkers + w;
            let e = cpu.evaluate(row);
            close("constrained E", &[p.e[sample]], &[e.energy], 1e-12, 1e-12);
            close(
                "constrained O",
                &p.o[sample * np..][..np],
                &e.derivatives,
                1e-12,
                1e-12,
            );
        }
    }
    if general && live.model.nopt > 0 {
        fsz::check_weights(&mut engine, live, &parameters);
    } else if live.model.nopt > 0 {
        let cpu = crate::opt::dh_tests::Cpu::new(&live.model, &parameters);
        let expected: Vec<_> = cpu
            .data
            .qp_weights
            .as_ref()
            .unwrap()
            .qp_full_weight
            .iter()
            .map(|z| z.re)
            .collect();
        // One real product per plane after the gauge, with signed fixed
        // weights in the fastest dimension (C 1.5 qp.c UpdateQPWeight).
        close(
            "post-gauge QP weights",
            &weights,
            &expected,
            0.,
            f64::EPSILON,
        );
        assert!(weights
            .iter()
            .zip(&live.model.weights)
            .any(|(x, y)| (x - y).abs() > 1e-10));
        if let Some(p) = &products {
            let tail = np - live.model.nopt;
            let opt = &live.model.parameters[tail..];
            for row in p.o.chunks_exact(np) {
                let terms = opt.iter().zip(&row[tail..]).map(|(w, o)| w * o);
                // Three sectors, three fixed translations each. Account
                // for cancellation when summing the sector overlaps.
                let scale = terms.clone().map(f64::abs).sum::<f64>().max(1.);
                assert!((terms.sum::<f64>() - 1.).abs() <= 64. * f64::EPSILON * scale);
            }
            if opt[2] == 0. {
                assert!(live.model.weights[4..].iter().all(|&w| w == 0.));
                for sector in 1..=2 {
                    assert!(p
                        .o
                        .chunks_exact(np)
                        .any(|row| row[tail + sector].abs() > 1e-6));
                }
            }
        }
    }
    Trace {
        packets,
        labels,
        accepted,
        next,
        parameters,
        products,
        theta,
        refreshed,
    }
}

#[test]
#[ignore = "requires two CUDA devices"]
fn two_gpu_opt_supplied_tape_matches_direct_stages() {
    // End a fresh run at each window boundary to inspect the live labels
    // and acceptance counters without a production per-window download.
    for windows in 1..=3 {
        for supplied in [false, true] {
            compare(tests::input("two-gpu-opt-tape", 1, 1), windows, supplied);
        }
    }
}

#[test]
#[ignore = "requires two CUDA devices"]
fn two_gpu_opttrans_weights_and_derivatives() {
    for supplied in [false, true] {
        let path = tests::opttrans_input("two-gpu-opttrans-tape", 1, 1);
        if supplied {
            let file = path.with_file_name("opttrans.def");
            let text = std::fs::read_to_string(&file).unwrap();
            // Rank 1 owns planes 4..9 in the last two sectors. Its
            // partial sum vanishes, but both derivatives are still needed.
            assert!(text.contains("1 -0.75\n2 0.5\n"));
            std::fs::write(file, text.replace("1 -0.75\n2 0.5\n", "1 0\n2 0\n")).unwrap();
        }
        compare(path, 3, supplied);
    }
}

fn compare(path: std::path::PathBuf, windows: usize, supplied: bool) {
    compare_with_initial(path, windows, supplied, InitialDef::None);
}

fn compare_with_initial(
    path: std::path::PathBuf,
    windows: usize,
    supplied: bool,
    initial_def: InitialDef,
) {
    let mut cfg = OptConfig {
        samples_per_walker: windows,
        initial_def,
        warmup: Some(0),
        nsteps: 1,
        ..tests::config()
    };
    let model = Model::prepare(&path, &cfg).unwrap();
    if supplied && windows == 1 && (model.localspins.contains(&1) || model.projected_path != 0) {
        cfg.interval = Some(1);
    }
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    let baseline = replay(model.clone(), &cfg, 0, None, supplied);
    let [a, b] = Links::pair();
    let replica = model.clone();
    let [left, right] = std::thread::scope(|scope| {
        let cfg = &cfg;
        let peer = scope.spawn(move || replay(replica, cfg, 1, Some(b), supplied));
        [
            replay(model, cfg, 0, Some(a), supplied),
            peer.join().unwrap(),
        ]
    });
    assert!(baseline.accepted.iter().any(|&a| a > 0));
    for trace in [&left, &right] {
        assert_eq!(trace.packets, baseline.packets);
        assert_eq!(trace.labels, baseline.labels);
        assert_eq!(trace.accepted, baseline.accepted);
        assert_eq!(trace.next, baseline.next);
        // Identical update order for at most twelve proposals and a fresh
        // bias plus four charge couplings after the first global solve.
        close(
            "theta after proposals",
            &trace.theta,
            &baseline.theta,
            1e-13,
            1e-13,
        );
        close(
            "theta after SR",
            &trace.refreshed,
            &baseline.refreshed,
            1e-12,
            1e-12,
        );
        // Matched full refresh and the same regularized global solve.
        close(
            "parameters",
            &trace.parameters,
            &baseline.parameters,
            1e-12,
            1e-12,
        );
    }
    let (a, b) = (left.products.unwrap(), baseline.products.unwrap());
    assert_eq!(a.active, b.active);
    close("effective weight", &[a.total], &[b.total], 1e-13, 1e-13);
    // Small full refactors and identical order over up to 99 samples.
    for (name, actual, expected) in [
        ("weights", a.weights, b.weights),
        ("O", a.o, b.o),
        ("E", a.e, b.e),
        ("Gram", a.gram, b.gram),
        ("HO", a.ho, b.ho),
        ("means", a.means, b.means),
    ] {
        close(name, &actual, &expected, 1e-13, 1e-13);
    }
}

#[test]
#[ignore = "requires two CUDA devices"]
fn two_gpu_opt_preserves_peer_error_across_windows() {
    sticky(tests::input("two-gpu-opt-sticky", 0, 1));
}

#[test]
#[ignore = "requires two CUDA devices for reweighted packets and direct SR"]
fn two_gpu_reweighted_direct_stages() {
    for supplied in [true, false] {
        for windows in [1, 3] {
            compare(
                tests::reweight_input("two-gpu-weighted-stages", 1, 1),
                windows,
                supplied,
            );
        }
    }
    sticky(tests::reweight_input("two-gpu-weighted-sticky", 1, 1));
}

fn sticky(path: std::path::PathBuf) {
    let cfg = OptConfig {
        samples_per_walker: 3,
        nsteps: 1,
        ..tests::config()
    };
    let model = Model::prepare(&path, &cfg).unwrap();
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    let devices = partition::devices(&cfg).unwrap();
    let run = |rank: usize, links: Links| {
        let mut engine = CudaEngine::open(devices[rank]).unwrap();
        let mut worker =
            Worker::new(&mut engine, model.clone(), &cfg, rank, cfg.walkers.unwrap()).unwrap();
        if rank == 1 {
            with_raw_exec(&mut engine, "split.inject", |exec| {
                // SAFETY: one i32, matching RESIDENT_ENERGY in resident_status.cuh.
                unsafe { exec.upload(exec.ptr(&worker.live.resident.error)?, &[2i32]) }
            })
            .unwrap();
        }
        let (_, metrics) = worker
            .observe(&mut engine, links.sampling, links.observations, 0, None)
            .unwrap();
        assert_eq!(metrics.exchanges, 3);
        let status = with_raw_exec(&mut engine, "split.sticky", |exec| {
            download::<i32>(exec, &worker.live.resident.error, 1)
        })
        .unwrap();
        assert_eq!(status, [2]);
    };
    let [local, remote] = Links::pair();
    std::thread::scope(|scope| {
        let peer = scope.spawn(|| run(1, remote));
        run(0, local);
        peer.join().unwrap();
    });
}

#[test]
#[ignore = "requires two CUDA devices"]
fn two_gpu_dh_direct_stages() {
    for (dh2, dh4) in [(true, false), (false, true), (true, true)] {
        for supplied in [false, true] {
            compare(
                tests::dh_input("two-gpu-dh-stages", 1, 1, dh2, dh4),
                3,
                supplied,
            );
        }
    }
}

#[test]
#[ignore = "requires two CUDA devices for projected packets and direct SR"]
fn two_gpu_projected_direct_stages() {
    for update in 4..=6 {
        for supplied in [true, false] {
            for windows in [1, 3] {
                compare(
                    tests::projected_input("two-gpu-projected-stages", update, 1),
                    windows,
                    supplied,
                );
            }
        }
    }
}

#[test]
#[ignore = "requires two CUDA devices for local-spin proposals and direct SR"]
fn two_gpu_local_spin_direct_stages() {
    for (update, explicit) in [(1, false), (2, false), (2, true)] {
        for supplied in [true, false] {
            for windows in [1, 3] {
                compare(
                    tests::local_input("two-gpu-local-stages", update, 1, explicit),
                    windows,
                    supplied,
                );
            }
        }
    }
}

#[test]
#[ignore = "requires two CUDA devices for real RBM packets and refreshed fields"]
fn two_gpu_rbm_direct_stages() {
    for hidden in [true, false] {
        for supplied in [true, false] {
            for windows in [1, 3] {
                compare(
                    tests::rbm_input("two-gpu-rbm-stages", 1, 1, hidden),
                    windows,
                    supplied,
                );
            }
        }
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for BackFlow direct SR"]
fn two_gpu_backflow_direct_stages() {
    for supplied in [true, false] {
        for (name, restart) in crate::opt::physcal::split::bf_records::CASES {
            let weighted = name.contains("normal_complex") || name.contains("namelist_ap");
            let path = tests::backflow_input("stages", name, restart, weighted);
            let initial = InitialDef::Path(path.with_file_name("zqp_opt.dat"));
            compare_with_initial(path, 3, supplied, initial);
        }
    }
}
