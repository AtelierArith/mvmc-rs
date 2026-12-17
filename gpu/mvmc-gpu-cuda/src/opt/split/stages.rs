//! Supplied packets isolate the two partitions from cuRAND and SR feedback.
use super::*;
use crate::opt::{complex_tests::download, dh_tests::tape, tests::close};

struct Products {
    o: Vec<f64>,
    e: Vec<f64>,
    gram: Vec<f64>,
    ho: Vec<f64>,
    means: Vec<f64>,
    active: Vec<bool>,
}

struct Trace {
    labels: Vec<i32>,
    accepted: Vec<i32>,
    next: Vec<u32>,
    parameters: Vec<f64>,
    products: Option<Products>,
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
    let words = tape(samples, hops);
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
        assert_eq!(sampling.exchanges, (hops * windows) as u64);
        assert_eq!(gather.exchanges, windows as u64);
        Some(links.parameters)
    } else {
        let live = &mut worker.live;
        let detached = tests::detached(&mut engine, live);
        for (window, chunk) in words.chunks_exact(walkers * hops * 5).enumerate() {
            if supplied {
                live.resident.advance_with_tape(&mut engine, chunk).unwrap();
            } else {
                live.resident.advance(&mut engine).unwrap();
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
    let np = live.model.np;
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
                    o: download(exec, &b.derivatives, samples * np)?,
                    e: download(exec, &b.local_energy, samples)?,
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
        assert_eq!(download::<i32>(exec, &live.resident.error, 1)?, [0]);
        if let Some(p) = &mut products {
            let x = download::<f64>(exec, &b.rhs, np)?;
            let variance = download::<f64>(exec, &b.variance, np)?;
            let cutoff = download::<f64>(exec, &b.cutoff, 1)?[0];
            let mp = &live.model.data.modpara;
            let n = samples as f64;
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
            download::<f64>(exec, &b.parameters, np)?,
            download::<f64>(exec, &live.resident.sampler.weights, live.model.nq)?,
        ))
    })
    .unwrap();
    if live.model.nopt > 0 {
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
        labels,
        accepted,
        next,
        parameters,
        products,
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
    let cfg = OptConfig {
        samples_per_walker: windows,
        warmup: Some(0),
        nsteps: 1,
        ..tests::config()
    };
    let model = Model::prepare(&path, &cfg).unwrap();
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
        assert_eq!(trace.labels, baseline.labels);
        assert_eq!(trace.accepted, baseline.accepted);
        assert_eq!(trace.next, baseline.next);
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
    // Two-electron full refactors and identical order over up to 99 samples.
    for (name, actual, expected) in [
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
    let path = tests::input("two-gpu-opt-sticky", 0, 1);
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
