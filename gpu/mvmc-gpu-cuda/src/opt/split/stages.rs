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

fn replay(model: Model, cfg: &OptConfig, rank: usize, links: Option<Links>) -> Trace {
    let walkers = cfg.walkers.unwrap();
    let mut engine = CudaEngine::open(partition::devices(cfg).unwrap()[rank]).unwrap();
    let mut worker = Worker::new(&mut engine, model, cfg, rank, walkers).unwrap();
    let words = tape(walkers, worker.live.interval);
    let parameters = if let Some(links) = links {
        let (sampling, gather) = worker
            .observe(
                &mut engine,
                links.sampling,
                links.observations,
                0,
                Some(&words),
            )
            .unwrap();
        assert_eq!(sampling.exchanges, worker.live.interval as u64);
        assert_eq!(gather.exchanges, 1);
        Some(links.parameters)
    } else {
        let live = &mut worker.live;
        live.resident
            .advance_with_tape(&mut engine, &words)
            .unwrap();
        with_raw_exec(&mut engine, "split.baseline", |exec| {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            live.rebuild_all(exec, &module)?;
            live.observe(exec, &module)?;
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
                    o: download(exec, &b.derivatives, walkers * np)?,
                    e: download(exec, &b.local_energy, walkers)?,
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
    let (next, parameters) = with_raw_exec(&mut engine, "split.after", |exec| {
        let b = &live.buffers;
        assert_eq!(download::<i32>(exec, &live.resident.error, 1)?, [0]);
        if let Some(p) = &mut products {
            let x = download::<f64>(exec, &b.rhs, np)?;
            let variance = download::<f64>(exec, &b.variance, np)?;
            let cutoff = download::<f64>(exec, &b.cutoff, 1)?[0];
            let mp = &live.model.data.modpara;
            let n = walkers as f64;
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
        ))
    })
    .unwrap();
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
    let path = tests::input("two-gpu-opt-tape", 1, 1);
    let cfg = OptConfig {
        warmup: Some(0),
        nsteps: 1,
        ..tests::config()
    };
    let model = Model::prepare(&path, &cfg).unwrap();
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    let baseline = replay(model.clone(), &cfg, 0, None);
    let [a, b] = Links::pair();
    let replica = model.clone();
    let [left, right] = std::thread::scope(|scope| {
        let cfg = &cfg;
        let peer = scope.spawn(move || replay(replica, cfg, 1, Some(b)));
        [replay(model, cfg, 0, Some(a)), peer.join().unwrap()]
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
    // Two-electron full refactors and identical order over 33 samples.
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
