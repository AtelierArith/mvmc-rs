//! Nonuniform sampling weights through the real split direct SR gather.
use super::*;
use crate::opt::{complex_tests::download, dh_tests::Cpu, tests::close};

struct Samples {
    labels: Vec<i32>,
    logs: Vec<f64>,
    weights: Vec<f64>,
    columns: Vec<f64>,
}

fn samples(model: &Model, walkers: usize, empty: bool) -> Samples {
    assert_eq!((model.ns, model.ne), (4, 1));
    let mut cpu = Cpu::new(model, &model.parameters);
    let mut labels = Vec::new();
    let mut logs = Vec::new();
    let mut weights = Vec::new();
    let mut columns = Vec::new();
    let root = partition_range(walkers, 2, 0);
    for window in 0..3 {
        for w in 0..walkers {
            // First only rank 1 contributes, then neither, then only rank 0.
            // Different denominators distinguish a global sum from an average
            // of locally normalized means. Include all 16 configurations.
            let slot = (w + 3 * window) % 16;
            let row = [(slot % 4) as i32, (slot / 4) as i32];
            let e = cpu.evaluate(&row);
            let weight = if empty || window == 1 || root.contains(&w) != (window == 2) {
                0.
            } else {
                0.5 + (1 + w + 4 * window) as f64 / 16.
            };
            // A finite saved log far above the measured amplitude makes
            // exp(measured - saved) underflow without a NaN or a failed plane.
            let log = if weight == 0. {
                512.
            } else {
                e.ip.abs().ln() - 0.5 * weight.ln()
            };
            labels.extend(row);
            logs.push(log);
            weights.push(weight);
            let root_weight = weight.sqrt();
            columns.push(root_weight);
            columns.extend(e.derivatives.into_iter().map(|d| root_weight * d));
            columns.push(root_weight * e.energy);
        }
    }
    Samples {
        labels,
        logs,
        weights,
        columns,
    }
}

pub(super) fn gather(
    engine: &mut CudaEngine,
    worker: &mut Worker,
    endpoint: DeviceExchange,
    labels: &[i32],
    logs: &[f64],
    weights: &[f64],
) {
    with_raw_exec(engine, "split.weighted.gather", |exec| {
        let live = &worker.live;
        let s = &live.resident.sampler;
        let walkers = s.geom.walkers;
        let mut link = worker.shard.bind(exec, endpoint)?;
        for (window, (labels, logs)) in labels
            .chunks_exact(2 * walkers)
            .zip(logs.chunks_exact(walkers))
            .enumerate()
        {
            // SAFETY: one initialized pair and one FP64 log per walker.
            // The test keeps both input slices alive through this scope.
            unsafe {
                exec.upload(exec.ptr(&s.ele)?, labels)?;
                exec.upload(exec.ptr(&s.logip)?, logs)?;
            }
            worker
                .shard
                .gather(exec, live, &mut link, window * walkers)?;
        }
        assert_eq!(link.metrics().exchanges, 3);
        link.finish()?;
        let error = download::<i32>(exec, &live.resident.error, 1)?;
        assert_eq!(error, [0], "premature zero-weight error");
        if worker.rank == 0 {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            live.finish_all_weights(exec, &module, true)?;
            let weighted = live.buffers.reweight.as_ref().unwrap();
            let actual = download::<f64>(exec, &weighted.weights, live.samples)?;
            let total = download::<f64>(exec, &weighted.total, 1)?;
            // Reconstructing weights requires a fresh signed overlap, log
            // and exponential. Bound their rounding independently of SR.
            close("effective weights", &actual, weights, 1e-13, 1e-13);
            let sum = weights.iter().sum::<f64>();
            close("total weight", &total, &[sum], 1e-13, 1e-13);
            let status = download::<i32>(exec, &live.resident.error, 1)?[0];
            if sum == 0. {
                assert_eq!(
                    ResidentFailure::from_status(status),
                    Some(ResidentFailure::Energy)
                );
            } else {
                assert_eq!(status, 0);
                live.capture_energy(exec, &module, 0)?;
                live.direct_means(exec, &module)?;
            }
        }
        Ok(())
    })
    .unwrap();
}

fn compare_products(engine: &mut CudaEngine, live: &mut State, rows: &Samples) -> Vec<f64> {
    let np = live.model.np;
    let width = np + 2;
    let mut gram = vec![0.; width * width];
    mvmc_core::sr::tenferro::TenferroSr::new()
        .gram_real(&rows.columns, width, live.samples, &mut gram)
        .unwrap();
    let total = rows.weights.iter().sum::<f64>();
    let means: Vec<_> = gram[1..width].iter().map(|v| v / total).collect();
    let ho = &gram[(width - 1) * width + 1..width * width - 1];
    let oo: Vec<_> = gram
        .chunks_exact(width)
        .skip(1)
        .take(np)
        .flat_map(|column| column[1..=np].iter().copied())
        .collect();
    live.tensor_products(engine).unwrap();
    with_raw_exec(engine, "split.weighted.products", |exec| {
        if !live.tenferro_products {
            live.direct_raw_products(exec)?;
        }
        let b = &live.buffers;
        // Same fresh three-plane factors, followed by sqrt(w) and 99-term
        // reductions with different CPU and CUDA summation orders.
        for (name, buffer, expected) in [
            ("means", &b.mean, means.as_slice()),
            ("HO", &b.ho, ho),
            ("OO", &b.gram, oo.as_slice()),
        ] {
            let actual = download::<f64>(exec, buffer, expected.len())?;
            close(name, &actual, expected, 1e-12, 1e-12);
        }
        let o = download::<f64>(exec, &b.derivatives, np * live.samples)?;
        let energy = download::<f64>(exec, &b.local_energy, live.samples)?;
        for (i, row) in rows.columns.chunks_exact(width).enumerate() {
            close("scaled O", &o[i * np..][..np], &row[1..=np], 1e-12, 1e-12);
            close("scaled E", &energy[i..=i], &row[np + 1..], 1e-12, 1e-12);
        }
        Ok(())
    })
    .unwrap();
    gram
}

#[test]
#[ignore = "requires two matching CUDA devices for synthetic weighted SR"]
fn two_gpu_reweighted_global_normalization() {
    let path = tests::reweight_input("opt-reweighted-synthetic", 1, 1);
    let cfg = OptConfig {
        nsteps: 1,
        samples_per_walker: 3,
        ..tests::config()
    };
    let walkers = cfg.walkers.unwrap();
    let mut model = Model::prepare(&path, &cfg).unwrap();
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    model.restart_steps = 1;
    let devices = partition::devices(&cfg).unwrap();
    for empty in [false, true] {
        let rows = samples(&model, walkers, empty);
        let run = |rank: usize, links: Links| {
            let mut engine = CudaEngine::open(devices[rank]).unwrap();
            let mut worker = Worker::new(&mut engine, model.clone(), &cfg, rank, walkers).unwrap();
            gather(
                &mut engine,
                &mut worker,
                links.observations,
                &rows.labels,
                &rows.logs,
                &rows.weights,
            );
            if empty {
                return None;
            }
            let gram = (rank == 0).then(|| compare_products(&mut engine, &mut worker.live, &rows));
            worker.update(&mut engine, links.parameters, 0).unwrap();
            let parameters = with_raw_exec(&mut engine, "split.weighted.parameters", |exec| {
                download::<f64>(exec, &worker.live.buffers.parameters, model.np)
            })
            .unwrap();
            if let Some(gram) = gram {
                let mut cpu = Cpu::new(&model, &model.parameters);
                let expected =
                    tests::cpu_update(&mut cpu, model.np, gram, rows.weights.iter().sum());
                let result = worker.live.result(&mut engine).unwrap();
                let restart = result.restart.unwrap();
                close(
                    "weighted E and E²",
                    &[result.energies[0], restart.final_energy_squared],
                    &[expected.energy.re, expected.energy_squared.re],
                    1e-12,
                    1e-12,
                );
                let updated: Vec<_> = expected.parameters.iter().map(|x| x.re).collect();
                // Same centered and regularized solve bound as cpu_step.
                close(
                    "weighted post-gauge SR",
                    &parameters,
                    &updated,
                    5e-11,
                    5e-11,
                );
            }
            Some(parameters)
        };
        let [a, b] = Links::pair();
        std::thread::scope(|scope| {
            let peer = scope.spawn(|| run(1, b));
            let root = run(0, a);
            let replica = peer.join().unwrap();
            if !empty {
                close(
                    "weighted broadcast",
                    &replica.unwrap(),
                    &root.unwrap(),
                    1e-12,
                    1e-12,
                );
            }
        });
    }
}
