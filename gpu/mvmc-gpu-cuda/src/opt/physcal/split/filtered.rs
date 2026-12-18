//! Global support ordinals must skip zero weights across both walker ranges.
use super::*;
use crate::opt::{
    complex_tests::Cpu as ComplexCpu,
    dh_tests::Cpu,
    physcal::{
        lanczos_tests::{complex_dh, power},
        projected_tests::upload_saved_samples,
    },
    tests::close,
};
use std::fs;

const WALKERS: usize = 17;
const WINDOWS: usize = 7;
type Table = [[f64; WALKERS]; WINDOWS];
const LABELS: [[i32; 4]; 5] = [
    [0, 1, 2, 3],
    [0, 2, 1, 2],
    [0, 2, 1, 3],
    [1, 3, 0, 2],
    [2, 3, 0, 1],
];

fn weights(empty_rank: Option<usize>) -> Table {
    std::array::from_fn(|window| {
        std::array::from_fn(|w| {
            let rank = usize::from(w >= WALKERS / 2);
            if empty_rank == Some(rank) || window == 3 || (window + w).is_multiple_of(5) {
                0.
            } else {
                [0.125, 0.5, 1., 2., 4.][(3 * w + window) % 5]
            }
        })
    })
}

fn injected(
    engine: &mut CudaEngine,
    worker: &Worker,
    weights: &Table,
    fresh: &[f64],
    endpoint: DeviceExchange,
) -> Vec<f64> {
    // Finite log differences produce both up- and down-weighting. A saved
    // log of 1000 forces exp(measured - saved) to underflow to zero.
    let logs: Table = weights.map(|row| {
        std::array::from_fn(|w| {
            if row[w] == 0. {
                1000.
            } else {
                fresh[w] - 0.5 * row[w].ln()
            }
        })
    });
    with_raw_exec(engine, "split.filtered", |exec| {
        let ptr = exec.ptr(&worker.live.resident.sampler.logip)?;
        for (window, row) in logs.iter().enumerate() {
            // SAFETY: one FP64 log per walker, valid through the download.
            unsafe { exec.upload(ptr, row)? };
            worker.shard.enqueue(exec, &worker.live, window)?;
        }
        worker.shard.pool_support(exec, endpoint)?;
        worker.shard.download(exec)
    })
    .unwrap()
}

fn endpoints(model: &Model) -> [[Complex64; 2]; 5] {
    if model.complex {
        let cpu = ComplexCpu::new(model, &model.parameters);
        LABELS.map(|[a, b, c, d]| {
            let h = |n| complex_dh::power(&cpu.data, &cpu.state, [a, b, c + 4, d + 4], n);
            [h(1) / h(0), h(2) / h(0)]
        })
    } else {
        let cpu = Cpu::new(model, &model.parameters);
        LABELS.map(|row| {
            let h = |n| power(&cpu, &row, n);
            [(h(1) / h(0)).into(), (h(2) / h(0)).into()]
        })
    }
}

fn check_bin(model: &Model, values: &[f64], weights: &Table) {
    let h = endpoints(model);
    let rows: Vec<_> = weights
        .iter()
        .flat_map(|window| window.iter().copied().enumerate())
        .filter(|&(_, x)| x > 0.)
        .collect();
    let blocks = rows.len() / 8;
    assert!((4..=16).contains(&blocks));
    let mut q = [Complex64::ZERO; 16];
    let mut expected = vec![
        0.;
        lanczos::OUTPUT
            + lanczos::WEIGHTED_OUTPUT
            + usize::from(model.complex) * lanczos::COMPLEX_OUTPUT
    ];
    let extra = lanczos::OUTPUT;
    let imag = extra + lanczos::WEIGHTED_OUTPUT;
    expected[extra + 8] = rows.len() as f64;
    for (k, &(w, weight)) in rows.iter().enumerate() {
        let [h1, h2] = h[w % h.len()];
        mvmc_core::lanczos::accumulate_lanczos_qqqq(&mut q, weight, h1, h2, model.complex).unwrap();
        let b = k * blocks / rows.len();
        expected[16 + 2 * b] += weight * h2.re;
        expected[17 + 2 * b] += weight * h1.norm_sqr();
        expected[extra + 9] += weight;
        expected[extra + 10] += weight * weight;
        expected[extra + 11 + b] += weight;
        if model.complex {
            expected[imag] += weight * h2.im;
            expected[imag + 1 + b] += weight * h2.im;
        }
    }
    expected[..16].copy_from_slice(&q.map(|z| z.re));
    let offset = Operators::prepare(model).unwrap().rows() * model.lanes();
    close(
        "filtered bin Wc",
        &values[offset + 1..offset + 2],
        &[q[0].re],
        1e-12,
        1e-12,
    );
    // Same four-site two-hop endpoint bound as the unweighted replay.
    close(
        "filtered QQQQ and support",
        &values[offset + 4..],
        &expected,
        5e-11,
        5e-11,
    );
}

#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_lanczos_filtered_support_and_empty_rank() {
    for path in [
        windows::lanczos_input("filtered-real"),
        windows::complex_lanczos_input("filtered-complex"),
    ] {
        let file = path.with_file_name("modpara.def");
        let text = fs::read_to_string(&file)
            .unwrap()
            .replace("NVMCSample 15", "NVMCSample 119");
        fs::write(file, format!("{text}\nreweight 1\n")).unwrap();
        let config = OptConfig {
            walkers: Some(WALKERS),
            nsteps: WINDOWS,
            warmup: Some(0),
            interval: Some(0),
            seed: Some(79),
            ..Default::default()
        };
        let model = Model::prepare_for_execution(
            mvmc_core::ExpertInput::parse_namelist(&path).unwrap(),
            &config,
            true,
            Some(&path.with_file_name("zqp_opt.dat")),
            true,
        )
        .unwrap();
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
        let [root, peer] = partition::devices(&config).unwrap();
        let labels = std::array::from_fn::<_, WALKERS, _>(|w| LABELS[w % LABELS.len()]);
        let mut engine = CudaEngine::open(root).unwrap();
        let mut worker = Worker::new(&mut engine, model.clone(), &config, 0, WALKERS).unwrap();
        upload_saved_samples(&mut engine, &worker.live, labels.as_flattened());
        let fresh = worker.live.resident.snapshot(&mut engine).unwrap().logip;
        for empty in [None, Some(0), Some(1)] {
            let weights = weights(empty);
            let [a, b] = DeviceExchange::pair();
            let (mut values, other) = std::thread::scope(|scope| {
                let remote = scope.spawn(|| {
                    let mut gpu = CudaEngine::open(peer).unwrap();
                    let other = Worker::new(&mut gpu, model.clone(), &config, 1, WALKERS).unwrap();
                    upload_saved_samples(&mut gpu, &other.live, labels.as_flattened());
                    injected(&mut gpu, &other, &weights, &fresh, b)
                });
                let local = injected(&mut engine, &worker, &weights, &fresh, a);
                (local, remote.join().unwrap())
            });
            worker.shard.combine(&mut values, &other).unwrap();
            check_bin(&model, &values, &weights);
        }
    }
}
