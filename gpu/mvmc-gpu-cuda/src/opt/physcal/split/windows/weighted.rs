//! C vmccal.c normalizes once, after both the sample and rank sums.
use super::*;
use crate::opt::physcal::projected_tests::upload_saved_samples;
use mvmc_core::state::VmcOptimizationState;

fn fixture(tag: &str) -> PathBuf {
    let path = input(tag, false);
    add_twist(&path);
    let controls = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&controls).unwrap();
    fs::write(controls, format!("{text}\nreweight 1\n")).unwrap();
    path
}

// Projection factors are identical on the saved labels, so only the
// difference between fresh and sampled log overlaps enters this ratio.
pub(super) fn sample_weights(cpu: &mut Cpu, snapshot: &IntervalResults) -> [f64; WALKERS] {
    let labels = snapshot.ele.as_chunks::<4>().0;
    std::array::from_fn(|w| {
        let ip = cpu.factor(&labels[w].map(i64::from));
        (2. * (ip.abs().ln() - snapshot.logip[w])).exp()
    })
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_reweight_trajectory_and_indexed_bins() {
    let plain = input("split-weight-baseline", false);
    add_twist(&plain);
    let path = fixture("split-weight-bins");
    for supplied in [true, false] {
        let (original, words) = compare_bins(&plain, false, supplied, false);
        let (bins, next) = compare_bins(&path, false, supplied, false);
        assert_eq!(words, next);
        for (base, weighted) in original.iter().zip(&bins) {
            assert_eq!(base.snapshot.ele, weighted.snapshot.ele);
            assert_eq!(base.snapshot.aw, weighted.snapshot.aw);
            assert_eq!(base.accepts, weighted.accepts);
            let wc = weighted.values[weighted.values.len() - 7];
            assert!(wc.is_finite() && wc > 0.);
        }
        if !supplied {
            check_records(&path, &[], false, Some(&bins));
        }
    }
    for file in [plain, path] {
        fs::remove_dir_all(file.parent().unwrap()).unwrap();
    }
}

const LABELS: [[i32; 4]; WALKERS] = [
    [0, 1, 2, 3],
    [0, 2, 1, 2],
    [0, 2, 1, 3],
    [1, 3, 0, 2],
    [2, 3, 0, 1],
];
type Weights = [[f64; WALKERS]; WINDOWS];

// Rank 0 owns walkers 0 and 1. Bin 0 has a zero-weight middle window and
// unequal totals on both ranks. Bin 1 has a completely empty rank. In bin 2
// the entire ensemble vanishes, so no indexed files may be written.
const BINS: [Weights; 3] = [
    [
        [0., 0., 0.25, 1., 2.],
        [0.; WALKERS],
        [0.125, 4., 0., 0., 0.],
    ],
    [
        [0., 0., 0., 0.5, 1.],
        [0., 0., 2., 0., 0.],
        [0., 0., 1., 1., 0.],
    ],
    [[0.; WALKERS]; WINDOWS],
];

fn saved_logs(cpu: &mut Cpu, weights: &Weights) -> Weights {
    let fresh = LABELS.map(|row| cpu.factor(&row.map(i64::from)).abs().ln());
    weights.map(|window| {
        std::array::from_fn(|w| {
            // A finite sampled log keeps the input valid while exp(-2000) underflows.
            if window[w] == 0. {
                1000.
            } else {
                fresh[w] - 0.5 * window[w].ln()
            }
        })
    })
}

fn injected(
    engine: &mut CudaEngine,
    worker: &Worker,
    logs: &Weights,
    single: Option<&Measurement>,
) -> Vec<f64> {
    with_raw_exec(engine, "test.split.reweight", |exec| {
        let live = &worker.live;
        let cache = &live.resident.sampler.logip;
        if let Some(m) = single {
            // SAFETY: clear the entire packed single-device bin.
            unsafe { exec.zero_bytes(exec.ptr(&m.means)?, m.means.byte_len())? };
        }
        for (window, row) in logs.iter().enumerate() {
            // SAFETY: one FP64 log per walker. All rows remain live through
            // the synchronizing scope. A scheduled refresh can replace them.
            unsafe { exec.upload(exec.ptr(cache)?, row)? };
            if let Some(m) = single {
                m.observe(exec, live, window)?;
            } else {
                worker.shard.enqueue(exec, live, window)?;
            }
        }
        if let Some(m) = single {
            let mut result = vec![0.; m.output_len];
            m.download_measurement(exec, live, &mut result)?;
            Ok(result)
        } else {
            worker.shard.download(exec)
        }
    })
    .unwrap()
}

fn expected(cpu: &mut Cpu, rows: usize, weights: &Weights) -> Vec<f64> {
    let mut result = vec![0.; rows + 4];
    let mut twist = [0.; 4];
    for window in weights {
        accumulate_cpu(cpu, LABELS.as_flattened(), window, &mut result[..=rows]);
        result[rows + 1] += window.iter().sum::<f64>();
        // Sz and Sz² vanish for the fixed two-up, two-down population.
        accumulate_twist(LABELS.as_flattened(), window, &mut twist);
    }
    result.extend(twist);
    result
}

fn check_injected(path: &Path, refresh: bool) {
    let config = OptConfig {
        walkers: Some(WALKERS),
        nsteps: WINDOWS,
        warmup: Some(0),
        interval: Some(0),
        seed: Some(79),
        ..Default::default()
    };
    let restart = path.with_file_name("zqp_opt.dat");
    let model = Model::prepare_physcal(path, &config, Some(&restart)).unwrap();
    assert_eq!(Measurement::refresh_real(&model), refresh);
    let mut cpu = Cpu::new(&model, &model.parameters);
    let logs = BINS.map(|weights| saved_logs(&mut cpu, &weights));
    let [root, peer] = partition::devices(&config).unwrap();
    let mut engine = CudaEngine::open(root).unwrap();
    let mut worker = Worker::new(&mut engine, model.clone(), &config, 0, WALKERS).unwrap();
    upload_saved_samples(&mut engine, &worker.live, LABELS.as_flattened());
    let single = Measurement::prepare_output(
        &mut engine,
        Operators::prepare(&model).unwrap(),
        &worker.live,
        Output::IndexedBin,
    )
    .unwrap();
    let rows = single.operators.rows();
    let others = std::thread::spawn(move || {
        let mut gpu = CudaEngine::open(peer).unwrap();
        let worker = Worker::new(&mut gpu, model, &config, 1, WALKERS).unwrap();
        upload_saved_samples(&mut gpu, &worker.live, LABELS.as_flattened());
        logs.each_ref()
            .map(|log| injected(&mut gpu, &worker, log, None))
    })
    .join()
    .unwrap();
    let out = path.with_file_name("injected");
    fs::create_dir(&out).unwrap();
    for (bin, weights) in BINS.iter().enumerate() {
        let baseline = injected(&mut engine, &worker, &logs[bin], Some(&single));
        let mut values = injected(&mut engine, &worker, &logs[bin], None);
        let other = &others[bin];
        let local_total: f64 = weights.iter().map(|row| row[0] + row[1]).sum();
        let cpu_rows = expected(&mut cpu, rows, weights);
        let wc = cpu_rows[rows + 1];
        // The sampled logs use CPU factors; rounding in the GPU refactor
        // and exp affects every numerator. Match the four-site window bound.
        close(
            "shard Wc",
            &[values[rows + 1], other[rows + 1]],
            &[local_total, wc - local_total],
            1e-12,
            1e-12,
        );
        worker.shard.combine(&mut values, other).unwrap();
        close("single weighted bin", &values, &baseline, 1e-12, 1e-12);
        close("CPU weighted bin", &values, &cpu_rows, 1e-12, 1e-12);
        let before = fs::read_dir(&out).unwrap().count();
        let written = worker.shard.write(&worker.live, &values, bin, &out, false);
        if wc == 0. {
            assert!(written.unwrap_err().contains("positive bin weight"));
            assert_eq!(fs::read_dir(&out).unwrap().count(), before);
            continue;
        }
        written.unwrap();
        let mut report = VmcOptimizationState::zeros(0, 0, 0, 0, 0, 0, false, false);
        single
            .decode_bin(&values, &worker.live, &mut report)
            .unwrap();
        close(
            "C Wc and normalized energy moments",
            &[
                report.energy.wc.re,
                report.energy.etot.re,
                report.energy.etot2.re,
            ],
            &[wc, cpu_rows[0] / wc, cpu_rows[rows] / wc],
            1e-12,
            1e-12,
        );
        let file = out.join(format!("zvo_out_{:03}.dat", bin + 1));
        let record: Vec<f64> = fs::read_to_string(file)
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        close(
            "indexed weighted E and E²",
            &[record[0], record[2]],
            &[cpu_rows[0] / wc, cpu_rows[rows] / wc],
            1e-12,
            1e-12,
        );
    }
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_reweight_raw_shards_zero_windows_and_empty_bin() {
    let path = fixture("split-weight-saved");
    check_injected(&path, false);
    with_spinjastrow(&path, |spin| {
        let restart = spin.with_file_name("zqp_opt.dat");
        let text = fs::read_to_string(&restart).unwrap();
        let mut fields: Vec<_> = text.split_whitespace().collect();
        fields.splice(9..9, ["0.125", "0", "0", "-0.0625", "0", "0"]);
        fs::write(restart, fields.join(" ") + "\n").unwrap();
        check_injected(spin, true);
    });
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
