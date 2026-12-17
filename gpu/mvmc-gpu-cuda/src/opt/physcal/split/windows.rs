//! Three windows per bin, two consecutive bins, odd walker and plane counts.
use super::*;
use crate::interval::IntervalResults;
use crate::opt::{
    complex_tests::download, dh_tests::tape,
    physcal::lanczos_tests::corrected::four_electron_input, scope_tests::with_spinjastrow,
    tests::close,
};
use std::fs;

const WALKERS: usize = 5;
const WINDOWS: usize = 3;
const WARMUP: usize = 17;
const INTERVAL: usize = 7;

struct Bin {
    values: Vec<f64>,
    snapshot: IntervalResults,
    accepts: Vec<i32>,
}

fn checkpoint(engine: &mut CudaEngine, state: &mut State, values: Vec<f64>) -> Bin {
    Bin {
        values,
        snapshot: state.resident.snapshot(engine).unwrap(),
        // The resident API reports the final interval of the bin.
        accepts: state.resident.accepted(engine).unwrap(),
    }
}

fn next_words(engine: &mut CudaEngine, state: &mut State) -> Vec<u32> {
    with_raw_exec(engine, "test.split.windows.next", |exec| {
        let mut words = exec.alloc_bytes(16 * 4)?;
        state.resident.rng.fill_u32(exec, &mut words, 16)?;
        download(exec, &words, 16)
    })
    .unwrap()
}

// Keep the single-device proposal and measurement implementations independent
// of partition::advance and of the split worker's detached sample ranges.
fn single(
    engine: &mut CudaEngine,
    model: Model,
    config: &OptConfig,
    tapes: [Option<&[u32]>; 2],
) -> (Vec<Bin>, Vec<u32>) {
    let operators = Operators::prepare(&model).unwrap();
    assert!(operators.n_one > 0 && operators.n_two > 0 && operators.n_ex > 0);
    let mut state = State::prepare_with_derivatives(engine, model, config, false).unwrap();
    state.resident.delayed_updates = false;
    state.initialize(engine).unwrap();
    let measure =
        Measurement::prepare_output(engine, operators, &state, Output::IndexedBin).unwrap();
    let mut bins = Vec::new();
    for (bin, mut supplied) in tapes.into_iter().enumerate() {
        with_raw_exec(engine, "test.windows.clear", |exec| {
            // SAFETY: reset the full packed aggregate before the first sample.
            unsafe { exec.zero_bytes(exec.ptr(&measure.means)?, measure.means.byte_len()) }
        })
        .unwrap();
        for window in 0..WINDOWS {
            let warmup = if bin == 0 && window == 0 { WARMUP } else { 0 };
            for hops in [warmup, INTERVAL].into_iter().filter(|&n| n != 0) {
                let live = &mut state.resident;
                live.sampler.total_hops = hops;
                if let Some(words) = supplied {
                    let (head, tail) = words.split_at(5 * WALKERS * hops);
                    live.advance_with_tape(engine, head).unwrap();
                    supplied = Some(tail);
                } else {
                    live.advance(engine).unwrap();
                }
            }
            with_raw_exec(engine, "test.windows.observe", |exec| {
                measure.observe(exec, &state, window)
            })
            .unwrap();
        }
        assert!(supplied.is_none_or(<[u32]>::is_empty));
        let mut values = vec![0.; measure.output_len];
        with_raw_exec(engine, "test.windows.download", |exec| {
            measure.download_measurement(exec, &state, &mut values)
        })
        .unwrap();
        assert!((values[measure.operators.rows() + 1] - WINDOWS as f64).abs() <= f64::EPSILON);
        bins.push(checkpoint(engine, &mut state, values));
    }
    (bins, next_words(engine, &mut state))
}

fn split(
    engine: &mut CudaEngine,
    worker: &mut Worker,
    endpoints: [DeviceExchange; 2],
    tapes: [Option<&[u32]>; 2],
) -> (Vec<Bin>, Vec<u32>) {
    let mut bins = Vec::new();
    for (bin, endpoint) in endpoints.into_iter().enumerate() {
        let values = worker
            .bin_with_tape(engine, endpoint, bin, tapes[bin])
            .unwrap();
        bins.push(checkpoint(engine, &mut worker.live, values));
    }
    (bins, next_words(engine, &mut worker.live))
}

fn compare(path: &Path, spin: bool, supplied: bool) {
    let config = OptConfig {
        walkers: Some(WALKERS),
        nsteps: WINDOWS,
        warmup: Some(WARMUP),
        interval: Some(INTERVAL),
        seed: Some(79),
        ..Default::default()
    };
    let restart = path.with_file_name("zqp_opt.dat");
    if spin {
        // Insert two SpinJastrow triples between the one Gutzwiller and Slater.
        let text = fs::read_to_string(&restart).unwrap();
        let mut fields: Vec<_> = text.split_whitespace().collect();
        fields.splice(9..9, ["0.125", "0", "0", "-0.0625", "0", "0"]);
        fs::write(&restart, fields.join(" ") + "\n").unwrap();
    }
    let model = Model::prepare_physcal(path, &config, Some(&restart)).unwrap();
    assert_eq!(model.nq, 3);
    assert_eq!(model.nj != model.ncharge, spin);
    assert_eq!(validate(&model, &config).unwrap(), WALKERS);
    let weights = model.weights.clone();
    let words = tape(WALKERS, WARMUP + 2 * WINDOWS * INTERVAL);
    let (a, b) = words.split_at(5 * WALKERS * (WARMUP + WINDOWS * INTERVAL));
    let tapes = [supplied.then_some(a), supplied.then_some(b)];

    let [root, peer] = partition::devices(&config).unwrap();
    let mut engine = CudaEngine::open(root).unwrap();
    let (reference, rng) = single(&mut engine, model.clone(), &config, tapes);
    let mut worker = Worker::new(&mut engine, model.clone(), &config, 0, WALKERS).unwrap();
    let [a, b] = DeviceExchange::pair();
    let [c, d] = DeviceExchange::pair();
    let ((mut left, l_rng), (right, r_rng)) = std::thread::scope(|scope| {
        let other = scope.spawn(move || {
            let mut gpu = CudaEngine::open(peer).unwrap();
            let mut worker = Worker::new(&mut gpu, model, &config, 1, WALKERS).unwrap();
            split(&mut gpu, &mut worker, [b, d], tapes)
        });
        let local = split(&mut engine, &mut worker, [a, c], tapes);
        (local, other.join().unwrap())
    });
    assert_eq!(l_rng, rng);
    assert_eq!(r_rng, rng);
    for ((root, peer), base) in left.iter_mut().zip(right).zip(reference) {
        worker
            .shard
            .combine(&mut root.values, &peer.values)
            .unwrap();
        // Four-electron incremental vs detached factors, and a short sum
        // over two unequal sample slices. Same bound as the one-window case.
        close(
            "E, Greens, second moment, weight and spin",
            &root.values,
            &base.values,
            1e-12,
            1e-12,
        );
        let mut pf = vec![0.; WALKERS * weights.len()];
        for (rank, actual) in [&*root, &peer].into_iter().enumerate() {
            assert_eq!(actual.snapshot.ele, base.snapshot.ele);
            assert_eq!(actual.snapshot.aw, base.snapshot.aw);
            assert_eq!(actual.accepts, base.accepts);
            close(
                "log overlap",
                &actual.snapshot.logip,
                &base.snapshot.logip,
                1e-12,
                1e-12,
            );
            for walker in 0..WALKERS {
                for q in partition_range(weights.len(), 2, rank) {
                    let k = walker * weights.len() + q;
                    pf[k] = actual.snapshot.pf[k];
                }
            }
        }
        close("owned Pfaffians", &pf, &base.snapshot.pf, 1e-12, 1e-12);
        let signed = |p: &[f64]| {
            p.chunks_exact(weights.len())
                .map(|row| row.iter().zip(&weights).map(|(p, w)| p * w).sum::<f64>())
                .collect::<Vec<_>>()
        };
        close(
            "signed overlap",
            &signed(&pf),
            &signed(&base.snapshot.pf),
            1e-12,
            1e-12,
        );
    }
}

fn run(spin: bool, supplied: bool) {
    let path = four_electron_input(&format!("split-windows-{spin}-{supplied}"));
    let controls = path.with_file_name("modpara.def");
    let input = fs::read_to_string(&controls)
        .unwrap()
        .replace("NLanczosMode 2", "NLanczosMode 0")
        .replace("NDataQtySmp    1", "NDataQtySmp 2")
        .replace("NVMCSample      256", "NVMCSample 15")
        .replace("NMPTrans 4", "NMPTrans 3")
        .replace(
            "NExUpdatePath 1",
            if spin {
                "NExUpdatePath 1"
            } else {
                "NExUpdatePath 0"
            },
        );
    fs::write(controls, input).unwrap();
    let qp = path.with_file_name("qptransidx.def");
    let content = fs::read_to_string(&qp)
        .unwrap()
        .replace("NQPTrans          4", "NQPTrans 3");
    let lines: Vec<_> = content
        .lines()
        .filter(|line| line.split_whitespace().next() != Some("3"))
        .collect();
    fs::write(qp, lines.join("\n") + "\n").unwrap();
    if spin {
        with_spinjastrow(&path, |file| compare(file, true, supplied));
    } else {
        compare(&path, false, supplied);
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_three_windows_generated_xorwow() {
    run(false, false);
    run(true, false);
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_three_windows_supplied_tape() {
    run(false, true);
    run(true, true);
}
