//! Three windows per bin, two consecutive bins, odd walker and plane counts.
use super::*;
use crate::interval::IntervalResults;
use crate::opt::{
    complex_tests::download,
    dh_tests::{tape, Cpu},
    physcal::lanczos_tests::corrected::four_electron_input,
    scope_tests::with_spinjastrow,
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

fn compare(path: &Path, spin: bool, supplied: bool, opttrans: bool) {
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
    assert_eq!(model.nq, if opttrans { 9 } else { 3 });
    let mut cpu = opttrans.then(|| {
        check_opttrans(&model);
        Cpu::new(&model, &model.parameters)
    });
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
        if let Some(cpu) = &mut cpu {
            let expected: Vec<_> = root
                .snapshot
                .ele
                .as_chunks::<4>()
                .0
                .iter()
                .map(|row| {
                    let sites = row.iter().map(|&r| i64::from(r)).collect::<Vec<_>>();
                    cpu.factor(&sites)
                })
                .collect();
            // Full CPU refactor against the nine incrementally updated planes.
            close("CPU signed overlap", &signed(&pf), &expected, 1e-12, 1e-12);
        }
        close(
            "signed overlap",
            &signed(&pf),
            &signed(&base.snapshot.pf),
            1e-12,
            1e-12,
        );
    }
}

fn input(tag: &str, spin: bool) -> PathBuf {
    let path = four_electron_input(tag);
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
    path
}

fn run(spin: bool, supplied: bool) {
    let path = input(&format!("split-windows-{spin}-{supplied}"), spin);
    if spin {
        with_spinjastrow(&path, |file| compare(file, true, supplied, false));
    } else {
        compare(&path, false, supplied, false);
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

fn opttrans_input(tag: &str) -> PathBuf {
    let path = input(tag, false);
    let controls = path.with_file_name("modpara.def");
    let content = fs::read_to_string(&controls).unwrap();
    fs::write(controls, content.replace("NMPTrans 3", "NMPTrans -3")).unwrap();

    // Use antiperiodic translations in both tables. The second sector
    // crosses the device partition and the third is not a cyclic shift.
    let fixed = path.with_file_name("qptransidx.def");
    let table = fs::read_to_string(&fixed).unwrap();
    let signed: String = table
        .lines()
        .map(|row| {
            let fields: Vec<_> = row.split_whitespace().collect();
            match fields.as_slice() {
                [t, from, to, "1"]
                    if from.parse::<usize>().unwrap() > to.parse::<usize>().unwrap() =>
                {
                    format!("{t} {from} {to} -1\n")
                }
                _ => format!("{row}\n"),
            }
        })
        .collect();
    fs::write(fixed, signed).unwrap();
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/guide_809/projected/opttrans.def");
    let table = fs::read_to_string(source)
        .unwrap()
        .replace("1 3 0 1", "1 3 0 -1");
    fs::write(path.with_file_name("opttrans.def"), table).unwrap();
    let list = fs::read_to_string(&path).unwrap();
    fs::write(&path, format!("{list}\nOptTrans opttrans.def\n")).unwrap();
    let restart = path.with_file_name("zqp_opt.dat");
    let record = fs::read_to_string(&restart).unwrap();
    fs::write(
        restart,
        format!("{} 1 0 0 -0.21875 0 0 0.3125 0 0\n", record.trim_end()),
    )
    .unwrap();
    path
}

fn check_opttrans(model: &Model) {
    assert_eq!(model.nopt, 3);
    assert_eq!(
        mvmc_core::qp::translated_site(&model.data, 3, 1, 0, true),
        (0, -1)
    );
    assert_eq!(
        mvmc_core::qp::translated_site(&model.data, 3, 0, 1, true),
        (0, -1)
    );
    let expected: Vec<_> = [1., -0.21875, 0.3125]
        .into_iter()
        .flat_map(|w| [w, 0.5 * w, -0.25 * w])
        .collect();
    close(
        "sector-major weights",
        &model.weights,
        &expected,
        0.,
        f64::EPSILON,
    );
}

#[test]
fn two_gpu_opttrans_signed_planes_cpu() {
    let path = opttrans_input("split-windows-opttrans-cpu");
    let restart = path.with_file_name("zqp_opt.dat");
    let model = Model::prepare_physcal(&path, &OptConfig::default(), Some(&restart)).unwrap();
    check_opttrans(&model);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_opttrans_three_windows_both_tapes() {
    let path = opttrans_input("split-windows-opttrans");
    for supplied in [false, true] {
        compare(&path, false, supplied, true);
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_opttrans_indexed_bins_match_single_and_repeat() {
    let path = opttrans_input("split-windows-opttrans-indexed");
    let run = |dir: &str| {
        let out = path.with_file_name(dir);
        fs::create_dir(&out).unwrap();
        let config = PhysCalConfig {
            walkers: Some(WALKERS),
            seed: Some(79),
            warmup: Some(WARMUP),
            interval: Some(INTERVAL),
            opt_para: Some(path.with_file_name("zqp_opt.dat")),
            ..Default::default()
        };
        let input = mvmc_core::ExpertInput::parse_namelist(&path).unwrap();
        assert_eq!(
            run_gpu_phys_cal_bins(input, config, &out, false).unwrap(),
            2
        );
        assert_eq!(fs::read_dir(&out).unwrap().count(), 10);
        out
    };
    let single = run("single");
    let controls = path.with_file_name("modpara.def");
    let content = fs::read_to_string(&controls).unwrap();
    assert!(content.contains("NSplitSize     1"));
    fs::write(
        controls,
        content.replace("NSplitSize     1", "NSplitSize 2"),
    )
    .unwrap();
    let split = run("split");
    let repeat = run("repeat");
    for index in 1..=2 {
        for (suffix, count) in [
            ("out", 6),
            ("var", 3 * (2 + 17 + 3)),
            ("cisajs", 9 * 6),
            ("cisajscktalt", 11 * 10),
            ("cisajscktaltex", 7 * 2),
        ] {
            let read = |dir: &Path| {
                let file = dir.join(format!("zvo_{suffix}_{index:03}.dat"));
                let values: Vec<f64> = fs::read_to_string(file)
                    .unwrap()
                    .split_whitespace()
                    .map(|s| s.parse().unwrap())
                    .collect();
                assert_eq!(values.len(), count);
                values
            };
            let actual = read(&split);
            // Same full refactor vs incremental bound as the in-memory comparison.
            close(suffix, &actual, &read(&single), 1e-12, 1e-12);
            close(suffix, &actual, &read(&repeat), 1e-14, 1e-14);
            if suffix == "var" {
                close(
                    "OptTrans record",
                    &actual[count - 9..],
                    &[1., 0., 0., -0.21875, 0., 0., 0.3125, 0., 0.],
                    1e-14,
                    1e-14,
                );
            }
        }
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
