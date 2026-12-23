//! Cross a projected node in each direction, then replay the resident stream.
use super::*;
use crate::opt::{
    complex_tests::download, physcal::projected_tests::upload_saved_samples,
    scope_tests::edited_from, tests::close,
};
use std::fs;
use windows::{checkpoint, next_words, Bin};

const WALKERS: usize = 17;
const HOPS: usize = 17;
const FIRST: [u32; 5 * WALKERS] = [0; 5 * WALKERS];

fn initial() -> Vec<i32> {
    (0..WALKERS as i32)
        .flat_map(|k| [(k / 4) % 4, k % 4])
        .collect()
}

fn replay(rows: &[[f64; 11]], labels: &mut [i32], words: &[u32]) -> (Vec<i32>, Vec<f64>, [f64; 8]) {
    let index = |e: &[i32]| (4 * e[0] + e[1]) as usize;
    let mut accepted = Vec::new();
    let mut logs = Vec::new();
    let mut stats = [0.; 8];
    stats[6] = f64::INFINITY;
    for (sites, packet) in labels
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(words.as_chunks::<5>().0)
    {
        let spin = (packet[1] >> 31) as usize;
        let hole = (packet[2] % 3) as i32;
        let old = sites[spin];
        let before = &rows[index(sites)];
        sites[spin] = hole + i32::from(hole >= old);
        // C fixture column 8 is the full log target including projection.
        let ratio = (rows[index(sites)][8] - before[8]).exp();
        let u = packet[4] as f64 / 4294967296.;
        assert!((ratio - u).abs() > 1e-9);
        let accept = ratio.is_finite() && ratio > u;
        if !accept {
            sites[spin] = old;
        }
        accepted.push(i32::from(accept));
        let row = &rows[index(sites)];
        logs.push(row[5]);
        stats[0] += 1.;
        stats[1] += row[6];
        stats[2] += f64::from(u8::from(row[2] == 0.));
        stats[4] += row[9];
        stats[5] += row[9] * row[9];
        stats[6] = stats[6].min(row[9]);
        stats[7] = stats[7].max(row[10]);
    }
    (accepted, logs, stats)
}

fn single(
    engine: &mut CudaEngine,
    model: Model,
    config: &OptConfig,
    rows: &[[f64; 11]],
) -> (Vec<Bin>, Vec<u32>) {
    let ops = Operators::prepare(&model).unwrap();
    let mut state = State::prepare_with_derivatives(engine, model, config, false).unwrap();
    state.resident.delayed_updates = false;
    state.initialize(engine).unwrap();
    let m = Measurement::prepare_output(engine, ops, &state, Output::IndexedBin).unwrap();
    let mut labels = initial();
    upload_saved_samples(engine, &state, &labels);
    let mut bins = Vec::new();
    for hop in 0..HOPS {
        if hop == 0 {
            state.resident.advance_with_tape(engine, &FIRST).unwrap();
        } else {
            state.resident.advance(engine).unwrap();
        }
        let (values, words) = with_raw_exec(engine, "guide.tape", |exec| {
            // SAFETY: clear the full packed output at the bin boundary.
            unsafe {
                exec.zero_bytes(exec.ptr(&m.means)?, m.means.byte_len())?;
            }
            m.observe(exec, &state, 0)?;
            let (values, _) = m.download_measurement(exec, &state)?;
            let words = download::<u32>(exec, state.resident.tape().0, FIRST.len())?;
            Ok((values, words))
        })
        .unwrap();
        if hop == 0 {
            assert_eq!(words, FIRST);
        }
        let (accepts, logs, stats) = replay(rows, &mut labels, &words);
        if hop == 0 {
            assert_eq!(&labels[..2], &[1, 0]);
            assert_eq!(&labels[8..10], &[0, 0]);
        }
        let base = checkpoint(engine, &mut state, values);
        assert_eq!(base.accepts, accepts);
        assert_eq!(base.snapshot.ele, labels);
        // Four weighted scalar Pfaffians, the floor logarithm and sums
        // of 17 exponentials. Use the guide replay bound on each bin.
        close("C guide logs", &base.snapshot.logip, &logs, 2e-12, 2e-12);
        let start = m.lanczos_offset + lanczos::OUTPUT;
        close(
            "C guide statistics",
            &base.values[start..start + 8],
            &stats,
            2e-12,
            2e-12,
        );
        bins.push(base);
    }
    (bins, next_words(engine, &mut state))
}

fn split_hops(
    engine: &mut CudaEngine,
    worker: &mut Worker,
    links: Vec<DeviceExchange>,
) -> (Vec<Bin>, Vec<u32>) {
    upload_saved_samples(engine, &worker.live, &initial());
    let mut bins = Vec::new();
    for (hop, link) in links.into_iter().enumerate() {
        let supplied = (hop == 0).then_some(FIRST.as_slice());
        let values = worker.bin_with_tape(engine, link, hop, supplied).unwrap();
        bins.push(checkpoint(engine, &mut worker.live, values));
    }
    (bins, next_words(engine, &mut worker.live))
}

#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_lanczos_guide_crosses_nodes_and_replays_xorwow() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809");
    let rows: Vec<[f64; 11]> = fs::read_to_string(root.join("expected/cancel_rows.dat"))
        .unwrap()
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| {
            s.split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        })
        .collect();
    assert_eq!(rows.len(), 16);
    let path = edited_from(
        &root.join("namelist.def"),
        "split-guide-tape",
        &[
            ("namelist.def", "qptransidx.def", "cancel_qptransidx.def"),
            ("modpara.def", "NSplitSize     1", "NSplitSize 2"),
        ],
    );
    let config = OptConfig {
        walkers: Some(WALKERS),
        warmup: Some(0),
        interval: Some(1),
        nsteps: 1,
        seed: Some(79),
        ..Default::default()
    };
    let model = Model::prepare_for_execution(
        mvmc_core::ExpertInput::parse_namelist(&path).unwrap(),
        &config,
        true,
        Some(&path.with_file_name("cancel.dat")),
        true,
    )
    .unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
    assert_eq!(validate(&model, &config).unwrap(), WALKERS);
    let [root, peer] = partition::devices(&config).unwrap();
    let mut engine = CudaEngine::open(root).unwrap();
    let (reference, rng) = single(&mut engine, model.clone(), &config, &rows);
    let mut worker = Worker::new(&mut engine, model.clone(), &config, 0, WALKERS).unwrap();
    let (left, right) = (0..HOPS)
        .map(|_| {
            let [a, b] = DeviceExchange::pair();
            (a, b)
        })
        .unzip();
    let ((mut a, rng_a), (b, rng_b)) = std::thread::scope(|scope| {
        let other = scope.spawn(move || {
            let mut gpu = CudaEngine::open(peer).unwrap();
            let mut peer = Worker::new(&mut gpu, model, &config, 1, WALKERS).unwrap();
            split_hops(&mut gpu, &mut peer, right)
        });
        let local = split_hops(&mut engine, &mut worker, left);
        (local, other.join().unwrap())
    });
    assert_eq!(rng_a, rng);
    assert_eq!(rng_b, rng);
    for ((local, peer), expected) in a.iter_mut().zip(b).zip(reference) {
        for actual in [&*local, &peer] {
            assert_eq!(actual.snapshot.ele, expected.snapshot.ele);
            assert_eq!(actual.accepts, expected.accepts);
            close(
                "guided overlap",
                &actual.snapshot.logip,
                &expected.snapshot.logip,
                2e-12,
                2e-12,
            );
        }
        worker
            .shard
            .combine(&mut local.values, &peer.values)
            .unwrap();
        // Ordered two-hop contractions and the changed order of the shard sums.
        close(
            "guided moments",
            &local.values,
            &expected.values,
            5e-11,
            5e-11,
        );
    }
}
