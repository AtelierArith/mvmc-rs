//! C 1.5.0 proposal packets from projected_update_809. Each walker replays
//! one independent candidate, followed by a generated multi-hop interval.
use super::*;
use crate::opt::{
    complex_tests::download, physcal::projected_tests::upload_saved_samples,
    scope_tests::edited_from, tests::close,
};
use std::fs;

const CASES: [(usize, usize); 4] = [(4, 1), (5, 1), (5, 2), (6, 2)];
const HOPS: usize = 3;

struct Packets {
    initial: Vec<i32>,
    expected: Vec<i32>,
    accepts: Vec<i32>,
    tape: Vec<u32>,
}

fn input(path: usize, ne: usize, tag: &str) -> (Model, OptConfig, Packets) {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/projected_update_809");
    let mut packets = Packets {
        initial: vec![],
        expected: vec![],
        accepts: vec![],
        tape: vec![],
    };
    let fixture = if path == 4 {
        "path4_packets.txt"
    } else {
        "path56_packets.txt"
    };
    for line in fs::read_to_string(root.join(fixture)).unwrap().lines() {
        let row: Vec<u32> = line
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        if path == 4 {
            // First C-saved pair. The final attempt rejects even when it
            // finds a hole. Another packet accepts on the last legal draw.
            let [draws, from, to, spin, rejected] = row[..5] else {
                unreachable!()
            };
            let mut labels = [1, 3];
            assert_eq!(labels[spin as usize], from as i32);
            packets.initial.extend(labels);
            if rejected == 0 {
                assert_eq!(row[5 + draws as usize], 0);
                labels[spin as usize] = to as i32;
            }
            packets.expected.extend(labels);
            packets.accepts.push(1 - rejected as i32);
            packets.tape.extend_from_slice(&row[5..]);
        } else if row[..2] == [path as u32, ne as u32] {
            // C labels include both exchange orientations and a pair whose
            // down-spin partner occupies a different electron slot.
            let n = 2 * ne;
            let words = &row[4 + 2 * n..];
            if row[3] == 0 {
                assert_eq!(words[row[2] as usize], 0);
            }
            packets
                .initial
                .extend(row[4..4 + n].iter().map(|&x| x as i32));
            packets
                .expected
                .extend(row[4 + n..4 + 2 * n].iter().map(|&x| x as i32));
            packets.accepts.push(1 - row[3] as i32);
            packets.tape.extend_from_slice(words);
        }
    }
    if path == 5 && ne == 1 {
        // The holes fixture has a single row. Populate both sample shards.
        packets.initial = packets.initial.repeat(2);
        packets.expected = packets.expected.repeat(2);
        packets.accepts = packets.accepts.repeat(2);
        packets.tape = packets.tape.repeat(2);
    }
    if path == 6 {
        // Reverse the accepted pair move. Its squared amplitude ratio is
        // ((0.8 - 0.2²) / (1 - 0.2²))² < 1. The first destination is occupied,
        // so the decision must consume word 3. Word 4 would always accept.
        for u in [u32::MAX, 0] {
            let mut packet = [0; 20];
            packet[1] = 1;
            packet[3] = u;
            let before = [1, 3, 3, 1];
            packets.initial.extend(before);
            packets
                .expected
                .extend(if u == 0 { [0, 3, 3, 0] } else { before });
            packets.accepts.push(i32::from(u == 0));
            packets.tape.extend(packet);
        }
    }
    let walkers = packets.accepts.len();
    let width = match (path, ne) {
        (4, 1) => {
            assert_eq!(packets.accepts, [1, 0, 1, 1]);
            21
        }
        (5, 1) => {
            assert_eq!(packets.accepts, [1, 1]);
            22
        }
        (5, 2) => {
            assert_eq!(packets.accepts, [1, 1, 0]);
            22
        }
        (6, 2) => {
            assert_eq!(packets.accepts, [1, 0, 0, 1]);
            20
        }
        _ => unreachable!(),
    };
    assert_eq!(packets.tape.len(), walkers * width);
    let directory = if path == 6 { "pair" } else { "tj" };
    let mut edits = vec![("modpara.def", "NLanczosMode   2", "NLanczosMode   0")];
    if path == 5 && ne == 1 {
        edits.push(("modpara.def", "NExUpdatePath  4", "NExUpdatePath  5"));
    }
    if path == 6 {
        edits.push(("modpara.def", "NMPTrans       1", "NMPTrans       2"));
    }
    let mut file = edited_from(&root.join(directory).join("namelist.def"), tag, &edits);
    if path == 5 && ne == 2 {
        file = file.with_file_name("namelist_tj5full.def");
    }
    if path == 6 {
        duplicate_identity(&file);
    }
    let cfg = OptConfig {
        walkers: Some(walkers),
        seed: Some(891),
        warmup: Some(0),
        interval: Some(HOPS),
        initial_def: InitialDef::None,
        nsteps: 1,
        ..Default::default()
    };
    let model =
        Model::prepare_physcal(&file, &cfg, Some(&file.with_file_name("initial.def"))).unwrap();
    fs::remove_dir_all(file.parent().unwrap()).unwrap();
    assert_eq!((model.ne, model.projected_path), (ne, path as i32));
    assert_eq!(validate(&model, &cfg).unwrap(), walkers);
    if path == 6 {
        close(
            "identity sectors",
            &model.weights,
            &[0.5, 0.5],
            0.,
            f64::EPSILON,
        );
    }
    (model, cfg, packets)
}

#[test]
fn two_gpu_projected_packet_inputs_and_sector_weights() {
    for (path, ne) in CASES {
        input(path, ne, "split-projected-cpu");
    }
}

fn draw(engine: &mut CudaEngine, state: &mut State, n: usize) -> Vec<u32> {
    with_raw_exec(engine, "split.projected.rng", |exec| {
        let mut words = exec.alloc_bytes(n * size_of::<u32>())?;
        state.resident.rng.fill_u32(exec, &mut words, n)?;
        download(exec, &words, n)
    })
    .unwrap()
}

#[derive(Debug, PartialEq, Eq)]
struct Checkpoint {
    labels: Vec<i32>,
    accepts: Vec<i32>,
    aw: Vec<i32>,
    next: Vec<u32>,
}

fn run(
    model: Model,
    cfg: &OptConfig,
    packets: &Packets,
    rank: usize,
    endpoints: Option<[DeviceExchange; 2]>,
) -> Checkpoint {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[rank].id()).unwrap();
    let w = packets.accepts.len();
    let mut worker = Worker::new(&mut engine, model, cfg, rank, w).unwrap();
    upload_saved_samples(&mut engine, &worker.live, &packets.initial);
    let path = worker.live.model.projected_path;
    let live = &mut worker.live.resident;
    // Force a refill after two hops without allocating a 64 MiB fixture.
    live.sampler.total_hops = HOPS - 1;
    live.set_projected_hops(&mut engine, path).unwrap();
    assert_eq!(live.tape_geometry(), (packets.tape.len(), HOPS - 1));
    let mut links = endpoints.map(IntoIterator::into_iter);
    for (hops, supplied) in [(1, Some(packets.tape.as_slice())), (HOPS, None)] {
        live.sampler.total_hops = hops;
        if let Some(links) = &mut links {
            let endpoint = links.next().unwrap();
            with_raw_exec(&mut engine, "split.projected.tape", |exec| {
                sample(
                    exec,
                    live,
                    endpoint,
                    worker.owned.clone(),
                    &worker.packet,
                    [0, hops],
                    supplied,
                )
            })
            .unwrap();
        } else if let Some(words) = supplied {
            live.advance_with_tape(&mut engine, words).unwrap();
        } else {
            live.advance(&mut engine).unwrap();
        }
        if supplied.is_some() {
            assert_eq!(live.snapshot(&mut engine).unwrap().ele, packets.expected);
            assert_eq!(live.accepted(&mut engine).unwrap(), packets.accepts);
        }
    }
    let snapshot = live.snapshot(&mut engine).unwrap();
    Checkpoint {
        labels: snapshot.ele,
        accepts: live.accepted(&mut engine).unwrap(),
        aw: snapshot.aw,
        next: draw(&mut engine, &mut worker.live, 32),
    }
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_projected_supplied_c_packets_and_next_rng() {
    for (path, ne) in CASES {
        let (model, cfg, packets) = input(path, ne, "split-projected-tape");
        check_packets(model, cfg, packets);
    }
}

fn check_packets(model: Model, cfg: OptConfig, packets: Packets) {
    let [root, _] = partition::devices(&cfg).unwrap();
    let next = {
        let mut engine = CudaEngine::open(root).unwrap();
        let mut fresh =
            Worker::new(&mut engine, model.clone(), &cfg, 0, packets.accepts.len()).unwrap();
        // Supplied proposals consume no XORWOW. Each generated proposal
        // reserves the entire packet regardless of rejection or early exit.
        let _ = draw(
            &mut engine,
            &mut fresh.live,
            (HOPS - 1) * packets.tape.len(),
        );
        let _ = draw(&mut engine, &mut fresh.live, packets.tape.len());
        draw(&mut engine, &mut fresh.live, 32)
    };
    let single = run(model.clone(), &cfg, &packets, 0, None);
    assert_eq!(single.next, next);
    let [a, b] = DeviceExchange::pair();
    let [c, d] = DeviceExchange::pair();
    let other = model.clone();
    std::thread::scope(|scope| {
        let cfg = &cfg;
        let packets = &packets;
        let peer = scope.spawn(move || run(other, cfg, packets, 1, Some([b, d])));
        assert_eq!(run(model, cfg, packets, 0, Some([a, c])), single);
        assert_eq!(peer.join().unwrap(), single);
    });
}

// Two identical half-weight translations preserve the C overlap.
pub(super) fn duplicate_identity(file: &Path) {
    fs::write(file.with_file_name("qptransidx.def"),
        "====\nNQPTrans 2\n====\ntranslations\n====\n0 0.5\n1 0.5\n0 0 0\n0 1 1\n0 2 2\n0 3 3\n1 0 0\n1 1 1\n1 2 2\n1 3 3\n"
    ).unwrap();
}

#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_fsz_projected_retry_and_spin_packets() {
    for kind in ["real", "complex"] {
        for fixed in [false, true] {
            for path in [4, 5] {
                let file = super::super::projected_tests::fsz_input(kind, fixed, path);
                let controls = file.with_file_name("modpara.def");
                let raw = fs::read_to_string(&controls).unwrap();
                fs::write(controls, raw.replace("NMPTrans       1", "NMPTrans 2")).unwrap();
                duplicate_identity(&file);
                let cfg = OptConfig {
                    walkers: Some(3),
                    seed: Some(891),
                    warmup: Some(0),
                    interval: Some(HOPS),
                    initial_def: InitialDef::None,
                    nsteps: 1,
                    ..Default::default()
                };
                let model =
                    Model::prepare_physcal(&file, &cfg, Some(&file.with_file_name("initial.def")))
                        .unwrap();
                fs::remove_dir_all(file.parent().unwrap()).unwrap();
                assert_eq!(validate(&model, &cfg).unwrap(), 3);
                // As in replay_fsz, retry occupied site 0. Only free-spin
                // packets carry a destination spin. Attempt 18 is too late.
                let selector = usize::from(path == 5);
                let stride = if fixed { 1 } else { 2 };
                let width = 2 + 18 * stride + selector;
                let mut tape = vec![0u32; 3 * width];
                for (packet, attempt) in tape.chunks_exact_mut(width).zip([1, 16, 17]) {
                    if path == 5 {
                        packet[0] = 1 << 31;
                    }
                    let pos = selector + 1 + attempt * stride;
                    packet[pos] = 2;
                    if !fixed {
                        packet[pos + 1] = 1 << 31;
                    }
                }
                let dest = if fixed { 2 } else { 6 };
                check_packets(
                    model,
                    cfg,
                    Packets {
                        initial: [0, 5].repeat(3),
                        expected: vec![dest, 5, dest, 5, 0, 5],
                        accepts: vec![1, 1, 0],
                        tape,
                    },
                );
            }
        }
    }
}
