//! Exact two-electron proposals with a 1+2 split of signed projection planes.
use super::*;
use crate::interval::IntervalResults;
use crate::opt::{
    complex_tests::download, physcal::projected_tests::upload_saved_samples,
    scope_tests::edited_from, tests::close,
};
use mvmc_gpu::{pfaffian_inverse_batched, Backend, PlaneStatus};
use std::fs;

const W: usize = 5;
const Q: usize = 3;
const STEPS: usize = 6;
const WEIGHTS: [f64; Q] = [1., 1., -1.];

fn input() -> (Model, OptConfig) {
    let path = edited_from(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/namelist.def"),
        "split-tape",
        &[
            ("modpara.def", "NLanczosMode    1", "NLanczosMode 0"),
            ("modpara.def", "DLanczosGuideEps 0.125", ""),
            ("modpara.def", "NExUpdatePath  0", "NExUpdatePath 1"),
            ("modpara.def", "NMPTrans 4", "NMPTrans 3"),
            ("qptransidx.def", "NQPTrans          4", "NQPTrans 3"),
        ],
    );
    let file = path.with_file_name("qptransidx.def");
    let text = fs::read_to_string(&file).unwrap();
    let three: Vec<_> = text
        .lines()
        .filter(|line| line.split_whitespace().next() != Some("3"))
        .collect();
    fs::write(file, three.join("\n") + "\n").unwrap();
    let config = OptConfig {
        seed: Some(79),
        initial_def: InitialDef::None,
        walkers: Some(W),
        warmup: Some(0),
        interval: Some(STEPS),
        nsteps: 1,
        ..Default::default()
    };
    let m =
        Model::prepare_physcal(&path, &config, Some(&path.with_file_name("zqp_opt.dat"))).unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
    assert_eq!((m.ns, m.ne, m.nq), (4, 1, Q));
    assert_eq!(validate(&m, &config).unwrap(), W);
    (m, config)
}

// S(up,down) is the only independent entry of each occupied 2x2 plane.
// All nonsingular planes have condition number 2 in Frobenius norm.
fn entries(up: usize, down: usize) -> [f64; Q] {
    match (up, down) {
        (1, 0) => [0., 2., 1.], // singular first plane, nonzero global overlap
        (2, 0) => [1., 1., 1.], // zero partial on rank 1
        (3, 0) => [1., 1., 2.], // both partials nonzero, global cancellation
        _ => [2., 1., 1.],
    }
}

fn reset(engine: &mut CudaEngine, state: &State) {
    let mut slater = vec![0.; Q * 8 * 8];
    for up in 0..4 {
        for down in 0..4 {
            for (q, p) in entries(up, down).into_iter().enumerate() {
                slater[q * 64 + 8 * up + 4 + down] = p;
                slater[q * 64 + 8 * (4 + down) + up] = -p;
            }
        }
    }
    let s = &state.resident.sampler;
    with_raw_exec(engine, "split.tape.reset", |exec| {
        // SAFETY: the fixture fixes the real geometry to three 8x8 tables
        // and three weights. Zero projectors leave only the overlap ratio.
        unsafe {
            exec.upload(exec.ptr(&s.slater)?, &slater)?;
            exec.upload(exec.ptr(&s.weights)?, &WEIGHTS)?;
            exec.zero_bytes(exec.ptr(&s.params)?, s.params.byte_len())
        }
    })
    .unwrap();
    upload_saved_samples(engine, state, &[0; 2 * W]);
}

struct Checkpoint {
    result: IntervalResults,
    accepts: Vec<i32>,
    valid: Vec<i32>,
    inv: Vec<f64>,
    tape: Vec<u32>,
}

fn replay(
    model: Model,
    config: &OptConfig,
    rank: usize,
    links: Option<Vec<DeviceExchange>>,
) -> Vec<Checkpoint> {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[rank].id()).unwrap();
    let mut worker = Worker::new(&mut engine, model, config, rank, W).unwrap();
    reset(&mut engine, &worker.live);
    let live = &mut worker.live.resident;
    let mut links = links.map(Vec::into_iter);
    // Word 2 chooses an empty destination. Word 3 chooses hop/exchange.
    // First round: singular acceptance, regular acceptance, cancellation,
    // invalid exchange on a doublon, and finite-ratio rejection at u near 1.
    let hop = |slot: u32| [0, 0, slot, u32::MAX, 0];
    let swap = [0u32; 5];
    let first = [hop(0), hop(1), hop(2), swap, [0, 0, 0, u32::MAX, u32::MAX]].concat();
    // The first walker recovers the invalid plane by moving from 1 to 2.
    let second = [hop(1), swap, hop(1), hop(1), hop(1)].concat();
    let exchanges = vec![0; 5 * W * STEPS];
    let mut results = Vec::new();
    for supplied in [
        Some(first.as_slice()),
        Some(second.as_slice()),
        Some(exchanges.as_slice()),
        None,
    ] {
        let hops = supplied.map_or(STEPS, |t| t.len() / (5 * W));
        if let Some(endpoints) = &mut links {
            let endpoint = endpoints.next().unwrap();
            with_raw_exec(&mut engine, "split.tape", |exec| {
                sample(
                    exec,
                    live,
                    endpoint,
                    worker.owned.clone(),
                    &worker.packet,
                    [0, hops],
                    supplied,
                )?;
                Ok(())
            })
            .unwrap();
        } else {
            // The allocated tape holds STEPS, but the public one-device
            // supplied-tape entry consumes exactly total_hops packets.
            live.sampler.total_hops = hops;
            if let Some(tape) = supplied {
                live.advance_with_tape(&mut engine, tape).unwrap();
            } else {
                live.advance(&mut engine).unwrap();
            }
        }
        let result = live.snapshot(&mut engine).unwrap();
        let accepts = live.accepted(&mut engine).unwrap();
        let (valid, inv, tape) = with_raw_exec(&mut engine, "split.tape.read", |exec| {
            Ok((
                download::<i32>(exec, &live.valid, W * Q)?,
                download::<f64>(exec, &live.sampler.inv, 4 * W * Q)?,
                download::<u32>(exec, &live.sampler.tape, 5 * W * hops)?,
            ))
        })
        .unwrap();
        if let Some(words) = supplied {
            assert_eq!(tape, words);
        }
        results.push(Checkpoint {
            result,
            accepts,
            valid,
            inv,
            tape,
        });
    }
    results
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_supplied_tape_rebuilds_and_recovers_singular_planes() {
    let devices = cuda_devices().unwrap();
    assert!(devices.len() >= 2);
    assert_ne!(devices[0].uuid(), devices[1].uuid());
    assert_eq!(
        devices[0].compute_capability(),
        devices[1].compute_capability()
    );
    let (model, config) = input();
    let single = replay(model.clone(), &config, 0, None);
    let (local, remote): (Vec<_>, Vec<_>) = (0..single.len())
        .map(|_| {
            let [a, b] = DeviceExchange::pair();
            (a, b)
        })
        .unzip();
    let other = model.clone();
    let [left, right] = std::thread::scope(|scope| {
        let cfg = &config;
        let peer = scope.spawn(move || replay(other, cfg, 1, Some(remote)));
        [replay(model, cfg, 0, Some(local)), peer.join().unwrap()]
    });

    // P = [2,1,1] initially. The first two proposals halve |sum wP|
    // and accept at u=0. The fifth proposes the first move at u near 1.
    assert_eq!(single[0].result.ele, [1, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(single[0].accepts, [1, 1, 0, 0, 0]);
    assert_eq!(single[0].result.aw, [0, 1, 0, 0, 0]);
    assert_eq!(single[0].valid[0], 0);
    let recovered = [2, 0, 0, 2, 2, 0, 2, 0, 2, 0];
    assert_eq!(single[1].result.ele, recovered);
    assert_eq!(single[1].accepts, [1; W]);
    assert_eq!(single[1].valid, [1; W * Q]);
    assert_eq!(single[1].result.aw, [0, 2, 1, 1, 1]);
    // Six forced exchanges return to the same labels, crossing the
    // nsite+1 periodic rebuild threshold at different hops per walker.
    assert_eq!(single[2].result.ele, recovered);
    assert_eq!(single[2].accepts, [6; W]);
    assert_eq!(single[2].result.aw, [1, 3, 2, 2, 2]);

    for (step, base) in single.iter().enumerate() {
        let planes: Vec<_> = base
            .result
            .ele
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[up, down]| entries(up as usize, down as usize))
            .flat_map(|p| [0., -p, p, 0.])
            .collect();
        let cpu = pfaffian_inverse_batched(&Backend::CpuPfapack, &planes, 2, Q, W).unwrap();
        let mut pf = vec![0.; Q * W];
        for (rank, actual) in [&left[step], &right[step]].into_iter().enumerate() {
            // The final interval draws fresh XORWOW packets. Exact equality
            // verifies supplied runs did not consume either rank's stream.
            assert_eq!(actual.tape, base.tape);
            assert_eq!(actual.result.ele, base.result.ele);
            assert_eq!(actual.result.aw, base.result.aw);
            assert_eq!(actual.accepts, base.accepts);
            assert_eq!(actual.valid, base.valid);
            close(
                "cached overlap",
                &actual.result.logip,
                &base.result.logip,
                1e-13,
                1e-13,
            );
            for w in 0..W {
                for q in partition_range(Q, 2, rank) {
                    let k = w * Q + q;
                    pf[k] = actual.result.pf[k];
                    let valid = cpu.status[k] == PlaneStatus::Ok;
                    assert_eq!(actual.valid[k], i32::from(valid));
                    if valid {
                        let span = 4 * k..4 * (k + 1);
                        let inverse: Vec<_> = cpu.inv[span.clone()].iter().map(|x| -x).collect();
                        close(
                            "owned inverse",
                            &actual.inv[span.clone()],
                            &inverse,
                            1e-13,
                            1e-13,
                        );
                        close(
                            "single inverse",
                            &actual.inv[span],
                            &base.inv[4 * k..4 * (k + 1)],
                            1e-13,
                            1e-13,
                        );
                    }
                }
            }
        }
        // A few two-slot updates of well-conditioned dyadic planes and
        // one logarithm. The absolute floor covers exact cancellations.
        close("owned Pfaffians", &pf, &base.result.pf, 1e-13, 1e-13);
        for (w, chunk) in pf.as_chunks::<Q>().0.iter().enumerate() {
            let exact: [f64; Q] = std::array::from_fn(|q| {
                let k = w * Q + q;
                if cpu.status[k] == PlaneStatus::Ok {
                    cpu.pf[k]
                } else {
                    0.
                }
            });
            close("CPU Pfaffians", chunk, &exact, 1e-13, 1e-13);
            let signed = |a: &[f64; Q]| a.iter().zip(WEIGHTS).map(|(p, c)| p * c).sum::<f64>();
            let ip = signed(&exact);
            close("signed overlap", &[signed(chunk)], &[ip], 1e-13, 1e-13);
            close(
                "log magnitude",
                &[base.result.logip[w]],
                &[ip.abs().ln()],
                1e-13,
                1e-13,
            );
        }
    }
}
