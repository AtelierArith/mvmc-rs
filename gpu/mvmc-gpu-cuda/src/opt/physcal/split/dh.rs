//! One proposal per walker distinguishes the DH2 and DH4 decisions from
//! an unchanged Slater overlap model with both correlation tables disabled.
use super::*;
use crate::opt::{
    complex_tests::download,
    dh_tests::{replay, Cpu},
    physcal::{
        lanczos_tests::corrected::four_electron_input, projected_tests::upload_saved_samples,
    },
};
use std::fs;

const W: usize = 5;
const INITIAL: [i32; 4] = [0, 1, 2, 3];
// Up electron 0 hops to either 2 or 3, or exchanges with down electron 2.
// The last two walkers force the same two hops with u=0.
const TAPE: [[u32; 5]; W] = [
    [0, 0, 0, u32::MAX, 4096],
    [0, 0, 1, u32::MAX, 4096],
    [0, 0, 0, 0, 1 << 28],
    [0, 0, 0, u32::MAX, 0],
    [0, 0, 1, u32::MAX, 0],
];

fn input(tag: &str) -> (Model, OptConfig) {
    let path = four_electron_input(tag);
    let controls = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&controls).unwrap();
    fs::write(controls, text.replace("NLanczosMode 2", "NLanczosMode 0")).unwrap();
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/projected");
    for file in ["dh2.def", "dh4.def"] {
        fs::copy(root.join(file), path.with_file_name(file)).unwrap();
    }
    let names = fs::read_to_string(&path).unwrap();
    fs::write(&path, format!("{names}\nDH2 dh2.def\nDH4 dh4.def\n")).unwrap();
    let restart = path.with_file_name("zqp_opt.dat");
    let record = fs::read_to_string(&restart).unwrap();
    let mut fields: Vec<_> = record.split_whitespace().collect();
    // Two energy triples and Gutzwiller precede the DH2 and DH4 blocks.
    fields.splice(9..9, ["0"; 3 * (6 + 10)]);
    fs::write(&restart, fields.join(" ") + "\n").unwrap();
    let config = OptConfig {
        walkers: Some(W),
        seed: Some(79),
        interval: Some(1),
        warmup: Some(0),
        nsteps: 1,
        ..Default::default()
    };
    let mut model = Model::prepare_physcal(&path, &config, Some(&restart)).unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
    assert_eq!(
        (model.ns, model.ne, model.nq, model.n2, model.n4),
        (4, 2, 4, 1, 1)
    );
    assert_eq!(validate(&model, &config).unwrap(), W);

    // Isolate the counters after parameter synchronization. A holon at 0
    // sees no DH2 doublon for 0→2 and one DH4 doublon for 0→3. The DH4
    // table lists the opposite site twice, so 0→2 belongs to another bin.
    model.parameters[..model.nproj].fill(0.);
    model.parameters[1] = -16.;
    model.parameters[1 + 6 + 2] = -16.;
    (model, config)
}

fn cpu(model: &Model) -> (Vec<i32>, Vec<i32>) {
    let mut cpu = Cpu::new(model, &model.parameters);
    let (ele, accepted, margin) = replay(
        &mut cpu,
        model,
        &INITIAL.repeat(W),
        TAPE.as_flattened(),
        W,
        1,
    );
    // All three nonzero-u decisions have ample separation in log space.
    assert!(margin > 0.5, "log margin {margin}");
    (ele, accepted)
}

#[test]
fn two_gpu_dh_cpu_tape_distinguishes_each_factor_and_exchange() {
    let (mut model, _) = input("split-dh-cpu");
    let (ele, accepted) = cpu(&model);
    assert_eq!(accepted, [0, 0, 1, 1, 1]);
    assert_eq!(&ele[8..12], &[2, 1, 0, 3]);
    // Remove only DH2, then both. replay also verifies that the exchange
    // leaves every DH counter invariant by fully recounting the proposal.
    model.parameters[1] = 0.;
    assert_eq!(cpu(&model).1, [1, 0, 1, 1, 1]);
    model.parameters[1 + 6 + 2] = 0.;
    assert_eq!(cpu(&model).1, [1; W]);
}

fn run(
    model: Model,
    config: &OptConfig,
    rank: usize,
    endpoint: Option<DeviceExchange>,
) -> (Vec<i32>, Vec<i32>, Vec<u32>) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[rank].id()).unwrap();
    let mut worker = Worker::new(&mut engine, model, config, rank, W).unwrap();
    upload_saved_samples(&mut engine, &worker.live, &INITIAL.repeat(W));
    let live = &mut worker.live.resident;
    if let Some(endpoint) = endpoint {
        with_raw_exec(&mut engine, "split.dh.tape", |exec| {
            sample(
                exec,
                live,
                endpoint,
                worker.owned.clone(),
                &worker.packet,
                [0, 1],
                Some(TAPE.as_flattened()),
            )
        })
        .unwrap();
    } else {
        live.advance_with_tape(&mut engine, TAPE.as_flattened())
            .unwrap();
    }
    let ele = live.snapshot(&mut engine).unwrap().ele;
    let accepts = live.accepted(&mut engine).unwrap();
    let next = with_raw_exec(&mut engine, "split.dh.next", |exec| {
        let mut words = exec.alloc_bytes(16 * 4)?;
        live.rng.fill_u32(exec, &mut words, 16)?;
        download(exec, &words, 16)
    })
    .unwrap();
    (ele, accepts, next)
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_dh_supplied_tape_matches_cpu_single_and_next_rng() {
    let (model, config) = input("split-dh-tape");
    partition::devices(&config).unwrap();
    let (ele, accepts) = cpu(&model);
    let single = run(model.clone(), &config, 0, None);
    assert_eq!(single.0, ele);
    assert_eq!(single.1, accepts);

    let [left, right] = DeviceExchange::pair();
    let other = model.clone();
    std::thread::scope(|scope| {
        let cfg = &config;
        let peer = scope.spawn(move || run(other, cfg, 1, Some(right)));
        assert_eq!(run(model, cfg, 0, Some(left)), single);
        assert_eq!(peer.join().unwrap(), single);
    });
}
