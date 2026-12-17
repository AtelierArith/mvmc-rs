//! Mixed local and itinerant sites. One five-word proposal per walker makes
//! the final acceptance count the decision for that specific move.
use super::*;
use crate::opt::{
    complex_tests::download,
    dh_tests::{replay_with, Cpu},
    localspin_tests::assert_local_spins,
    physcal::{
        lanczos_tests::corrected::four_electron_input, projected_tests::upload_saved_samples,
    },
};
use std::fs;

const W: usize = 7;
const SINGLES: [i32; 4] = [0, 1, 2, 3];
const BLOCKED: [i32; 4] = [1, 3, 0, 2];
const INITIAL: [[i32; 4]; W] = [
    SINGLES, SINGLES, BLOCKED, SINGLES, SINGLES, SINGLES, SINGLES,
];
// Sites 0 and 2 carry local spins. Word 2 is a rank among the *itinerant*
// empty destinations of the chosen spin. u=0 accepts every legal nonnode.
const TAPE: [[u32; 5]; W] = [
    [0, 0, 0, u32::MAX, 0],        // forbidden source 0
    [0, u32::MAX, 0, u32::MAX, 0], // forbidden source 2
    [0, 0, 0, u32::MAX, 0],        // both up vacancies are local
    [1, 0, 0, u32::MAX, 0],        // 1 → 3, skipping local 2
    [1, u32::MAX, 0, u32::MAX, 0], // 3 → 1, skipping local 0
    [0, 0, 0, 0, 0],               // exchange two local spins
    [1, 0, 0, 0, 0],               // exchange itinerant 1 with local 2
];

fn input(tag: &str) -> (Model, OptConfig) {
    let path = four_electron_input(tag);
    let controls = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&controls)
        .unwrap()
        .replace("NLanczosMode 2", "NLanczosMode 0")
        .replace("Ncond 4", "Ncond 2");
    fs::write(controls, text).unwrap();
    fs::write(
        path.with_file_name("locspn.def"),
        "====\nNlocalSpin 2\n====\nsite flag\n====\n0 1\n1 0\n2 1\n3 0\n",
    )
    .unwrap();
    let cfg = OptConfig {
        walkers: Some(W),
        seed: Some(79),
        interval: Some(1),
        warmup: Some(0),
        nsteps: 1,
        ..Default::default()
    };
    let model =
        Model::prepare_physcal(&path, &cfg, Some(&path.with_file_name("zqp_opt.dat"))).unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
    assert_eq!((model.ns, model.ne, model.nq), (4, 2, 4));
    assert_eq!(model.localspins, [1, 0, 1, 0]);
    assert_eq!(validate(&model, &cfg).unwrap(), W);
    (model, cfg)
}

fn cpu(model: &Model) -> (Vec<i32>, Vec<i32>) {
    let mut cpu = Cpu::new(model, &model.parameters);
    assert_local_spins(model, INITIAL.as_flattened());
    let (labels, accepted, _) = replay_with(
        &mut cpu,
        model,
        INITIAL.as_flattened(),
        TAPE.as_flattened(),
        W,
        1,
        |cpu, row| cpu.factor(&row.iter().map(|&x| i64::from(x)).collect::<Vec<_>>()),
    );
    assert_local_spins(model, &labels);
    (labels, accepted)
}

#[test]
fn two_gpu_local_cpu_tape_filters_both_hop_endpoints() {
    let (model, _) = input("split-local-cpu");
    let (labels, accepted) = cpu(&model);
    assert_eq!(accepted, [0, 0, 0, 1, 1, 1, 1]);
    let expected = [
        SINGLES,
        SINGLES,
        BLOCKED,
        [0, 3, 2, 3],
        [0, 1, 2, 1],
        [2, 1, 0, 3],
        [0, 2, 1, 3],
    ];
    assert_eq!(labels, expected.as_flattened());
}

fn next_words(engine: &mut CudaEngine, live: &mut ResidentInterval) -> Vec<u32> {
    with_raw_exec(engine, "split.local.next", |exec| {
        let mut words = exec.alloc_bytes(16 * 4)?;
        live.rng.fill_u32(exec, &mut words, 16)?;
        download(exec, &words, 16)
    })
    .unwrap()
}

fn run(
    model: Model,
    config: &OptConfig,
    rank: usize,
    endpoint: Option<DeviceExchange>,
) -> (Vec<i32>, Vec<i32>, Vec<u32>) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[rank].id()).unwrap();
    let mut worker = Worker::new(&mut engine, model, config, rank, W).unwrap();
    upload_saved_samples(&mut engine, &worker.live, INITIAL.as_flattened());
    let live = &mut worker.live.resident;
    if let Some(endpoint) = endpoint {
        with_raw_exec(&mut engine, "split.local.tape", |exec| {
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
    let labels = live.snapshot(&mut engine).unwrap().ele;
    assert_local_spins(&worker.live.model, &labels);
    let accepts = live.accepted(&mut engine).unwrap();
    (labels, accepts, next_words(&mut engine, live))
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_local_supplied_tape_matches_cpu_single_and_next_rng() {
    let (model, config) = input("split-local-tape");
    let [root, _] = partition::devices(&config).unwrap();
    let (labels, accepts) = cpu(&model);
    // The supplied packet must leave XORWOW at the initialization boundary.
    let next = {
        let mut engine = CudaEngine::open(root).unwrap();
        let mut fresh = Worker::new(&mut engine, model.clone(), &config, 0, W).unwrap();
        next_words(&mut engine, &mut fresh.live.resident)
    };
    let single = run(model.clone(), &config, 0, None);
    assert_eq!(single, (labels, accepts, next));
    let [left, right] = DeviceExchange::pair();
    let other = model.clone();
    std::thread::scope(|scope| {
        let cfg = &config;
        let peer = scope.spawn(move || run(other, cfg, 1, Some(right)));
        assert_eq!(run(model, cfg, 0, Some(left)), single);
        assert_eq!(peer.join().unwrap(), single);
    });
}
