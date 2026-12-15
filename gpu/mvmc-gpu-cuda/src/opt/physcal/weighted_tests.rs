//! C 1.5 weighted local-spin updates and resident XORWOW packets.
use super::projected_tests::{assert_c_measurement, upload_saved_samples};
use super::*;
use crate::opt::scope_tests::edited_from;
use std::{fs, time::Instant};
use tenferro_ext::raw_exec::raw_exec_counters;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/update_weight_809")
}

fn initial() -> PathBuf {
    fixture().join("../nbody_fsz_809/initial_real.dat")
}

fn sampling(walkers: usize, steps: usize) -> OptConfig {
    OptConfig {
        walkers: Some(walkers),
        nsteps: steps,
        seed: Some(2468),
        warmup: Some(4),
        interval: Some(4),
        initial_def: InitialDef::None,
        ..Default::default()
    }
}

fn model(config: &OptConfig) -> Model {
    Model::prepare_physcal(
        &fixture().join("namelist_cuda.def"),
        config,
        Some(&initial()),
    )
    .unwrap()
}

fn initialize(
    backend: &mut CudaEngine,
    config: &OptConfig,
    weights: Option<[f64; 3]>,
    mut model: Model,
) -> State {
    if let Some(weights) = weights {
        let mut data = model.data.clone();
        data.update_weights = Some(weights);
        let params = model.parameters.clone();
        model = Model::from_data(data, model.seed).unwrap();
        model.parameters = params;
    }
    let mut state = State::prepare_with_derivatives(backend, model, config, false).unwrap();
    state.resident.delayed_updates = false;
    state.initialize(backend).unwrap();
    state
}

#[test]
fn resident_weighted_path2_validates_selector_before_cuda() {
    let model = model(&sampling(64, 1));
    assert_eq!(model.weighted_moves, 2);
    assert_eq!(model.exchange, 1.0 / 3.0);
    assert_eq!(model.flip, 1.0 / 3.0);
    let mut data = model.data.clone();
    data.update_weights = Some([0.0, 1.0, 0.0]);
    let local = Model::from_data(data.clone(), model.seed).unwrap();
    assert_eq!(local.weighted_moves, 1);
    assert_eq!((local.exchange, local.flip), (0.0, 1.0));
    data.modpara.nex_update_path = 1;
    assert!(Model::from_data(data, model.seed)
        .err()
        .unwrap()
        .contains("requires NExUpdatePath=2"));
}

#[test]
#[ignore = "requires CUDA for weighted path 2"]
fn resident_weighted_path2_replays_selectors_and_rng() {
    check_selectors(model);
}

#[test]
#[ignore = "requires CUDA for complex weighted local and pair flips"]
fn resident_weighted_path2_complex_replays_selectors_and_rng() {
    let source = fixture().join("namelist_cuda.def");
    let input = edited_from(&source, "complex-weighted", &[]);
    let namelist = fs::read_to_string(source)
        .unwrap()
        .replace("../", &format!("{}/../", fixture().display()))
        .replace("orbital_real.def", "orbital_complex.def");
    let spin = fixture().join("../spinjastrow_820/spinjastrow.def");
    fs::write(
        &input,
        format!("{namelist}\nSpinJastrow {}\n", spin.display()),
    )
    .unwrap();
    let orbitals = fs::read_to_string(initial().with_file_name("initial_complex.dat")).unwrap();
    let (header, values) = orbitals.split_once('\n').unwrap();
    let parameters = input.with_file_name("spin_parameters.dat");
    fs::write(&parameters, format!("{header}\n-0.125 0 0\n{values}")).unwrap();
    check_selectors(|config| {
        let m = Model::prepare_physcal(&input, config, Some(&parameters)).unwrap();
        assert!(m.complex);
        m
    });
    fs::remove_dir_all(input.parent().unwrap()).unwrap();
}

fn check_selectors(base: impl Fn(&OptConfig) -> Model) {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let config = sampling(8, 1);
    let initial = [0, 1, 6, 7];
    let lower = u32::MAX / 3;
    let upper = 2 * lower + 1;
    for (weights, select, partner, expected, accepted) in [
        (None, lower, 2, [2, 1, 4, 7], 1),
        (None, lower + 1, 2, [4, 1, 6, 7], 1),
        (None, upper - 1, 2, [4, 1, 6, 7], 1),
        (None, upper, 0, [4, 5, 6, 7], 1),
        (None, upper, 1, initial, 0),
        (Some([0.0, 0.0, 1.0]), 0, 0, [4, 5, 6, 7], 1),
        (Some([0.0, 1.0, 0.0]), u32::MAX, 0, [4, 1, 6, 7], 1),
        (Some([1.0, 0.0, 0.0]), u32::MAX, 2, [2, 1, 4, 7], 1),
    ] {
        let mut state = initialize(&mut backend, &config, weights, base(&config));
        state.resident.sampler.total_hops = 1;
        upload_saved_samples(&mut backend, &state, &initial.repeat(8));
        let tape = [0, 0, partner, select, 0].repeat(8);
        state
            .resident
            .advance_with_tape(&mut backend, &tape)
            .unwrap();
        assert_eq!(
            state.resident.snapshot(&mut backend).unwrap().ele,
            expected.repeat(8)
        );
        assert_eq!(
            state.resident.accepted(&mut backend).unwrap(),
            vec![accepted; 8]
        );
    }

    let weights = Some([0.0, 0.0, 1.0]);
    if base(&config).complex {
        // For 0167 -> 4567 the four-slot Pfaffian expansion
        // (ab)(cd) - (ac)(bd) + (ad)(bc) gives |Pf'/Pf|² = 0.04825038...
        // Sum_{i<j} m_i m_j rises from -2 to 6, so multiply by exp(-2).
        // The resulting 0.00653... straddles these two decisions. Counting
        // both flips at the first site would incorrectly accept both.
        for (word, expected) in [(1 << 24, [4, 5, 6, 7]), (1 << 25, initial)] {
            let mut state = initialize(&mut backend, &config, weights, base(&config));
            state.resident.sampler.total_hops = 1;
            upload_saved_samples(&mut backend, &state, &initial.repeat(8));
            let tape = [0, 0, 0, 0, word].repeat(8);
            state
                .resident
                .advance_with_tape(&mut backend, &tape)
                .unwrap();
            assert_eq!(
                state.resident.snapshot(&mut backend).unwrap().ele,
                expected.repeat(8)
            );
        }
    }
    let mut actual = initialize(&mut backend, &config, weights, base(&config));
    let mut oracle = initialize(&mut backend, &config, weights, base(&config));
    let read_rng = |backend: &mut CudaEngine, state: &mut State, len| {
        let mut words = vec![0u32; len];
        with_raw_exec(backend, "weighted.rng", |exec| {
            let mut buffer = exec.alloc_bytes(len * size_of::<u32>())?;
            state.resident.rng.fill_u32(exec, &mut buffer, len)?;
            // SAFETY: buffer and output have exactly len words.
            unsafe { exec.download(&mut words, exec.ptr(&buffer)?) }
        })
        .unwrap();
        words
    };
    let tape = read_rng(
        &mut backend,
        &mut oracle,
        8 * actual.resident.sampler.total_hops * 5,
    );
    let following = read_rng(&mut backend, &mut oracle, 32);
    actual.resident.advance(&mut backend).unwrap();
    oracle
        .resident
        .advance_with_tape(&mut backend, &tape)
        .unwrap();
    assert_eq!(
        actual.resident.snapshot(&mut backend).unwrap().ele,
        oracle.resident.snapshot(&mut backend).unwrap().ele
    );
    assert_eq!(read_rng(&mut backend, &mut actual, 32), following);
}

#[test]
#[ignore = "requires CUDA for C observables and resident traffic"]
fn resident_weighted_path2_matches_c_observables_and_repeats() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let expected = fixture().join("expected_cuda");
    let samples: Vec<i32> = fs::read_to_string(expected.join("saved_rs.txt"))
        .unwrap()
        .split_whitespace()
        .map(|word| word.parse().unwrap())
        .collect();
    let walkers = samples.len() / 4;
    let config = sampling(walkers, 1);
    let state = initialize(&mut backend, &config, None, model(&config));
    let operators = Operators::prepare(&state.model).unwrap();
    let measurement = Measurement::prepare(&mut backend, operators, &state, true).unwrap();
    upload_saved_samples(&mut backend, &state, &samples);
    assert_c_measurement(&mut backend, &state, &measurement, &expected);

    let mut replay = || {
        let start = Instant::now();
        let config = sampling(64, 20);
        let mut state = initialize(&mut backend, &config, None, model(&config));
        let operators = Operators::prepare(&state.model).unwrap();
        let mut measurement = Measurement::prepare(&mut backend, operators, &state, true).unwrap();
        let before = raw_exec_counters();
        measurement.run(&mut backend, &mut state).unwrap();
        let traffic = raw_exec_counters() - before;
        assert_eq!(traffic.upload_bytes, 0);
        assert_eq!(traffic.download_bytes, 0);
        assert_eq!(traffic.synchronizations, 1);
        let value = measurement.result(&mut backend, &state).unwrap();
        eprintln!(
            "weighted path 2, 64 walkers and 20 PhysCal windows: {:?}, {traffic:?}",
            start.elapsed()
        );
        let config = state.resident.snapshot(&mut backend).unwrap().ele;
        let (rows, remainder) = config.as_chunks::<4>();
        assert!(remainder.is_empty());
        assert!(rows.iter().all(|row| {
            let mut sites = row.map(|rs| rs % 4);
            sites.sort_unstable();
            sites == [0, 1, 2, 3]
        }));
        (config, value.energy, value.green_one, value.green_two)
    };
    assert_eq!(replay(), replay());

    let source = fixture().join("namelist_cuda.def");
    let opt = edited_from(
        &source,
        "weighted-path2-opt",
        &[("modpara.def", "NVMCCalMode    1", "NVMCCalMode    0")],
    );
    let namelist = fs::read_to_string(source)
        .unwrap()
        .replace("../", &format!("{}/../", fixture().display()));
    fs::write(&opt, namelist).unwrap();
    let config = OptConfig {
        initial_def: InitialDef::Path(initial()),
        ..sampling(64, 2)
    };
    let run_opt = || {
        let result = run_gpu_para_opt_from_namelist(&opt, config.clone()).unwrap();
        assert_eq!(result.energies.len(), 2);
        assert!(result.energies.iter().all(|value| value.is_finite()));
        (result.energies, result.parameters)
    };
    assert_eq!(run_opt(), run_opt());
    fs::remove_dir_all(opt.parent().unwrap()).unwrap();
}
