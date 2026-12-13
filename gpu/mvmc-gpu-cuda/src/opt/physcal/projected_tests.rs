//! Real projected paths 4–6 against independent C 1.5.0 fixtures.
use super::*;
use crate::opt::scope_tests::edited_from;
use std::fs;
use std::time::Instant;
use tenferro_ext::raw_exec::raw_exec_counters;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/projected_update_809")
}

fn input() -> PathBuf {
    edited_from(
        &root().join("tj/namelist.def"),
        "projected-path4",
        &[("modpara.def", "NLanczosMode   2", "NLanczosMode   0")],
    )
}

fn initialize(
    backend: &mut CudaEngine,
    path: &Path,
    walkers: usize,
    steps: usize,
) -> (State, Measurement) {
    let config = OptConfig {
        walkers: Some(walkers),
        nsteps: steps,
        seed: Some(891),
        warmup: Some(8),
        interval: Some(4),
        initial_def: InitialDef::None,
        ..Default::default()
    };
    let model =
        Model::prepare_physcal(path, &config, Some(&path.with_file_name("initial.def"))).unwrap();
    let operators = Operators::prepare(&model).unwrap();
    let mut state = State::prepare_with_derivatives(backend, model, &config, false).unwrap();
    state.resident.delayed_updates = false;
    state.initialize(backend).unwrap();
    let measurement = Measurement::prepare(backend, operators, &state, true).unwrap();
    (state, measurement)
}

pub(super) fn upload_saved_samples(backend: &mut CudaEngine, state: &State, samples: &[i32]) {
    let sampler = &state.resident.sampler;
    let walkers = sampler.geom.walkers;
    assert_eq!(samples.len(), walkers * sampler.geom.n);
    with_raw_exec(backend, "projected.c_samples", |exec| {
        // SAFETY: each supplied slice fills exactly its allocation.
        unsafe {
            exec.upload(exec.ptr(&sampler.ele)?, samples)?;
            exec.upload(exec.ptr(&sampler.rebuild)?, &vec![1i32; walkers])?;
        }
        let module = crate::load_module(exec, INTERVAL_MODULE, INTERVAL_KERNELS)?;
        state.resident.enqueue_rebuild(exec, &module)?;
        let module = crate::load_module(exec, SOURCE, KERNELS)?;
        state.counts(exec, &module)
    })
    .unwrap();
}

#[test]
fn resident_projected_path4_has_bounded_scope() {
    let path = input();
    let model = Model::prepare_physcal(&path, &OptConfig::default(), None).unwrap();
    assert_eq!(model.projected_path, 4);
    let mut full = model.data.clone();
    full.modpara.nelec = full.modpara.nsite / 2;
    assert!(Model::from_data(full, model.seed)
        .err()
        .unwrap()
        .contains("nonempty hole sector"));
    for update in [5, 6] {
        let mut data = model.data.clone();
        data.modpara.nex_update_path = update;
        assert_eq!(
            Model::from_data(data, model.seed).unwrap().projected_path,
            update as i32
        );
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for projected t-J proposal and PhysCal comparison against C 1.5.0"]
fn resident_projected_path4_matches_c() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let path = input();
    let expected = root().join("expected/tj");
    let samples = c_saved_samples(&expected);
    let (mut state, measurement) = initialize(&mut backend, &path, samples.len() / 2, 1);
    upload_saved_samples(&mut backend, &state, &samples);
    assert_c_measurement(&mut backend, &state, &measurement, &expected);
    let rows: Vec<Vec<u32>> = fs::read_to_string(root().join("path4_packets.txt"))
        .unwrap()
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect()
        })
        .collect();
    let walkers = state.resident.sampler.geom.walkers;
    let initial = samples[..2].repeat(walkers);
    // Replay each C candidate from the same configuration. Its Metropolis
    // word is zero for a valid proposal, placing the decision outside rounding ambiguity.
    state.resident.sampler.total_hops = 1;
    for row in rows {
        let [draws, from, to, spin, rejected] = row[..5] else {
            unreachable!()
        };
        assert_eq!(initial[spin as usize], from as i32);
        if rejected == 0 {
            assert_eq!(row[5 + draws as usize], 0);
        }
        upload_saved_samples(&mut backend, &state, &initial);
        state
            .resident
            .advance_with_tape(&mut backend, &row[5..].repeat(walkers))
            .unwrap();
        let mut pair = [initial[0], initial[1]];
        if rejected == 0 {
            pair[spin as usize] = to as i32;
        }
        assert_eq!(
            state.resident.snapshot(&mut backend).unwrap().ele,
            pair.repeat(walkers)
        );
        assert_eq!(
            state.resident.accepted(&mut backend).unwrap(),
            vec![1 - rejected as i32; walkers]
        );
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for resident t-J path-4 RNG repeatability and traffic"]
fn resident_projected_path4_repeats_without_window_transfers() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let path = input();
    let mut run = || {
        let free = |backend: &mut CudaEngine| {
            with_raw_exec(backend, "projected.mem_get_info", |_| {
                cudarc::driver::result::mem_get_info()
                    .map(|(bytes, _)| bytes)
                    .map_err(|e| tenferro_tensor::Error::unsupported("mem_get_info", e.to_string()))
            })
            .unwrap()
        };
        let free_before = free(&mut backend);
        let start_total = Instant::now();
        let total_before = raw_exec_counters();
        let (mut state, mut measurement) = initialize(&mut backend, &path, 64, 20);
        let init_traffic = raw_exec_counters() - total_before;
        let free_resident = free(&mut backend);
        let before = raw_exec_counters();
        let start = Instant::now();
        measurement.run(&mut backend, &mut state).unwrap();
        let traffic = raw_exec_counters() - before;
        eprintln!(
            "t-J path 4 PhysCal, 64 walkers and 20 windows: {:?}, {traffic:?}",
            start.elapsed()
        );
        assert_eq!(traffic.upload_calls, 0);
        assert_eq!(traffic.download_calls, 0);
        assert_eq!(traffic.synchronizations, 1);
        let observed = measurement.result(&mut backend, &state).unwrap();
        eprintln!("t-J path 4 PhysCal end to end: {:?}, init traffic {init_traffic:?}, run/result traffic {:?}, device used delta {} bytes, projected tape {} bytes",
            start_total.elapsed(), raw_exec_counters() - before,
            free_before as i64 - free_resident as i64, 64 * 8 * (4 * 4 + 5) * 4);
        let samples = state.resident.snapshot(&mut backend).unwrap().ele;
        assert!(samples
            .as_chunks::<2>()
            .0
            .iter()
            .all(|pair| pair[0] != pair[1]));
        (
            samples,
            observed.energy,
            observed.green_one,
            observed.green_two,
        )
    };
    assert_eq!(run(), run());
    let opt = OptConfig {
        walkers: Some(64),
        nsteps: 2,
        seed: Some(891),
        warmup: Some(8),
        interval: Some(4),
        initial_def: InitialDef::None,
        ..Default::default()
    };
    let run_opt = || {
        let start = Instant::now();
        let stats = raw_exec_counters();
        let result =
            run_gpu_para_opt_from_namelist(path.with_file_name("namelist_opt.def"), opt.clone())
                .unwrap();
        eprintln!(
            "t-J path 4 Opt, 64 walkers and two updates: {:?}, {:?}",
            start.elapsed(),
            raw_exec_counters() - stats
        );
        assert!(result.energies.iter().all(|x| x.is_finite()));
        (result.energies, result.parameters)
    };
    assert_eq!(run_opt(), run_opt());
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for path-4 RNG packet consumption"]
fn resident_projected_path4_consumes_whole_xorwow_packets() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let path = input();
    assert_whole_xorwow_packets(&mut backend, &path, 4 * 4 + 5);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

fn assert_whole_xorwow_packets(backend: &mut CudaEngine, path: &Path, width: usize) {
    let walkers = 3;
    let (mut actual, _) = initialize(backend, path, walkers, 1);
    let (mut replay, _) = initialize(backend, path, walkers, 1);
    let words = walkers * actual.resident.sampler.total_hops * width;
    let mut read_rng = |state: &mut State, len| {
        let mut words = vec![0u32; len];
        with_raw_exec(backend, "projected.rng_oracle", |exec| {
            let mut buffer = exec.alloc_bytes(len * size_of::<u32>())?;
            state.resident.rng.fill_u32(exec, &mut buffer, len)?;
            // SAFETY: buffer and host slice have exactly len entries.
            unsafe { exec.download(&mut words, exec.ptr(&buffer)?) }
        })
        .unwrap();
        words
    };
    let tape = read_rng(&mut replay, words);
    let following = read_rng(&mut replay, 32);
    actual.resident.advance(backend).unwrap();
    replay.resident.advance_with_tape(backend, &tape).unwrap();
    let got = actual.resident.snapshot(backend).unwrap();
    let expected = replay.resident.snapshot(backend).unwrap();
    assert_eq!(got.ele, expected.ele);
    assert_eq!(got.aw, expected.aw);
    let mut next = vec![0u32; 32];
    with_raw_exec(backend, "projected.rng_next", |exec| {
        let mut buffer = exec.alloc_bytes(next.len() * size_of::<u32>())?;
        actual
            .resident
            .rng
            .fill_u32(exec, &mut buffer, next.len())?;
        // SAFETY: buffer and host slice have exactly 32 entries.
        unsafe { exec.download(&mut next, exec.ptr(&buffer)?) }
    })
    .unwrap();
    assert_eq!(next, following);
}

fn c_saved_samples(reference: &Path) -> Vec<i32> {
    fs::read_to_string(reference.join("state.txt"))
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect()
}

pub(super) fn assert_c_measurement(
    backend: &mut CudaEngine,
    state: &State,
    measurement: &Measurement,
    expected: &Path,
) {
    with_raw_exec(backend, "projected.c_observe", |exec| {
        measurement.observe(exec, state, 0)
    })
    .unwrap();
    let measured = measurement.result(backend, state).unwrap();
    let read = |name| fs::read_to_string(expected.join(name)).unwrap();
    let energy = read("zvo_out_001.dat");
    let energy: Vec<f64> = energy
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let close = |got: f64, reference: f64| {
        // The corresponding CPU fixture uses a 2e-13 absolute/relative bound.
        assert!(
            (got - reference).abs() <= 2e-13 + 2e-13 * reference.abs(),
            "{got:.17e} vs C {reference:.17e}"
        );
    };
    close(measured.energy, energy[0]);
    close(measured.energy_second_moment, energy[2]);
    for (actual, name, columns) in [
        (&measured.green_one, "zvo_cisajs_001.dat", 4),
        (&measured.green_two, "zvo_cisajscktalt_001.dat", 8),
    ] {
        let text = read(name);
        assert_eq!(actual.len(), text.lines().count(), "{name}");
        for (&got, row) in actual.iter().zip(text.lines()) {
            close(
                got,
                row.split_whitespace()
                    .nth(columns)
                    .unwrap()
                    .parse()
                    .unwrap(),
            );
        }
    }
}

#[test]
#[ignore = "requires CUDA for real projected paths 5 and 6 and their C fixtures"]
fn resident_projected_path56_matches_c() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let full = edited_from(
        &root().join("tj/namelist_tj5full.def"),
        "projected-path5",
        &[],
    )
    .with_file_name("namelist_tj5full.def");
    let holes = edited_from(
        &root().join("tj/namelist.def"),
        "projected-path5-holes",
        &[
            ("modpara.def", "NLanczosMode   2", "NLanczosMode   0"),
            ("modpara.def", "NExUpdatePath  4", "NExUpdatePath  5"),
        ],
    );
    let pair = edited_from(
        &root().join("pair/namelist.def"),
        "projected-path6",
        &[("modpara.def", "NLanczosMode   2", "NLanczosMode   0")],
    );
    assert_whole_xorwow_packets(&mut backend, &holes, 4 * 4 + 6);
    assert_whole_xorwow_packets(&mut backend, &pair, 4 * 4 + 4);
    for (path, reference, ne) in [
        (&full, Some("tj5full"), 2),
        (&holes, None, 1),
        (&pair, Some("pair"), 2),
    ] {
        let (mut state, measurement) = initialize(&mut backend, path, 64, 1);
        if let Some(reference) = reference {
            let expected = root().join("expected").join(reference);
            let samples = c_saved_samples(&expected);
            upload_saved_samples(&mut backend, &state, &samples);
            assert_c_measurement(&mut backend, &state, &measurement, &expected);
        }
        let path_number = state.model.projected_path as u32;
        let walkers = state.resident.sampler.geom.walkers;
        state.resident.sampler.total_hops = 1;
        let packets = fs::read_to_string(root().join("path56_packets.txt")).unwrap();
        let mut replayed = 0;
        for line in packets.lines() {
            let row: Vec<u32> = line
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            if row[..2] != [path_number, ne as u32] {
                continue;
            }
            replayed += 1;
            let n = 2 * ne;
            let initial: Vec<i32> = row[4..4 + n].iter().map(|&x| x as i32).collect();
            let expected: Vec<i32> = row[4 + n..4 + 2 * n].iter().map(|&x| x as i32).collect();
            let tape = &row[4 + 2 * n..];
            if row[3] == 0 {
                assert_eq!(tape[row[2] as usize], 0);
            }
            upload_saved_samples(&mut backend, &state, &initial.repeat(walkers));
            state
                .resident
                .advance_with_tape(&mut backend, &tape.repeat(walkers))
                .unwrap();
            assert_eq!(
                state.resident.snapshot(&mut backend).unwrap().ele,
                expected.repeat(walkers)
            );
            assert_eq!(
                state.resident.accepted(&mut backend).unwrap(),
                vec![1 - row[3] as i32; walkers]
            );
        }
        assert!(replayed > 0);
        let advance = |backend: &mut CudaEngine| {
            let start = Instant::now();
            let (mut state, mut measurement) = initialize(backend, path, walkers, 20);
            let initial = raw_exec_counters();
            let windows = Instant::now();
            measurement.run(backend, &mut state).unwrap();
            let traffic = raw_exec_counters() - initial;
            assert_eq!(traffic.upload_calls, 0);
            assert_eq!(traffic.download_calls, 0);
            assert_eq!(traffic.synchronizations, 1);
            eprintln!(
                "projected path {path_number} ({ne} per spin), 20 PhysCal windows: {:?}, {traffic:?}",
                windows.elapsed()
            );
            let value = measurement.result(backend, &state).unwrap();
            eprintln!(
                "projected path {path_number} ({ne} per spin), PhysCal end-to-end: {:?}",
                start.elapsed()
            );
            let config = state.resident.snapshot(backend).unwrap().ele;
            for row in config.chunks_exact(2 * ne) {
                let mut up = row[..ne].to_vec();
                let mut down = row[ne..].to_vec();
                up.sort_unstable();
                down.sort_unstable();
                if path_number == 6 {
                    assert_eq!(up, down);
                } else {
                    assert!(up.iter().all(|site| !down.contains(site)));
                }
            }
            (config, value.energy)
        };
        let (first, first_energy) = advance(&mut backend);
        let (second, second_energy) = advance(&mut backend);
        assert_eq!(first, second);
        assert!((first_energy - second_energy).abs() < 1e-12);

        let modpara = if path == &full {
            "modpara_tj5full.def"
        } else {
            "modpara.def"
        };
        let opt_path = edited_from(
            path,
            &format!("projected-path{path_number}-{ne}-opt"),
            &[(modpara, "NVMCCalMode    1", "NVMCCalMode    0")],
        );
        let opt_path = opt_path.with_file_name(path.file_name().unwrap());
        let config = OptConfig {
            walkers: Some(walkers),
            nsteps: 2,
            seed: Some(891),
            warmup: Some(8),
            interval: Some(4),
            initial_def: InitialDef::None,
            ..Default::default()
        };
        let run_opt = || {
            let result = run_gpu_para_opt_from_namelist(&opt_path, config.clone()).unwrap();
            assert_eq!(result.energies.len(), 2);
            assert!(result.energies.iter().all(|x| x.is_finite()));
            (result.energies, result.parameters)
        };
        assert_eq!(run_opt(), run_opt());
        fs::remove_dir_all(opt_path.parent().unwrap()).unwrap();
    }
    for path in [full, holes, pair] {
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
