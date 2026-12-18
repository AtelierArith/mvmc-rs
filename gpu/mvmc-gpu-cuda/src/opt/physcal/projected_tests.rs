//! Real and complex projected paths 4–6 against independent C 1.5.0 fixtures.
use super::*;
use crate::opt::complex_tests::Cpu;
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
    replay_path4(&mut backend, &mut state);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

fn replay_path4(backend: &mut CudaEngine, state: &mut State) {
    let samples = c_saved_samples(&root().join("expected/tj"));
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
        upload_saved_samples(backend, state, &initial);
        state
            .resident
            .advance_with_tape(backend, &row[5..].repeat(walkers))
            .unwrap();
        let mut pair = [initial[0], initial[1]];
        if rejected == 0 {
            pair[spin as usize] = to as i32;
        }
        assert_eq!(
            state.resident.snapshot(backend).unwrap().ele,
            pair.repeat(walkers)
        );
        assert_eq!(
            state.resident.accepted(backend).unwrap(),
            vec![1 - rejected as i32; walkers]
        );
    }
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
    close(measured.energy_imag, energy[1]);
    close(measured.energy_second_moment, energy[2]);
    if !measured.green_n_body.is_empty() {
        let text = read("zvo_NBodyG_001.dat");
        assert_eq!(measured.green_n_body.len(), text.lines().count());
        for (i, row) in text.lines().enumerate() {
            let mut fields = row.split_whitespace().rev();
            close(
                measured.green_n_body_imag[i],
                fields.next().unwrap().parse().unwrap(),
            );
            close(
                measured.green_n_body[i],
                fields.next().unwrap().parse().unwrap(),
            );
        }
    }
    for (actual, imaginary, name, columns) in [
        (
            &measured.green_one,
            &measured.green_one_imag,
            "zvo_cisajs_001.dat",
            4,
        ),
        (
            &measured.green_two,
            &measured.green_two_imag,
            "zvo_cisajscktalt_001.dat",
            8,
        ),
    ] {
        if actual.is_empty() && state.model.fsz {
            continue;
        }
        let text = read(name);
        assert_eq!(actual.len(), text.lines().count(), "{name}");
        assert_eq!(actual.len(), imaginary.len());
        for ((&re, &im), row) in actual.iter().zip(imaginary).zip(text.lines()) {
            let mut fields = row.split_whitespace().skip(columns);
            close(re, fields.next().unwrap().parse().unwrap());
            close(im, fields.next().unwrap().parse().unwrap());
        }
    }
}

#[test]
#[ignore = "requires CUDA for real projected paths 5 and 6 and their C fixtures"]
fn resident_projected_path56_matches_c() {
    check_projected(false);
}

#[test]
fn resident_projected_complex_accepts_both_public_runners() {
    for (path, family, name) in [
        (4, "tj", "tj5complex"),
        (5, "tj", "tj5complex"),
        (6, "pair", "paircomplex"),
    ] {
        let input = root().join(family).join(format!("namelist_{name}.def"));
        let modpara = if path == 6 {
            "modpara.def"
        } else {
            "modpara_tj5complex.def"
        };
        let mut edits = vec![(modpara, "NLanczosMode   2", "NLanczosMode   0")];
        if path == 4 {
            edits.push((modpara, "NExUpdatePath  5", "NExUpdatePath  4"));
        }
        for opt in [false, true] {
            if opt {
                edits.push((modpara, "NVMCCalMode    1", "NVMCCalMode    0"));
            }
            let file = edited_from(&input, "complex-projected-scope", &edits)
                .with_file_name(input.file_name().unwrap());
            let config = OptConfig {
                initial_def: InitialDef::None,
                ..Default::default()
            };
            let model = if opt {
                Model::prepare(&file, &config)
            } else {
                Model::prepare_physcal(&file, &config, None)
            }
            .unwrap();
            assert!(model.complex && !model.fsz);
            assert_eq!(model.projected_path, path);
            fs::remove_dir_all(file.parent().unwrap()).unwrap();
        }
    }
}

#[test]
#[ignore = "requires CUDA for projected complex paths 4–6 with C packets and complex C configurations"]
fn resident_projected_complex_matches_c() {
    check_projected(true);
}

fn check_projected(complex: bool) {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let full = edited_from(
        &root().join("tj/namelist_tj5full.def"),
        &format!("projected-path5-{complex}"),
        &[],
    )
    .with_file_name("namelist_tj5full.def");
    let holes = edited_from(
        &root().join("tj/namelist.def"),
        &format!("projected-path5-holes-{complex}"),
        &[
            ("modpara.def", "NLanczosMode   2", "NLanczosMode   0"),
            ("modpara.def", "NExUpdatePath  4", "NExUpdatePath  5"),
        ],
    );
    let pair = edited_from(
        &root().join("pair/namelist.def"),
        &format!("projected-path6-{complex}"),
        &[("modpara.def", "NLanczosMode   2", "NLanczosMode   0")],
    );
    let four = edited_from(
        &root().join("tj/namelist.def"),
        &format!("projected-path4-{complex}"),
        &[("modpara.def", "NLanczosMode   2", "NLanczosMode   0")],
    );
    let cases = if complex {
        for (path, suffix) in [
            (&four, "tj5complex"),
            (&full, "tj5complex"),
            (&holes, "tj5complex"),
            (&pair, "paircomplex"),
        ] {
            for table in ["orbitalidx", "initial"] {
                fs::copy(
                    path.with_file_name(format!("{table}_{suffix}.def")),
                    path.with_file_name(format!("{table}.def")),
                )
                .unwrap();
            }
        }
        // Paths 4 and 5 have identical matrix elements on a fixed t-J sample.
        vec![
            (&four, Some("tj5complex"), 1),
            (&full, None, 2),
            (&holes, Some("tj5complex"), 1),
            (&pair, Some("paircomplex"), 2),
        ]
    } else {
        vec![
            (&full, Some("tj5full"), 2),
            (&holes, None, 1),
            (&pair, Some("pair"), 2),
        ]
    };
    for (path, reference, ne) in cases {
        let (mut state, measurement) = initialize(&mut backend, path, 64, 1);
        assert_eq!(state.model.ne, ne);
        assert_eq!(state.model.complex, complex);
        let path_number = state.model.projected_path as u32;
        let width = match path_number {
            4 => 21,
            5 => 22,
            6 => 20,
            _ => unreachable!(),
        };
        assert_whole_xorwow_packets(&mut backend, path, width);
        if let Some(reference) = reference {
            let expected = root().join("expected").join(reference);
            let samples = c_saved_samples(&expected);
            upload_saved_samples(&mut backend, &state, &samples);
            assert_c_measurement(&mut backend, &state, &measurement, &expected);
            if complex {
                let mut cpu = Cpu::new(&state.model, &state.model.parameters);
                super::complex_tests::assert_values(
                    reference,
                    "saved C samples",
                    &mut backend,
                    &state,
                    &measurement,
                    &mut cpu,
                );
                // Force the full-Pfaffian observable path on the same samples.
                let fallback = Measurement::prepare(
                    &mut backend,
                    Operators::prepare(&state.model).unwrap(),
                    &state,
                    true,
                )
                .unwrap();
                with_raw_exec(&mut backend, "projected.invalid_planes", |exec| {
                    let valid = &state.resident.valid;
                    // SAFETY: every byte of this walker/plane flag table is writable.
                    unsafe { exec.zero_bytes(exec.ptr(valid)?, valid.byte_len()) }
                })
                .unwrap();
                assert_c_measurement(&mut backend, &state, &fallback, &expected);
            }
        }
        if path_number == 4 {
            replay_path4(&mut backend, &mut state);
        } else {
            replay_path56(&mut backend, &mut state);
        }
        let modpara = if path == &full {
            "modpara_tj5full.def"
        } else {
            "modpara.def"
        };
        check_runners(&mut backend, path, modpara, &state);
    }
    for path in [four, full, holes, pair] {
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

fn check_runners(backend: &mut CudaEngine, path: &Path, modpara: &str, state: &State) {
    let model = &state.model;
    let (ne, complex, path_number) = (model.ne, model.complex, model.projected_path);
    let walkers = state.resident.sampler.geom.walkers;
    let label = format!(
        "path {path_number} ({} electrons, complex {complex}, fsz {}, spin_free {})",
        2 * ne,
        model.fsz,
        model.spin_free
    );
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
            "projected {label}, 20 PhysCal windows: {:?}, {traffic:?}",
            windows.elapsed()
        );
        let value = measurement.result(backend, &state).unwrap();
        eprintln!(
            "projected {label}, PhysCal end-to-end: {:?}",
            start.elapsed()
        );
        let config = state.resident.snapshot(backend).unwrap().ele;
        for row in config.chunks_exact(2 * ne) {
            if model.fsz {
                assert_ne!(row[0] % 4, row[1] % 4);
                if !model.spin_free {
                    assert_eq!([row[0] / 4, row[1] / 4], [0, 1]);
                }
                continue;
            }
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
    let (first, first_energy) = advance(backend);
    let (second, second_energy) = advance(backend);
    assert_eq!(first, second);
    assert!((first_energy - second_energy).abs() < 1e-12);

    let opt_path = edited_from(
        path,
        &format!("projected-path{path_number}-{ne}-{complex}-opt"),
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
        let start = Instant::now();
        let before = raw_exec_counters();
        let result = run_gpu_para_opt_from_namelist(&opt_path, config.clone()).unwrap();
        eprintln!(
            "projected {label}, two Opt updates end-to-end: {:?}, {:?}",
            start.elapsed(),
            raw_exec_counters() - before
        );
        assert_eq!(result.energies.len(), 2);
        assert!(result.energies.iter().all(|x| x.is_finite()));
        (result.energies, result.parameters)
    };
    assert_eq!(run_opt(), run_opt());
    fs::remove_dir_all(opt_path.parent().unwrap()).unwrap();
}

fn replay_path56(backend: &mut CudaEngine, state: &mut State) {
    let path_number = state.model.projected_path as u32;
    let ne = state.model.ne;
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
        upload_saved_samples(backend, state, &initial.repeat(walkers));
        state
            .resident
            .advance_with_tape(backend, &tape.repeat(walkers))
            .unwrap();
        assert_eq!(
            state.resident.snapshot(backend).unwrap().ele,
            expected.repeat(walkers)
        );
        assert_eq!(
            state.resident.accepted(backend).unwrap(),
            vec![1 - row[3] as i32; walkers]
        );
    }
    assert!(replayed > 0);
    if path_number == 6 && state.model.complex {
        // Reverse the C packet's accepted pair hop. The down-spin partner
        // belongs to a different slot. Check that a Metropolis rejection
        // restores both labels and the next hop reads the original occupancy.
        let mut cpu = Cpu::new(&state.model, &state.model.parameters);
        let old = cpu.factor(&[1, 3, 3, 1]);
        let new = cpu.factor(&[0, 3, 3, 0]);
        let ratio = (new / old).norm_sqr();
        assert!(ratio > 0.0 && ratio < 0.99, "{ratio}");
        let mut packet = [0u32; 20];
        packet[1] = 1; // occupied
        packet[2] = 0; // empty
        packet[3] = u32::MAX; // the next word would accept
        let initial = [1, 3, 3, 1].repeat(walkers);
        upload_saved_samples(backend, state, &initial);
        state
            .resident
            .advance_with_tape(backend, &packet.repeat(walkers))
            .unwrap();
        assert_eq!(state.resident.accepted(backend).unwrap(), vec![0; walkers]);
        assert_eq!(state.resident.snapshot(backend).unwrap().ele, initial);
        packet[3] = 0;
        state
            .resident
            .advance_with_tape(backend, &packet.repeat(walkers))
            .unwrap();
        assert_eq!(state.resident.accepted(backend).unwrap(), vec![1; walkers]);
        assert_eq!(
            state.resident.snapshot(backend).unwrap().ele,
            [0, 3, 3, 0].repeat(walkers)
        );
    }
}

pub(super) fn fsz_input(kind: &str, fixed: bool, path: usize) -> PathBuf {
    let file = format!("namelist_{kind}.def");
    let mut edits = Vec::new();
    if fixed {
        edits.push(("modpara.def", "", "2Sz 0\n"));
    }
    if path == 4 {
        edits.push(("modpara.def", "NExUpdatePath  5", "NExUpdatePath  4"));
    }
    let input = edited_from(
        &root().join("fsz").join(&file),
        &format!("projected-fsz-{kind}-{fixed}-{path}"),
        &edits,
    )
    .with_file_name(file);
    fs::copy(
        input.with_file_name(format!("initial_{kind}.dat")),
        input.with_file_name("initial.def"),
    )
    .unwrap();
    input
}

#[test]
fn resident_projected_fsz_scope() {
    for kind in ["real", "complex"] {
        for fixed in [false, true] {
            for path in [4, 5] {
                let input = fsz_input(kind, fixed, path);
                let model = Model::prepare_physcal(&input, &OptConfig::default(), None).unwrap();
                assert!(model.fsz);
                assert_eq!(model.spin_free, !fixed);
                assert_eq!(model.projected_path, path as i32);
                let mut data = model.data;
                data.modpara.nex_update_path = 6;
                assert!(Model::from_data(data, model.seed).is_err());
                fs::remove_dir_all(input.parent().unwrap()).unwrap();
            }
        }
    }
}

#[test]
#[ignore = "CUDA, C 1.5 projected FSZ samples and supplied packets"]
fn resident_projected_fsz_matches_c() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for kind in ["real", "complex"] {
        for fixed in [false, true] {
            for path in [4, 5] {
                let input = fsz_input(kind, fixed, path);
                let (mut state, measurement) = initialize(&mut backend, &input, 64, 1);
                let width = if fixed { 20 } else { 38 } + usize::from(path == 5);
                assert_whole_xorwow_packets(&mut backend, &input, width);
                // The same t-J matrix elements apply for both move mixes.
                // The fixed 2Sz C fixture only covers real orbitals.
                if !fixed || kind == "real" {
                    let reference = if fixed { "fixed" } else { kind };
                    let expected = root().join(format!("expected/fsz_{reference}"));
                    let mut sites = c_saved_samples(&expected);
                    let text = fs::read_to_string(expected.join("state.txt")).unwrap();
                    let spins = text
                        .lines()
                        .find_map(|l| l.strip_prefix("ele_spn "))
                        .unwrap()
                        .split_whitespace();
                    assert_eq!(sites.len(), spins.clone().count());
                    for (site, spin) in sites.iter_mut().zip(spins) {
                        *site += 4 * spin.parse::<i32>().unwrap();
                    }
                    upload_saved_samples(&mut backend, &state, &sites);
                    assert_c_measurement(&mut backend, &state, &measurement, &expected);
                }
                replay_fsz(&mut backend, &mut state, width);
                check_runners(&mut backend, &input, "modpara.def", &state);
                fs::remove_dir_all(input.parent().unwrap()).unwrap();
            }
        }
    }
}

fn replay_fsz(backend: &mut CudaEngine, state: &mut State, width: usize) {
    let walkers = state.resident.sampler.geom.walkers;
    state.resident.sampler.total_hops = 1;
    let selector = usize::from(state.model.projected_path == 5);
    let free = state.model.spin_free;
    let mut check = |initial: [i32; 2], packet: &[u32], expected: [i32; 2]| {
        upload_saved_samples(backend, state, &initial.repeat(walkers));
        state
            .resident
            .advance_with_tape(backend, &packet.repeat(walkers))
            .unwrap();
        assert_eq!(
            state.resident.snapshot(backend).unwrap().ele,
            expected.repeat(walkers)
        );
        assert_eq!(
            state.resident.accepted(backend).unwrap(),
            vec![i32::from(initial != expected); walkers]
        );
    };
    let mut packet = vec![0u32; width];
    if selector == 1 {
        check([0, 5], &packet, [1, 4]);
        if free {
            check([0, 1], &packet, [0, 1]);
        }
        packet[0] = 1 << 31;
    }
    // C vmcmake_fsz.c permits 17 attempts on four sites. Retry occupied
    // site 0 and choose site 2, with a fresh down spin only for 2Sz=-1.
    let stride = 1 + usize::from(free);
    for attempt in [1, 16, 17] {
        let index = selector + 1 + attempt * stride;
        packet[index] = 2;
        if free {
            packet[index + 1] = 1 << 31;
        }
        let dest = if free { 6 } else { 2 };
        check([0, 5], &packet, [if attempt == 17 { 0 } else { dest }, 5]);
        // On the supplied two-electron C inputs the Pfaffian changes
        // from orbital 4 to 25 (free) or 15 (fixed), both smaller in norm.
        packet[index + stride] = u32::MAX;
        check([0, 5], &packet, [0, 5]);
        packet[index..].fill(0);
    }
}

#[test]
#[ignore = "CUDA, projected FSZ exchange with nonzero fixed 2Sz"]
fn resident_projected_fsz_full_filling() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let input = fsz_input("real", true, 5);
    let file = input.with_file_name("modpara.def");
    let text = fs::read_to_string(&file)
        .unwrap()
        .replace("Ncond          2", "Ncond          4")
        .replace("2Sz 0", "2Sz 2");
    fs::write(file, text).unwrap();
    let walkers = 4;
    let (mut state, _) = initialize(&mut backend, &input, walkers, 1);
    for row in state
        .resident
        .snapshot(&mut backend)
        .unwrap()
        .ele
        .as_chunks::<4>()
        .0
    {
        let mut sites = row.iter().map(|r| r % 4).collect::<Vec<_>>();
        sites.sort_unstable();
        assert_eq!(sites, [0, 1, 2, 3]);
        assert_eq!(row.iter().filter(|&&r| r < 4).count(), 3);
    }
    state.resident.sampler.total_hops = 1;
    let initial = [0, 1, 2, 7].repeat(walkers);
    upload_saved_samples(&mut backend, &state, &initial);
    // The down spin at site 3 cannot hop. Exchanging with the second up
    // spin preserves 2Sz and does not need an empty destination.
    let mut packet = [0u32; 21];
    packet[1] = 3;
    packet[2] = 1;
    packet[0] = 1 << 31;
    state
        .resident
        .advance_with_tape(&mut backend, &packet.repeat(walkers))
        .unwrap();
    assert_eq!(
        state.resident.accepted(&mut backend).unwrap(),
        vec![0; walkers]
    );
    assert_eq!(state.resident.snapshot(&mut backend).unwrap().ele, initial);
    packet[0] = 0;
    state
        .resident
        .advance_with_tape(&mut backend, &packet.repeat(walkers))
        .unwrap();
    assert_eq!(
        state.resident.accepted(&mut backend).unwrap(),
        vec![1; walkers]
    );
    assert_eq!(
        state.resident.snapshot(&mut backend).unwrap().ele,
        [0, 3, 2, 5].repeat(walkers)
    );
    fs::remove_dir_all(input.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for a complex projected pair hop with DH2"]
fn resident_projected_complex_dh_pair_hop_counts_both_spins() {
    let path = edited_from(
        &root().join("pair/namelist.def"),
        "complex-dh-pair",
        &[
            ("modpara.def", "NLanczosMode   2", "NLanczosMode   0"),
            ("namelist.def", "orbitalidx.def", "orbitalidx_paircomplex.def"),
            ("namelist.def", "", "\nDH2 dh2.def\n"),
            ("dh2.def", "", "===\nNDoublonHolon2siteIdx 1\nComplexType 1\n===\n===\n0 3 1 0\n1 0 2 0\n2 1 3 0\n3 2 0 0\n0 1\n1 1\n2 1\n3 1\n4 1\n5 1\n"),
        ],
    );
    let parameters = fs::read_to_string(path.with_file_name("initial_paircomplex.def")).unwrap();
    let mut words: Vec<_> = parameters.split_whitespace().collect();
    words.splice(
        6..6,
        "0 0 0  0 0 0  -0.5 0.25 0  0 0 0  0 0 0  0 0 0".split_whitespace(),
    );
    fs::write(path.with_file_name("initial.def"), words.join(" ") + "\n").unwrap();
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let (mut state, _) = initialize(&mut backend, &path, 8, 1);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
    assert_eq!((state.model.projected_path, state.model.n2), (6, 1));
    state.resident.sampler.total_hops = 1;

    // Moving the pair at site 1 to 0 turns alternating doublons and holons
    // into adjacent pairs. Both holons now have exactly one doublon neighbor.
    // The DH2 log change is 2*(-0.5). The bare two-by-two determinant ratio
    // squared is |0.8+0.125i-0.04|² / |1-0.04|², giving P ≈ 0.087 after DH.
    let initial = [1, 3, 3, 1];
    for (word, expected) in [(1 << 29, initial), (1 << 28, [0, 3, 3, 0])] {
        upload_saved_samples(&mut backend, &state, &initial.repeat(8));
        let mut packet = [0u32; 20];
        packet[1] = 1;
        packet[3] = word;
        state
            .resident
            .advance_with_tape(&mut backend, &packet.repeat(8))
            .unwrap();
        assert_eq!(
            state.resident.snapshot(&mut backend).unwrap().ele,
            expected.repeat(8)
        );
    }
}
