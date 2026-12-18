//! Rebuild the BackFlow matrix at every CPU endpoint of H and H².
use super::fsz::{INTERVAL, WALKERS};
use super::*;
use crate::opt::{
    complex_tests::{download, replay, Cpu},
    fsz_complex_tests::ComplexFszCpu,
    fsz_tests,
    physcal::lanczos_tests::complex_dh::power,
    tests::close,
};

pub(super) fn single(
    engine: &mut CudaEngine,
    model: Model,
    config: &OptConfig,
    tapes: [Option<&[u32]>; 2],
) -> (Vec<windows::Bin>, Vec<u32>) {
    // Both declarations use the complex BackFlow storage.
    assert!(model.complex && model.data.backflow.is_some());
    let complex = mvmc_core::get_all_complex_flag(&model.data).unwrap();
    let mut normal = (!model.fsz).then(|| {
        (
            Cpu::new(&model, &model.parameters),
            Cpu::real_weights(&model, &model.parameters),
        )
    });
    let mut general = model
        .fsz
        .then(|| ComplexFszCpu::new(&model, &model.parameters));
    let operators = Operators::prepare(&model).unwrap();
    let mut state = State::prepare_with_derivatives(engine, model, config, false).unwrap();
    state.resident.delayed_updates = false;
    state.initialize(engine).unwrap();
    let m = Measurement::prepare_output(engine, operators, &state, Output::IndexedBin).unwrap();
    let mut labels = state.resident.snapshot(engine).unwrap().ele;
    let mut bins = Vec::new();
    let mut flips = 0;
    for supplied in tapes {
        let mut moments = [Complex64::ZERO; 16];
        // Five windows of nine walkers yield five support blocks.
        assert_eq!(config.nsteps * WALKERS / 8, 5);
        let mut blocks = [0.; 10];
        with_raw_exec(engine, "bf.pl.reset", |exec| {
            // SAFETY: clear the whole indexed bin before the first window.
            unsafe { exec.zero_bytes(exec.ptr(&m.means)?, m.means.byte_len()) }
        })
        .unwrap();
        for window in 0..config.nsteps {
            let live = &mut state.resident;
            let stride = WALKERS * INTERVAL * 5;
            live.sampler.total_hops = INTERVAL;
            if let Some(words) = supplied {
                live.advance_with_tape(engine, &words[window * stride..(window + 1) * stride])
                    .unwrap();
            } else {
                live.advance(engine).unwrap();
            }
            let words = with_raw_exec(engine, "bf.pl.words", |exec| {
                download::<u32>(exec, live.tape().0, stride)
            })
            .unwrap();
            let (cfg, accepted, margin, data, cpu) = if let Some((cpu, plain)) = &mut normal {
                let h = replay(cpu, plain, &state.model, &labels, &words, WALKERS, INTERVAL);
                (h.cfg, h.accepted, h.margin, &cpu.data, &cpu.state)
            } else {
                let cpu = general.as_mut().unwrap();
                let h = fsz_tests::replay(cpu, &state.model, &labels, &words, WALKERS, INTERVAL);
                flips += h.spin_moves;
                (h.cfg, h.accepted, h.margin, &cpu.data, &cpu.state)
            };
            assert!(margin > 1e-8, "decision margin {margin}");
            assert_eq!(live.snapshot(engine).unwrap().ele, cfg);
            assert_eq!(live.accepted(engine).unwrap(), accepted);
            labels = cfg;
            for &row in labels.as_chunks::<4>().0 {
                let [a, b, c, d] = row;
                let slots = if state.model.fsz {
                    row
                } else {
                    [a, b, c + 4, d + 4]
                };
                let h = |order| power(data, cpu, slots, order);
                let norm = h(0);
                let (h1, h2) = (h(1) / norm, h(2) / norm);
                // Sampling and measurement use the same parameters here.
                mvmc_core::lanczos::accumulate_lanczos_qqqq(&mut moments, 1., h1, h2, complex)
                    .unwrap();
                blocks[2 * window] += h2.re;
                blocks[2 * window + 1] += h1.norm_sqr();
            }
            with_raw_exec(engine, "bf.pl.observe", |exec| {
                m.observe(exec, &state, window)
            })
            .unwrap();
        }
        let mut values = vec![0.; m.output_len];
        with_raw_exec(engine, "bf.pl.read", |exec| {
            m.download_measurement(exec, &state, &mut values)
        })
        .unwrap();
        let ls = &values[m.lanczos_offset..];
        // Same four-electron endpoint bound as the one-device replay.
        close(
            "BackFlow CPU QQQQ",
            &ls[..16],
            &moments.map(|v| v.re),
            5e-11,
            5e-11,
        );
        close("BackFlow CPU support", &ls[16..26], &blocks, 5e-11, 5e-11);
        bins.push(windows::checkpoint(engine, &mut state, values));
    }
    assert_eq!(flips > 0, state.model.fsz && state.model.spin_free);
    (bins, windows::next_words(engine, &mut state))
}

#[test]
#[ignore = "requires two matching CUDA devices for BackFlow first-step replay"]
fn two_gpu_lanczos_backflow_signed_endpoints_and_rng() {
    for kind in ["real", "complex"] {
        let (name, record) = if kind == "real" {
            ("namelist.def", "init.dat")
        } else {
            ("namelist_complex.def", "complex.dat")
        };
        for weighted in [false, true] {
            compare(&format!("backflow_805/inputs/{name}"), record, weighted);
        }
        for spin in ["fixed", "free"] {
            compare(
                &format!("backflow_fsz_809/namelist_{kind}_{spin}_phys.def"),
                &format!("initial_{kind}.dat"),
                false,
            );
        }
    }
}

fn compare(name: &str, record: &str, weighted: bool) {
    let path = super::bf_pl_records::input("bf-tape", name, record, weighted);
    super::pl_records::controls(&path, "NVMCSample", 45);
    let config = OptConfig {
        walkers: Some(WALKERS),
        nsteps: 5,
        warmup: Some(0),
        interval: Some(INTERVAL),
        seed: Some(79),
        initial_def: InitialDef::None,
        ..Default::default()
    };
    let model = Model::prepare_for_execution(
        mvmc_core::ExpertInput::parse_namelist(&path).unwrap(),
        &config,
        true,
        Some(&path.with_file_name("zqp_opt.dat")),
        true,
    )
    .unwrap();
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    assert!(model.data.modpara.nmp_trans < 0);
    assert_eq!(model.data.modpara.reweight == 1, weighted);
    for supplied in [true, false] {
        super::fsz::compare_model(model.clone(), config.clone(), supplied);
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for detached BackFlow weights"]
fn two_gpu_lanczos_backflow_keeps_sampled_logs() {
    let (name, restart) = bf_records::CASES[1];
    let path = bf_pl_records::input("bf-logs", name, restart, true);
    let config = OptConfig {
        walkers: Some(33),
        nsteps: 3,
        warmup: Some(0),
        interval: Some(0),
        seed: Some(79),
        ..Default::default()
    };
    let model = Model::prepare_for_execution(
        mvmc_core::ExpertInput::parse_namelist(&path).unwrap(),
        &config,
        true,
        Some(&path.with_file_name("zqp_opt.dat")),
        true,
    )
    .unwrap();
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    let wc = Operators::prepare(&model).unwrap().rows() * model.lanes() + 1;
    let [root, peer] = partition::devices(&config).unwrap();
    let measure = |gpu: &mut CudaEngine, worker: &mut Worker, link: DeviceExchange| {
        let initial = worker.live.resident.snapshot(gpu).unwrap();
        // A synthetic log displacement gives different exact target weights
        // on both sides of the 16 + 17 partition. No moves between windows.
        let logs: Vec<_> = initial
            .logip
            .iter()
            .enumerate()
            .map(|(i, log)| log - 0.5 * (1. + i as f64).ln())
            .collect();
        let values = with_raw_exec(gpu, "split.bf.logs", |exec| {
            // SAFETY: one log per walker, kept alive through synchronization.
            unsafe { exec.upload(exec.ptr(&worker.live.resident.sampler.logip)?, &logs)? };
            for t in 0..3 {
                worker.shard.enqueue(exec, &worker.live, t)?;
            }
            worker.shard.pool_support(exec, link)?;
            worker.shard.download(exec)
        })
        .unwrap();
        let after = worker.live.resident.snapshot(gpu).unwrap();
        close("detached BackFlow logs", &after.logip, &logs, 1e-13, 1e-13);
        values
    };
    let mut gpu = CudaEngine::open(root).unwrap();
    let mut a = Worker::new(&mut gpu, model.clone(), &config, 0, 33).unwrap();
    let [left, right] = DeviceExchange::pair();
    std::thread::scope(|scope| {
        let other = scope.spawn(|| {
            let mut device = CudaEngine::open(peer).unwrap();
            let mut b = Worker::new(&mut device, model.clone(), &config, 1, 33).unwrap();
            measure(&mut device, &mut b, right)
        });
        let mut values = measure(&mut gpu, &mut a, left);
        a.shard
            .combine(&mut values, &other.join().unwrap())
            .unwrap();
        close(
            "pooled BackFlow weight",
            &[values[wc]],
            &[3. * 33. * 17.],
            1e-12,
            1e-12,
        );
    });
}
