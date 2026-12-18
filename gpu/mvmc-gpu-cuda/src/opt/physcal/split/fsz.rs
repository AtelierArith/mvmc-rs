//! FSZ indexed sampling against independent full CPU factors and one GPU.
use super::*;
use crate::opt::{
    complex_tests::download,
    dh_tests::tape,
    fsz_complex_tests::ComplexFszCpu,
    fsz_tests::{arrays, assert_initial, replay, Cpu, FszOverlap},
    physcal::{complex_tests::ComplexRows, fsz_tests::cpu_rows},
    scope_tests::{edited_from, fsz_input},
    tests::close,
};
use mvmc_core::observables::calculate_sz;
use num_complex::Complex64;

pub(super) const WALKERS: usize = 9;
pub(super) const INTERVAL: usize = 13;
const WINDOWS: usize = 3;

fn single<C: FszOverlap>(
    engine: &mut CudaEngine,
    model: Model,
    config: &OptConfig,
    tapes: [Option<&[u32]>; 2],
    mut cpu: C,
    rows: impl Fn(&mut C, &Model, &[i32]) -> Vec<Complex64>,
) -> (Vec<windows::Bin>, Vec<u32>) {
    let operators = Operators::prepare(&model).unwrap();
    let mut state = State::prepare_with_derivatives(engine, model, config, false).unwrap();
    state.resident.delayed_updates = false;
    state.initialize(engine).unwrap();
    let measure =
        Measurement::prepare_output(engine, operators, &state, Output::IndexedBin).unwrap();
    let mut labels = state.resident.snapshot(engine).unwrap().ele;
    assert_initial(&state.model, &labels);
    let mut bins = Vec::new();
    let mut flips = 0;
    for supplied in tapes {
        let mut expected = vec![0.; measure.output_len];
        with_raw_exec(engine, "fsz.bin.reset", |exec| {
            // SAFETY: the indexed accumulator is cleared before its first window.
            unsafe { exec.zero_bytes(exec.ptr(&measure.means)?, measure.means.byte_len()) }
        })
        .unwrap();
        for window in 0..WINDOWS {
            let live = &mut state.resident;
            let stride = WALKERS * INTERVAL * 5;
            live.sampler.total_hops = INTERVAL;
            if let Some(words) = supplied {
                live.advance_with_tape(engine, &words[window * stride..(window + 1) * stride])
                    .unwrap();
            } else {
                live.advance(engine).unwrap();
            }
            // The whole interval fits in a single XORWOW fill.
            let words = with_raw_exec(engine, "fsz.bin.tape", |exec| {
                download::<u32>(exec, live.tape().0, stride)
            })
            .unwrap();
            let m = &state.model;
            let host = replay(&mut cpu, m, &labels, &words, WALKERS, INTERVAL);
            assert!(host.margin > 1e-8, "decision margin {}", host.margin);
            assert_eq!(live.snapshot(engine).unwrap().ele, host.cfg);
            assert_eq!(live.accepted(engine).unwrap(), host.accepted);
            flips += host.local_flips;
            labels = host.cfg;
            for walker in labels.chunks_exact(2 * m.ne) {
                let (_, _, _, num) = arrays(walker, m.ns);
                for r in (0..m.ns).filter(|&r| m.localspins[r] == 1) {
                    assert_eq!(num[r] + num[r + m.ns], 1);
                }
                let sz = calculate_sz(&num, m.ns);
                if !m.spin_free {
                    assert_eq!(sz, m.data.modpara.two_sz as f64);
                }
                let obs = rows(&mut cpu, m, walker);
                let (means, moments) = expected.split_at_mut(obs.len() * m.lanes());
                for (dst, z) in means.chunks_exact_mut(m.lanes()).zip(&obs) {
                    dst[0] += z.re / WALKERS as f64;
                    if m.complex {
                        dst[1] += z.im / WALKERS as f64;
                    }
                }
                for (dst, x) in moments.iter_mut().zip([obs[0].norm_sqr(), 1., sz, sz * sz]) {
                    *dst += x / WALKERS as f64;
                }
            }
            with_raw_exec(engine, "fsz.bin.observe", |exec| {
                measure.observe(exec, &state, window)
            })
            .unwrap();
        }
        let mut values = vec![0.; measure.output_len];
        with_raw_exec(engine, "fsz.bin.download", |exec| {
            measure.download_measurement(exec, &state, &mut values)
        })
        .unwrap();
        // Short, well-separated L16 trajectories. Full C-order CPU factors
        // versus device inverses and tree reductions, as in split windows.
        close(
            "FSZ CPU means and moments",
            &values,
            &expected,
            1e-12,
            1e-12,
        );
        bins.push(windows::checkpoint(engine, &mut state, values));
    }
    if state.model.data.modpara.nex_update_path == 3 {
        assert!(flips > 0);
    }
    (bins, windows::next_words(engine, &mut state))
}

pub(super) fn compare(path: &Path, supplied: bool) {
    compare_input(path, None, supplied);
}

pub(super) fn compare_input(path: &Path, initial: Option<&Path>, supplied: bool) {
    let config = OptConfig {
        walkers: Some(WALKERS),
        nsteps: WINDOWS,
        warmup: Some(0),
        interval: Some(INTERVAL),
        seed: Some(79),
        initial_def: InitialDef::None,
        ..Default::default()
    };
    let model = Model::prepare_physcal(path, &config, initial).unwrap();
    if initial.is_some() {
        assert!(model.data.backflow.is_some());
    } else {
        assert!(model.fsz);
    }
    compare_model(model, config, supplied);
}

pub(super) fn compare_model(model: Model, config: OptConfig, supplied: bool) {
    assert_eq!(validate(&model, &config).unwrap(), WALKERS);
    let words = tape(WALKERS, 2 * config.nsteps * INTERVAL);
    let (first, second) = words.split_at(words.len() / 2);
    let tapes = [supplied.then_some(first), supplied.then_some(second)];
    let [root, peer] = partition::devices(&config).unwrap();
    let mut engine = CudaEngine::open(root).unwrap();
    let (reference, rng) = if model.data.modpara.lanczos_mode == 1 {
        if model.data.modpara.lanczos_step == 2 {
            super::second_tape::single(&mut engine, model.clone(), &config, tapes)
        } else if model.data.backflow.is_some() {
            super::bf_pl_tape::single(&mut engine, model.clone(), &config, tapes)
        } else {
            super::fsz_pl_tape::single(&mut engine, model.clone(), &config, tapes)
        }
    } else if !model.fsz {
        super::backflow::single(&mut engine, model.clone(), &config, tapes)
    } else if model.complex {
        single(
            &mut engine,
            model.clone(),
            &config,
            tapes,
            ComplexFszCpu::new(&model, &model.parameters),
            |cpu, m, w| cpu.rows(m, w).0,
        )
    } else {
        single(
            &mut engine,
            model.clone(),
            &config,
            tapes,
            Cpu::new(&model, &model.parameters),
            |cpu, m, w| {
                cpu_rows(cpu, m, w)
                    .0
                    .into_iter()
                    .map(Complex64::from)
                    .collect()
            },
        )
    };
    let mut worker = Worker::new(&mut engine, model.clone(), &config, 0, WALKERS).unwrap();
    let [a, b] = DeviceExchange::pair();
    let [c, d] = DeviceExchange::pair();
    let ((left, l_rng), (right, r_rng)) = std::thread::scope(|scope| {
        let other = scope.spawn(move || {
            let mut gpu = CudaEngine::open(peer).unwrap();
            let mut worker = Worker::new(&mut gpu, model, &config, 1, WALKERS).unwrap();
            windows::split(&mut gpu, &mut worker, [b, d], tapes)
        });
        let local = windows::split(&mut engine, &mut worker, [a, c], tapes);
        (local, other.join().unwrap())
    });
    assert_eq!(rng, l_rng);
    assert_eq!(rng, r_rng);
    for ((mut root, peer), base) in left.into_iter().zip(right).zip(reference) {
        worker
            .shard
            .combine(&mut root.values, &peer.values)
            .unwrap();
        close(
            "split means and moments",
            &root.values,
            &base.values,
            1e-12,
            1e-12,
        );
        for actual in [&root, &peer] {
            assert_eq!(actual.snapshot.ele, base.snapshot.ele);
            assert_eq!(actual.accepts, base.accepts);
            assert_eq!(actual.snapshot.aw, base.snapshot.aw);
            close(
                "split overlap",
                &actual.snapshot.logip,
                &base.snapshot.logip,
                1e-12,
                1e-12,
            );
        }
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for FSZ Kondo sampling"]
fn two_gpu_fsz_fixed_and_kondogc_both_tapes() {
    for name in ["kondo_fsz_2sz2", "kondo_fsz_kgc"] {
        let path = edited_from(
            &fsz_input(name),
            name,
            &[
                ("modpara.def", "NVMCCalMode    0", "NVMCCalMode    1"),
                ("modpara.def", "NDataQtySmp    1", "NDataQtySmp    2"),
                ("modpara.def", "NVMCSample     64", "NVMCSample     27"),
            ],
        );
        for supplied in [true, false] {
            compare(&path, supplied);
        }
        super::fsz_complex::check_indexed(&path, WALKERS);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
