//! Both ranks refactor occupation-dependent BackFlow matrices. Replay
//! every ordinary proposal on the CPU before comparing the split result.
use super::*;
use crate::opt::{
    complex_tests::{download, replay, Cpu},
    physcal::complex_tests::ComplexRows,
    tests::close,
};

pub(super) fn single(
    engine: &mut CudaEngine,
    model: Model,
    config: &OptConfig,
    tapes: [Option<&[u32]>; 2],
) -> (Vec<windows::Bin>, Vec<u32>) {
    assert!(model.data.backflow.is_some() && !model.fsz && model.complex);
    let operators = Operators::prepare(&model).unwrap();
    let mut cpu = Cpu::new(&model, &model.parameters);
    let mut plain = Cpu::real_weights(&model, &model.parameters);
    let mut state = State::prepare_with_derivatives(engine, model, config, false).unwrap();
    state.resident.delayed_updates = false;
    state.initialize(engine).unwrap();
    let measure =
        Measurement::prepare_output(engine, operators, &state, Output::IndexedBin).unwrap();
    let mut labels = state.resident.snapshot(engine).unwrap().ele;
    let walkers = state.resident.sampler.geom.walkers;
    let hops = state.interval;
    let stride = 5 * walkers * hops;
    let mut bins = Vec::new();
    let mut accepts = 0;
    let mut imaginary = false;
    for supplied in tapes {
        let mut expected = vec![0.; measure.output_len];
        with_raw_exec(engine, "backflow.bin.reset", |exec| {
            // SAFETY: clear the full packed accumulator before each bin.
            unsafe { exec.zero_bytes(exec.ptr(&measure.means)?, measure.means.byte_len()) }
        })
        .unwrap();
        for window in 0..config.nsteps {
            let live = &mut state.resident;
            live.sampler.total_hops = hops;
            if let Some(words) = supplied {
                live.advance_with_tape(engine, &words[window * stride..(window + 1) * stride])
                    .unwrap();
            } else {
                live.advance(engine).unwrap();
            }
            let words = with_raw_exec(engine, "backflow.bin.tape", |exec| {
                download::<u32>(exec, live.tape().0, stride)
            })
            .unwrap();
            let m = &state.model;
            let host = replay(&mut cpu, &mut plain, m, &labels, &words, walkers, hops);
            assert!(host.margin > 1e-8, "decision margin {}", host.margin);
            assert_eq!(live.snapshot(engine).unwrap().ele, host.cfg);
            assert_eq!(live.accepted(engine).unwrap(), host.accepted);
            accepts += host.accepted.iter().sum::<i32>();
            labels = host.cfg;
            for walker in labels.chunks_exact(2 * m.ne) {
                let (obs, _) = cpu.rows(m, walker);
                let (means, moments) = expected.split_at_mut(2 * obs.len());
                for (dst, z) in means.as_chunks_mut::<2>().0.iter_mut().zip(&obs) {
                    dst[0] += z.re / walkers as f64;
                    dst[1] += z.im / walkers as f64;
                    imaginary |= z.im.abs() > 1e-8;
                }
                moments[0] += obs[0].norm_sqr() / walkers as f64;
                moments[1] += 1. / walkers as f64;
            }
            with_raw_exec(engine, "backflow.bin.observe", |exec| {
                measure.observe(exec, &state, window)
            })
            .unwrap();
        }
        let mut values = vec![0.; measure.output_len];
        with_raw_exec(engine, "backflow.bin.download", |exec| {
            measure.download_measurement(exec, &state, &mut values)
        })
        .unwrap();
        // Independent four-electron CPU factors and short GPU tree sums.
        close(
            "BackFlow CPU means and moments",
            &values,
            &expected,
            1e-12,
            1e-12,
        );
        bins.push(windows::checkpoint(engine, &mut state, values));
    }
    assert!(accepts > 0 && imaginary);
    (bins, windows::next_words(engine, &mut state))
}

#[test]
#[ignore = "requires two matching CUDA devices for BackFlow"]
fn two_gpu_backflow_signed_both_tapes_and_next_rng() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    for (name, record) in [
        ("backflow_805/inputs/namelist_ap_complex.def", "complex.dat"),
        ("backflow_opttrans_809/namelist_phys.def", "initial.dat"),
    ] {
        let path = root.join(name);
        for supplied in [true, false] {
            fsz::compare_input(&path, Some(&path.with_file_name(record)), supplied);
        }
    }
}
