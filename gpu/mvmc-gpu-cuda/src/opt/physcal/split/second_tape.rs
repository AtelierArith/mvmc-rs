//! Ordered endpoint powers on CPU and signed two-device replay on CUDA.
use super::fsz::{INTERVAL, WALKERS};
use super::*;
use crate::opt::{
    complex_tests::{self, download},
    dh_tests,
    physcal::lanczos_tests::{complex_dh, power},
    tests::close,
};
use num_complex::Complex64;

// Compute the shift once across windows. The shard sizes 4 and 5 both
// produce fewer support blocks independently than the full 45 samples.
fn check(rows: &[[Complex64; 3]], actual: &[f64]) {
    let n = rows.len();
    assert_eq!(n, 45);
    let shift = rows.iter().map(|r| r[0].re).sum::<f64>() / n as f64;
    let mut expected = [0.; SECOND_OUTPUT];
    expected[0] = shift;
    for (i, &[a, b, c]) in rows.iter().enumerate() {
        let shifted = [
            Complex64::ONE,
            a - shift,
            b - 2. * shift * a + shift * shift,
            c - 3. * shift * b + 3. * shift * shift * a - shift.powi(3),
        ];
        for (col, &right) in shifted.iter().enumerate() {
            for (row, &left) in shifted.iter().enumerate() {
                let j = 1 + 2 * (row + 4 * col);
                let z = left.conj() * right / n as f64;
                expected[j] += z.re;
                expected[j + 1] += z.im;
            }
        }
        for group in [0, 1 + i * 5 / n] {
            for (k, z) in [b, a.conj() * a, c, a.conj() * b].into_iter().enumerate() {
                let j = 33 + 8 * group + 2 * k;
                expected[j] += z.re;
                expected[j + 1] += z.im;
            }
        }
    }
    // Independent Laplace endpoint bound used by the first-step tape tests.
    close(
        "CPU cubic powers, centered Gram and raw blocks",
        actual,
        &expected,
        5e-11,
        5e-11,
    );
}

pub(super) fn single(
    engine: &mut CudaEngine,
    model: Model,
    config: &OptConfig,
    tapes: [Option<&[u32]>; 2],
) -> (Vec<windows::Bin>, Vec<u32>) {
    let mut real = (!model.complex).then(|| dh_tests::Cpu::new(&model, &model.parameters));
    let mut complex = model.complex.then(|| {
        (
            complex_tests::Cpu::new(&model, &model.parameters),
            complex_tests::Cpu::real_weights(&model, &model.parameters),
        )
    });
    let operators = Operators::prepare(&model).unwrap();
    let mut state = State::prepare_with_derivatives(engine, model, config, false).unwrap();
    state.resident.delayed_updates = false;
    state.initialize(engine).unwrap();
    let m = Measurement::prepare_output(engine, operators, &state, Output::IndexedBin).unwrap();
    let mut labels = state.resident.snapshot(engine).unwrap().ele;
    let mut bins = Vec::new();
    for supplied in tapes {
        let mut rows = Vec::new();
        with_raw_exec(engine, "second.reset", |exec| {
            // SAFETY: reset the packed bin before the first sample.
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
            let words = with_raw_exec(engine, "second.words", |exec| {
                download::<u32>(exec, live.tape().0, stride)
            })
            .unwrap();
            let (cfg, accepted, margin) = if let Some(cpu) = &mut real {
                dh_tests::replay_with(
                    cpu,
                    &state.model,
                    &labels,
                    &words,
                    WALKERS,
                    INTERVAL,
                    |cpu, sites| {
                        cpu.factor(&sites.iter().copied().map(i64::from).collect::<Vec<_>>())
                    },
                )
            } else {
                let (cpu, plain) = complex.as_mut().unwrap();
                let h = complex_tests::replay(
                    cpu,
                    plain,
                    &state.model,
                    &labels,
                    &words,
                    WALKERS,
                    INTERVAL,
                );
                (h.cfg, h.accepted, h.margin)
            };
            assert!(margin > 1e-8, "decision margin {margin}");
            assert_eq!(live.snapshot(engine).unwrap().ele, cfg);
            assert_eq!(live.accepted(engine).unwrap(), accepted);
            labels = cfg;
            for &row in labels.as_chunks::<4>().0 {
                let h = |order| {
                    if let Some(cpu) = &real {
                        Complex64::from(power(cpu, &row, order))
                    } else {
                        let cpu = &complex.as_ref().unwrap().0;
                        let [a, b, c, d] = row;
                        complex_dh::power(&cpu.data, &cpu.state, [a, b, c + 4, d + 4], order)
                    }
                };
                let norm = h(0);
                rows.push([h(1) / norm, h(2) / norm, h(3) / norm]);
            }
            with_raw_exec(engine, "second.observe", |exec| {
                m.observe(exec, &state, window)
            })
            .unwrap();
        }
        let mut values = vec![0.; m.output_len];
        with_raw_exec(engine, "second.read", |exec| {
            m.download_measurement(exec, &state, &mut values)
        })
        .unwrap();
        check(&rows, &values[m.lanczos_offset..]);
        bins.push(windows::checkpoint(engine, &mut state, values));
    }
    (bins, windows::next_words(engine, &mut state))
}

#[test]
#[ignore = "requires two matching CUDA devices for second-step replay"]
fn two_gpu_lanczos_second_signed_powers_and_rng() {
    for complex in [false, true] {
        let path = second_records::input("second-tape", complex);
        pl_records::controls(&path, "NVMCSample", 45);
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
        assert_eq!(model.complex, complex);
        assert!(model.data.modpara.nmp_trans < 0);
        assert_eq!(model.data.modpara.lanczos_step, 2);
        for supplied in [true, false] {
            fsz::compare_model(model.clone(), config.clone(), supplied);
        }
    }
}
