//! FSZ powers on fixed and free spin-orbital labels with signed projection.
use super::fsz::{INTERVAL, WALKERS};
use super::*;
use crate::opt::{
    complex_tests::download,
    fsz_complex_tests::ComplexFszCpu,
    fsz_tests::{replay, Cpu, FszOverlap},
    physcal::lanczos_tests::complex_dh::power,
    tests::close,
};
use mvmc_core::{ExpertModeData, VmcOptimizationState};

struct Exact {
    data: ExpertModeData,
    state: VmcOptimizationState,
}

impl FszOverlap for Exact {
    fn data(&self) -> &ExpertModeData {
        &self.data
    }
    fn log_overlap(&mut self, cfg: &[i32]) -> (f64, bool) {
        // These four-site inputs carry only orbital parameters.
        assert_eq!(self.data.projection_layout().n_proj, 0);
        let ip = power(&self.data, &self.state, cfg.try_into().unwrap(), 0).norm();
        ((ip + 1e-100).ln(), ip.is_finite() && ip != 0.)
    }
}

pub(super) fn single(
    engine: &mut CudaEngine,
    model: Model,
    config: &OptConfig,
    tapes: [Option<&[u32]>; 2],
) -> (Vec<windows::Bin>, Vec<u32>) {
    let mut cpu = if model.complex {
        let x = ComplexFszCpu::new(&model, &model.parameters);
        Exact {
            data: x.data,
            state: x.state,
        }
    } else {
        let x = Cpu::new(&model, &model.parameters);
        Exact {
            data: x.data,
            state: x.state,
        }
    };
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
        with_raw_exec(engine, "fsz.pl.reset", |exec| {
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
            let words = with_raw_exec(engine, "fsz.pl.words", |exec| {
                download::<u32>(exec, live.tape().0, stride)
            })
            .unwrap();
            let host = replay(&mut cpu, &state.model, &labels, &words, WALKERS, INTERVAL);
            assert!(host.margin > 1e-8, "decision margin {}", host.margin);
            assert_eq!(live.snapshot(engine).unwrap().ele, host.cfg);
            assert_eq!(live.accepted(engine).unwrap(), host.accepted);
            flips += host.spin_moves;
            labels = host.cfg;
            for &row in labels.as_chunks::<4>().0 {
                // FSZ stores spin-orbital indices directly. The CPU oracle
                // applies both transfers to slots before dividing by psi.
                let h = |order| power(&cpu.data, &cpu.state, row, order);
                let norm = h(0);
                mvmc_core::lanczos::accumulate_lanczos_qqqq(
                    &mut moments,
                    1.,
                    h(1) / norm,
                    h(2) / norm,
                    state.model.complex,
                )
                .unwrap();
            }
            with_raw_exec(engine, "fsz.pl.observe", |exec| {
                m.observe(exec, &state, window)
            })
            .unwrap();
        }
        let mut values = vec![0.; m.output_len];
        with_raw_exec(engine, "fsz.pl.read", |exec| {
            m.download_measurement(exec, &state, &mut values)
        })
        .unwrap();
        // Same two-hop endpoint tolerance as the normal-orbital replay.
        close(
            "FSZ CPU QQQQ",
            &values[m.lanczos_offset..m.lanczos_offset + 16],
            &moments.map(|v| v.re),
            5e-11,
            5e-11,
        );
        bins.push(windows::checkpoint(engine, &mut state, values));
    }
    assert_eq!(flips > 0, state.model.spin_free);
    (bins, windows::next_words(engine, &mut state))
}

#[test]
#[ignore = "requires two matching CUDA devices for FSZ first-step replay"]
fn two_gpu_lanczos_fsz_signed_endpoints_and_rng() {
    for complex in [false, true] {
        for free in [false, true] {
            let path = super::fsz_pl_records::input("fsz-pl-tape", complex, free);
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
            assert!(model.fsz && model.data.modpara.nmp_trans < 0);
            assert_eq!((model.complex, model.spin_free), (complex, free));
            if free {
                assert!(model.data.transfer_terms.iter().any(|t| t.spin1 != t.spin2));
            }
            for supplied in [true, false] {
                super::fsz::compare_model(model.clone(), config.clone(), supplied);
            }
        }
    }
}
