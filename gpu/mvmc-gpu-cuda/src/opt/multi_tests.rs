//! Check a full SR step against separate single-window observations (#741).
use super::complex_tests::{complex_sr_backward_error, download, input};
use super::tests::{close, sr_backward_error};
use super::*;
use tenferro_ext::raw_exec::raw_exec_counters;

pub(super) fn continuation(engine: &mut CudaEngine, state: &mut State) -> Vec<u32> {
    with_raw_exec(engine, "multi.continuation", |exec| {
        let mut data = exec.alloc_bytes(16 * 4)?;
        state.resident.rng.fill_u32(exec, &mut data, 16)?;
        download(exec, &data, 16)
    })
    .unwrap()
}

fn check_windows(path: &Path) {
    let walkers = 8;
    let windows = 3;
    let samples = walkers * windows;
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut prepare = |samples_per_walker| {
        let config = OptConfig {
            nsteps: 1,
            walkers: Some(walkers),
            samples_per_walker,
            warmup: Some(7),
            interval: Some(16),
            seed: Some(79),
            initial_def: InitialDef::None,
            ..Default::default()
        };
        let model = Model::prepare(path, &config).unwrap();
        let mut state = State::prepare(&mut engine, model, &config).unwrap();
        state.initialize(&mut engine).unwrap();
        state
    };
    let mut single = prepare(1);
    let mut multi = prepare(windows);
    let width = single.model.sr_dimension();
    let lanes = single.model.lanes();
    // A single-window run gives [Re; Im] for each observation. Stack all
    // real windows first, then all imaginary windows, preserving walker order.
    let mut energy = vec![0.; lanes * samples];
    let mut deriv = vec![0.; lanes * samples * width];
    with_raw_exec(&mut engine, "multi.reference", |exec| {
        let module = crate::load_module(exec, SOURCE, KERNELS)?;
        single.resident.enqueue_random(exec, single.warmup)?;
        for window in 0..windows {
            single.resident.enqueue_random(exec, single.interval)?;
            single.observe(exec, &module)?;
            let e = download::<f64>(exec, &single.buffers.local_energy, lanes * walkers)?;
            let d = download::<f64>(exec, &single.buffers.derivatives, lanes * walkers * width)?;
            for lane in 0..lanes {
                let src = lane * walkers;
                let dst = lane * samples + window * walkers;
                energy[dst..dst + walkers].copy_from_slice(&e[src..src + walkers]);
                deriv[dst * width..(dst + walkers) * width]
                    .copy_from_slice(&d[src * width..(src + walkers) * width]);
            }
        }
        Ok(())
    })
    .unwrap();

    let before = raw_exec_counters();
    multi.run(&mut engine).unwrap();
    let traffic = raw_exec_counters() - before;
    assert_eq!(
        (
            traffic.upload_calls,
            traffic.download_calls,
            traffic.synchronizations
        ),
        (0, 0, 1)
    );
    let result = multi.result(&mut engine).unwrap();
    assert_eq!(
        (result.walkers, result.samples_per_step),
        (walkers, samples)
    );
    assert_eq!(
        multi.resident.snapshot(&mut engine).unwrap().ele,
        single.resident.snapshot(&mut engine).unwrap().ele
    );
    assert_eq!(
        multi.resident.accepted(&mut engine).unwrap(),
        single.resident.accepted(&mut engine).unwrap()
    );
    assert_eq!(
        continuation(&mut engine, &mut multi),
        continuation(&mut engine, &mut single)
    );
    assert_eq!(multi.buffers.local_energy.byte_len(), energy.len() * 8);
    assert_eq!(multi.buffers.derivatives.byte_len(), deriv.len() * 8);
    let (got_e, got_d, update) = with_raw_exec(&mut engine, "multi.results", |exec| {
        Ok((
            download::<f64>(exec, &multi.buffers.local_energy, energy.len())?,
            download::<f64>(exec, &multi.buffers.derivatives, deriv.len())?,
            download::<f64>(exec, &multi.buffers.rhs, width)?,
        ))
    })
    .unwrap();
    // Identical observation kernels at different offsets, then a parallel
    // reduction whose order can differ from the host sum of 24 real parts.
    let eps = 8. * f64::EPSILON;
    close("window energy", &got_e, &energy, eps, eps);
    close("window derivatives", &got_d, &deriv, eps, eps);
    let mean = energy[..samples].iter().sum::<f64>() / samples as f64;
    let bound = 2. * f64::EPSILON * energy[..samples].iter().map(|v| v.abs()).sum::<f64>();
    close("SR energy", &result.energies, &[mean], bound, 0.);
    // Reconstruct the full covariance and force on the host. Use the
    // same normalized residual bounds as the single-window SR tests.
    let relative = if multi.model.complex {
        complex_sr_backward_error(&multi.model, &deriv, &energy, &update)
    } else {
        sr_backward_error(&multi.model, &deriv, &energy, &update)
    };
    assert!(relative < 1e-11, "SR backward error {relative:e}");
}

#[test]
#[ignore = "requires CUDA"]
fn resident_multi_window_real_sr() {
    check_windows(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmark/hubbard_chain/inputs/hubbard_chain_L16/namelist.def"),
    );
}

#[test]
#[ignore = "requires CUDA"]
fn resident_multi_window_complex_sr() {
    check_windows(&input("hubbard_complex_L16"));
}

#[test]
fn multi_window_sample_count_checks_before_allocation() {
    let mut config = OptConfig {
        samples_per_walker: 24,
        ..Default::default()
    };
    assert_eq!(config.sample_count(2000).unwrap(), 48000);
    for invalid in [0, i32::MAX as usize, usize::MAX] {
        config.samples_per_walker = invalid;
        assert!(config.sample_count(2).is_err());
    }
}
