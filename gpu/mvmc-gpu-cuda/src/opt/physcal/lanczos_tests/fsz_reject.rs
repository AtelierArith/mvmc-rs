//! C 1.5.0 vmccal_fsz.c checks the rejection fraction over the entire bin.
use super::*;

fn prepare(
    backend: &mut CudaEngine,
    walkers: usize,
    steps: usize,
) -> Result<(State, Measurement), String> {
    let path = fsz::fixture().join("namelist_real_free.def");
    let (state, mut m) = corrected::prepare(backend, &path, "initial_real.dat", walkers, steps)?;
    m.lanczos.as_mut().unwrap().inject_fsz_nonfinite = Some(37);
    Ok((state, m))
}

pub(super) fn replay(backend: &mut CudaEngine, state: &State, m: &Measurement, ele: &[i32]) {
    let sampler = &state.resident.sampler;
    let w = sampler.geom.walkers;
    assert_eq!(ele.len(), w * state.steps * sampler.geom.n);
    let (samples, rebuild) = with_raw_exec(backend, "fsz.reject.samples", |exec| {
        Ok((upload(exec, ele)?, upload(exec, &vec![1i32; w])?))
    })
    .unwrap();
    let before = raw_exec_counters();
    with_raw_exec(backend, "fsz.reject.replay", |exec| {
        let interval = crate::load_module(exec, INTERVAL_MODULE, INTERVAL_KERNELS)?;
        let ops = crate::load_module(exec, SOURCE, KERNELS)?;
        let bytes = w * sampler.geom.n * size_of::<i32>();
        for window in 0..state.steps {
            // SAFETY: the saved bin contains exactly one labelled configuration
            // per walker per window. All buffers live through this scope.
            unsafe {
                exec.copy_device(
                    exec.ptr(&sampler.ele)?,
                    exec.ptr(&samples)? + (window * bytes) as u64,
                    bytes,
                )?;
                exec.copy_device(
                    exec.ptr(&sampler.rebuild)?,
                    exec.ptr(&rebuild)?,
                    w * size_of::<i32>(),
                )?;
            }
            // BackFlow reads both the electron labels and their occupations
            // during factorization. Refresh the overlap again afterwards.
            if !state.model.backflow.is_empty() {
                state.counts(exec, &ops)?;
            }
            state.resident.enqueue_rebuild(exec, &interval)?;
            state.counts(exec, &ops)?;
            // A label upload bypasses the sampler's accepted-hop field updates.
            state.rbm_theta(exec, &ops)?;
            m.observe(exec, state, window)?;
        }
        Ok(())
    })
    .unwrap();
    let traffic = raw_exec_counters() - before;
    assert_eq!(
        (
            traffic.scopes,
            traffic.synchronizations,
            traffic.upload_calls,
            traffic.download_calls
        ),
        (1, 1, 0, 0)
    );
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_fsz_rejects_one_percent_without_biasing_the_remaining_samples() {
    with_runtime(0, |backend| {
        let dir = fsz::fixture().join("expected_real_free_reject");
        let ele = fsz::samples(&dir, true, 100);
        // The injected sample moves across windows. With one walker the
        // entire 38th window is empty, yet the bin remains admissible.
        for walkers in [100, 25, 1] {
            let (state, m) = prepare(backend, walkers, 100 / walkers)?;
            replay(backend, &state, &m, &ele);
            let result = m.result(backend, &state)?;
            assert_eq!(result.lanczos.as_ref().unwrap().support.sample_count, 99);
            fsz::check(result, &dir);
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_fsz_rejects_nonfinite_imaginary_power() {
    with_runtime(0, |backend| {
        let root = fsz::fixture();
        let ele = fsz::samples(&root.join("expected_complex_free"), true, 64);
        let (state, mut m) = corrected::prepare(
            backend,
            &root.join("namelist_complex_free.def"),
            "initial_complex.dat",
            1,
            64,
        )?;
        m.lanczos.as_mut().unwrap().inject_fsz_nonfinite = Some(37);
        replay(backend, &state, &m, &ele);
        let error = m
            .result_with_report(backend, &state, |_, _, _| {
                panic!("invalid complex bin emitted a support report")
            })
            .unwrap_err();
        assert!(
            error.contains("FSZ Lanczos rejected 1/64 samples (>1%)"),
            "{error}"
        );
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_fsz_stops_before_reporting_above_one_percent() {
    with_runtime(0, |backend| {
        let dir = fsz::fixture().join("expected_real_free_reject");
        let ele = fsz::samples(&dir, true, 100);
        let (state, m) = prepare(backend, 33, 3)?;
        replay(backend, &state, &m, &ele[..99 * 4]);
        let failure = |backend: &mut CudaEngine| {
            m.result_with_report(backend, &state, |_, _, _| {
                panic!("invalid bin emitted a support report")
            })
            .unwrap_err()
        };
        let error = failure(backend);
        assert!(
            error.contains("FSZ Lanczos rejected 1/99 samples (>1%)"),
            "{error}"
        );
        Ok(())
    })
    .unwrap();
}
