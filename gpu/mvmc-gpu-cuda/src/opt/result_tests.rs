use super::*;
use tenferro_ext::raw_exec::{raw_exec_counters, with_kernel_exec, RawExecCounters};

#[test]
fn parameter_results_use_whole_complex_pairs_and_reuse_real_storage() {
    let real = vec![1., 2., -3.];
    let original = real.as_ptr();
    let (re, im) = parameter_components(real, false).unwrap();
    assert_eq!(re.as_ptr(), original);
    assert_eq!(im, [0.; 3]);

    let (re, im) = parameter_components(vec![1., -2., 3., -0.], true).unwrap();
    assert_eq!(re, [1., 3.]);
    assert_eq!(im, [-2., 0.]);
    assert!(im[1].is_sign_negative());
    assert!(parameter_components(vec![1., -2., 3.], true).is_err());
}

#[test]
#[ignore = "requires CUDA for paired FP64 result measurements"]
fn full_f64_result_traffic_and_latency() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    // GC PhysCal returns one packed result (including the status word).
    // Opt returns an energy history plus real or interleaved parameter values.
    for (n, dim) in [(72, 0), (208, 0), (20, 100), (20, 772), (1024, 100)] {
        engine.runtime().clear_pinned_staging();
        let history: Vec<_> = (0..n).map(|i| i as f64).collect();
        let values: Vec<_> = (0..dim).map(|i| -(i as f64)).collect();
        let (first, second) = with_kernel_exec(&mut engine, "results.prepare", |exec| {
            Ok((
                exec.upload_f64(&history)?,
                (dim != 0).then(|| exec.upload_f64(&values)).transpose()?,
            ))
        })
        .unwrap();
        let read = |engine: &mut CudaEngine, typed| {
            with_kernel_exec(engine, "results.read", |exec| {
                if typed {
                    return match &second {
                        Some(p) => download_opt_results(exec, (&first, n), (p, dim)),
                        None => Ok((exec.download_f64(&first, n)?, Vec::new())),
                    };
                }
                let mut a = vec![0.; n];
                let mut b = vec![0.; dim];
                // SAFETY: both host slices exactly cover their respective uploads.
                unsafe {
                    exec.download(&mut a, exec.ptr(&first)?)?;
                    if let Some(p) = &second {
                        exec.download(&mut b, exec.ptr(p)?)?;
                    }
                }
                Ok((a, b))
            })
            .unwrap()
        };
        let calls = 1 + u64::from(second.is_some());
        let expected = |reps| RawExecCounters {
            scopes: reps,
            download_calls: reps * calls,
            download_bytes: reps * (8 * (n + dim)) as u64,
            synchronizations: reps * (calls + 1),
            ..Default::default()
        };
        let initial = engine.runtime().pinned_staging_stats();
        let live = engine.runtime().stats().unwrap().live_allocations;
        let cold = [false, true].map(|typed| {
            let before = raw_exec_counters();
            let start = std::time::Instant::now();
            let (a, b) = read(&mut engine, typed);
            let ns = start.elapsed().as_nanos();
            assert_eq!(raw_exec_counters() - before, expected(1));
            assert_eq!(a, history);
            assert_eq!(b, values);
            ns
        });
        // Alternate which implementation runs first within each matched pair.
        const REPS: u64 = 16;
        let mut paired = [Vec::new(), Vec::new()];
        for i in 0..12 {
            for mode in [i % 2, 1 - i % 2] {
                let before = raw_exec_counters();
                let start = std::time::Instant::now();
                for _ in 0..REPS {
                    std::hint::black_box(read(&mut engine, mode == 1));
                }
                paired[mode].push(start.elapsed().as_nanos() / u128::from(REPS));
                assert_eq!(raw_exec_counters() - before, expected(REPS));
            }
        }
        let staging = engine.runtime().pinned_staging_stats();
        assert_eq!(staging.allocations - initial.allocations, 1);
        assert_eq!(staging.retained_bytes, 8 * n.max(dim));
        assert_eq!(engine.runtime().stats().unwrap().live_allocations, live);
        let [raw, typed] = paired;
        eprintln!(
            "result n={n} dim={dim} cold_ns={cold:?} raw_ns={raw:?} typed_ns={typed:?} pinned={} {:?}",
            staging.retained_bytes, expected(1)
        );
    }
}
