//! CUDA initialization and transfer checks for the interval sampler (#1162).
use super::*;
use tenferro_ext::raw_exec::raw_exec_counters;
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

#[test]
#[ignore = "requires CUDA"]
fn fresh_interval_buffers_use_zeroed_storage_and_only_upload_supplied_tables() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let geom = IntervalGeometry {
        walkers: 2,
        n: 2,
        ne: 1,
        nsite: 2,
        nqp: 1,
        ngutz: 1,
        nproj: 1,
    };
    // Dirty the allocations after each check so a cached device
    // allocation must be cleared again before it is handed back.
    let mut dirty = std::collections::HashSet::new();
    let mut reused = 0;
    for (supplied, complex) in [(true, false), (false, false), (false, true)].repeat(3) {
        let lanes = if complex { 2 } else { 1 };
        let host = IntervalHost {
            ele: &[0, 0, 1, 1],
            inv: &[11.; 8],
            pf: &[3., 5.],
            slater: &[1.; 32][..16 * lanes],
            weights: &[1., 0.][..lanes],
            gutz: &[0; 2],
            jast: &[-1; 4],
            params: &[0.5],
        };
        let before = raw_exec_counters();
        let s = if supplied {
            IntervalSampler::prepare(&mut backend, geom, &host, 1, 0.)
        } else {
            IntervalSampler::prepare_for_rebuild(&mut backend, geom, &host, 1, complex)
        }
        .unwrap();
        let traffic = raw_exec_counters() - before;
        // ele + occ + gutz + jast + params, slater + weights, then
        // the optional real inverse, Pfaffian and cached log amplitude.
        let expected = if supplied {
            (10, 312)
        } else {
            (7, 80 + 136 * lanes as u64)
        };
        assert_eq!((traffic.upload_calls, traffic.upload_bytes), expected);
        assert_eq!((traffic.download_calls, traffic.synchronizations), (0, 1));
        with_raw_exec(&mut backend, "test.interval.initial", |exec| {
            // SAFETY: two i32s per counter, table sizes in FP64 lanes.
            unsafe {
                for b in [&s.aw, &s.hop_off, &s.hops_done, &s.rebuild, &s.accepts] {
                    let mut values = [-1i32; 2];
                    exec.download(&mut values, exec.ptr(b)?)?;
                    assert_eq!(values, [0; 2]);
                }
                let logs = [3f64.ln(), 5f64.ln()];
                for (b, values) in [(&s.inv, host.inv), (&s.pf, host.pf), (&s.logip, &logs[..])] {
                    if supplied {
                        assert_eq!(b.byte_len(), std::mem::size_of_val(values));
                        let mut actual = vec![f64::NAN; values.len()];
                        exec.download(&mut actual, exec.ptr(b)?)?;
                        for (value, want) in actual.iter().zip(values) {
                            assert!((value - want).abs() <= f64::EPSILON * want.abs());
                        }
                    } else {
                        // No numerical result yet. Check the allocation's byte contents.
                        let mut bytes = vec![0xffu8; b.byte_len()];
                        exec.download(&mut bytes, exec.ptr(b)?)?;
                        assert!(bytes.iter().all(|&byte| byte == 0));
                    }
                }
                for b in [
                    &s.aw,
                    &s.hop_off,
                    &s.hops_done,
                    &s.rebuild,
                    &s.accepts,
                    &s.inv,
                    &s.pf,
                    &s.logip,
                ] {
                    let ptr = exec.ptr(b)?;
                    reused += usize::from(dirty.contains(&ptr));
                    exec.upload(ptr, &[0xa5u8; 128][..b.byte_len()])?;
                    dirty.insert(ptr);
                }
            }
            Ok(())
        })
        .unwrap();
        let before = raw_exec_counters();
        s.reset_offsets(&mut backend).unwrap();
        assert_eq!((raw_exec_counters() - before).upload_calls, 0);
        let mut offsets = [-1i32; 2];
        with_raw_exec(&mut backend, "test.interval.reset", |exec| unsafe {
            exec.download(&mut offsets, exec.ptr(&s.hop_off)?)
        })
        .unwrap();
        assert_eq!(offsets, [0; 2]);
    }
    // Address reuse is a runtime policy, independent of zero-fill semantics.
    eprintln!("interval preparation reused {reused} previously dirtied addresses");
}

#[test]
#[ignore = "requires CUDA"]
fn interval_preparation_traffic_and_latency() {
    let mut b = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let geom = IntervalGeometry {
        walkers: 64,
        n: 16,
        ne: 8,
        nsite: 16,
        nqp: 32,
        ngutz: 1,
        nproj: 2,
    };
    for (upload, complex) in [(true, false), (false, false), (false, true)] {
        let lanes = 1 + usize::from(complex);
        let host = IntervalHost {
            ele: &[0, 1, 2, 3, 4, 5, 6, 7].repeat(128),
            inv: &vec![2.; 64 * 32 * 16 * 16],
            pf: &vec![3.; 64 * 32],
            slater: &vec![1.; 32 * 32 * 32 * lanes],
            weights: &vec![1.; 32 * lanes],
            gutz: &[0; 16],
            jast: &[1; 256],
            params: &[0.5, 0.5],
        };
        let mut prepare = || {
            IntervalSampler::prepare_buffers(&mut b, geom, &host, 64, 0., upload, complex).unwrap()
        };
        for _ in 0..20 {
            drop(prepare());
        }
        let mut timings = Vec::new();
        let mut traffic = Default::default();
        for _ in 0..101 {
            let c = raw_exec_counters();
            let now = std::time::Instant::now();
            let s = prepare();
            timings.push(now.elapsed().as_nanos());
            traffic = raw_exec_counters() - c;
            drop(s);
        }
        timings.sort_unstable();
        eprintln!(
            "interval.prepare upload={upload} complex={complex} median_ns={} {:?}",
            timings[50], traffic
        );
    }
}
