//! CUDA initialization and transfer checks for the interval sampler (#1162).
use super::*;
use tenferro_ext::raw_exec::{raw_exec_counters, RawExecCounters};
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
            jast: &[-2, -1, -1, -1],
            params: &[0.5],
        };
        let before = raw_exec_counters();
        let s = if supplied {
            IntervalSampler::prepare(&mut backend, geom, &host, 1, 0.)
        } else {
            IntervalSampler::prepare_for_rebuild(
                &mut backend,
                geom,
                &host,
                1,
                complex,
                false,
                InitialSlater::Host,
            )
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
        assert_eq!(traffic.scopes, 1);
        with_raw_exec(&mut backend, "test.interval.initial", |exec| {
            assert_eq!(exec.download_i32(&s.ele, 4)?, host.ele);
            assert_eq!(exec.download_i32(&s.occ, 8)?, [1, 0, 1, 0, 0, 1, 0, 1]);
            assert_eq!(exec.download_i32(&s.gutz, 2)?, host.gutz);
            assert_eq!(exec.download_i32(&s.jast, 4)?, host.jast);
            for b in [&s.aw, &s.hop_off, &s.hops_done, &s.rebuild, &s.accepts] {
                assert_eq!(exec.download_i32(b, 2)?, [0; 2]);
            }
            // SAFETY: table sizes in FP64 lanes, dirty writes in bytes.
            unsafe {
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
#[ignore = "requires CUDA for paired interval integer transfers"]
fn full_i32_interval_transfer_traffic_and_latency() {
    use tenferro_ext::raw_exec::with_kernel_exec;

    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    // One walker, a 64-walker counter vector and 64 columns of 128 electrons.
    for n in [1, 64, 64 * 128] {
        let input: Vec<i32> = (0..n).map(|i| i as i32 - 2).collect();
        let bytes = std::mem::size_of_val(input.as_slice());
        let round_trip = |engine: &mut CudaEngine, typed: bool| {
            with_kernel_exec(engine, "interval.integer_round_trip", |exec| {
                if typed {
                    let buffer = exec.upload_i32(&input)?;
                    return exec.download_i32(&buffer, n);
                }
                let buffer = exec.alloc_bytes(bytes)?;
                let ptr = exec.ptr(&buffer)?;
                let mut output = vec![0i32; n];
                // SAFETY: both i32 vectors cover exactly the allocated bytes.
                unsafe {
                    exec.upload(ptr, &input)?;
                    exec.download(&mut output, ptr)?;
                }
                Ok(output)
            })
            .unwrap()
        };
        engine.runtime().clear_pinned_staging();
        for typed in [false, true] {
            assert_eq!(round_trip(&mut engine, typed), input);
        }
        let pinned = engine.runtime().pinned_staging_stats();
        assert_eq!(pinned.retained_bytes, bytes);
        const REPS: u64 = 16;
        let expected = RawExecCounters {
            scopes: REPS,
            upload_calls: REPS,
            upload_bytes: REPS * bytes as u64,
            download_calls: REPS,
            download_bytes: REPS * bytes as u64,
            synchronizations: 2 * REPS,
        };
        let mut timings = [Vec::new(), Vec::new()];
        for pair in 0..12 {
            for mode in [pair % 2, 1 - pair % 2] {
                let before = raw_exec_counters();
                let start = std::time::Instant::now();
                for _ in 0..REPS {
                    std::hint::black_box(round_trip(&mut engine, mode == 1));
                }
                timings[mode].push(start.elapsed().as_nanos() / u128::from(REPS));
                assert_eq!(raw_exec_counters() - before, expected);
            }
        }
        assert_eq!(
            engine.runtime().pinned_staging_allocations(),
            pinned.allocations
        );
        let [raw, typed] = timings;
        eprintln!("interval.i32 n={n} raw_ns={raw:?} typed_ns={typed:?} reps={REPS} {expected:?}");
    }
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
            jast: &[0; 256], // one Jastrow class after the Gutzwiller block
            params: &[0.5, 0.5],
        };
        let mut prepare = || {
            if upload {
                IntervalSampler::prepare(&mut b, geom, &host, 64, 0.)
            } else {
                IntervalSampler::prepare_for_rebuild(
                    &mut b,
                    geom,
                    &host,
                    64,
                    complex,
                    false,
                    InitialSlater::Host,
                )
            }
            .unwrap()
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

fn bounds_fixture() -> (IntervalGeometry, IntervalHost<'static>) {
    let g = IntervalGeometry {
        walkers: 2,
        n: 2,
        ne: 1,
        nsite: 2,
        nqp: 1,
        ngutz: 1,
        nproj: 2,
    };
    let h = IntervalHost {
        ele: &[0, 0, 1, 1],
        inv: &[2.; 8],
        pf: &[3., 5.],
        slater: &[1.; 16],
        weights: &[1.],
        gutz: &[0, -1],
        jast: &[-2, 0, -1, -1],
        params: &[0.5, 0.25],
    };
    (g, h)
}

#[test]
fn interval_layout_checks_cuda_indices_byte_extents_and_offsets() {
    let (g, _) = bounds_fixture();
    let source = InitialTables::Supplied;
    let max = i32::MAX as usize;
    for invalid in [
        IntervalGeometry { walkers: 0, ..g },
        IntervalGeometry {
            ne: usize::MAX,
            ..g
        },
        IntervalGeometry { n: 4, ..g },
        IntervalGeometry {
            nsite: usize::MAX,
            ..g
        },
        IntervalGeometry { nsite: 46341, ..g },
        IntervalGeometry { nqp: 0, ..g },
        IntervalGeometry {
            walkers: max,
            nqp: 2,
            ..g
        },
        IntervalGeometry { ngutz: 3, ..g },
    ] {
        assert!(invalid.checked_layout(1, source).is_err(), "{invalid:?}");
    }
    assert!(g.checked_layout(max + 1, source).is_err());
    // The word count fits in isize on 64-bit but its byte extent does not.
    let large = IntervalGeometry {
        walkers: 300_000_000,
        ..g
    };
    assert!(large.checked_layout(max, source).is_err());
    // Resident storage is capped to one complete hop for this geometry.
    assert_eq!(
        large
            .checked_layout(max, InitialTables::Resident)
            .unwrap()
            .tape_words,
        large.walkers * 5
    );
    let layout = g.checked_layout(1, source).unwrap();
    assert_eq!(layout.tape_words, 10);
    assert!(layout.slots.offsets(g.walkers).is_err());
    assert!(layout.slots.offsets(usize::MAX).is_err());
    let last = layout.slots.offsets(1).unwrap();
    assert_eq!(
        (last.ele, last.occ, last.inv, last.pf, last.aw, last.logip),
        (8, 16, 32, 8, 4, 8)
    );
    assert!(layout.slots.check_tables(1, &[1.; 5], &[1.]).is_err());
    assert!(layout.slots.check_tables(1, &[1.; 4], &[]).is_err());
    assert!(check_prefix("tape", &[0u32; 6], 20).is_err());
    assert!(check_prefix("tape", &[0u32], 1).is_err());
    check_prefix("tape", &[0u32; 5], 20).unwrap();
    check_prefix::<u32>("tape", &[], 1).unwrap();
}

#[test]
fn interval_host_checks_every_uploaded_slice_and_spin_occupancy() {
    let (g, h) = bounds_fixture();
    for source in [InitialTables::Supplied, InitialTables::Resident] {
        let layout = g.checked_layout(1, source).unwrap();
        let validate = |host: &IntervalHost<'_>| layout.validate_host(g, host, source);
        assert_eq!(validate(&h).unwrap(), [1, 0, 1, 0, 0, 1, 0, 1]);
        for invalid in [
            IntervalHost {
                ele: &[0, 0, 1],
                ..h
            },
            IntervalHost {
                ele: &[0, 0, -1, 1],
                ..h
            },
            IntervalHost {
                ele: &[0, 2, 1, 1],
                ..h
            },
            IntervalHost { inv: &[0.; 9], ..h },
            IntervalHost { pf: &[1.], ..h },
            IntervalHost { slater: &[], ..h },
            IntervalHost { weights: &[], ..h },
            IntervalHost {
                weights: &[1.; 2],
                ..h
            },
            IntervalHost { gutz: &[], ..h },
            IntervalHost { gutz: &[0, 1], ..h },
            IntervalHost {
                jast: &[-1; 5],
                ..h
            },
            IntervalHost {
                jast: &[-1, -2, 0, 0],
                ..h
            },
            IntervalHost {
                jast: &[-2, 1, 0, 0],
                ..h
            },
            IntervalHost {
                params: &[1.; 3],
                ..h
            },
            IntervalHost { params: &[1.], ..h },
            IntervalHost { params: &[], ..h },
        ] {
            assert!(validate(&invalid).is_err());
        }
    }
    let g = IntervalGeometry { n: 4, ne: 2, ..g };
    assert!(g.occupancy(&[0, 1, 1, 1], 1).is_err());
    assert_eq!(g.occupancy(&[0, 1, 1, 0], 1).unwrap(), [1; 4]);
}

#[test]
fn interval_rebuild_checks_complex_lanes_and_accepts_backflow_and_empty_inputs() {
    let (g, h) = bounds_fixture();
    let g = IntervalGeometry {
        ngutz: 0,
        nproj: 0,
        ..g
    };
    let h = IntervalHost {
        inv: &[],
        pf: &[],
        slater: &[0.; 32],
        weights: &[1., 0.],
        gutz: &[],
        jast: &[],
        params: &[],
        ..h
    };
    let source = InitialTables::Rebuild {
        slater: InitialSlater::Host,
        complex: true,
        split: false,
    };
    let layout = g.checked_layout(0, source).unwrap();
    assert_eq!(
        (layout.slater, layout.weights, layout.tape_words),
        (32, 2, 0)
    );
    let last = layout.slots.offsets(1).unwrap();
    assert_eq!((last.inv, last.pf), (64, 16));
    layout.validate_host(g, &h, source).unwrap();
    for invalid in [
        IntervalHost {
            slater: &[0.; 16],
            ..h
        },
        IntervalHost {
            weights: &[1.],
            ..h
        },
        IntervalHost {
            params: &[0.; 2],
            ..h
        },
    ] {
        assert!(layout.validate_host(g, &invalid, source).is_err());
    }
    let empty = IntervalHost {
        slater: &[],
        params: &[0.],
        ..h
    };
    assert!(layout.validate_host(g, &empty, source).is_err());
    for (slater, len) in [
        (InitialSlater::Backflow, 0),
        (InitialSlater::ZeroedDense, 32),
    ] {
        let source = InitialTables::Rebuild {
            complex: true,
            split: false,
            slater,
        };
        let layout = g.checked_layout(0, source).unwrap();
        assert_eq!(layout.slater, len);
        layout.validate_host(g, &empty, source).unwrap();
        assert!(layout.validate_host(g, &h, source).is_err());
    }
}

#[test]
#[ignore = "requires CUDA; exact FP64 lanes and initialized interval sentinels"]
fn interval_preparation_keeps_full_fp64_inputs_and_empty_sentinels() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let (g, h) = bounds_fixture();
    let g = IntervalGeometry {
        ngutz: 0,
        nproj: 0,
        ..g
    };
    let table = std::array::from_fn::<_, 32, _>(|i| i as f64 - 16.);
    for complex in [false, true] {
        let lanes = 1 + usize::from(complex);
        // An omitted parameter table and a supplied one-element placeholder
        // have the same logical device length, but only the latter transfers.
        let zeros = [0.; 32];
        for (init, slater, params, expected_table) in [
            (
                InitialSlater::Host,
                &table[..16 * lanes],
                &[][..],
                &table[..16 * lanes],
            ),
            (
                InitialSlater::ZeroedDense,
                &[][..],
                &[][..],
                &zeros[..16 * lanes],
            ),
            (InitialSlater::Backflow, &[][..], &[3.5][..], &zeros[..1]),
            (InitialSlater::Backflow, &[][..], &[][..], &zeros[..1]),
        ] {
            let host = IntervalHost {
                ele: h.ele,
                inv: &[],
                pf: &[],
                slater,
                weights: &[2., -3.][..lanes],
                gutz: &[],
                jast: &[],
                params,
            };
            let before = raw_exec_counters();
            let s = IntervalSampler::prepare_for_rebuild(
                &mut backend,
                g,
                &host,
                0,
                complex,
                false,
                init,
            )
            .unwrap();
            // Four electron slots and eight occupancy words contribute
            // 48 bytes. Only the nonempty FP64 inputs add transfers.
            assert_eq!(
                raw_exec_counters() - before,
                RawExecCounters {
                    upload_calls: 3 + u64::from(!slater.is_empty()) + u64::from(!params.is_empty()),
                    upload_bytes: 48 + 8 * (slater.len() + lanes + params.len()) as u64,
                    scopes: 1,
                    synchronizations: 1,
                    ..Default::default()
                }
            );
            with_raw_exec(&mut backend, "test.interval.inputs", |exec| {
                assert_eq!(exec.download_i32(&s.gutz, g.nsite)?, [0; 2]);
                assert_eq!(exec.download_i32(&s.jast, g.nsite * g.nsite)?, [0; 4]);
                for (buffer, input) in [
                    (&s.slater, expected_table),
                    (&s.weights, host.weights),
                    (&s.params, params),
                ] {
                    let expected = if input.is_empty() { &[0.][..] } else { input };
                    assert_eq!(buffer.byte_len(), std::mem::size_of_val(expected));
                    let ptr = exec.ptr(buffer)?;
                    assert_ne!(ptr, 0);
                    let actual = exec.download_f64(buffer, expected.len())?;
                    assert_eq!(actual, expected); // copies and zero-filled storage
                }
                Ok(())
            })
            .unwrap();
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn interval_bounds_reject_inputs_before_submitting_any_transfers() {
    let b = &mut CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let (g, h) = bounds_fixture();
    let s = IntervalSampler::prepare(b, g, &h, 1, 0.).unwrap();
    let start = raw_exec_counters();
    let bad = IntervalHost { inv: &[0.; 9], ..h };
    assert!(IntervalSampler::prepare(b, g, &bad, 1, 0.).is_err());
    assert!(ResidentInterval::prepare(b, g, &bad, 1, 79).is_err());
    assert!(
        IntervalSampler::prepare_for_rebuild(b, g, &h, 1, true, false, InitialSlater::Host)
            .is_err()
    );
    assert!(s.upload_tape(b, &[0; 11]).is_err());
    assert!(s.upload_tables(b, &[0.; 9], &[], &[], &[]).is_err());
    assert!(s.upload_tables(b, h.inv, &[0.; 3], &[], &[]).is_err());
    assert!(s.upload_tables(b, h.inv, h.pf, &[0; 3], &[]).is_err());
    assert!(s.upload_tables(b, h.inv, h.pf, &[0; 2], &[0.; 3]).is_err());
    for w in [g.walkers, usize::MAX] {
        assert!(s.download_ele(b, w).is_err());
        assert!(s.download_pf(b, w).is_err());
        assert!(s.download_walker(b, w).is_err());
        assert!(s
            .upload_walker(b, w, &[0, 0], &[1.; 4], &[1.], 0, 0.)
            .is_err());
    }
    assert!(s
        .upload_walker(b, 0, &[0, 0], &[1.; 5], &[1.], 0, 0.)
        .is_err());
    assert!(s
        .upload_walker(b, 0, &[0, 0], &[1.; 4], &[1.; 2], 0, 0.)
        .is_err());
    assert!(s
        .upload_walker(b, 0, &[0, 2], &[1.; 4], &[1.], 0, 0.)
        .is_err());
    assert_eq!(raw_exec_counters(), start);

    let start = raw_exec_counters();
    s.upload_tape(b, &[7; 5]).unwrap();
    s.upload_tables(b, &[], &[8.], &[9], &[]).unwrap();
    let traffic = raw_exec_counters() - start;
    assert_eq!((traffic.upload_calls, traffic.upload_bytes), (3, 32));
    assert_eq!((traffic.scopes, traffic.synchronizations), (2, 2));
    let start = raw_exec_counters();
    let out = s.download_all(b).unwrap();
    let traffic = raw_exec_counters() - start;
    assert_eq!((traffic.download_calls, traffic.download_bytes), (4, 56));
    assert_eq!((traffic.scopes, traffic.synchronizations), (1, 5));
    assert_eq!(out.aw, [9, 0]);
    assert_eq!(out.pf, [8., 5.]); // exact copies from the two uploads
    with_raw_exec(b, "test.interval.prefix", |exec| {
        let mut tape = [0u32; 10];
        // SAFETY: the fixture has two walkers and a five-word hop each.
        unsafe { exec.download(&mut tape, exec.ptr(&s.tape)?)? };
        assert_eq!(tape, [7, 7, 7, 7, 7, 0, 0, 0, 0, 0]);
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for whole-tensor and single-column Pfaffian reads"]
fn interval_pf_download_traffic_and_latency() {
    let device = cuda_devices().unwrap()[0].id();
    let mut engine = CudaEngine::open(device).unwrap();
    let mut foreign = CudaEngine::open(device).unwrap();
    let (g, h) = bounds_fixture();
    const NQP: usize = 8; // Same projection count as the L128 interval benchmark.
    let values = std::array::from_fn::<_, { 2 * NQP }, _>(|i| i as f64 - 7.25);
    for complex in [false, true] {
        let n = NQP * (1 + usize::from(complex));
        let pf = &values[..n];
        let bytes = std::mem::size_of_val(pf);
        // Read the same payload via a nonzero column and a complete tensor.
        // The first column of the two-walker group stays zero.
        let samples = [2, 1].map(|walkers| {
            let geom = IntervalGeometry {
                walkers,
                nqp: NQP,
                ..g
            };
            let host = IntervalHost {
                ele: &h.ele[..walkers * g.n],
                inv: &[],
                pf: &[],
                slater: &[1.; 32 * NQP][..16 * n],
                weights: &[1.; 2 * NQP][..n],
                ..h
            };
            let s = IntervalSampler::prepare_for_rebuild(
                &mut engine,
                geom,
                &host,
                0,
                complex,
                false,
                InitialSlater::Host,
            )
            .unwrap();
            assert_eq!(s.pf.byte_len(), walkers * bytes);
            let w = walkers - 1;
            s.upload_walker(&mut engine, w, &[1, 0], &[7.; 8 * NQP][..4 * n], pf, 0, 0.)
                .unwrap();
            let before = raw_exec_counters();
            assert!(s.download_pf(&mut engine, walkers).is_err());
            assert!(s.download_pf(&mut engine, usize::MAX).is_err());
            assert_eq!(raw_exec_counters(), before);
            assert!(s.download_pf(&mut foreign, w).is_err());
            assert_eq!(
                raw_exec_counters() - before,
                RawExecCounters {
                    scopes: 1,
                    synchronizations: 1,
                    ..Default::default()
                }
            );
            (s, w)
        });
        let expected = |reps| RawExecCounters {
            scopes: reps,
            download_calls: reps,
            download_bytes: reps * bytes as u64,
            synchronizations: 2 * reps,
            ..Default::default()
        };
        engine.runtime().clear_pinned_staging();
        for (s, w) in &samples {
            let before = raw_exec_counters();
            assert_eq!(s.download_pf(&mut engine, *w).unwrap(), pf);
            assert_eq!(raw_exec_counters() - before, expected(1));
            // Only the full read goes through Session::download_tensor.
            let pinned = engine.runtime().pinned_staging_stats();
            assert_eq!(
                pinned.retained_bytes,
                if s.geom.walkers == 1 { bytes } else { 0 }
            );
        }

        const REPS: u64 = 16;
        let allocations = engine.runtime().pinned_staging_allocations();
        let mut timings = [Vec::new(), Vec::new()];
        for pair in 0..12 {
            for mode in [pair % 2, 1 - pair % 2] {
                let (s, w) = &samples[mode];
                let before = raw_exec_counters();
                let start = std::time::Instant::now();
                for _ in 0..REPS {
                    std::hint::black_box(s.download_pf(&mut engine, *w).unwrap());
                }
                timings[mode].push(start.elapsed().as_nanos() / u128::from(REPS));
                assert_eq!(raw_exec_counters() - before, expected(REPS));
            }
        }
        assert_eq!(engine.runtime().pinned_staging_allocations(), allocations);
        let [raw, typed] = timings;
        eprintln!(
            "interval.pf complex={complex} raw_ns={raw:?} typed_ns={typed:?} reps={REPS} {:?}",
            expected(1)
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn interval_complex_walker_transfer_preserves_the_first_slot() {
    let b = &mut CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let (g, h) = bounds_fixture();
    let h = IntervalHost {
        weights: &[1., 0.],
        slater: &[1.; 32],
        ..h
    };
    let s = IntervalSampler::prepare_for_rebuild(b, g, &h, 0, true, false, InitialSlater::Host)
        .unwrap();
    let start = raw_exec_counters();
    assert!(s.upload_tape(b, &[1]).is_err());
    assert_eq!(raw_exec_counters(), start);
    s.upload_walker(b, 1, &[1, 0], &[7.; 8], &[5., -3.], 4, -2.)
        .unwrap();
    let (ele, pf, aw, logip) = s.download_walker(b, 1).unwrap();
    let traffic = raw_exec_counters() - start;
    // Exact host payloads, with no floating-point arithmetic.
    assert_eq!(ele, [1, 0]);
    assert_eq!(pf, [5., -3.]);
    assert_eq!((aw, logip), (4, -2.));
    assert_eq!((traffic.upload_calls, traffic.upload_bytes), (6, 116));
    assert_eq!((traffic.download_calls, traffic.download_bytes), (4, 36));
    assert_eq!((traffic.scopes, traffic.synchronizations), (2, 6));
    assert_eq!(s.download_pf(b, 1).unwrap(), pf);
    let start = raw_exec_counters();
    let out = s.download_all(b).unwrap();
    let traffic = raw_exec_counters() - start;
    assert_eq!((traffic.download_calls, traffic.download_bytes), (4, 72));
    assert_eq!((traffic.scopes, traffic.synchronizations), (1, 5));
    assert_eq!(out.ele, [0, 0, 1, 0]);
    assert_eq!(out.pf, [0., 0., 5., -3.]);
    assert_eq!(out.aw, [0, 4]);
    assert_eq!(out.logip, [0., -2.]);
    with_raw_exec(b, "test.interval.complex_slots", |exec| {
        let mut inv = [0f64; 16];
        // SAFETY: two interleaved 2×2 inverse matrices.
        unsafe { exec.download(&mut inv, exec.ptr(&s.inv)?)? };
        assert_eq!(inv[..8], [0.; 8]);
        assert_eq!(inv[8..], [7.; 8]);
        Ok(())
    })
    .unwrap();
}
