//! Device RNG and transfer-free interval scheduling (#560). Opt E2E is separate.

use mvmc_core::pfaffian::calc_m_all_real;
use mvmc_core::state::{InvMColMajor, SlaterElmFlat, ThreadedPfaPackWorkspace};
use mvmc_gpu_cuda::interval::{IntervalGeometry, IntervalHost, IntervalSampler, ResidentInterval};
use tenferro_ext::raw_exec::{
    enqueue_raw_exec, raw_exec_counters, with_kernel_exec, with_raw_exec, DeviceBuffer, DeviceRng,
    RawExec, RawExecCounters,
};
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};
use tenferro_tensor::ErrorKind;

fn backend() -> CudaEngine {
    let devices = cuda_devices().expect("CUDA discovery");
    CudaEngine::open(devices[0].id()).expect("CUDA backend")
}

#[test]
#[ignore = "requires CUDA"]
fn julia_log_decision_handles_overflow_and_zero_uniform() {
    let mut backend = backend();
    // Constant Pfaffians, one Gutzwiller parameter. Forming a doublon gives
    // logratio=2000; breaking one gives -2000. Julia compares in log space,
    // avoiding exp overflow/underflow and preserving its log(0)=-Inf branch.
    for (down, uniform, accepted) in [
        (1, u32::MAX / 2, true),
        (0, 0, true),
        (0, u32::MAX / 2, false),
    ] {
        let mut state = State::new(1, 2, 1, 1, true);
        state.ele[1] = down;
        state.geom.ngutz = 1;
        state.geom.nproj = 1;
        state.gutz.fill(0);
        state.params = vec![1000.];
        let mut run = {
            let s: &mut CudaEngine = &mut backend;
            ResidentInterval::prepare(s, state.geom, &state.host(), 1, 79)
        }
        .unwrap();
        {
            let s: &mut CudaEngine = &mut backend;
            run.advance_with_tape(s, &[0, 0, 0, 0, uniform])
        }
        .unwrap();
        let result = {
            let s: &mut CudaEngine = &mut backend;
            run.snapshot(s)
        }
        .unwrap();
        assert_eq!(result.ele, vec![i32::from(accepted), down]);
        assert_eq!(
            {
                let s: &mut CudaEngine = &mut backend;
                run.accepted(s)
            }
            .unwrap(),
            vec![i32::from(accepted)]
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn nonfinite_proposal_overlap_preserves_walker_state() {
    let mut backend = backend();
    // The initial weighted overlap is finite and nonzero. Moving up-spin 0->1
    // gives finite candidate Pfaffians, but their weighted sum is +/-Inf or NaN.
    for (weights, candidate) in [
        ([f64::MAX / 4., f64::MAX / 4.], 4.),
        ([-f64::MAX / 4., -f64::MAX / 4.], 4.),
        ([f64::MAX / 4., -f64::MAX / 8.], 16.),
    ] {
        let mut state = State::new(1, 2, 1, 2, true);
        state.weights = weights.to_vec();
        for q in 0..2 {
            state.slater.set(q, 1, 2, -candidate);
            state.slater.set(q, 2, 1, candidate);
        }
        let initial_ip = weights
            .iter()
            .zip(&state.pf)
            .map(|(w, p)| w * p)
            .sum::<f64>();
        assert!(initial_ip.is_finite() && initial_ip != 0.);
        let candidate_ip = weights
            .iter()
            .zip(&state.pf)
            .map(|(w, p)| w * (candidate * p))
            .sum::<f64>();
        assert!(!candidate_ip.is_finite());
        let check = |result: mvmc_gpu_cuda::interval::IntervalResults| {
            assert_eq!(result.ele, state.ele);
            assert_eq!(result.aw, vec![0]);
            for (actual, expected) in result.pf.iter().zip(&state.pf) {
                assert!((actual - expected).abs() <= 1e-14);
            }
            assert!((result.logip[0] - initial_ip.abs().ln()).abs() <= 1e-12);
        };
        let tape = [0, 0, 0, 0, 0]; // Even u=0 must not accept a nonfinite overlap.
        let mut resident = {
            let s: &mut CudaEngine = &mut backend;
            ResidentInterval::prepare(s, state.geom, &state.host(), 1, 79)
        }
        .unwrap();
        {
            let s: &mut CudaEngine = &mut backend;
            resident.advance_with_tape(s, &tape)
        }
        .unwrap();
        check(
            {
                let s: &mut CudaEngine = &mut backend;
                resident.snapshot(s)
            }
            .unwrap(),
        );
        assert_eq!(
            {
                let s: &mut CudaEngine = &mut backend;
                resident.accepted(s)
            }
            .unwrap(),
            vec![0]
        );
        let legacy = {
            let s: &mut CudaEngine = &mut backend;
            IntervalSampler::prepare(s, state.geom, &state.host(), 1, 0.)
        }
        .unwrap();
        {
            let s: &mut CudaEngine = &mut backend;
            legacy.upload_tape(s, &tape)
        }
        .unwrap();
        assert_eq!(
            {
                let s: &mut CudaEngine = &mut backend;
                legacy.run(s)
            }
            .unwrap(),
            vec![(1, 0, 0)]
        );
        check(
            {
                let s: &mut CudaEngine = &mut backend;
                legacy.download_all(s)
            }
            .unwrap(),
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn refused_resident_allocations_preserve_tenferro_errors() {
    use std::error::Error as _;

    let mut engine = backend();
    // Exceed the device's *total* memory in one request. The pool must
    // refuse it without reserving any large host or device buffers.
    let total = engine.runtime().memory_info().unwrap().device_total_bytes;
    let bytes = (usize::try_from(total).unwrap() + 1).next_multiple_of(1 << 30);
    let before = engine.runtime().stats().unwrap();
    for result in [
        with_kernel_exec(&mut engine, "refuse.f32", |exec| exec.alloc(bytes / 4)),
        with_kernel_exec(&mut engine, "refuse.f64", |exec| exec.alloc_f64(bytes / 8)),
        with_kernel_exec(&mut engine, "refuse.i32", |exec| exec.alloc_i32(bytes / 4)),
        with_kernel_exec(&mut engine, "refuse.tensor", |exec| {
            exec.alloc_f64_tensor(&[2, bytes / 16])
        }),
        // The physical request rounds the logical length up to an i32 word.
        with_kernel_exec(&mut engine, "refuse.bytes", |exec| {
            exec.alloc_bytes(bytes - 1)
        }),
    ] {
        let error = result.expect_err("allocation exceeds device capacity");
        assert_eq!(error.kind(), ErrorKind::OutOfMemory, "{error:?}");
        assert_eq!(error.requested_bytes(), Some(bytes));
        assert!(error.source().is_some(), "missing CUDA cause: {error:?}");
    }
    let after = engine.runtime().stats().unwrap();
    assert_eq!(after.live_allocations, before.live_allocations);
    assert_eq!(after.live_bytes, before.live_bytes);

    let mut actual = [f64::NAN; 2];
    with_kernel_exec(&mut engine, "refuse.recover", |exec| {
        let values = exec.alloc_f64(actual.len())?;
        // SAFETY: the destination fits the allocation and outlives the scope.
        unsafe { exec.download(&mut actual, exec.ptr(&values)?) }
    })
    .unwrap();
    assert_eq!(actual, [0.0; 2]);
}

#[test]
#[ignore = "requires CUDA stream capture"]
fn full_f64_upload_rejects_graph_capture_before_allocating() {
    use cudarc::driver::{
        result::{graph, stream},
        sys::CUstreamCaptureMode,
    };

    let mut engine = backend();
    let (input, counts, floats) = with_kernel_exec(&mut engine, "prepare.capture", |exec| {
        Ok((exec.alloc_f64(1)?, exec.alloc_i32(1)?, exec.alloc(1)?))
    })
    .unwrap();
    let before = engine.runtime().stats().unwrap().retirement;
    let pinned = engine.runtime().pinned_staging_allocations();
    let errors = with_kernel_exec(&mut engine, "transfer.capture", |exec| {
        let stream = exec.stream_handle() as _;
        let counters = raw_exec_counters();
        // SAFETY: capture is confined to this thread and scope. Drop even an
        // unexpected allocation inside capture. Never execute the graph.
        let errors = unsafe {
            stream::begin_capture(
                stream,
                CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .unwrap();
            let uploads = [&[][..], &[1.0][..]]
                .map(|values| exec.upload_f64(values).err().map(|error| error.kind()));
            let download = exec.download_f64(&input, 1).err().map(|error| error.kind());
            let integer_uploads = [&[][..], &[1][..]]
                .map(|values| exec.upload_i32(values).err().map(|error| error.kind()));
            let allocate = exec.alloc_i32(1).err().map(|error| error.kind());
            let read = exec
                .download_i32(&counts, 1)
                .err()
                .map(|error| error.kind());
            let singles = [&[][..], &[1_f32][..]]
                .map(|values| exec.upload_f32(values).err().map(|error| error.kind()));
            let scratch = exec.alloc(1).err().map(|error| error.kind());
            let read_f32 = exec
                .download_f32(&floats, 1)
                .err()
                .map(|error| error.kind());
            graph::destroy(stream::end_capture(stream).unwrap()).unwrap();
            [
                uploads[0],
                uploads[1],
                download,
                integer_uploads[0],
                integer_uploads[1],
                allocate,
                read,
                singles[0],
                singles[1],
                scratch,
                read_f32,
            ]
        };
        assert_eq!(raw_exec_counters(), counters);
        Ok(errors)
    })
    .unwrap();
    let after = engine.runtime().stats().unwrap().retirement;
    assert_eq!(engine.runtime().pinned_staging_allocations(), pinned);
    // Even the empty sentinel would record an allocation and a zero fill.
    // A rejected nonempty upload must leave no allocation in the graph either.
    let allocations = after.allocations - before.allocations;
    let zero_fills = after.zero_fills - before.zero_fills;
    assert_eq!(
        (errors, allocations, zero_fills),
        ([Some(ErrorKind::Unsupported); 11], 0, 0)
    );
}

#[test]
#[ignore = "requires CUDA stream capture"]
fn raw_upload_rejects_graph_capture_before_submitting_host_pointers() {
    use cudarc::driver::{
        result::{graph, stream},
        sys::CUstreamCaptureMode,
    };

    let mut engine = backend();
    with_kernel_exec(&mut engine, "upload.capture", |exec| {
        let buffer = exec.alloc_bytes(8)?;
        let ptr = exec.ptr(&buffer)?;
        let stream = exec.stream_handle() as _;
        let before = raw_exec_counters();
        // SAFETY: capture is local to this thread on the active stream.
        // End it and destroy the unexecuted graph before checking the results.
        let (empty, rejected) = unsafe {
            stream::begin_capture(
                stream,
                CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .unwrap();
            let empty = exec.upload::<u64>(ptr, &[]);
            let rejected = exec.upload(ptr, &[1u64]);
            graph::destroy(stream::end_capture(stream).unwrap()).unwrap();
            (empty, rejected)
        };
        empty?;
        assert_eq!(rejected.unwrap_err().kind(), ErrorKind::Unsupported);
        assert_eq!(raw_exec_counters(), before);
        // SAFETY: the resident allocation holds one u64 through completion.
        unsafe { exec.upload(ptr, &[2u64])? };
        let mut out = [0u64];
        // SAFETY: the destination holds the single element being read.
        unsafe { exec.download(&mut out, ptr)? };
        assert_eq!(out, [2]);
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for short-lived raw upload sources"]
fn raw_upload_consumes_host_input_before_return_even_on_early_exit() {
    let mut engine = backend();
    // A non-power-of-two region also exercises writes at an interior address.
    const N: usize = 131_073;
    const BYTES: usize = N * size_of::<u32>();
    let buffer = with_kernel_exec(&mut engine, "upload.alloc", |exec| {
        exec.alloc_bytes(2 * BYTES)
    })
    .unwrap();
    // Use distinct values so the second scope cannot pass on stale data.
    for (wait, first) in [(true, 11u32), (false, 51)] {
        let before = raw_exec_counters();
        let write = |exec: &mut RawExec<'_, '_>| -> tenferro_tensor::Result<()> {
            let dst = exec.ptr(&buffer)?;
            let mut words = vec![first; N];
            // SAFETY: each write covers one half of the resident allocation.
            // The host words are ready before each call and can be reused on return.
            unsafe {
                exec.upload(dst, &words)?;
                words.fill(first + 1);
                exec.upload(dst + BYTES as u64, &words)?;
                words.fill(first + 2);
                exec.upload(dst + BYTES as u64, &words)?;
                words.fill(first + 3);
                exec.upload(dst, &words[..0])?;
            }
            drop(std::hint::black_box(words));
            Err(tenferro_tensor::Error::runtime_state(
                "upload.write",
                "intentional early exit",
            ))
        };
        let result = if wait {
            with_kernel_exec(&mut engine, "upload.write", write)
        } else {
            // SAFETY: the buffer and engine survive through the following
            // same-stream read and synchronization even on submission error.
            unsafe { enqueue_raw_exec(&mut engine, "upload.enqueue", write) }
        };
        let sent = raw_exec_counters() - before;
        let mut out = vec![0u32; 2 * N];
        with_kernel_exec(&mut engine, "upload.read", |exec| {
            // SAFETY: the output holds both adjacent regions.
            unsafe { exec.download(&mut out, exec.ptr(&buffer)?) }
        })
        .unwrap();
        let error = result.unwrap_err();
        assert!(
            error.to_string().contains("intentional early exit"),
            "{error}"
        );
        assert!(out[..N].iter().all(|&word| word == first));
        assert!(out[N..].iter().all(|&word| word == first + 2));
        assert_eq!(
            sent,
            RawExecCounters {
                upload_calls: 3,
                upload_bytes: (3 * BYTES) as u64,
                scopes: 1,
                synchronizations: u64::from(wait),
                ..Default::default()
            }
        );
        assert_eq!(
            raw_exec_counters() - before,
            RawExecCounters {
                download_calls: 1,
                download_bytes: (2 * BYTES) as u64,
                scopes: 2,
                synchronizations: sent.synchronizations + 2,
                ..sent
            }
        );
    }
}

#[test]
#[ignore = "requires CUDA for repeated waiting FP64 uploads"]
fn raw_upload_retains_distinct_fp64_sources_across_waiting_scopes() {
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};

    // Split the first MiB at an odd element offset. The first 17 writes
    // occupy exactly 16 MiB, then one more crosses that staging boundary.
    const N: usize = 131_072;
    let mut lengths = [N; 18];
    lengths[0] = N / 2 - 1;
    lengths[1] = N / 2 + 1;
    lengths[17] = 8193;
    let bytes = (lengths.iter().sum::<usize>() * size_of::<f64>()) as u64;
    let calls = lengths.len() as u64;
    let mut engine = backend();
    // Warm twice, exit early, unwind the owner of the host slice, clear
    // the engine cache, then exercise a cold submission again.
    for round in 0..6 {
        let value =
            |slot: usize, index: usize| (1 + (round * lengths.len() + slot) * N + index) as f64;
        let mut buffers = Vec::with_capacity(lengths.len());
        let before = raw_exec_counters();
        let sent = with_kernel_exec(&mut engine, "upload.reuse", |exec| {
            // An unwind escaping the raw scope poisons the provider runtime.
            // Catch only the deliberate one, after it has dropped the source.
            struct DropSource;
            let result = catch_unwind(AssertUnwindSafe(|| {
                let mut host = vec![0.; N];
                for (slot, &len) in lengths.iter().enumerate() {
                    for (i, x) in host[..len].iter_mut().enumerate() {
                        *x = value(slot, i);
                    }
                    buffers.push(exec.upload_f64(&host[..len])?);
                    host[..len].fill(-1.);
                    std::hint::black_box(&host[..len]);
                }
                if round == 2 {
                    return Err(tenferro_tensor::Error::runtime_state(
                        "upload.reuse",
                        "intentional early exit",
                    ));
                }
                if round == 3 {
                    resume_unwind(Box::new(DropSource));
                }
                Ok(())
            }));
            match result {
                Ok(status) => status,
                Err(payload) if payload.is::<DropSource>() => Ok(()),
                Err(payload) => resume_unwind(payload),
            }
        });
        if round == 2 {
            assert!(sent
                .unwrap_err()
                .to_string()
                .contains("intentional early exit"));
        } else {
            sent.unwrap();
        }
        let writes = RawExecCounters {
            upload_calls: calls,
            upload_bytes: bytes,
            synchronizations: 1,
            scopes: 1,
            ..Default::default()
        };
        assert_eq!(raw_exec_counters() - before, writes);
        if round == 4 {
            engine.clear_vendor_resources();
            assert_eq!(engine.vendor_resource_stats().entries, 0);
        }
        assert_eq!(buffers.len(), lengths.len());
        with_kernel_exec(&mut engine, "upload.reuse.read", |exec| {
            let mut out = vec![0.; N];
            for (slot, (buffer, &len)) in buffers.iter().zip(&lengths).enumerate() {
                assert_eq!(buffer.byte_len(), len * size_of::<f64>());
                // SAFETY: the full FP64 allocation remains live through download.
                unsafe { exec.download(&mut out[..len], exec.ptr(buffer)?)? };
                // These are exact integer payloads copied without arithmetic.
                assert!(
                    out[..len]
                        .iter()
                        .enumerate()
                        .all(|(i, &x)| x == value(slot, i)),
                    "round={round} slot={slot}"
                );
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(
            raw_exec_counters() - before,
            RawExecCounters {
                download_calls: calls,
                download_bytes: bytes,
                synchronizations: calls + 2,
                scopes: 2,
                ..writes
            }
        );
    }
}

#[test]
#[ignore = "requires CUDA for a typed result after asynchronous uploads and a Rust kernel"]
fn full_f64_download_checks_ranges_and_stream_completion() {
    use tenferro_ext::raw_exec::Arg;
    use tenferro_tensor::ValidationKind;

    let mut engine = backend();
    let before = raw_exec_counters();
    let values = with_kernel_exec(&mut engine, "result.full", |exec| {
        let module = exec.module(ptx_test_support::rust_ptx(), &["fmad_probe"])?;
        let input = exec.upload_f64(&[1.5, -2., 0.5])?;
        let result = exec.alloc_f64_tensor(&[2, 2])?;
        let words = exec.alloc_bytes(32)?;
        let empty = exec.alloc_f64(0)?;
        let initial = raw_exec_counters();
        for (buffer, len) in [
            (&result, 3),
            (&result, 5),
            (&words, 4),
            (&empty, 0),
            (&empty, 1),
        ] {
            assert_eq!(
                exec.download_f64(buffer, len).unwrap_err().kind(),
                ErrorKind::Validation(ValidationKind::InvalidArgument)
            );
        }
        assert_eq!(raw_exec_counters(), initial);
        let mut host = [0., -0., 1.25, -2.5];
        let output = exec.ptr(&result)?;
        // SAFETY: one thread reads three initialized inputs and overwrites
        // the first of four result elements on this stream.
        unsafe {
            exec.upload(output, &host)?;
            host.fill(f64::NAN);
            exec.launch(
                module.function("fmad_probe")?,
                (1, 1, 1),
                1,
                0,
                &[Arg::P(exec.ptr(&input)?), Arg::P(output)],
            )?;
        }
        let values = exec.download_f64(&result, 4)?;
        // The raw path still handles a partial range without the other lanes.
        let mut tail = [0.0_f64; 2];
        // SAFETY: tail covers the last two FP64 elements.
        unsafe { exec.download(&mut tail, output + 16)? };
        assert_eq!(tail, [1.25, -2.5]);
        Ok(values)
    })
    .unwrap();
    // One exact binary multiply and addition. The other lanes are pure copies.
    assert!((values[0] + 2.5).abs() <= f64::EPSILON);
    assert_eq!(values[1..], [-0., 1.25, -2.5]);
    assert!(values[1].is_sign_negative());
    assert_eq!(
        raw_exec_counters() - before,
        RawExecCounters {
            scopes: 1,
            upload_calls: 2,
            upload_bytes: 56,
            download_calls: 2,
            download_bytes: 48,
            synchronizations: 3, // one per read and the final scope wait
        }
    );
}

#[test]
#[ignore = "requires CUDA for typed integer transfers across two allocation domains"]
fn full_i32_transfers_check_storage_lengths_and_scope_ownership() {
    check_word_transfers(
        [i32::MIN, -2, -1, i32::MAX],
        |exec, data| exec.upload_i32(data),
        |exec, buffer, n| exec.download_i32(buffer, n),
        |exec| exec.alloc(4),
    );
}

#[test]
#[ignore = "requires CUDA for typed FP32 transfers across two allocation domains"]
fn full_f32_transfers_check_storage_lengths_and_scope_ownership() {
    check_word_transfers(
        [0.125_f32, -1.5, 2.25, -512.],
        |exec, data| exec.upload_f32(data),
        |exec, buffer, n| exec.download_f32(buffer, n),
        |exec| exec.alloc_i32(4),
    );
}

// FP32 and i32 have the same width. Exercise each with the other's
// backing allocation as well as an aligned byte buffer.
fn check_word_transfers<T: Copy + Default + PartialEq + std::fmt::Debug>(
    values: [T; 4],
    upload: impl Fn(&RawExec<'_, '_>, &[T]) -> tenferro_tensor::Result<DeviceBuffer>,
    download: impl Fn(&RawExec<'_, '_>, &DeviceBuffer, usize) -> tenferro_tensor::Result<Vec<T>>,
    other: impl Fn(&RawExec<'_, '_>) -> tenferro_tensor::Result<DeviceBuffer>,
) {
    use tenferro_tensor::ValidationKind;

    let mut owner = backend();
    let mut foreign = backend();
    let before = raw_exec_counters();
    let input = with_kernel_exec(&mut owner, "word.write", |exec| {
        let mut host = values;
        let input = upload(exec, &host)?;
        host.fill(T::default());
        std::hint::black_box(&host);
        assert_eq!(input.byte_len(), std::mem::size_of_val(&values));
        let sentinel = upload(exec, &[])?;
        assert!(sentinel.is_empty());
        assert_ne!(exec.ptr(&sentinel)?, 0);
        let bytes = exec.alloc_bytes(16)?;
        let padded = exec.alloc_bytes(15)?;
        let wrong_type = other(exec)?;
        let doubles = exec.alloc_f64(2)?;
        let initial = raw_exec_counters();
        for (buffer, len) in [
            (&input, 0),
            (&input, 3),
            (&input, 5),
            (&input, usize::MAX),
            (&sentinel, 0),
            (&sentinel, 1),
            (&bytes, 4),
            (&padded, 4),
            (&wrong_type, 4),
            (&doubles, 4),
        ] {
            assert_eq!(
                download(exec, buffer, len).unwrap_err().kind(),
                ErrorKind::Validation(ValidationKind::InvalidArgument)
            );
        }
        assert_eq!(raw_exec_counters(), initial);
        Ok(input)
    })
    .unwrap();
    with_kernel_exec(&mut foreign, "word.foreign", |exec| {
        assert_eq!(
            download(exec, &input, 4).unwrap_err().kind(),
            ErrorKind::RuntimeState
        );
        Ok(())
    })
    .unwrap();
    let restored = with_kernel_exec(&mut owner, "word.read", |exec| {
        download(exec, &input, values.len())
    })
    .unwrap();
    assert_eq!(restored, values); // copied payload, no arithmetic
    assert_eq!(
        raw_exec_counters() - before,
        RawExecCounters {
            scopes: 3,
            upload_calls: 1,
            upload_bytes: 16,
            download_calls: 1,
            download_bytes: 16,
            synchronizations: 4,
        }
    );
}

#[test]
#[ignore = "requires CUDA to check contraction ownership across runtimes"]
fn resident_contractions_reject_foreign_empty_outputs() {
    use tenferro_ext::raw_exec::dot_general_f64_into;
    use tenferro_tensor::DotGeneralConfig;

    let devices = cuda_devices().unwrap();
    let mut owner = CudaEngine::open(devices[0].id()).unwrap();
    let dot = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    let (lhs, rhs, mut empty, square, inner, mut full) =
        with_kernel_exec(&mut owner, "dot.owner", |exec| {
            let full = exec.alloc_f64_tensor(&[2, 3])?;
            // SAFETY: six FP64 entries cover the entire output.
            unsafe { exec.upload(exec.ptr(&full)?, &[7_f64; 6])? };
            Ok((
                exec.alloc_f64_tensor(&[0, 2])?,
                exec.alloc_f64_tensor(&[2, 3])?,
                exec.alloc_f64_tensor(&[0, 3])?,
                exec.alloc_f64_tensor(&[2, 2])?,
                exec.alloc_f64_tensor(&[2, 0])?,
                full,
            ))
        })
        .unwrap();
    let before = raw_exec_counters();
    dot_general_f64_into(&mut owner, &lhs, &rhs, &dot, &mut empty).unwrap();
    // The empty inner dimension still has a nonempty result. The operation
    // must overwrite all six sentinels without requiring cuTENSOR.
    dot_general_f64_into(&mut owner, &inner, &empty, &dot, &mut full).unwrap();
    assert_eq!(raw_exec_counters(), before);
    let zeros =
        with_kernel_exec(&mut owner, "dot.read", |exec| exec.download_f64(&full, 6)).unwrap();
    assert_eq!(zeros, [0.; 6]);
    assert_eq!(
        raw_exec_counters() - before,
        RawExecCounters {
            download_calls: 1,
            download_bytes: 48,
            synchronizations: 2,
            scopes: 1,
            ..Default::default()
        }
    );

    // First use a distinct runtime on the same device. Also exercise a
    // second device when visible, reporting all rejected domains together.
    let mut failures = Vec::new();
    for (ordinal, device) in devices.iter().take(2).enumerate() {
        let mut other = CudaEngine::open(device.id()).unwrap();
        let (left, right, mut dst, mut matrix) =
            with_kernel_exec(&mut other, "dot.foreign", |exec| {
                Ok((
                    exec.alloc_f64_tensor(&[0, 2])?,
                    exec.alloc_f64_tensor(&[2, 3])?,
                    exec.alloc_f64_tensor(&[0, 3])?,
                    exec.alloc_f64_tensor(&[2, 3])?,
                ))
            })
            .unwrap();
        let before = raw_exec_counters();
        for (case, a, b, out) in [
            ("empty output", &lhs, &rhs, &mut dst),
            ("nonempty output", &square, &rhs, &mut matrix),
            ("empty input", &left, &rhs, &mut empty),
            ("nonempty input", &square, &right, &mut full),
        ] {
            let kind = dot_general_f64_into(&mut owner, a, b, &dot, out)
                .err()
                .map(|err| err.kind());
            if kind != Some(ErrorKind::RuntimeState) {
                failures.push((ordinal, case, kind));
            }
        }
        assert_eq!(raw_exec_counters(), before);
    }
    assert!(
        failures.is_empty(),
        "unexpected domain results {failures:?}"
    );
}

#[test]
#[ignore = "requires CUDA"]
fn resident_tensor_buffers_preserve_scope_and_runtime_ownership() {
    let device = cuda_devices().unwrap()[0].id();
    let mut owner = CudaEngine::open(device).unwrap();
    let mut foreign = CudaEngine::open(device).unwrap();
    let before = owner.runtime().stats().unwrap().live_allocations;
    let (mut rng, mut tape, values, shaped, sentinel) =
        with_raw_exec(&mut owner, "tensor.alloc", |exec| {
            Ok((
                DeviceRng::new(exec, 42)?,
                exec.alloc_bytes(17)?,
                exec.alloc_f64(2)?,
                exec.alloc_f64_tensor(&[2, 1])?,
                exec.alloc(0)?,
            ))
        })
        .unwrap();
    assert_eq!(
        owner.runtime().stats().unwrap().live_allocations,
        before + 4
    );
    assert_eq!(tape.byte_len(), 17);
    assert_eq!(shaped.byte_len(), values.byte_len());
    assert!(sentinel.is_empty());

    with_raw_exec(&mut foreign, "tensor.foreign", |exec| {
        let mut foreign_tape = exec.alloc_bytes(16)?;
        for buffer in [&values, &shaped, &tape, &sentinel] {
            assert_eq!(
                exec.ptr(buffer).unwrap_err().kind(),
                ErrorKind::RuntimeState
            );
        }
        assert_eq!(
            exec.download_f64(&values, 2).unwrap_err().kind(),
            ErrorKind::RuntimeState
        );
        assert!(rng.fill_u32(exec, &mut tape, 4).is_err());
        assert!(rng.fill_u32(exec, &mut foreign_tape, 4).is_err());
        Ok(())
    })
    .unwrap();

    with_raw_exec(&mut owner, "tensor.write", |exec| {
        assert_ne!(exec.ptr(&sentinel)?, 0);
        assert_ne!(exec.ptr(&shaped)?, exec.ptr(&values)?);
        rng.fill_u32(exec, &mut tape, 4)?;
        // SAFETY: the allocation has two f64 elements; the raw scope synchronizes.
        unsafe { exec.upload(exec.ptr(&values)?, &[0.5_f64, -1.25]) }
    })
    .unwrap();
    let mut actual = [0.0; 2];
    let mut words = [0u32; 4];
    with_raw_exec(&mut owner, "tensor.read", |exec| {
        // SAFETY: both outputs fit in the resident allocations.
        unsafe {
            exec.download(&mut actual, exec.ptr(&values)?)?;
            exec.download(&mut words, exec.ptr(&tape)?)
        }
    })
    .unwrap();
    assert_eq!(actual, [0.5, -1.25]);
    assert!(words.iter().any(|&word| word != 0));
    drop((values, tape, shaped, sentinel));
    assert_eq!(owner.runtime().stats().unwrap().live_allocations, before);

    // A fresh export list in a second scope must reuse the engine's
    // image. A different image or a second engine needs its own load.
    let load = |engine: &mut CudaEngine, image: &str| {
        with_raw_exec(engine, "module.alloc", |exec| {
            let module = exec.module(image, &["retain_test_module"])?;
            assert!(module.function("missing").is_err());
            // SAFETY: the kernel accepts no arguments and touches no memory.
            unsafe {
                exec.launch(module.function("retain_test_module")?, (1, 1, 1), 1, 0, &[])?;
            }
            exec.module_cache_stats()
        })
        .unwrap()
    };
    let a = load(&mut owner, DEVICE_PTX);
    assert_eq!(a.loads, 1);
    let b = load(&mut owner, DEVICE_PTX);
    assert_eq!(b.loads, 1);
    assert_eq!(b.hits, a.hits + 1);
    assert_eq!(load(&mut owner, ptx_test_support::rust_ptx()).loads, 2);
    let other = load(&mut foreign, DEVICE_PTX);
    assert_eq!(other.loads, 1);
    assert_eq!(other.hits, 0);
}

#[test]
#[ignore = "requires CUDA"]
fn device_rng_matches_julia_calls_reseed_and_independent_owners() {
    let mut backend = backend();
    let (mut rng, mut buffer) = {
        let s: &mut CudaEngine = &mut backend;
        {
            with_raw_exec(s, "rng.fixture.prepare", |exec| {
                Ok((DeviceRng::new(exec, 42)?, exec.alloc_bytes(4097 * 4)?))
            })
        }
    }
    .unwrap();
    let fixture = include_str!("fixtures/curand_julia.txt");
    let mut tokens = fixture
        .lines()
        .filter(|l| !l.starts_with('#'))
        .flat_map(str::split_whitespace);
    while let Some(key) = tokens.next() {
        let value: u64 = tokens.next().unwrap().parse().unwrap();
        match key {
            "seed" => {
                let s: &mut CudaEngine = &mut backend;
                {
                    with_raw_exec(s, "rng.fixture.reseed", |exec| rng.reseed(exec, value))
                }
            }
            .unwrap(),
            "words" => {
                let words = value as usize;
                let expected: Vec<u32> = (0..words)
                    .map(|_| tokens.next().unwrap().parse().unwrap())
                    .collect();
                // A second generator must not reseed or consume the first one's stream.
                let before = raw_exec_counters();
                {
                    let s: &mut CudaEngine = &mut backend;
                    {
                        with_raw_exec(s, "rng.fixture.generate", |exec| {
                            let mut unrelated = DeviceRng::new(exec, 999)?;
                            unrelated.fill_u32(exec, &mut buffer, words)?;
                            rng.fill_u32(exec, &mut buffer, words)?;
                            exec.synchronize()?;
                            Ok(())
                        })
                    }
                }
                .unwrap();
                let traffic = raw_exec_counters() - before;
                assert_eq!((traffic.upload_calls, traffic.download_calls), (0, 0));
                let mut actual = vec![0u32; words];
                {
                    let s: &mut CudaEngine = &mut backend;
                    {
                        with_raw_exec(s, "rng.fixture.read", |exec| unsafe {
                            exec.download(&mut actual, exec.ptr(&buffer)?)
                        })
                    }
                }
                .unwrap();
                assert_eq!(
                    actual, expected,
                    "exact Julia cuRAND UInt32 sequence, length {words}"
                );
            }
            _ => panic!("unexpected fixture token {key}"),
        }
    }
    // Wrong capacity is rejected before launching; no RNG state is consumed.
    {
        let s: &mut CudaEngine = &mut backend;
        {
            with_raw_exec(s, "rng.bounds", |exec| {
                assert!(rng.fill_u32(exec, &mut buffer, 4098).is_err());
                Ok(())
            })
        }
    }
    .unwrap();
    // Owners retain the primary context and may be destroyed on another host thread.
    std::thread::spawn(move || drop((rng, buffer)))
        .join()
        .unwrap();
}

struct State {
    geom: IntervalGeometry,
    ele: Vec<i32>,
    inv: Vec<f64>,
    pf: Vec<f64>,
    slater: SlaterElmFlat<f64>,
    weights: Vec<f64>,
    gutz: Vec<i32>,
    jast: Vec<i32>,
    params: Vec<f64>,
}

impl State {
    fn host(&self) -> IntervalHost<'_> {
        IntervalHost {
            ele: &self.ele,
            inv: &self.inv,
            pf: &self.pf,
            slater: self.slater.as_slice(),
            weights: &self.weights,
            gutz: &self.gutz,
            jast: &self.jast,
            params: &self.params,
        }
    }

    fn new(walkers: usize, nsite: usize, ne: usize, nqp: usize, constant: bool) -> Self {
        let n = 2 * ne;
        let mut slater = SlaterElmFlat::<f64>::zeros(nqp, nsite);
        let mut rng = sfmt19937::Sfmt19937Rng::new(79);
        for q in 0..nqp {
            for i in 0..2 * nsite {
                for j in 0..i {
                    let v = if constant {
                        1.0
                    } else {
                        rng.gen_rand32() as f64 / 4294967296.0 - 0.5
                    };
                    slater.set(q, i, j, v);
                    slater.set(q, j, i, -v);
                }
            }
        }
        let one: Vec<i64> = (0..n).map(|i| (i % ne) as i64).collect();
        let mut inv = InvMColMajor::<f64>::zeros(nqp, ne);
        let mut pf = vec![0.; nqp];
        calc_m_all_real(
            &one,
            &slater,
            &mut inv,
            &mut pf,
            0,
            nqp,
            nsite,
            ne,
            &ThreadedPfaPackWorkspace::new(n, 1),
        )
        .unwrap();
        let inverse: Vec<_> = (0..nqp)
            .flat_map(|q| inv.qp_matrix_slice(q).iter().copied())
            .collect();
        Self {
            geom: IntervalGeometry {
                walkers,
                n,
                ne,
                nsite,
                nqp,
                ngutz: 0,
                nproj: 0,
            },
            ele: one
                .iter()
                .map(|&x| x as i32)
                .collect::<Vec<_>>()
                .repeat(walkers),
            inv: inverse.repeat(walkers),
            pf: pf.repeat(walkers),
            slater,
            weights: vec![1.; nqp],
            gutz: vec![-1; nsite],
            jast: vec![-1; nsite * nsite],
            params: vec![],
        }
    }

    /// Independent C-order (`calc_m_all_real`) Pfaffians of every walker's
    /// configuration in `ele`, and each plane's Frobenius condition number
    /// `||A||_F ||A^-1||_F`, both walker-major `[walkers][nqp]`.
    fn cpu_reference(&self, ele: &[i32]) -> (Vec<f64>, Vec<f64>) {
        let g = self.geom;
        let pool = ThreadedPfaPackWorkspace::new(g.n, 1);
        let (mut pf, mut kappa) = (vec![], vec![]);
        for walker in ele.chunks_exact(g.n) {
            let sites: Vec<i64> = walker.iter().map(|&x| x as i64).collect();
            let mut inv = InvMColMajor::<f64>::zeros(g.nqp, g.ne);
            let mut plane_pf = vec![0.; g.nqp];
            calc_m_all_real(
                &sites,
                &self.slater,
                &mut inv,
                &mut plane_pf,
                0,
                g.nqp,
                g.nsite,
                g.ne,
                &pool,
            )
            .unwrap();
            let rs: Vec<usize> = (0..g.n)
                .map(|i| walker[i] as usize + if i >= g.ne { g.nsite } else { 0 })
                .collect();
            for q in 0..g.nqp {
                let mut a2 = 0.;
                for &ri in &rs {
                    for &rj in &rs {
                        a2 += self.slater.get(q, ri, rj).powi(2);
                    }
                }
                let i2 = inv.qp_matrix_slice(q).iter().map(|x| x * x).sum::<f64>();
                kappa.push((a2 * i2).sqrt());
            }
            pf.extend(plane_pf);
        }
        (pf, kappa)
    }
}

/// Pfaffian bound of the L128 interval comparison (#656), relative to
/// `max(|a|, |b|)`: `C (aw + 1) n eps kappa_F` per walker plane.
///
/// Each value is one fresh skew factorization (Parlett-Reid partial pivoting,
/// relative forward error ~ n eps kappa) times `aw` accepted rank-two ratios,
/// each read from the propagated inverse with a further ~ n eps kappa relative
/// error. The legacy sampler (C-order factor, immediate C UpdateMAll) and the
/// resident sampler (paired Julia factor, four queued Julia updates, FMA) round
/// differently by design; with identical tapes they make identical decisions.
/// Measured on W=64 over all 20 steps (kappa_F up to 2e10, aw <= 128), the
/// largest normalized differences are 2.2 (resident vs legacy), 1.4
/// (resident vs CPU) and 0.8 (legacy vs CPU); at the final step W=64 gives
/// 0.73/0.75/0.40 and W=320 gives 5.1/5.5/1.6. kappa_F is that of the final
/// configuration: an earlier near-singular plane in the same interval also
/// enlarges the propagated inverse error, so C is a regression envelope for
/// this fixed input, not a forward-error guarantee. C = 16 leaves a 2.9x
/// margin. Before the #656 fix the legacy sampler published the row-dot
/// proposal Pfaffian while pivoting its inverse with the column contraction;
/// after a near-singular plane that mismatch persisted (W=64 legacy vs CPU
/// 4222, 1.3e-5 relative), which this bound rejects.
const L128_PF_CONSTANT: f64 = 16.0;

/// Largest `|a - b| / (max(|a|, |b|) (aw + 1) n eps kappa)` over all planes.
fn l128_pf_normalized(a: &[f64], b: &[f64], aw: &[i32], kappa: &[f64], n: usize) -> f64 {
    // A NaN ratio would vanish in the max fold; these planes are all nonsingular.
    assert!(a.iter().chain(b).all(|v| v.is_finite() && *v != 0.));
    let nqp = a.len() / aw.len();
    a.iter()
        .zip(b)
        .zip(kappa)
        .enumerate()
        .map(|(k, ((a, b), kappa))| {
            let unit = (aw[k / nqp] + 1) as f64 * n as f64 * f64::EPSILON * kappa;
            (a - b).abs() / (a.abs().max(b.abs()) * unit)
        })
        .fold(0., f64::max)
}

#[test]
#[ignore = "requires CUDA"]
fn resident_intervals_complete_rebuild_boundaries_without_transfers() {
    let mut backend = backend();
    // Two sites and one electron per spin: every proposal flips exactly one site.
    // Constant nonzero amplitudes make every move accepted, hitting the scheduling
    // bound (including rebuild on the very last hop), across 20 persistent calls.
    for hops in [0, 1, 2, 3, 4, 17] {
        let state = State::new(3, 2, 1, 1, true);
        let mut resident = {
            let s: &mut CudaEngine = &mut backend;
            {
                ResidentInterval::prepare(s, state.geom, &state.host(), hops, 79)
            }
        }
        .unwrap();
        let mut expected = state.ele.clone();
        for step in 0..20 {
            let mut tape = vec![0u32; 5 * 3 * hops];
            for hop in 0..hops {
                for w in 0..3 {
                    let spin = (step + hop + w) % 2;
                    tape[5 * (w + 3 * hop) + 1] = (spin as u32) << 31;
                    expected[w * 2 + spin] ^= 1;
                }
            }
            {
                let s: &mut CudaEngine = &mut backend;
                resident.advance_with_tape(s, &tape)
            }
            .unwrap();
            assert_eq!(
                {
                    let s: &mut CudaEngine = &mut backend;
                    resident.accepted(s)
                }
                .unwrap(),
                vec![hops as i32; 3]
            );
            let snapshot = {
                let s: &mut CudaEngine = &mut backend;
                resident.snapshot(s)
            }
            .unwrap();
            assert_eq!(snapshot.ele, expected);
            assert!(snapshot
                .aw
                .iter()
                .all(|&a| a == ((step + 1) * hops % 3) as i32));
            for p in snapshot.pf {
                assert!((p - state.pf[0]).abs() < 1e-13);
            }
        }
        let before = raw_exec_counters();
        for _ in 0..20 {
            {
                let s: &mut CudaEngine = &mut backend;
                resident.advance(s)
            }
            .unwrap();
        }
        let traffic = raw_exec_counters() - before;
        assert_eq!(
            (
                traffic.upload_calls,
                traffic.upload_bytes,
                traffic.download_calls,
                traffic.download_bytes
            ),
            (0, 0, 0, 0)
        );
        assert_eq!((traffic.scopes, traffic.synchronizations), (20, 20));
        {
            let s: &mut CudaEngine = &mut backend;
            resident.check_status(s)
        }
        .unwrap();
    }
}

#[test]
#[ignore = "requires CUDA"]
fn resident_schedule_matches_host_control_for_mixed_walkers_and_full_filling() {
    let mut backend = backend();
    let reads = |scopes, calls, bytes| RawExecCounters {
        scopes,
        download_calls: calls,
        download_bytes: bytes,
        synchronizations: calls + scopes,
        ..Default::default()
    };
    for (nsite, ne, nqp, hops) in [(8, 4, 3, 73), (3, 3, 2, 17), (66, 32, 2, 140)] {
        let state = State::new(4, nsite, ne, nqp, false);
        let walkers = state.geom.walkers as u64;
        // Electron sites, real Pfaffians, window count and log amplitude.
        let result_bytes = walkers * (4 * state.geom.n + 8 * nqp + 4 + 8) as u64;
        let mut resident = {
            let s: &mut CudaEngine = &mut backend;
            {
                ResidentInterval::prepare(s, state.geom, &state.host(), hops, 79)
            }
        }
        .unwrap();
        let host_control = {
            let s: &mut CudaEngine = &mut backend;
            {
                IntervalSampler::prepare(s, state.geom, &state.host(), hops, 0.0)
            }
        }
        .unwrap();
        let mut rng = sfmt19937::Sfmt19937Rng::new(19);
        for _ in 0..20 {
            let tape: Vec<u32> = (0..4 * hops * 5).map(|_| rng.gen_rand32()).collect();
            {
                let s: &mut CudaEngine = &mut backend;
                resident.advance_with_tape(s, &tape)
            }
            .unwrap();
            {
                let s: &mut CudaEngine = &mut backend;
                host_control.upload_tape(s, &tape)
            }
            .unwrap();
            {
                let s: &mut CudaEngine = &mut backend;
                host_control.reset_offsets(s)
            }
            .unwrap();
            let mut accepted = vec![0i32; 4];
            loop {
                let before = raw_exec_counters();
                let progress = {
                    let s: &mut CudaEngine = &mut backend;
                    host_control.run(s)
                }
                .unwrap();
                assert_eq!(raw_exec_counters() - before, reads(1, 3, 12 * walkers));
                let mut rebuild = vec![];
                for (w, &(_, flag, count)) in progress.iter().enumerate() {
                    accepted[w] += count;
                    if flag != 0 {
                        rebuild.push(w);
                    }
                }
                if rebuild.is_empty() {
                    break;
                }
                {
                    let s: &mut CudaEngine = &mut backend;
                    host_control.rebuild(s, &rebuild)
                }
                .unwrap();
            }
            let before = raw_exec_counters();
            let actual = {
                let s: &mut CudaEngine = &mut backend;
                resident.snapshot(s)
            }
            .unwrap();
            // The resident API checks one status word in a separate scope.
            assert_eq!(raw_exec_counters() - before, reads(2, 5, 4 + result_bytes));
            let before = raw_exec_counters();
            let expected = {
                let s: &mut CudaEngine = &mut backend;
                host_control.download_all(s)
            }
            .unwrap();
            assert_eq!(raw_exec_counters() - before, reads(1, 4, result_bytes));
            assert_eq!(actual.ele, expected.ele);
            assert_eq!(actual.aw, expected.aw);
            let before = raw_exec_counters();
            assert_eq!(
                {
                    let s: &mut CudaEngine = &mut backend;
                    resident.accepted(s)
                }
                .unwrap(),
                accepted
            );
            assert_eq!(raw_exec_counters() - before, reads(2, 2, 4 + 4 * walkers));
            for (a, b) in actual.pf.iter().zip(&expected.pf) {
                assert!(
                    (a - b).abs() <= 1e-12 + 1e-12 * b.abs(),
                    "Pfaffian {a} vs {b}"
                );
            }
            for (a, b) in actual.logip.iter().zip(&expected.logip) {
                assert!(
                    (a - b).abs() <= 1e-12 + 1e-12 * b.abs(),
                    "log overlap {a} vs {b}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires two CUDA devices"]
fn device_rng_rejects_a_different_device_context() {
    let devices = cuda_devices().unwrap();
    if devices.len() < 2 {
        return;
    }
    let mut first = CudaEngine::open(devices[0].id()).unwrap();
    let mut second = CudaEngine::open(devices[1].id()).unwrap();
    let (mut rng, mut buffer) = {
        let s: &mut CudaEngine = &mut first;
        {
            with_raw_exec(s, "rng.device.first", |exec| {
                Ok((DeviceRng::new(exec, 79)?, exec.alloc_bytes(64)?))
            })
        }
    }
    .unwrap();
    {
        let s: &mut CudaEngine = &mut second;
        {
            with_raw_exec(s, "rng.device.second", |exec| {
                let mut foreign = exec.alloc_bytes(64)?;
                assert!(exec.ptr(&buffer).is_err());
                assert!(rng.fill_u32(exec, &mut buffer, 16).is_err());
                assert!(rng.fill_u32(exec, &mut foreign, 16).is_err());
                assert!(rng.reseed(exec, 79).is_err());
                Ok(())
            })
        }
    }
    .unwrap();
    {
        let s: &mut CudaEngine = &mut first;
        {
            with_raw_exec(s, "rng.device.valid", |exec| {
                rng.fill_u32(exec, &mut buffer, 16)
            })
        }
    }
    .unwrap();
}

#[test]
#[ignore = "requires CUDA; L128 sampling benchmark and Pfaffian check, not Opt E2E"]
fn resident_l128_sampling_transfer_benchmark() {
    use std::time::Instant;
    let mut backend = backend();
    for walkers in [64, 320] {
        let hops = 128;
        let steps = 20;
        let words = walkers * hops * 5;
        let state = State::new(walkers, 128, 64, 32, false);
        // Untimed fixture staging gives the host-controlled baseline the exact
        // same 20 library calls. Baseline time excludes generating these tapes.
        let tapes = {
            let s: &mut CudaEngine = &mut backend;
            {
                with_raw_exec(s, "bench.tapes", |exec| {
                    let mut rng = DeviceRng::new(exec, 79)?;
                    let mut buffer = exec.alloc_bytes(words * 4)?;
                    let mut tapes = vec![];
                    for _ in 0..steps {
                        rng.fill_u32(exec, &mut buffer, words)?;
                        let mut tape = vec![0u32; words];
                        unsafe {
                            exec.download(&mut tape, exec.ptr(&buffer)?)?;
                        }
                        tapes.push(tape);
                    }
                    Ok(tapes)
                })
            }
        }
        .unwrap();
        let mut reference: Option<(Vec<i32>, Vec<f64>, Vec<f64>)> = None;
        for rep in 0..4 {
            let legacy = {
                let s: &mut CudaEngine = &mut backend;
                {
                    IntervalSampler::prepare(s, state.geom, &state.host(), hops, 0.0)
                }
            }
            .unwrap();
            let before = raw_exec_counters();
            let start = Instant::now();
            for tape in &tapes {
                {
                    let s: &mut CudaEngine = &mut backend;
                    legacy.upload_tape(s, tape)
                }
                .unwrap();
                {
                    let s: &mut CudaEngine = &mut backend;
                    legacy.reset_offsets(s)
                }
                .unwrap();
                loop {
                    let result = {
                        let s: &mut CudaEngine = &mut backend;
                        legacy.run(s)
                    }
                    .unwrap();
                    let rebuild: Vec<_> = result
                        .iter()
                        .enumerate()
                        .filter_map(|(w, &(_, flag, _))| (flag != 0).then_some(w))
                        .collect();
                    if rebuild.is_empty() {
                        break;
                    }
                    {
                        let s: &mut CudaEngine = &mut backend;
                        legacy.rebuild(s, &rebuild)
                    }
                    .unwrap();
                }
            }
            let elapsed = start.elapsed().as_secs_f64();
            let traffic = raw_exec_counters() - before;
            let expected = {
                let s: &mut CudaEngine = &mut backend;
                legacy.download_all(s)
            }
            .unwrap();
            eprintln!("L128 sampling only W={walkers} QP=32 steps={steps} hops={hops} rep={rep} host_control seconds={elapsed:.9} {traffic:?}");
            drop(legacy);

            let mut resident = {
                let s: &mut CudaEngine = &mut backend;
                {
                    ResidentInterval::prepare(s, state.geom, &state.host(), hops, 79)
                }
            }
            .unwrap();
            let before = raw_exec_counters();
            let start = Instant::now();
            for _ in 0..steps {
                {
                    let s: &mut CudaEngine = &mut backend;
                    resident.advance(s)
                }
                .unwrap();
            }
            let elapsed = start.elapsed().as_secs_f64();
            let traffic = raw_exec_counters() - before;
            let actual = {
                let s: &mut CudaEngine = &mut backend;
                resident.snapshot(s)
            }
            .unwrap();
            assert_eq!(traffic.upload_bytes + traffic.download_bytes, 0);
            assert_eq!(
                actual.ele, expected.ele,
                "same seeded tapes/configurations W={walkers} rep={rep}"
            );
            assert_eq!(actual.aw, expected.aw);
            // Independent CPU refactor of the shared final configurations,
            // once per walker count (every rep must reach the same ones).
            let (ele, cpu_pf, kappa) = reference.get_or_insert_with(|| {
                let (pf, kappa) = state.cpu_reference(&expected.ele);
                (expected.ele.clone(), pf, kappa)
            });
            assert_eq!(&expected.ele, ele, "repeatable configurations rep={rep}");
            let n = state.geom.n;
            let pairs = [
                ("resident vs legacy", &actual.pf, &expected.pf),
                ("resident vs CPU", &actual.pf, &*cpu_pf),
                ("legacy vs CPU", &expected.pf, &*cpu_pf),
            ];
            for (label, a, b) in pairs {
                let normalized = l128_pf_normalized(a, b, &actual.aw, kappa, n);
                eprintln!("L128 W={walkers} rep={rep} {label}: max |dPf|/(|Pf| (aw+1) n eps kappa_F) = {normalized:.3}");
                assert!(
                    normalized <= L128_PF_CONSTANT,
                    "{label} W={walkers} rep={rep}: {normalized} > {L128_PF_CONSTANT}"
                );
            }
            eprintln!("L128 sampling only W={walkers} QP=32 steps={steps} hops={hops} rep={rep} resident seconds={elapsed:.9} {traffic:?}");
        }
    }
}

static DEVICE_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mvmc.ptx"));

#[path = "../../ptx_test_support.rs"]
mod ptx_test_support;

#[cfg(feature = "two-gpu-tests")]
#[test]
#[ignore = "requires cuSOLVER on two CUDA devices with distinct primary contexts"]
fn two_gpu_nested_solver_queries_preserve_the_owner_context() {
    let devices = cuda_devices().unwrap();
    let mut failures = Vec::new();
    for (a, b) in [(0, 0), (0, 1), (1, 0)] {
        for warm in [false, true] {
            let mut owner = CudaEngine::open(devices[a].id()).unwrap();
            let mut nested = CudaEngine::open(devices[b].id()).unwrap();
            let matrix =
                with_kernel_exec(&mut owner, "solver.matrix", |exec| exec.upload_f64(&[4.]))
                    .unwrap();
            let before = owner.vendor_resource_inits();
            let traffic = raw_exec_counters();
            let result = with_kernel_exec(&mut owner, "solver.outer", |outer| {
                let ptr = outer.ptr(&matrix)?;
                // SAFETY: the 1x1 matrix belongs to the outer session and
                // survives both scopes. Only query sizes while nested.
                let query = || unsafe { outer.dpotrf_workspace(ptr, 1) };
                if warm {
                    query()?;
                }
                with_kernel_exec(&mut nested, "solver.inner", |_| Ok(query()))
            })
            .unwrap();
            assert_eq!(
                raw_exec_counters() - traffic,
                RawExecCounters {
                    scopes: 2,
                    synchronizations: 2,
                    ..Default::default()
                }
            );
            assert_eq!(nested.vendor_resource_inits(), 0);
            let created = owner.vendor_resource_inits() - before;
            // Distinct runtimes on the same device share its primary context.
            let expected = if a == b {
                result.is_ok()
            } else {
                matches!(
                    result,
                    Err(tenferro_tensor::Error::RuntimeState {
                        op: "raw_exec::solver",
                        ..
                    })
                )
            };
            if !expected || created != u64::from(warm || a == b) {
                // Never run a solve on a potentially misbound cached handle.
                failures.push((a, b, warm, result, created));
                continue;
            }

            let (rhs, info, work, len) = with_kernel_exec(&mut owner, "solver.prepare", |exec| {
                // SAFETY: the owner still holds the complete 1x1 matrix.
                let len = unsafe { exec.dpotrf_workspace(exec.ptr(&matrix)?, 1)? };
                Ok((
                    exec.upload_f64(&[8.])?,
                    exec.alloc_bytes(8)?,
                    exec.alloc_f64(len)?,
                    len,
                ))
            })
            .unwrap();
            let traffic = raw_exec_counters();
            with_kernel_exec(&mut owner, "solver.owner", |exec| {
                let mut status = [-1i32; 2];
                // SAFETY: the owner context is current. Matrix and RHS
                // each hold one f64. The queried workspace and both
                // solver status words outlive this scope, even on error.
                unsafe {
                    exec.dpotrf_solve(
                        exec.ptr(&matrix)?,
                        exec.ptr(&rhs)?,
                        1,
                        exec.ptr(&work)?,
                        len,
                        exec.ptr(&info)?,
                    )?;
                    exec.download(&mut status, exec.ptr(&info)?)?;
                }
                assert_eq!(status, [0, 0]);
                // sqrt(4) and both triangular divisions are exact in binary.
                assert!((exec.download_f64(&rhs, 1)?[0] - 2.).abs() <= f64::EPSILON);
                Ok(())
            })
            .unwrap();
            assert_eq!(
                raw_exec_counters() - traffic,
                RawExecCounters {
                    scopes: 1,
                    download_calls: 2,
                    download_bytes: 16,
                    synchronizations: 3,
                    ..Default::default()
                }
            );
            assert_eq!(owner.vendor_resource_inits() - before, 1);
            owner.clear_vendor_resources();
            assert_eq!(owner.vendor_resource_stats().entries, 0);
        }
    }
    assert!(
        failures.is_empty(),
        "unexpected solver queries {failures:?}"
    );
}

#[cfg(feature = "two-gpu-tests")]
#[test]
#[ignore = "requires two CUDA devices with distinct primary contexts"]
fn two_gpu_nested_ptx_lookups_preserve_the_owner_context() {
    use tenferro_ext::raw_exec::ModuleCacheStats;

    let devices = cuda_devices().unwrap();
    let ptx = ptx_test_support::rust_ptx();
    let mut failures = Vec::new();
    // Different runtimes on the same device share its primary context.
    for (a, b) in [(0, 0), (0, 1), (1, 0)] {
        let mut owner = CudaEngine::open(devices[a].id()).unwrap();
        let mut nested = CudaEngine::open(devices[b].id()).unwrap();
        let expected = (a != b).then_some(ErrorKind::RuntimeState);
        let before = raw_exec_counters();
        let (error, cache) = with_kernel_exec(&mut owner, "ptx.outer", |outer| {
            with_kernel_exec(&mut nested, "ptx.inner", |inner| {
                let cold = outer.module(ptx, &["retain_test_module"]);
                assert_eq!(inner.module_cache_stats()?, ModuleCacheStats::default());
                Ok((cold.err().map(|e| e.kind()), outer.module_cache_stats()?))
            })
        })
        .unwrap();
        let count = u64::from(a == b);
        if error != expected || cache.loads != count {
            // Report both device orders without launching a misbound function.
            failures.push((a, b, error, cache));
            continue;
        }
        assert_eq!(cache.modules, count as usize);
        assert_eq!(cache.functions, count as usize);
        assert_eq!(cache.hits, 0);

        with_kernel_exec(&mut owner, "ptx.owner", |outer| {
            let module = outer.static_module(ptx, &["retain_test_module"])?;
            let function = module.function("retain_test_module")?;
            with_kernel_exec(&mut nested, "ptx.lookup", |_| {
                // An existing image still needs the owner for a new symbol.
                let lookup = outer.module(ptx, &["fmad_probe"]);
                assert_eq!(lookup.err().map(|e| e.kind()), expected);
                assert_eq!(function.attributes().err().map(|e| e.kind()), expected);
                Ok(())
            })?;
            assert_eq!(outer.module_cache_stats()?.functions, 1 + count as usize);
            with_kernel_exec(&mut nested, "ptx.empty", |_| Ok(()))?;
            outer.module(ptx, &["fmad_probe"])?;
            let stats = outer.module_cache_stats()?;
            assert_eq!((stats.loads, stats.modules, stats.functions), (1, 1, 2));
            assert!(stats.hits > 0);
            assert!(function.attributes()?.max_threads_per_block > 0);
            // SAFETY: the restored owner launches a no-argument, no-access kernel.
            unsafe { outer.launch(function, (1, 1, 1), 1, 0, &[]) }
        })
        .unwrap();
        assert_eq!(
            raw_exec_counters() - before,
            RawExecCounters {
                scopes: 5,
                synchronizations: 5,
                ..Default::default()
            }
        );
    }
    assert!(
        failures.is_empty(),
        "unexpected cold PTX loads {failures:?}"
    );
}

#[test]
#[ignore = "requires CUDA"]
fn static_modules_preserve_image_and_exports_within_a_scope() {
    use std::rc::Rc;
    let mut engine = backend();
    with_raw_exec(&mut engine, "modules.static", |exec| {
        let a = exec.static_module(DEVICE_PTX, &["fmad_probe"])?;
        let again = exec.static_module(DEVICE_PTX, &["fmad_probe"])?;
        assert!(Rc::ptr_eq(&a, &again));
        let b = exec.static_module(DEVICE_PTX, &["fused_probe"])?;
        b.function("fused_probe")?;
        assert!(a.function("fused_probe").is_err());
        let c = exec.static_module(ptx_test_support::rust_ptx(), &["fmad_probe"])?;
        let d = exec.static_module(DEVICE_PTX, &["fmad_probe", "fused_probe"])?;
        for other in [b, c, d] {
            assert!(!Rc::ptr_eq(&a, &other));
        }
        let stats = exec.module_cache_stats()?;
        assert_eq!(stats.loads, 2);
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.functions, 3);
        Ok(())
    })
    .unwrap();
}
