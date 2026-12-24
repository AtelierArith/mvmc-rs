# tenferro-ext (adapted vendored copy)

This crate is a **heavily modified copy** of `tenferro-ext` from
[`AtelierArith/tenferro-decision-rs`](https://github.com/AtelierArith/tenferro-decision-rs),
brought into mvmc-rs to reuse its single-stream raw CUDA execution helper for the
device-resident interval sampler (issue #547).

## Build and test

This package belongs to the [CUDA workspace](../mvmc-gpu-cuda/Cargo.toml).
The workspace owns the tenferro and cudarc requirements, `Cargo.lock` and
`target/`. The CPU workspace remains independent. From the repository root,
run the extension tests with the same locked dependencies as the runner.

```sh
cargo nextest run --manifest-path gpu/tenferro-ext/Cargo.toml --locked
cargo clippy --manifest-path gpu/tenferro-ext/Cargo.toml --locked --all-targets -- -D warnings
cargo test --manifest-path gpu/tenferro-ext/Cargo.toml --locked --doc
```

In `gpu/mvmc-gpu-cuda`, the default package is still `mvmc-gpu-cuda`.
Use `-p tenferro-ext` for only this package or `--workspace` for both.
The [CUDA gate](../../scripts/run_cuda_gate.sh) runs the runner's tests,
including `resident_interval`, on one GPU. It does not select this
package's ignored `ptx_runtime` integration test. To check the extension
on hardware, install the [Rust device compiler](../mvmc-gpu-cuda/README.md#build)
and run the [PTX lifetime and cache check](#rust-ptx-lifetime-and-cache-checks-1463)
separately.

## Provenance

| field | value |
| --- | --- |
| origin repository | `https://github.com/AtelierArith/tenferro-decision-rs` |
| origin commit | `5b78172f78ff8cc523276233a0e869542dbd9e8a` |
| origin path | `crates/tenferro-ext/` |
| upstream license | MIT OR Apache-2.0 (kept) |

## What is compiled

`src/lib.rs` exposes `raw_exec`, which includes the cuRAND and FP64 linear algebra helpers.

* `with_raw_exec(session, label, |exec| ...)` — runs a whole workload inside one
  `CudaEngine::with_raw` scope on tenferro's captured stream.
* `RawExec` loads Rust-generated PTX with cudarc's driver API.
  `launch(function, grid, block, shared, args)` uses the session's stream.
  `copy_device` and `synchronize` delegate to the same session. The adapter
  also exposes `alloc`, `ptr`, `upload`, `download` and `zero`.
* Since #1376, raw scopes, allocation and pointer validation propagate the
  original tenferro error. A refused allocation retains
  `ErrorKind::OutOfMemory`, `requested_bytes()` and the CUDA cause. The
  `resident_interval` test `refused_resident_allocations_preserve_tenferro_errors`
  exercises vector, shaped and byte allocations and reuses the engine after failure.
  Pinned host allocations in `DeviceExchange` also report their requested size
  on memory exhaustion. The driver remains available as the error source.
  Context acquisition and cuBLAS, cuSOLVER and cuRAND calls keep their
  original cudarc errors too. An internal allocation failure has
  `ErrorKind::OutOfMemory` and `requested_bytes() == None` because those
  libraries omit the allocation size. Other status failures have
  `ErrorKind::RuntimeState`.
* `RawExec::upload` copies an immediately readable host slice into owned
  storage before writing a resident range on the session stream. The
  caller can overwrite or drop the slice on return, including on error.
  After a successful stream wait, tenferro's `Session::resource` store
  can reuse up to 16 completed host buffers per engine. Each retained
  allocation has a capacity between 1 KiB and 1 MiB, so the cache holds
  at most 16 MiB of payload. Outstanding transfers can require additional
  space. Clearing vendor resources discards the cached allocations.
  A non-waiting scope
  schedules one [host function](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__EXEC.html)
  for all its outstanding uploads. That callback only frees ordinary
  host memory. It never returns buffers to the engine cache.
  Stream capture is unsupported because a graph could replay a copy
  after the source has been released. If the driver cannot establish
  completion or run the release, those sources stay allocated.
* tenferro 0.17.0 `upload_pending` submits a separate tensor transfer
  outside a raw session. `Session::upload_bytes` allocates new scratch.
  Neither API writes directly to a range of an existing tensor in the
  active session. Two-rank exchange keeps its event-ordered pinned copies
  because the peer can still be filling their source when they are queued.
* `RawExec::upload_f32`, `RawExec::upload_f64` and `RawExec::upload_i32` use tenferro's
  `alloc_output_uninit` for a complete vector and call `assume_init` only
  after the copy is enqueued on the owning stream. Empty inputs retain the
  zero-filled sentinel. All three reject graph capture before allocating. A captured
  zero fill alone cannot initialize a sentinel for use outside the graph.
  For partial writes and scratch use `alloc` (FP32), `alloc_f64` or `alloc_i32`.
  The CUDA test `raw_upload_retains_distinct_fp64_sources_across_waiting_scopes`
  checks immediate source reuse, early errors, source destruction and
  readback after clearing the cache.
* `RawExec::download_f32`, `RawExec::download_f64` and `RawExec::download_i32` check the backing
  type, allocation layout, element count and logical length before
  calling tenferro's `Session::download_tensor` for a complete result.
  They reject graph capture before allocating staging memory.
  One successful copy accounts for one download and one stream wait.
  The wait also releases completed uploads and clears pending kernel work.
  The caller takes ownership of the column-major vector. Partial ranges
  and existing output slices use `download`. Full downloads reject empty
  sentinels. FP32 and i32 vectors have the same element width but belong
  to distinct tensor types. A full read must match the original type.
  See the [FP64](../../docs/design/tenferro-015.md#complete-fp64-results-on-cuda-1469)
  and [interval integer](../../docs/design/tenferro-015.md#interval-integer-transfers-on-cuda-1482)
  comparisons for the staging and synchronization checks.
* SR contractions use tenferro via `dot_general_f64_into`. The FP64 cuBLAS
  fallback handles unsupported or unavailable contraction backends. A foreign
  CUDA allocation is a runtime error, even for an empty output. The helper
  checks that case with tenferro's allocation domain before dispatch (#1472).
* `DeviceBuffer` stores a tenferro `Tensor` and a logical byte length for the
  raw kernel ABI. Opaque bytes and cuRAND UInt32 words use aligned i32 backing.
  A separate byte layout keeps even word-aligned raw payloads out of
  `download_i32` because they can contain uninitialized padding.
  `RawExec::ptr` borrows the typed storage for validation in the current session.
  Only an explicit FP64 shape can be a contraction operand. Passing the owned
  tensor as the destination lets CUDA write the product directly into it.
  Tenferro orders deallocation on the same stream.
* The [Pfaffian rebuild tests](../mvmc-gpu-cuda/src/pfaffian_rebuild_tests.rs)
  transfer complete vectors in the kernel's scalar type. Complex entries
  use adjacent real and imaginary lanes. The [single-precision controls](../mvmc-gpu-cuda/src/pfaffian_fp32_tests.rs)
  check one input upload and three result downloads per batch (inverse,
  Pfaffian and i32 status), with one wait per download and a final scope wait.
* `DeviceRng` — one cuRAND library generator per owner, retaining its CUDA context
  and generating UInt32 tapes on the captured stream without host staging (#560).
* `raw_exec_counters()` — thread-local snapshots of explicit upload/download
  calls/bytes, raw scopes and stream synchronizations. Provider/library-internal
  transfers and barriers are outside these counters.

## What is not compiled

The upstream decision-engine extension ops (`erf`, GELU, `linear`/`gemm_bias`,
LayerNorm, GeGLU, gated SiLU, RMSNorm, the Laya/Jeff attention blocks, the fused CUDA
scope and `device.rs`) are not vendored; see the origin commit above.

## Local modifications

* `Cargo.toml` materialized as a standalone manifest (the upstream used
  `version.workspace`/`edition.workspace`/... and workspace dependencies) and reduced to
  the dependencies `raw_exec` needs.
* `src/lib.rs` reduced to `pub mod raw_exec;`.
* Upstream tests/examples removed (they exercise the decision-engine ops).
* Raw buffer pointers are checked against the captured runtime. The RNG is
  movable between host threads and requires exclusive generation and reseed access
  on its originating runtime.
* Since #1463, application kernels are compiled by Rust's NVPTX backend.
  The PTX records the target architecture and rounding choices. The device
  code uses explicit fused multiply-add for the operations that require it.
  tenferro-gpu 0.17.0's `Session::module` accepts CUDA source and internally
  invokes NVRTC. It has no input for an existing Rust PTX image. The adapter
  therefore uses `cuModuleLoadData` and `cuLaunchKernel` within tenferro's
  raw session. Tenferro's own GPU operations may still require NVRTC.
* Since #1217, tenferro `Session::resource` stores the cuBLAS and
  cuSOLVER handles separately per engine. Both bind to the current stream.
  Kernel-only scopes skip cuBLAS, and cuSOLVER is created on the first
  Cholesky request. Both the workspace query and the solve check the
  active CUDA context before accessing the cuSOLVER cache (#1481).
  A nested scope on another device causes the outer request to return
  `RuntimeState` before creating or rebinding a handle. Separate runtimes
  using the same primary context retain separate handles.
  Each handle retains its CUDA runtime and uses
  `with_current_context` for destruction, even after a worker-thread change.
  Finish asynchronous submissions before calling `clear_vendor_resources`.
* The CUDA Pfaffian kernels still supply paired skew pivots, per-plane
  validity and the inverse sign used by the sampler. The public 0.17
  tensor API lacks a matching batched CUDA operation
  ([upstream request](https://github.com/tensor4all/tenferro-rs/issues/2991)).
  The FP64 solver exposes device status, and cuRAND preserves the Julia
  XORWOW draw sequence.
* Subsequent adaptations (for example a `f64` element type for mvmc's sampler) are
  recorded in the commit history.

Keep this file in sync when updating the copy.

## Rust PTX lifetime and cache checks (#1463)

`module(ptx, names)` and `static_module(ptx, names)` share loaded images
by exact PTX contents. A handle exposes only the requested entry points and
cannot escape its session. Repeated static requests with identical exports
in a scope reuse the same handle. The cache is a tenferro
`Session::resource` owned by one engine. Each distinct image remains
resident until the engine drops or calls `clear_vendor_resources()`.
Production uses a fixed set of images. A caller submitting many distinct
dynamic images should clear resources between completed workloads.

Opening a nested session on a different device temporarily changes the
current CUDA context. An outer session returns `RuntimeState` if asked to
load an image, resolve a new symbol or query function attributes while
that other context is current (#1477). Return to the owner before launching
its kernels. Cached handles and launches need no extra driver queries.

`module_cache_stats()` reports successful driver loads, image hits, resident
images and resolved functions. Reusing the same static handle bypasses the
image lookup. Clearing resources resets these counts. The driver controls
PTX compilation and its own disk cache. Tenferro's NVRTC artifact counters
do not include the application's PTX. `Function::attributes()` reads the
loaded function's static shared bytes, maximum dynamic shared bytes, block
size limit, registers per thread and local bytes via `cuFuncGetAttribute`.

Waiting scopes finish all kernels before returning. For an enqueue-only
scope with outstanding kernels, the engine records a reusable CUDA event
after the last submission on the same stream. Later submissions can proceed
without a host wait. Cache destruction enters the owning context, waits for
the last recorded event and unloads the images. If context activation or
completion cannot be established, the driver handles are left allocated.
CUDA graph capture is unsupported.

The explicit device check compiles a tiny Rust probe in memory using
`rustup run "$MVMC_GPU_TOOLCHAIN" rustc` (default from [the device toolchain pin](../rust-device-toolchain)) with
the `nvptx64-nvidia-cuda` target installed. It exercises the five argument
types, a zero-argument kernel, export isolation, resource queries and
cross-thread clearing immediately after two nonblocking scopes.

```sh
CUDA_VISIBLE_DEVICES=0 cargo nextest run --manifest-path gpu/tenferro-ext/Cargo.toml \
  --locked --run-ignored only --test ptx_runtime --test-threads 1 --retries 0
```

The nested PTX and cuSOLVER checks need two devices. They exercise both
device orders and a pair of runtimes sharing the same primary context.
The solver test checks the workspace query on a fresh and a cached handle,
then solves on the owning stream. Run from `gpu/mvmc-gpu-cuda`.

```sh
CUDA_VISIBLE_DEVICES=0,1 cargo nextest run --locked --features two-gpu-tests \
  --test resident_interval --run-ignored only -E 'test(two_gpu_nested_)' \
  --test-threads 1 --retries 0
```

## Full FP64 upload measurements (#1257)

Run from `gpu/mvmc-gpu-cuda` on an idle device.

```sh
CUDA_VISIBLE_DEVICES=0 cargo nextest run --locked --features two-gpu-tests \
  --lib --run-ignored all -E 'test(full_f64_upload_setup_timing)' \
  --success-output immediate --test-threads 1 --retries 0
```

Each batch allocates and uploads 16 buffers and waits once. After a warmup
pair, the test alternates the order of the two methods and reports the
median of 11 batches per method. Three separate runs on an RTX 3060 gave
the following batch times in microseconds, rounded to one decimal place.

| FP64 values per buffer | Zero-filled then uploaded | Fully overwritten tenferro output |
| ---: | ---: | ---: |
| 256 | 109.4, 119.7, 113.9 | 75.0, 90.2, 78.0 |
| 131072 | 1646.5, 1676.8, 1676.9 | 1497.9, 1546.1, 1554.9 |

Transfer counts and bytes are unchanged. The timings cover allocation,
upload and synchronization only. They exclude sampling and optimization.

## Host input lifetime (#1425)

From `gpu/mvmc-gpu-cuda` run the following checks on an idle device.

```sh
CUDA_VISIBLE_DEVICES=0 cargo nextest run --locked --features two-gpu-tests \
  --lib --test resident_interval --run-ignored only \
  -E 'test(raw_upload_consumes_host_input) | test(full_f64_upload_round_trips)' \
  --test-threads 1 --retries 0
```

The raw upload test overwrites the source after each call and drops it
before an early return. It checks consecutive writes to the same range
in both waiting and enqueue-only scopes. The FP64 test covers empty,
complete and partial uploads. Both check explicit transfer counters.
