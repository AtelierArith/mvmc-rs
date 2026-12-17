# tenferro-ext (adapted vendored copy)

This crate is a **heavily modified copy** of `tenferro-ext` from
[`AtelierArith/tenferro-decision-rs`](https://github.com/AtelierArith/tenferro-decision-rs),
brought into mvmc-rs to reuse its single-stream raw CUDA execution helper for the
device-resident interval sampler (issue #547).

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
* `RawExec` — `module()` and `launch(function, grid, block, shared, args)`
  adapt [tenferro 0.14 raw modules](https://github.com/tensor4all/tenferro-rs/pull/3037).
  `copy_device` and `synchronize` delegate to the same session. The adapter
  also exposes `alloc`, `ptr`, `upload`, `download` and `zero`.
* SR contractions use tenferro via `dot_general_f64_into`. The FP64 cuBLAS
  fallback handles unsupported or unavailable contraction backends.
* `DeviceBuffer` — tenferro-owned resident tensors with a logical byte length for
  the raw kernel ABI. Opaque bytes and cuRAND UInt32 words use aligned i32 backing.
  Each session validates the tensor allocation before passing its address to a
  kernel. Tenferro orders deallocation on the same stream.
* `ArenaBuilder` — aligned host staging for resident weight uploads.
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
* Since #1049, tenferro owns the NVRTC artifact and loaded-module caches.
  `Session::module` derives the target from the device. The previous local
  `TENFERRO_CUDA_ARCH` override no longer applies. Production modules pass
  `--std=c++14` and `fmad: false` to preserve the numerical contract (#763).
  A handle lives within one raw scope. `ModuleHandle::launch` uses that
  scope's stream and tenferro retains the module until its launches retire.
  The interval tests check separate caches for different runtime owners
  and contraction modes.
* Since #1217, tenferro `Session::resource` stores the cuBLAS and
  cuSOLVER handles separately per engine. Both bind to the current stream.
  Kernel-only scopes skip cuBLAS, and cuSOLVER is created on the first
  Cholesky request. Each handle retains its CUDA runtime and uses
  `with_current_context` for destruction, even after a worker-thread change.
  Finish asynchronous submissions before calling `clear_vendor_resources`.
* The CUDA Pfaffian kernels still supply paired skew pivots, per-plane
  validity and the inverse sign used by the sampler. The public 0.14
  tensor API lacks a matching batched CUDA operation
  ([upstream request](https://github.com/tensor4all/tenferro-rs/issues/2991)).
  The FP64 solver exposes device status, and cuRAND preserves the Julia
  XORWOW draw sequence.
* Subsequent adaptations (for example a `f64` element type for mvmc's sampler) are
  recorded in the commit history.

Keep this file in sync when updating the copy.

## Reproducing module cache checks (#1053)

From `gpu/mvmc-gpu-cuda` with CUDA and NVRTC available, run

```sh
cargo nextest run --locked --run-ignored only -E 'test(fmad_tests) | test(resident_tensor_buffers)'
```

The subprocess test runs the small FMA probe using the production loader.
Each child requests it in two raw scopes from distinct strings with equal bytes.
Both disk and memory hits count toward `artifact_cache_hits()`. Compare the
counter changes for each scope separately.

| Request | Compile attempts | Artifact hits | Module loads |
| --- | ---: | ---: | ---: |
| First process with an empty temporary directory | 1 | 0 | 1 |
| New process with that directory | 0 | 1 | 1 |
| Each new process with `TENFERRO_CUDA_ARTIFACT_CACHE=none` | 1 | 0 | 1 |
| Second scope in any of those processes | 0 | 1 | 0 |

The other tests cover the full interval, optimization and measurement modules,
the FMA-enabled control and cache separation across runtime owners.
