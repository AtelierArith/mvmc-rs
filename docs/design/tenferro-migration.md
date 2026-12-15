# tenferro migration (v0.8 to v0.14)

See the [0.14 migration audit](tenferro-014.md) for the current APIs and dependencies (#1047).

The [C 1.5.0 audit](c-1.5-audit.md) lists the CPU and resident CUDA operations that reach public tenferro APIs and the measured exceptions.

The root and standalone CUDA workspaces use the caller-owned tenferro Engine API. The root workspace compiles the tenferro CPU kernels for the dtypes it uses and remains independent of CUDA. The benchmark and CUDA workspaces maintain separate lockfiles; the locks are authoritative for each dependency graph.

## Production SR (issue #775)

Since #775 the tenferro SR stages (`TenferroSr`) are the only production SR, by owner decision (`docs/PROJECT_DECISIONS.md`, "tenferro stages are the production implementation"). `MVMC_RS_SR_BACKEND` was removed. The former C-order SR (`dgemm` Gram, sequential complex Gram, `dpotrf`/`dpotrs`, `dgemv` CG product) lives in `crates/mvmc-core/tests/support/c_order_sr.rs` as a test reference; the C 1.4.0 fixtures stay the authority. Two contracts were added to the tenferro solve before the switch:

- A failed Cholesky reports LAPACK's INFO, the order of the first leading principal minor that is not positive definite, found by factoring the leading blocks again, by bisection, on the failure path only. C's DPOSV skips the substitution in that case, and so does the tenferro solve.
- The fixed-input CG comparison with C (`sr_cg.rs`) scales the absolute bound of the DiagScale direction by `1 / |dq|`, the clamped preconditioner: a residual difference within the budget reaches the direction multiplied by it (measured: complex DiagScale limit 1, component 31, `dq = 1.0e-3`, direction error 2.6e-12 from a residual error of 3e-15).

The S matrix assembly stays one scalar gather (`assemble_s_g`). The tenferro measurement is the only one since #778.

## v0.13 (issue #753)

The root workspace, the standalone CUDA workspace (`gpu/mvmc-gpu-cuda`, `gpu/tenferro-ext`) and the standalone `benchmark/pfapack_compare` lock resolved tenferro 0.13.0 (all components). Every lock still resolves only `lru 0.18.5`.

Features. tenferro 0.13 removed the `native` provider feature: faer (renamed `colmat`) is a non-optional dependency of tenferro-cpu and tenferro-linalg, and kernels are compiled per dtype (`dtype-*`). The root workspace enables `dtype-f64` and `dtype-c64` everywhere, plus `dtype-bool` (masks of `mvmc-gpu`'s `tenferro_native`) and `dtype-i32` (status output of the Pfaffian extension) on tenferro-cpu. A dtype that is left out has no kernel and fails at run time with `Unsupported`; it never falls back or casts. The optional `fused`, `nn` and `simd-math` features stay off, as nothing in mvmc-rs needs them. The CUDA workspace keeps tenferro-gpu's default features. pfapack's own `t4a-faer` git pin is a separate package from tenferro's `colmat` and is unchanged, so the C-order path's dependency graph does not move.

API changes absorbed (no behavior change intended):

| 0.9 | 0.13 |
|---|---|
| `tenferro_linalg::EagerSessionLinalgExt`, `triangular_solve(l, b, left, lower, transpose, unit)` | `tenferro_linalg::EagerLinalgOps`, `triangular_solve(l, b)` and `triangular_solve_with(l, b, &TriangularSolveOptions::default().op(MatOp::Transpose))` (defaults: left side, lower, non-unit) |
| `EagerSession::dot_general_with_conj(a, b, cfg, false, true)` | `EagerSession::dot_general_with(a, b, cfg, &DotGeneralOptions::default().rhs(Conj::Yes))` |
| `EagerTensor::to_tensor(engine)` then `host_data().to_vec()` | `EagerTensor::value()?.as_slice::<T>()?.to_vec()` (one copy) |
| `TracedTensor::from_tensor_concrete_shape(t)` | `TraceContext::new().from_tensor_concrete_shape(t)` |
| `tenferro_runtime::TensorSessionOpsExt` | `tenferro_runtime::CoreOps` (same method names and argument order for the ops used) |
| `tenferro_einsum::TypedTensorEinsumExt` | `tenferro_einsum::EinsumOps` |

Migration-time numerical check. At the 0.13 upgrade, the CPU C-order outputs and RNG stayed unchanged. The tenferro SR stages were opt-in at that point. `TenferroSr::{assemble_s_g, gram_real, gram_complex, cholesky_solve}` were dumped as bit patterns under 0.9.0 and 0.13.0 for three shapes (active sizes 5, 39 and 3 with 7 samples): all 5403 recorded values matched. The workspace run at the time reported 1534 passed and 47 skipped (`cargo nextest run --workspace --cargo-profile test-fast`), with the existing tolerances.

The CUDA 0.13 gate ran on two RTX 3060 GPUs with CUDA 12.9.1. The first run hit the NVRTC FMA failure tracked in #763. With the #769 fix, the gate passed 151 tests on `31b5ecfb`. The raw window enqueues uploads, kernels and device copies on the captured stream. Downloads wait for the stream, and raw scopes synchronize on exit. The gate verified this ordering after the tenferro launch behavior changed. [Hardware results for #757](https://github.com/AtelierArith/mvmc-rs/issues/757#issuecomment-7583871281).

Upper vector-register state. tenferro 0.13's CPU matrix-vector `dot_general` can return with the upper halves of the AVX registers in use. The rest of mvmc-rs is baseline x86_64 (SSE2) code, whose non-VEX instructions then merge into that state: on the recording host (AMD Ryzen 9 9955HX) a plain SSE loop after such a call ran 3x slower, and the PhysCal Green-function measurement after the tenferro local energy 2x slower. Each engine borrow of the production stages in `mvmc-core` (`TenferroSr`'s stage and CG product, `TenferroMeasurement::exec`) therefore ends with `tenferro_engine::clear_upper_vector_state`, one `vzeroupper` when the CPU has AVX. `mvmc-gpu`'s `TenferroNative` reference backend (tests and benchmarks only) is not covered. The same reproduction built with `-C target-feature=+avx,+avx2,+fma` shows no slowdown, consistent with the explanation that the cost comes from non-VEX instructions meeting the dirty state; that explanation is inferred, the measured facts are the slowdown and its removal by `vzeroupper`. Reproduction and timings: `benchmark/tenferro_measure_direct` ("Follow-up: upper AVX state", `mwe/`).

## Follow-up to the tenferro usage audit

The [#752 audit](https://github.com/AtelierArith/mvmc-rs/issues/752) reviewed tenferro 0.9 usage at `d3806087`. Its timings describe that baseline. The implementation work was tracked in [#753](https://github.com/AtelierArith/mvmc-rs/issues/753).

| Audit findings | Follow-up |
| --- | --- |
| C1–C5 and C15, SR transfers, copies and per-call work | SR moved to the direct API on borrowed CPU views. Assembly removed the weight matrix, and CG reuses its destination buffers under one engine borrow. [#761](https://github.com/AtelierArith/mvmc-rs/pull/761), [#764](https://github.com/AtelierArith/mvmc-rs/pull/764). |
| C6–C9, measurement contraction and Pfaffian batch | Measurement batches the translation sectors and reuses the gather operands. Production real non-FSZ Pfaffian rebuild without BackFlow shares the sampler’s colmat and PfaPack dispatch (#1048). [#766](https://github.com/AtelierArith/mvmc-rs/pull/766), [#770](https://github.com/AtelierArith/mvmc-rs/pull/770), [#771](https://github.com/AtelierArith/mvmc-rs/pull/771), [#786](https://github.com/AtelierArith/mvmc-rs/pull/786). |
| C10–C12, engine ownership and worker teams | Measurement owns its engine. CPU SR keeps one mutex-protected serial engine, and the worker-team settings were removed after testing rank-local budgets. [#767](https://github.com/AtelierArith/mvmc-rs/pull/767), [#776](https://github.com/AtelierArith/mvmc-rs/pull/776), [#780](https://github.com/AtelierArith/mvmc-rs/pull/780), [CPU ownership](#cpu-ownership). |
| C13–C16, reference and diagnostic code | The compiled extension and former backend-validation harness were removed. The inner complex derivative now borrows the orbital slice before iterating. The standalone tensor-native Pfaffian reference still constructs a serial engine per call. Its timing includes that setup. [#779](https://github.com/AtelierArith/mvmc-rs/issues/779), [#788](https://github.com/AtelierArith/mvmc-rs/pull/788), [reference implementation](../../crates/mvmc-gpu/src/tenferro_native.rs). |
| GPU FMA, allocation and raw API | Production NVRTC modules select `--fmad=false`, with a device probe and FMA-enabled control. CUDA state uses tenferro-owned tensors, the public raw window and an engine-owned NVRTC cache. The raw cuSOLVER solve keeps both status words on the device. [#769](https://github.com/AtelierArith/mvmc-rs/pull/769), [#839](https://github.com/AtelierArith/mvmc-rs/pull/839), [CUDA ownership](#cuda-ownership). |

CPU production switches followed the [bit-identity decision](https://github.com/AtelierArith/mvmc-rs/pull/768) and the later [owner decisions](../PROJECT_DECISIONS.md#tenferro-stages-are-the-production-implementation-2026-12-10-775). The same-host comparisons are recorded in the [direct SR benchmark](../../benchmark/tenferro_sr_direct/README.md) and the [direct measurement benchmark](../../benchmark/tenferro_measure_direct/README.md).

Further performance work remains measurable on its own. The audit's upstream candidates include Gram rank-k selection, current CPU Cholesky and small-call costs, a batched Pfaffian operator and a reusable NVRTC module cache. The resident path still uses native cuBLAS for FP64 products and cuRAND for Julia-compatible XORWOW. Result copies still synchronize individually, and the interval code looks up its cached module once per enqueued batch. The raw adapter still exposes a legacy `len()` measured in four-byte words and retains the legacy FP32 BLAS and staging helpers. Batching result downloads, retaining the interval module on the caller, and simplifying those helpers remain optional follow-ups.

## v0.9 (issue #644)

The root workspace, the standalone CUDA workspace (`gpu/mvmc-gpu-cuda`, `gpu/tenferro-ext`) and the standalone `benchmark/pfapack_compare` lock resolve tenferro 0.9.0 (all components, including tenferro-cpu), threadteam 0.3.0, strided-basic/-perm/-kernel/-fused/-nn 0.10.0, t4a-faer 0.28.2, tcontract 0.9.1, cpueinsum 0.9.1 and tlinalg 0.8.1. mvmc-rs passes no `threadteam`, `faer` or `strided` type across a tenferro boundary, and it never used the retired graph AD emitter (`tenferro_ops::ad::linearize`, `transpose_rule`, `transpose_input`), so the bump needed no source migration for those changes.

`CpuEngine::with_exec` replaced the bare `CpuEngine::exec` bundle in the experimental shared-team probe dispatcher (`MVMC_EXPERIMENT_SHARED_CPU_TEAM=1`), which #775 removed together with the per-Engine width (`MVMC_RS_TENFERRO_THREADS`, #589) and the process-local reservation (`MVMC_RS_TENFERRO_WORKER_BUDGET`, #616).

CPU C-order outputs and RNG are unchanged. Of the tenferro SR checks, only the CG local product changed, at roundoff level, because faer's GEMM backend moved from `gemm` 0.19 to `t4a-gemm` 0.20; every existing bound passes unchanged. The SR stage timings before and after are in [benchmark/tenferro_cpu_v09/README.md](../../benchmark/tenferro_cpu_v09/README.md).

The `third_party/tenferro-{ad,cpu,einsum,runtime,gpu}` 0.7.1 lru snapshots (#192/#420) were deleted together with their workspace `exclude` entries. No lock resolves them, and every lock resolves `lru 0.18.5`; see `docs/security/dependabot-alert-5.md`.

The v0.8 migration history follows. Its implementation is #588, with singular/collective fixes and numerical evidence in #589/#592/#594, dependency remediation in #596, and the final ownership evaluation in #620–#622.

## CPU ownership

SR uses one process-wide, mutex-protected Engine and each measurement owns its own; both call tenferro's direct (non-AD) API on borrowed views of their host buffers (#753; they no longer use `tenferro-ad`). The engine is borrowed exclusively for a complete stage operation. Since #775 it is always `CpuEngine::serial()`: C-order SR ran its BLAS calls on one thread, inner CPU threading stays on the mVMC Rayon pool ("CPU threading: Rayon only" in `docs/PROJECT_DECISIONS.md`), and a width-32 team was measured no faster (`docs/manual/12-accelerated-backends.md` section 12.4). The thread-team settings (`MVMC_RS_TENFERRO_THREADS`, `MVMC_RS_TENFERRO_WORKER_BUDGET`, `MVMC_RS_TENFERRO_SPIN_POLLS`, `MVMC_RS_TENFERRO_TEAM_LIFETIME`) and the shared-team probe were removed with it; their evaluation remains in [benchmark/tenferro_thread_budget](../../benchmark/tenferro_thread_budget/ownership-evaluation-20261102/README.md).

Concurrent SR callers serialize on the shared SR mutex. `MVMC_RS_MPI_CPUS_PER_RANK` plans disjoint node-local masks, checks that the inner workers fit and updates both the caller and existing inner workers, with collective rollback/recovery.

## CUDA ownership

Each CUDA Engine owns a runtime and stream. The eager context and its Engine are explicitly paired; uploads, eager operations and downloads borrow that same Engine. A raw-execution scope visits the actual CUDA Engine and uses its stream. Downstream specialized kernels are compiled by NVRTC and loaded by the CUDA driver. Compilation flags are part of the module cache key; the standalone Pfaffian kernel disables fused multiply-add as before.

Resident CUDA storage belongs to tenferro tensors (#753). The raw buffer adapter preserves the logical byte length of kernel arguments. Floating-point arrays use their native scalar type. Opaque data and the cuRAND UInt32 tape use aligned i32 backing because tenferro 0.13 has no byte or u32 tensor type. The session validates each tensor allocation, and tenferro queues its deallocation on the same stream. Other runtimes cannot borrow these allocations, even on the same GPU. The NVRTC cache drops with the engine, releasing the runtime references held by its modules. Raw scopes synchronize on both successful and returned-error paths.

Resident SR calls cuSOLVER in its raw session. In tenferro-linalg 0.13, GPU Cholesky factors the lower triangle and calls `raw.download_tensor::<i32>(&info, OP)` before it returns (`src/gpu/linalg.rs:1588–1615`). Using that API would add a four-byte status download and a host wait per resident factorization. The resident path factors the upper triangle and leaves both the factorization and solve status words on the device for the parameter-update kernel. Its matrix, right-hand side, workspace and status words use tenferro-owned storage.

### Resident direct SR products (#858)

When the public tenferro CUDA contraction provider is available, resident
direct SR uses `TensorDot::dot_general_read_into` for the Gram matrix
and energy product. Both outputs and their shaped FP64 input owners remain
on the same device. The raw proposal, derivative and solve launches are
queued on the same stream around the contractions, with one terminal wait.
An unavailable provider or unsupported contraction uses the existing
cuBLAS implementation. SR-CG keeps its sampled matvec path.

On witch (RTX 3060, driver 580.196.07, CUDA 12.9.1 and cuTENSOR 2.9.0),
the focused regression compared real and complex L16 runs with 16 walkers,
four warmup proposals and four proposals per update. Two warmed updates
took 1.642 ms with tenferro and 1.641 ms with raw cuBLAS on the real input,
and 9.131 ms and 9.148 ms on the complex input. These are individual paired
measurements over the complete resident loop. Both paths recorded zero
explicit transfers and one stream synchronization per run. The test
compares energies, real and imaginary parameters, and the device error
reported by a deliberately nonpositive SR system.

To repeat with a private cuTENSOR installation and the usual CUDA runtime
libraries available:

```sh
scratch=$(mktemp -d)
uv venv "$scratch/venv"
uv pip install --python "$scratch/venv/bin/python" cutensor-cu12==2.9.0
export TENFERRO_CUTENSOR_PATH=$(rg --files --hidden --no-ignore "$scratch/venv" -g libcutensor.so.2)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 cargo nextest run \
  --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --locked --lib \
  --run-ignored all --success-output final \
  -E 'test(resident_tenferro_products_preserve_opt_results_and_device_status)'
```

The production Pfaffian stage owns its persistent CUDA worker instead of leaking it. Dropping the stage closes the work channel and joins the worker. This changes resource lifetime; GPU tests must exercise repeated creation, use and destruction before merge.

## Numerical and security boundaries

CPU C-order execution retains the C numerical and SFMT contract. The resident GPU Opt path has a separate Julia GPU numerical and RNG contract; passing one path's tests does not validate the other. Review singular solve behavior and reduction-order changes when validating each tenferro update. Preserve explicit tolerances, first-divergence evidence and independent RNG checks.

The migration checks compare real and complex CPU Gram products to the C-order path under explicit dot-product bounds, and verify Cholesky solutions with residual bounds (`sr_tenferro_421`). The same gate rejects a non-positive-definite matrix and exact singular zero/rank-one matrices for both C-order and the CPU Engine; CUDA's resident SR gate also exercises non-positive-definite and singular zero-Gram solves and subsequent reuse. These are tested cases, not a claim that every ill-conditioned or provider-specific failure mode is classified. The 1- and 4-thread CPU SR timings and observed differences are in `benchmark/tenferro_cpu_v08/README.md`; different legal contraction/reduction orders need not be bitwise identical. Four-rank Opt/PhysCal formatted-output comparisons and their RNG limitations are recorded in `benchmark/tenferro_thread_budget/multi-process.md`.

The tenferro 0.7.1 `lru` patch snapshots were removed in #644. Verify each dependency tree; the historical provenance is retained in `docs/security/dependabot-alert-5.md`.

## Shared Pfaffian extension

The production measurement selector `MVMC_RS_MEASURE_PF_BACKEND=tenferro` used this extension from #613 until #753. Until #613 it was unsupported and rejected before I/O; that limitation predated the migration (`stage_backend.rs` at CPU migration baseline `af6aa25c68e821e4771b9db16580a4706787941a` already used `UnsupportedPfaffian` for tenferro 0.7.1). Since #753, the batched Pfaffian (`mvmc_core::batched_pfaffian` since #787) runs the operation's CPU kernel directly on the caller's planes and implements the in-place batch: no program is compiled per `(n, planes)` shape and no input leaf or output copy is kept. The program added only compile cost and copies around the same kernel, because tenferro has no Pfaffian of its own. Since #1048, each worker in the inner Rayon pool uses the same real rebuild as the sampler. With the default features, colmat computes the Pfaffian and inverse together at order 128 and above. Smaller matrices and provider errors use the C-order PfaPack sequence (`dsktf2`, `utu2pfa_real`, `utu2inv_real`). The runner batches real, non-FSZ inputs without BackFlow. It uses the per-sample Pfaffian paths for complex inputs, FSZ, and BackFlow.

Until #775, `mvmc_core::tenferro_pfaffian::PfaffianInverseOp` (re-exported as `mvmc_gpu::tenferro_ext::PfaffianInverseOp`, family `mvmc.pfaffian-inverse.v1`) and `cpu_extension_module` wrapped the same PfaPack kernel as a multi-output tenferro extension operation. Since #753 no production path ran it, so #775 removed it together with the `mvmc-gpu` `TenferroExtension` backend; the historical contract was: defines a multi-output tenferro operation on compact column-major `[n,n,NQP,B]` tensors. It accepts real `f64` and `Complex64`; matrix side `n` must be even and at least 2. It returns Pfaffians `[NQP,B]`, true inverses `[n,n,NQP,B]` (the mVMC stored `invM` is their negation), and i32 per-plane status `[NQP,B]`: zero for success, a positive one-based zero-pivot row, and `-1` for a non-finite Pfaffian. Failed inverse planes are zero-filled. Neither provider silently falls back to another device.

The CUDA provider `mvmc_gpu_cuda::pfaffian_extension::cuda_extension_module` and its gate had no production consumer and were removed in #643; the paragraph below records the contract it had.

The CUDA executor accepts owned, compact tensors in the same allocation domain and supports `n <= 1024`; it explicitly rejects tensor views and unsupported shapes or scalar types. Empty batches are accepted. It keeps input and outputs on that engine, runs the specialized CUDA kernel, and retains at most 64 MiB of intermediate scratch through the engine's bounded extension cache. Larger scratch allocations are scoped to the call. The compiled module is stored in the same engine-owned cache, with its host PTX length used as the retained-byte estimate; this is not a measurement of driver-side module memory. When the cache cannot retain the module, the executor synchronizes before releasing it. The executor synchronizes its raw scope before returning; it does not claim asynchronous behavior. Existing production sampler kernels remain unchanged and are not automatically replaced by this API.
