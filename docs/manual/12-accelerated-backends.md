# 12. Accelerated and GPU backends

[Contents](README.md) · Previous: [11. Compatibility and differences](11-compatibility.md) · Next: [Appendix: how the citations were checked](appendix-checks.md)

This chapter describes the accelerated implementations in `mvmc-rs`: the tenferro CPU stages that every normal `mvmc` run uses, and the device-resident GPU Opt/PhysCal runners of the standalone `gpu/mvmc-gpu-cuda` workspace. It covers how to build and select them, what has been validated and to what bounds, and their known limits. The design records are [docs/design/gpu-readiness.md](../design/gpu-readiness.md) (tenferro stages, issue #417), [docs/design/gpu-resident-opt.md](../design/gpu-resident-opt.md) and [docs/design/gpu-resident-physcal.md](../design/gpu-resident-physcal.md) (resident GPU runners); the validation policy is the section "Accelerated-backend validation (#424)" of [docs/NUMERICAL_COMPARISONS.md](../NUMERICAL_COMPARISONS.md).

The legacy C-order/SFMT GPU route (`MVMC_RS_SR_BACKEND`/`MVMC_RS_MEASURE_PF_BACKEND`/`MVMC_RS_MEASURE_BACKEND=cuda[:N]`, `MVMC_RS_SAMPLER_BACKEND`, the `gpu-cuda` feature, the CUDA provider and `mvmc-cuda` as a CPU-driver wrapper) was removed in #643. Its measurements remain as historical records in the dated `benchmark/*/results/` directories.

## 12.1 Policy

- **CPU execution.** The SR and measurement stages use serial tenferro engines for supported dense operations. Sampling decisions, irregular Green-function ratios and specialized skew factorizations retain their own kernels. Default builds and tests require no GPU.
- **No silent device fallback.** The GPU runners reject an input they do not support before any device work.
- **Two numerical contracts.** The tenferro CPU stages keep the C-order RNG draw order and count and differ only in floating-point summation order, within explicit bounds ([12.5](#125-numerical-guarantees-and-what-was-validated)). The resident GPU runners follow the Julia GPU contract (cuRAND XORWOW walker ensemble, as authorized in `AGENTS.md`); they are validated against Julia GPU fixtures, not against C/SFMT trajectories.

## 12.2 What exists

| Component | Where | What it does | Used by a normal `mvmc` run? |
|-----------|-------|--------------|------------------------------|
| SR through tenferro | [`TenferroSr`](../../crates/mvmc-core/src/sr/tenferro.rs) (#421) | Runs `dot_general`, `cholesky` and triangular solves on a [serial CPU engine](../../crates/mvmc-core/src/tenferro_engine.rs) created with `tenferro_cpu::CpuEngine::serial()` | Yes (#775) |
| Measurement stage B | `TenferroMeasurement` in `tenferro_measurement.rs` and `slater_derivative.rs` | Real non-FSZ transfer energies and eligible real, complex, FSZ and RBM Slater contractions | yes, with input-dependent kernels |
| Batched Pfaffian and inverse | `crates/mvmc-gpu` (#423) | `CpuPfapack` (oracle of the CUDA kernel) and `TenferroNative` batched Pfaffian/inverse of `[n,n,NQP,B]` planes (#779) | no: library |
| Batched measurement Pfaffian | `crates/mvmc-core/src/batched_pfaffian.rs` (#613, #753) | the PfaPack sequence over the planes of a sample chunk | yes: real, non-FSZ measurement (#785) |
| Sample-batched measurement | `crates/mvmc-core/src/measurement_batch.rs` (#422) | CPU reordering of independent per-sample work; `MVMC_RS_MEASURE_BATCH` | yes, always (output independent of the batch size) |
| Resident GPU Opt | `gpu/mvmc-gpu-cuda/src/opt.rs`, `opt/model.rs` (#560, #574) | `run_gpu_para_opt_from_namelist`: walker ensemble, sampling, observables and SR resident on the device; per-family support: [`docs/design/gpu-resident-model-support.md`](../design/gpu-resident-model-support.md) (#572) | no: standalone workspace |
| Resident GPU PhysCal | `gpu/mvmc-gpu-cuda/src/opt/physcal.rs` (#636) | `run_gpu_phys_cal_from_namelist`; `mvmc-cuda resident-physcal` | no: standalone workspace |

## 12.3 Building and running

### Default build (CPU only)

Nothing changes: `cargo build --release -p mvmc-cli`. The accelerated code that needs no GPU (the `mvmc-gpu` crate, the tenferro CPU stages) is part of the normal workspace and its tests run in normal CI.

The tenferro CPU stages run on serial engines, with one shared SR engine per process (issue #775): C-order SR ran its BLAS calls on one thread, and inner CPU threading stays on the mVMC Rayon pool (`MVMC_RS_INNER_THREADS`). The former tenferro thread-team settings (`MVMC_RS_TENFERRO_THREADS`, `MVMC_RS_TENFERRO_WORKER_BUDGET`, `MVMC_RS_TENFERRO_SPIN_POLLS`, `MVMC_RS_TENFERRO_TEAM_LIFETIME`, `MVMC_EXPERIMENT_SHARED_CPU_TEAM`) were removed and are no longer read.

```bash
cargo nextest run -p mvmc-gpu --cargo-profile test-fast          # batched Pfaffian CPU variants
cargo nextest run -p mvmc-core --cargo-profile test-fast \
  -E 'binary(sr_tenferro_421) | binary(measurement_tenferro_518) | binary(multiwalker_sr_435)'
```

### Experimental Linux MPI CPU placement

For a single hoisted CLI rank, count its inner participants (including its driver); the tenferro Engine is serial and adds no workers. Keep every optimizer caller runnable for collectives. Account separately for runtime helpers, external pools, physical-core allocation and quota.

`MVMC_RS_MPI_CPUS_PER_RANK=N` assigns each rank a disjoint set of `N` logical CPUs within its node, respecting its initial affinity. Use a Linux MPI build and a multi-rank launch. The configured inner participants must fit `N`. For example:

```bash
cargo build --release -p mvmc-cli --features mpi
MVMC_RS_MPI_CPUS_PER_RANK=2 MVMC_RS_INNER_THREADS=1 \
mpirun -n 4 target/release/mvmc namelist.def
```

All ranks must use the same placement setting. Impossible assignments or inconsistent controls stop collectively before input/output. Affinity is applied to the MPI calling thread and every existing mvmc inner Rayon worker; future threads inherit their creator's mask. Existing MPI threads are unaffected. This option does not inspect cgroup CPU quotas, distinguish SMT siblings, or cap externally created threads. The library guard restores the original caller and inner-worker affinities on drop; explicit `restore()` reports restoration errors. No performance benefit is established by this option alone.

### The standalone GPU workspace

The CUDA dependency tree (`tenferro-gpu` with `cuda`, cudarc and the vendored `gpu/tenferro-ext` raw-execution helper) lives in the standalone workspace `gpu/mvmc-gpu-cuda` (own `[workspace]`, own `Cargo.lock`, excluded from the root workspace). Keeping it out of the root lock file is deliberate: an optional `tenferro-gpu` dependency added about 2000 lines to the lock file and to the audit surface of every default build. Both runners use `ExpertInput` and `InitialDef` from `mvmc-core` for input definitions and initial parameter files.

CPU and CUDA direct SR share the Gram product layout (`SrProduct::gram`). The CPU uses tenferro `dot_general` and conjugates the right operand for complex samples. CUDA stacks real and imaginary sample columns. A runtime probe calls tenferro `dot_general_read_into` (#882). When available, this path computes the Gram and energy products. The tested cuTENSOR installation enabled it. With the CUDA toolkit alone, the runner used cuBLAS on the same stream. Both paths keep the operands and results on the device. The upper-triangle solve uses cuSOLVER. GPU CG uses separate kernels that honor the device stop flag.

Run the following from the repository root. Stable Rust builds the host program.
The [GPU build](../../gpu/mvmc-gpu-cuda/README.md) uses a pinned nightly compiler
and `rust-src` to build `core` and the Rust kernels for NVPTX. The installation
also supplies Clippy for device checks. Building needs no GPU or CUDA Toolkit.

```bash
toolchain=$(cat gpu/rust-device-toolchain)
rustup toolchain install "$toolchain" --profile minimal \
  --component rust-src,clippy --target nvptx64-nvidia-cuda
cargo build --release --locked --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --bin mvmc-cuda
```

The default output is `gpu/mvmc-gpu-cuda/target/release/mvmc-cuda`. It embeds
the generated PTX, so the execution host does not need Rust. Some GPU tests
compile separate Rust probes at run time and need the toolchain above.

For the resident runners, expose the NVIDIA driver (`libcuda` on Linux) and
the cuBLAS, cuSOLVER and cuRAND shared libraries. The driver compiles the
embedded PTX on first use. Provide NVRTC for tenferro operations that compile
their own kernels. cuTENSOR is optional. Set `TENFERRO_CUTENSOR_PATH` to the
library file if it is outside the normal search path.

- **`mvmc-cuda resident-opt NAMELIST NEW_OUTPUT_DIR [INITPARA] [OPTIONS]`** runs the resident optimizer and writes C-layout final parameters (`zqp_opt.dat`), per-step energy (`zvo_out.dat`), CG information (`zvo_SRinfo.dat`) and resolved settings (`sampling.txt`). See [resident Opt CLI](../design/gpu-resident-opt.md#command-line-optimization).
- **`mvmc-cuda resident-physcal NAMELIST PARAMS NEW_OUTPUT_DIR [--green-windows]`** writes overall means, `energy_windows.dat`, the energy second moment and `sampling.txt`. Optional Green histories use `(window, operator, real, imaginary)` rows. See [window statistics](../design/gpu-resident-physcal.md#windows-and-second-moments-729). Both resident commands require a new output directory; the CPU runner is `mvmc`.
- For **canonical and grand-canonical stabilized Power-Lanczos** (`NLanczosMode=1`, `NLanczosEstimatorMode=1`), the default is one chain per stage on one GPU. Choose at most one of the following options.
  - `mvmc-cuda resident-physcal NAMELIST PARAMS NEW_OUTPUT_DIR --chains 2` sets the chain count directly.
  - `--mpi-ranks N` uses `ceil(N / NSplitSize)` chains on one GPU without launching MPI. Both values must be positive 32-bit integers. With `NSplitSize=2`, `--mpi-ranks 3` gives two chains because the last group contains one rank.
  - `--seed N` overrides `RndSeed` for stabilized runs. Without an override, a negative `RndSeed` selects the clock once. Reuse the printed seed with `--seed N` to replay all bins.

  Each chain contributes `NVMCSample` samples per bin to the common coefficient fit and the same number to the final estimate. Both examples therefore use `2 × NVMCSample` samples per stage. Each bin produces one `HEAD_pl_out_NNN.dat`. Grand-canonical runs also write particle statistics to `HEAD_gc_pl_number_NNN.dat`. Omit `--walkers`, `--green-windows` and `--gc-c-replay`.
- The library calls and benchmark workers `examples/resident_opt_worker.rs` and `examples/resident_physcal_worker.rs` retain their timing scope ([gpu-resident-opt.md](../design/gpu-resident-opt.md), [gpu-resident-physcal.md](../design/gpu-resident-physcal.md)).

### The CUDA gate (native or docker)

`scripts/run_cuda_gate.sh [native|docker] [extra cargo-test args]` builds the standalone workspace and runs its CUDA tests with `--include-ignored`: the resident Opt/PhysCal library tests (Julia fixtures, 20-step repeatability, transfer and synchronization contracts), the resident interval sampler tests (`resident_interval`) and the interval kernel gates (`interval_gate`, `interval_parity`). The two-device context test and the throughput benchmarks are not part of the gate.

```bash
scripts/run_cuda_gate.sh native                          # needs driver + CUDA libraries on LD_LIBRARY_PATH
scripts/run_cuda_gate.sh docker                          # NVIDIA CUDA toolkit image, --gpus all
MVMC_RS_CUDA_IMAGE=my/cuda:tag scripts/run_cuda_gate.sh docker
```

- `docker` is the default when `docker` exists. The default image is `tenferro-benchmark-cuda:full-verify-20260822`; override with `MVMC_RS_CUDA_IMAGE`. The host `~/.rustup` and `~/.cargo` are mounted so the image needs no Rust toolchain. The script runs with your user and group IDs so `target/` files keep host ownership. Cargo targets go to `gpu/mvmc-gpu-cuda/target`.
- **Fail-closed.** `nvidia-smi -L` must list a device before any test runs; no device is a hard failure, never a pass.
- **Log.** The test log is written to `gpu/mvmc-gpu-cuda/results/cuda-gate.log` (override with `MVMC_RS_CUDA_GATE_OUT`; the directory is git-ignored).
- **CI.** The optional-gates workflow input `cuda_gate` dispatches the job `cuda-gate` on a self-hosted runner (`self-hosted, linux, x64, gpu`; placeholder labels), which calls `scripts/run_cuda_gate.sh native`. Hosted runners have no GPU, so default CI never runs it ([OPTIONAL_GATES_DISPATCH.md](../OPTIONAL_GATES_DISPATCH.md)).

### End-to-end GPU benchmark

`scripts/benchmark_gpu.sh` (`scripts/benchmark/run.py gpu`) times the resident Rust Opt/PhysCal workers against Julia GPU on one NVIDIA GPU for the shared L128 inputs; `--smoke` runs a short configuration and `--dry-run` prints the plan. See `scripts/benchmark/README.md`.

## 12.4 Selecting a backend

**SR has no selector.** Production SR always runs on the tenferro CPU engine (`TenferroSr`, issue #775): the Gram product (`finalize_oo_store_real` and the complex finalizer, `observables.rs`), active-index S/g assembly in C order followed by the tenferro Cholesky solve (`sr.rs`), and the CG product (`sr/cg.rs`). The former C-order implementation (BLAS `dgemm`/`dgemv`, LAPACK `dpotrf`/`dpotrs`, the sequential complex Gram sum) is a test reference only (`crates/mvmc-core/tests/support/c_order_sr.rs`); `MVMC_RS_SR_BACKEND` is no longer read. A failed factorization still follows C's DPOSV contract: no substitution, and LAPACK's INFO (the order of the first leading minor that is not positive definite) in the SR record. The sampler always uses the C-order kernels.

**Measurement stage B** chooses its kernels automatically. The real non-FSZ `CalH1` fast path contracts transfer energies. Slater derivatives have their own dispatch. Eligible complex, FSZ and RBM inputs also use tenferro to sum over projection sectors (#878, #879). The scatter into orbital slots preserves C order. Irregular two-body terms still use explicit kernels. `MVMC_RS_MEASURE_BACKEND` has no effect.

**Measurement stage A has no selector.** Since #785 real, non-FSZ samples without BackFlow build their Pfaffian/inverse tables with one batched call per chunk of the Pfaffian stage (`batched_pfaffian`, #613, #753). As of #1048, the batch shares the sampler's CPU implementation. With default features, colmat computes both outputs together for matrices of order 128 and above. Smaller matrices and failed colmat calls use the C-order PfaPack kernels. Complex and FSZ samples without BackFlow use per-sample Pfaffians. BackFlow rebuilds and factors the configuration-dependent pairing for each sample. `MVMC_RS_MEASURE_PF_BACKEND` was removed and is no longer read. On the L32 Hubbard chain (PhysCal, release) the batched stage took 3.66-3.69 / 2.16-2.19 / 2.00-2.01 s at 1 / 4 / 8 threads, against 3.70-3.73 / 2.15-2.16 / 2.05-2.06 s per sample (issue #785).

Rules:

- **The tenferro SR engine is built once per process** and shared (a tenferro engine is expensive); the constant CG operand is cached under an explicit version counter. Its engine is serial.
- **(observed, 2026-12-10, Ryzen 9 9955HX, 32 hardware threads)** Opt end to end, release build, `benchmark/hubbard_chain/inputs` (300 steps), mean of two runs, C-order SR (the last build with the selector) / tenferro SR at width 32 (the former default, all CPUs) / tenferro SR at width 1 (the default since #775): L32 direct 8.38 / 8.80 / 8.38 s; L32 CG (`NSRCG 1`) 8.84 / 9.08 / 8.95 s; L64 direct 38.11 / 38.94 / 38.46 s; L64 CG 39.26 / 39.42 / 40.07 s. At width 32 the held tenferro team slows the sampling sections (0.3 s on L32); `MVMC_RS_TENFERRO_SPIN_POLLS=0` gives 8.58 s on L32 direct. Widths 1 and 32 give byte-identical outputs. Width 1 is slower than width 32 only on L64 CG (1.6%) and adds no second thread pool, so the engine is now always serial and the width setting was removed (#775).
- **Results are not byte-identical to C.** The SR matrices and solutions agree with the C 1.4.0 fixtures within the derived bounds of `docs/NUMERICAL_COMPARISONS.md`. **(observed)** Against C-order SR on L64 (same seed), direct SR stays within a relative energy difference of 6e-12 for all 300 steps (largest at step 94, where the energy crosses zero). With `NSRCG 1` every solve stops at its iteration limit without converging; the step-1 energies differ by 7e-10 and the step-50 energies by 6e-9, and the still-descending trajectories then separate (4% at step 300). Two runs with the same inputs and seed are byte-identical.
- **There is no backend selection.** There is no `mvmc` command-line option or environment variable for the backends.

## 12.5 Numerical guarantees and what was validated

### Contract (tenferro CPU stages)

1. The C 1.4.0 fixtures are the authority and run through the production stages.
2. A tenferro stage is also compared with the C-order kernels (`crates/mvmc-core/tests/support/c_order_sr.rs`, `observables::calculate_local_energy`, `observables::slater_elm_diff`) with **explicit absolute and relative bounds** justified by the operation, the problem scale and the conditioning ([11.4](11-compatibility.md#114-numerical-comparison-policy)). Computed floating-point values are never compared bitwise, and bounds are derived from the first measured divergence, not tuned upward.
3. **Exact** (independently of the backend): RNG initialization and state, draw order and count, the update-type and candidate draws, indices, flags, and the discrete decision protocol.
4. A Metropolis decision may differ only through a *located* numerical flip: the decision margin `|w - u|` must be below the demonstrated weight error. A flip with a larger margin, or any difference in RNG draw count on an identical control path, is a **defect**. After a legitimate flip the trajectory may diverge; comparison then reverts to same-implementation repeatability.
5. Same backend, same input, same seed: reproducible to the stated tolerance (bitwise only where verified).
6. Statistical checks supplement, and never replace, these.

The resident GPU runners follow the Julia GPU contract instead: initialization, proposal, decision and update order of the Julia GPU implementation with its cuRAND XORWOW streams, validated against independent Julia fixtures with explicit bounds (`gpu/mvmc-gpu-cuda/tests/fixtures/opt_julia.md`, `physcal_julia.md`), plus same-implementation 20-step repeatability and transfer/synchronization counters.

### Bounds and observed agreement

| Stage | Bound (derived, not tuned) | Observed | Where |
|-------|----------------------------|----------|-------|
| Batched Pfaffian, CPU variants (normal CI) | pfapack-identical, or `1e-12` (Pfaffian) and `1e-11` (inverse) for tensor-native at `n = 16` | tensor-native inverse relative error 7e-18..1.4e-15 (real) | design 11.3, 11.6 |
| tenferro SR vs C order (Gram, CG product) | `2 gamma_k sum abs(terms)` per entry, `gamma_k = k eps/(1-k eps)` (`k` = samples, `+3` complex, `n + samples` for CG) | 1e-15..1.5e-13 relative | `NUMERICAL_COMPARISONS.md` row "tenferro SR vs C order"; design 12.3 |
| Cholesky solve | `2 * 8 n eps kappa(S)` plus residual `8 n eps norm(S) norm(x)` | within bound | same |
| Direct-SR short runs | `abs 1e-10 / rel 1e-8` | within bound | same |
| tenferro measurement stage B vs the C-order kernels | `abs 1e-13 / rel 1e-13` per sample; `abs 1e-11 / rel 1e-8` end to end | 6.8e-16 relative (local energy), 8.9e-16 absolute (Slater derivative) | design 14.5, `measurement_tenferro_518.rs` |

CG is **not** compared step by step: the sampled `S` is ill-conditioned (#358), the squared residual cancels to 1e-16, and a one-ulp change moves the C-order solution by 1e-4..7e-4 at `max_iterations = n`; the policy is repeatability. The complex Gram is validated by the pure reassociation bound (design section 12.2, "Complex Gram sample order").

## 12.6 What the measurements say

- **Where the time goes on the CPU** (Hubbard chain L=16/32/64, one thread, direct SR): the batched Pfaffian/inverse is 58-61 % of wall time, the sampler's rank-one updates 16-30 %, local energy plus Slater derivative 6-10 %, and the SR matrices only 0.2-0.3 % (0.6-1.5 % with the O store and Gram). SR dominates only when `NPara` reaches the thousands (design 3).
- **tenferro CPU stages** measured 1.1-4x slower than OpenBLAS/LAPACK per SR operation on one thread (design 12.3); end to end see [12.4](#124-selecting-a-backend).
- **Resident GPU runners**: the L128 optimization and PhysCal timings against Julia GPU on an RTX 3060 are recorded in [gpu-resident-opt.md](../design/gpu-resident-opt.md), [gpu-resident-physcal.md](../design/gpu-resident-physcal.md) and the reports of `scripts/benchmark_gpu.sh`.

## 12.7 Known limits

- **CPU linear algebra.** Normal BackFlow uses tenferro LU and triangular solves. Grand-canonical inversion retains a cofactor fallback. UHF and stabilized Lanczos use Hermitian eigensolvers from tenferro. The Pfaffian stage uses the skew factorizations described in [12.4](#124-selecting-a-backend).
- **[Ordinary second Lanczos step](../../crates/mvmc-core/src/lanczos/second.rs).** For real and complex input, colmat solves the three-dimensional generalized eigenproblem with `self_adjoint_generalized_eigen`. If the overlap matrix is not positive definite, `llt` identifies the failing pivot. Rust reports the C failure code `INFO = 3 + k` for the one-based pivot index `k`. This step needs no external LAPACK library.
- **Resident GPU runners** support subsets of real and complex normal and general orbitals. Check [Opt restrictions](../design/gpu-resident-opt.md), [PhysCal restrictions](../design/gpu-resident-physcal.md) and [grand-canonical stabilized PhysCal](../design/gpu-gc-stabilized.md) before combining controls. Stabilized Power-Lanczos uses SplitMix64.
- **RTX 3060 FP64.** The recorded GPU measurements come from a card that runs FP64 at 1/64 of FP32; a data-center GPU is expected to shift the ratios.
- **No GPU in CI.** The CUDA gate is optional on a self-hosted runner; the GPU numbers in the design documents come from local runs.

## 12.8 Reproducing the numbers

```bash
cargo nextest run -p mvmc-gpu --cargo-profile test-fast         # CPU batched Pfaffian variants
scripts/run_cuda_gate.sh docker                                 # resident GPU Opt/PhysCal and interval tests
bash scripts/benchmark_gpu.sh --smoke                           # resident Rust vs Julia GPU, short run
```

Record the metadata block with every result (device model, driver, CUDA library versions, tenferro version, host CPU and load, thread settings, git revision); GPU results without it are not comparable, and the reference environment for numerical comparison remains Linux x86_64 ([11.4](11-compatibility.md#114-numerical-comparison-policy)).
