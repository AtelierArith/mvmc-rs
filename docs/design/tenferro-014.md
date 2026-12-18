# tenferro 0.13 to 0.14 audit (#1047)

The [0.14.0 release](https://github.com/tensor4all/tenferro-rs/releases/tag/v0.14.0)
moves CPU kernels to colmat 0.36 and tlinalg 0.16. Resolve the root workspace,
`gpu/mvmc-gpu-cuda` (including `gpu/tenferro-ext`) and the path-dependent
`benchmark/pfapack_compare` together. Keep the standalone 0.13 reproducer in
`benchmark/tenferro_measure_direct/mwe` pinned. The
[previous audit](tenferro-migration.md) records the 0.13 measurements.

## CPU

The [BackFlow CG replay](backflow-cg.md) separates rounding in tenferro LU
from the subsequent sampled products. Both operations retain tenferro 0.14.

| Call site | Decision |
| --- | --- |
| `lanczos/stabilized/hamiltonian.rs` | C checks exact Hermiticity after sorting and compensated summation. Keep this sparse host preparation before CUDA packing. The projected Slater tables and stabilized fit retain tenferro. |
| `ClassicDiagonal` and `stabilized_potential.cuh` | [Coincident weights](../../tests/fixtures/stabilized_809/README.md) require ordered Neumaier summation over occupied orbital pairs before amplitude scaling. A generic sum has no such ordering or compensation guarantee. Canonical and [grand-canonical](../../tests/fixtures/krylov_1138/README.md) compact CUDA use CPU evaluation. Streamed CUDA evaluates the same descriptors on device. The fit stays on tenferro. |
| `StabilizedHop::ordered` | [GC destination order](../../tests/fixtures/krylov_1140/README.md) uses integer differences on up to four occupation words. The host shares the sorted transitions between CPU and CUDA. A tensor reduction cannot encode the word comparison or the fermionic occupancy tests. Tenferro still evaluates the fit. |
| Fixed-sector [Krylov rows](../../tests/fixtures/krylov_1142/README.md) | For a pair of spin exchanges the sort compares signed integer changes across up to eight affected words. The diagonal belongs at zero change. CPU and CUDA use host-prepared transition order for the sparse fermion operators. Dense fits use tenferro. |
| `StreamedCache` | The [per-chain table](../../tests/fixtures/krylov_1142/README.md#reusing-completed-powers-on-rtx-3060-1145) holds completed sparse Krylov columns in block shared memory. Tenferro 0.14 provides the CUDA module cache, raw execution and dense fit. It has no operation for reusing a column by occupation words and degree inside a running kernel. |
| `sampling/rbm.rs::log_rbm_ratio` | Keep the [serial C block products](../../tests/fixtures/rbm_1121/README.md). Each block needs its own principal log and a specific grouping of factors by eight. Only independent hidden factors run in parallel. |
| `sampling/rbm.rs::RbmDiffPlan` | Map [shared derivatives](../../tests/fixtures/rbm_1129/README.md) once per measurement pass. Compute independent complex hyperbolic tangents in parallel and accumulate coefficients in C neuron and site order. A tensor reduction may regroup cancelling terms. Keep tenferro for SR products and solves. |
| `validation::prepare_phys_cal` | For [GC Lanczos](../../tests/fixtures/krylov_1134/README.md), validate raw transfer sums before the compensated classic reduction. Neither operation permits tensor reassociation. Retain tenferro for the shared Krylov fit. |
| `observables.rs::with_rbm_hops` | Reuse the saved physical and hidden fields for Green functions and SR derivatives (#1122). Each sparse coupling update removes the source before adding the destination. A dense contraction from occupations would lose the walker history. |
| `slater_derivative.rs::inverse_overlap` | Retain tenferro sector and QP contractions and the dense Cholesky solve. Form the C reciprocal once outside the contractions. [Charge replay](../../tests/fixtures/rbm_818/dense-sr.md) isolates input roundoff from solve differences. |
| `mvmc-core/src/sr/tenferro.rs`, `tenferro_measurement.rs` | Keep serial engines and borrowed contractions. The [lock-free dot path](https://github.com/tensor4all/tenferro-rs/pull/2964) is upstream. Remeasure the CG operand order and AVX cleanup before dropping the workarounds from #753. |
| `mvmc-core/src/backflow.rs`, `mvmc-uhf/src/linalg.rs` | Use direct `LinalgOps`. The [LU convention](https://docs.rs/crate/tlinalg/0.16.0/source/src/lu.rs) remains `P F = L U`. BackFlow needs permutation parity and the first zero pivot as well as the inverse. UHF uses Hermitian eigendecomposition. |
| `mvmc-gpu/src/tenferro_native.rs` | Use concrete `triu(1)`, `dynamic_update_slice` and `embed_diagonal_read` in the batched CPU reference [for #1159](gpu-readiness.md#tenferro-slice-updates-1159). The existing `dtype-i64` feature covers slice starts. The new real `erfc` and `xlogy` primitives and their AD rules have no matching local kernels. Keep the explicit C derivative ordering. |
| `mvmc-greenr2k/src/lib.rs::fourier_cor` | Keep `dot_general_read_into` over the requested momenta and orbital phases. The new CPU real transforms and in-place FFTs require regular transform grids. A general k path can select arbitrary points. |

[Colmat 0.36](https://github.com/tensor4all/colmat-rs/issues/389) supplies
`pfaffian_inverse` with shared factorization. The public tenferro 0.14
tensor API still lacks a batched skew factorization with per-plane status
([upstream request](https://github.com/tensor4all/tenferro-rs/issues/2991)).
[#1048](https://github.com/AtelierArith/mvmc-rs/issues/1048) replaces the
Git fork with the published colmat dependency. CPU rebuilds and batched real
measurements use the same provider selection. Ordinary sampling gathers the
strict lower entries directly from Slater columns according to C’s authoritative
upper triangle of M (#1321). A failure rebuilds C’s full input from the original
Slater table. For preassembled FSZ and batch inputs, the adapter expands the
strict upper triangle into existing scratch without conjugation and leaves
the original input intact on failure. Colmat produces the true inverse and
Pfaffian together. Only the sampler negates the inverse on success.

### Grand-canonical CPU cofactors (#1324)

The GC derivative has a different acceptance rule from ordinary sampling.
[mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/mVMC/absolute_pfaffian.c#L600-L650)
uses the upper-triangle partial ZSKTRF factors to test the smallest pivot
magnitude divided by the largest matrix entry against `64 n ε`. A tiny
nonzero pivot can select signed Pfaffian minors even when an inverse exists.
The [C probe](../../tests/fixtures/gc_1324/README.md) checks regular,
rank-two and weak-pivot components, including nonzero derivatives at zero
Pfaffian.

[Colmat 0.36](https://docs.rs/colmat/0.36.0/colmat/linalg/pfaffian/fn.pfaffian_inverse.html)
reads the strict lower triangle and returns the Pfaffian and inverse.
It reports zero pivots and arithmetic failures but does not expose the
scaled minimum pivot from C's upper partial factorization. On the probe's
weak matrix, colmat returns `-2e-20 - 1e-20i` and a finite inverse with
an entry of magnitude `1e20`. C chooses `PFONLY` and signed minors. Calling colmat after
ZSKTRF would repeat the skew factorization. Keep the GC gate and use
tenferro `inv` on accepted components. Its borrowed inverse feeds
`dot_general_read_into` for the nonconjugated residual check, then
`scale_read_into` overwrites that scratch with the cofactors. The diagonal
is explicitly zeroed. Both derivative paths use column-major scratch and
retain C's ordered orbital accumulation.

### Sampled SR-CG output (#1218)

`TenferroSr::cg_local_product` keeps the vector-first contraction from #753.
The second contraction uses `dot_general_read_into` to overwrite the solver
vector, removing the explicit output tensor and slice copy. The intermediate
vector still belongs to tenferro. Complex inputs stack the real and imaginary
columns, so the contraction uses twice the listed sample count.

Build the same example with `src/sr/tenferro.rs` from `6ecd7e84` and with
the borrowed output. Run each pair in forward and reverse order.

```sh
cargo build --locked --profile test-fast -p mvmc-core --example cg_product_benchmark
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 8 target/test-fast/examples/cg_product_benchmark
```

Each number is the median time in ns per product over 11 batches following
20 warmups. The example checks that each operand is uploaded once.
Measurements used Linux x86_64, Xeon E5-2699 v3, rustc 1.99.1 and tenferro
0.14.0's serial native CPU engine. The first two runs per variant used
logical CPU 8 and the last two used CPU 16.

| Components × samples | Input | Products per batch | Owned output (ns) | Borrowed output (ns) |
| --- | --- | ---: | --- | --- |
| 37 × 90 | Real | 4000 | 15021, 14806, 15230, 13996 | 21213, 14592, 15909, 15232 |
| 37 × 90 | Complex | 4000 | 22195, 22289, 21393, 24072 | 36170, 22531, 23136, 24497 |
| 256 × 1024 | Real | 200 | 561608, 548566, 555439, 550980 | 1227493, 509584, 513688, 522211 |
| 256 × 1024 | Complex | 200 | 1078669, 1084851, 1140914, 2356390 | 2513940, 1009377, 1023421, 1068824 |

The shared host showed large timing variation in both variants. Small cases
sometimes slowed down. These measurements do not establish a general speedup.

### Stored SR Gram output (#1221)

Real Gram finalization uses `dot_general_read_into` on the first `n²` entries
of the solver buffer, then mirrors the upper triangle as in C. Complex
finalization uses `dot_general_read_into_accum` with overwrite semantics and
`rhs_conj = true` for column-major `O Oᴴ`. This removes the explicit copy of the
real product and both copies of the complex product. The non-store complex
path keeps separate multiplication and addition for exact cancellation (#917).

Run the same example with the core sources from `97cab386` and with borrowed
outputs. The example times full finalization after five warmups. Each number
is the median ns per Gram matrix over 11 batches of 200 products for 40 × 200
and 10 for 256 × 128. Dimensions count components and samples.

```sh
cargo build --locked --profile test-fast -p mvmc-core --example gram_benchmark
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 16 target/test-fast/examples/gram_benchmark
```

On the same CPU and toolchain as #1218, each pair ran in forward and reverse
order on logical CPU 16, then on CPU 12. The shared host showed substantial
timing variation, so these results establish no general speedup.

| Components × samples | Input | Owned output (ns) | Borrowed output (ns) |
| --- | --- | --- | --- |
| 40 × 200 | Real | 34985, 58781, 34671, 34163 | 54643, 54855, 31333, 32018 |
| 40 × 200 | Complex | 98958, 153427, 96516, 95366 | 152521, 154044, 97107, 140673 |
| 256 × 128 | Real | 1349555, 2155187, 1321289, 1307380 | 2094889, 2014156, 1341087, 1819670 |
| 256 × 128 | Complex | 7590214, 7473798, 5015254, 4910688 | 7305284, 7216323, 4729685, 4715744 |

## Resident CUDA

[Grand-canonical SR cofactors](gpu-grand-canonical.md#paired-cofactor-benchmark-1208)
reuse the paired panel factorization from resident Pfaffian/inverse
rebuilds. Each CUDA block owns a different particle count inside the
measurement kernel. Colmat's CPU `pfaffian_inverse` and the tenferro 0.14
host tensor API cannot perform this operation inside the block. Keep
the existing tenferro module, allocation, device tensors and SR contractions.

[Wide RBM families](gpu-resident-opt.md#rbm-correlation-factors-667-1037)
use tenferro for direct SR. The ordered derivative sum for shared
coefficients stays in the device kernel because the upstream CUDA
additive scatter uses atomic additions for repeated indices.

[BackFlow with DH2 and DH4](../../tests/fixtures/backflow_dh_1117) reuses
the resident occupation counts and sparse move deltas. These integer
lookups feed the same derivative columns as ordinary DH projections.
Direct SR retains tenferro contractions. The CG variant reuses the guarded
products below.

[Sample reweighting](gpu-resident-physcal.md#sample-reweighting-1110) scales
rows before the existing tenferro direct SR contractions on CPU and CUDA.
GC reuses the CUDA scaling kernel. CG keeps its device stop flag and uses
the same weighted covariance action without materializing a Gram matrix.

The [complex SR-CG comparison](gpu-resident-opt.md#complex-sr-cg-1109) covers
stacked derivative rows for normal and general orbitals.

The [real FSZ SR-CG comparison](gpu-resident-opt.md#real-fsz-sr-cg-1105)
repeats the public TensorDot and guarded product measurements on 0.14.0,
including the 55-parameter general-orbital inputs. The two device kernels
retain the convergence flag and covariance correction.

- [Raw modules](https://github.com/tensor4all/tenferro-rs/pull/3037) cover the
  NVRTC cache in `gpu/tenferro-ext/src/raw_exec.rs`. Use
  `Session::module` with `ModuleOptions.fmad = false` (#763). Reacquire the
  handle inside each raw scope. The runtime caches the loaded module.
- The allocator defaults to VMM with pool fallback on unsupported devices.
  Record the allocator for RTX 3060 comparisons. Set `TENFERRO_CUDA_ALLOCATOR=pool`
  to reproduce the earlier choice. Read fallible `runtime().stats()` outside
  raw scopes. Only use [uninitialized allocations](https://github.com/tensor4all/tenferro-rs/pull/3084)
  where every element is written before any read, including rejected moves.
- Keep the raw stream operations in `raw_exec/f64_linalg.rs` until public calls
  can preserve the resident upper-triangle input, device solver status and
  synchronization budget. The comparison in `tests/cholesky_residency.rs`
  exercises the lower-triangle public solve via
  `tenferro_linalg::provider::LinalgBackend`. Track transfers and waits as
  well as solve time. The cuRAND generator in `raw_exec/rng.rs` must preserve
  Julia GPU's interleaved XORWOW stream across steps.

### Long canonical streams (#1212)

In tenferro 0.14 every `Session::module` call retains a loaded module
through stream retirement, including cache hits. Calling it per window
or tape chunk exceeded the pending record limit for long resident runs.
`RawExec::static_module` shares the session handle for equal source,
kernel exports and FMAD mode. Its handles live in a single raw scope.
Compilation, disk artifacts and runtime module ownership remain with
tenferro. Dynamically generated sources continue to use `Session::module`
directly through `RawExec::module`.

On RTX 3060, `long_canonical_streams_share_tenferro_modules` runs
1,100 PhysCal windows and a single Opt step with 1,100 samples from
one walker. Both sampling regions use zero uploads, zero downloads and
one final wait. The test compares every energy, the overall mean and
the next 16 XORWOW words. Output and diagnostic downloads occur after
the measured regions.

### Canonical Opt restart records (#1215)

The CLI uses tenferro 0.14 device tensors for a column-major
`[2, NPara + 2, count]` history and a packed summary. These allocations
add `8 * ((NPara + 2) * (2 * count + 3) + 2)` bytes to preflight. A
single extra final download and wait returns `8 * (3 * (NPara + 2) + 2)`
bytes. The retained steps add no host transfers or RNG draws.

Two kernels use tenferro's resident module and stream. One reduces
the signed SR energy lanes before SR scaling, skipping rejected samples
before reading their energies. The other gathers synchronized parameters
and performs C's chronological mean and centered deviation passes on
the last step. Generic reductions would need separate masking, lane
conversion and packing, and could reorder the chronological sums.
