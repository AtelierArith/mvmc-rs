# Pfaffian backend measurements (#731)

See the [#1372 CPU comparison](rust-only-1372.md) for the transition to Rust kernels.

The timings below predate #1372. Current builds use Rust triangular kernels
for the PfaPack baseline. To reproduce the OpenBLAS baseline, use the
original revision and feature flags recorded with the measurement.

For the subsequent CUDA optimization relative to the merged #732 baseline,
see [the #733 report](../gpu_followup_733/README.md). It adds about 1.095x
complex Opt and 1.094x complex PhysCal throughput on the recorded RTX 3060
workload, with unchanged explicit transfer counters.

## Ordinary CPU sampler rebuilds (#1321)

The benchmark runs one QP of `calc_m_all_real` or `calc_m_all_complex`
with a deterministic site permutation, diagonally strengthened skew pairs
and a reusable workspace. Each call includes Slater assembly, colmat
`pfaffian_inverse` and publication of the negated inverse. The new path
gathers only the required entries from Slater columns. The baseline
`d570631b` assembles the entire plane and copies it for recovery.
For reproduction, published commit `3f7ff4a5` contains the identical source tree apart from a documentation edit.
The independent `faer_rebuild_bench --upper` mode measures the adapter for
already assembled planes, including input reset. It excludes Slater assembly.

Linux x86_64 on a shared Xeon E5-2699 v3, rustc 1.99.1, OpenBLAS 0.3.26,
colmat 0.36.0. Release profile, default mvmc-core features. The table gives
median microseconds per call from four runs per revision, alternating in
ABBA order twice. Each process warms each size once and times at least
350 ms per size. These measurements cover one successful rebuild.

| Type | Order | d570631b (µs) | #1321 (µs) |
|---|---:|---:|---:|
| f64 | 128 | 450.9 | 405.1 |
| f64 | 256 | 2995.4 | 2688.0 |
| f64 | 512 | 21198.0 | 17954.9 |
| c64 | 64 | 210.1 | 176.8 |
| c64 | 128 | 1061.5 | 933.7 |
| c64 | 256 | 6392.8 | 5613.4 |
| c64 | 512 | 42947.5 | 38263.4 |

For the baseline, copy `crates/mvmc-core/examples/sampler_rebuild.rs` to
the same path at `3f7ff4a5`. Build each checkout separately. Alternate the
two binaries with the same environment and CPU affinity.

```sh
cargo build --release --locked -p mvmc-core --example sampler_rebuild
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 11 target/release/examples/sampler_rebuild
```

The ordinary sampler saved 10–16% per rebuild on this input. Preassembled
planes still pay for skew completion and inverse publication. In a separate
paired probe we compiled both adapter sources into the same release example,
reset the plane before each call, and timed the old input backup plus
`Triangle::Upper` against `rebuild_upper::<true>`. Across eight runs with
250 ms per variant and size, median paired time ratios ranged from 1.002
to 1.020 at the production sizes above. The largest difference was real
order 128. This probe excludes FSZ assembly and real measurement batching.

## GC component cofactor timing (#1324)

An isolated `Wave::cofactors` probe ran on a shared Linux x86_64 Xeon
E5-2699 v3 with rustc 1.99.1, `test-fast`, OpenBLAS 0.3.26, one thread
and CPU 11. It used one QP, labels `0..n`, and independent skew pairs
with upper entries `1 + i·j/n` for odd zero-based column `j`. Removing
the first pair gave rank `n-2`. Each process reused a serial tenferro
engine, warmed once, then timed at least 250 ms per case. Entries are
median microseconds per call over eight processes per revision in ABBA
order repeated four times. The measurement includes occupied matrix
assembly and excludes orbital accumulation and the SR solve.

| n | Rank | 13f1062f (µs) | #1324 (µs) |
|---:|---:|---:|---:|
| 4 | n | 34.1 | 40.4 |
| 8 | n | 47.2 | 52.1 |
| 32 | n | 262.0 | 260.6 |
| 64 | n | 1000.4 | 979.7 |
| 128 | n | 5096.6 | 5117.6 |
| 8 | n−2 | 29.2 | 23.4 |
| 16 | n−2 | 544.3 | 413.4 |

On this host, dispatching tenferro scaling cost about 5–6 µs on the
small regular cases. The larger regular cases were within 2.1% of the
baseline. Signed minors repeatedly gather occupied matrices and benefited
from borrowing one Slater plane per gather. Concurrent builds made the
first timing series noisy, so the table uses a fresh series after the
workspace tests. The figures describe this probe only.

## Published colmat 0.36.0 CPU rebuilds (#1048, 2026-12-15)

The CPU adapter now uses colmat's shared-factor `pfaffian_inverse`. The real
measurement batch uses the same dispatch as the sampler. The timings below
compare the two available kernels on the strengthened-block workload of
`faer_rebuild_bench`. They measure one complete Pfaffian and inverse using
the lower triangle and reusable scratch. They exclude the sampler's input
backup and batched table assembly. They do not measure a change relative to
the former Git provider or predict end-to-end throughput.

Linux x86_64, shared Xeon E5-2699 v3, rustc 1.99.1, OpenBLAS 0.3.26.
Each entry is the median time per call across three runs of the release
example. Each run warms up once and times calls for at least 250 ms.

| Type | Order | PfaPack + BLAS (µs) | colmat (µs) | PfaPack / colmat |
| --- | ---: | ---: | ---: | ---: |
| f64 | 128 | 580.695 | 375.139 | 1.55 |
| f64 | 256 | 4057.230 | 2555.279 | 1.59 |
| f64 | 512 | 26567.184 | 17676.408 | 1.50 |
| c64 | 64 | 334.336 | 177.988 | 1.88 |
| c64 | 128 | 2452.472 | 923.347 | 2.66 |
| c64 | 256 | 17339.171 | 5786.496 | 3.00 |
| c64 | 512 | 119240.671 | 37989.011 | 3.14 |

```sh
cargo build --release -p pfapack --example faer_rebuild_bench --features 'faer-backend'
for sample in 1 2 3; do
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 27 target/release/examples/faer_rebuild_bench
done
```

The profile matters. In a separate three-run `test-fast` probe with debug
assertions, the ratios were 0.69 for f64 at 128 and 0.68 for c64 at 64.
The existing thresholds remain in place pending physical workload measurements.

## Selected CPU and GPU implementations (2026-11-12)

CPU uses the shared Pfaffian/inverse API in the public tensor4all/faer fork
`AtelierArith/faer`, pinned at `a3dd7b450e81df16065ebf51788414d87bb44171`.
It is enabled by default for real n>=128 and complex n>=64. Smaller matrices
and provider failures retain the C-order reference. See
[the design](../../docs/design/faer-pfaffian-migration.md) for signs, triangle
authority, failure restoration, explicit reference stages and fork provenance.

Matched public API medians on Linux x86_64 / Xeon E5-2699 v3:

| Backend / L128 input | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| CPU real Opt, 20 steps | 7.7481 s | 7.4370 s | 1.0418x |
| CPU real PhysCal | 0.4841 s | 0.4390 s | 1.1027x |
| CPU complex Opt, 20 steps | 83.5420 s | 68.7391 s | 1.2153x |
| CPU complex PhysCal | 5.0899 s | 4.0042 s | 1.2711x |
| CUDA complex Opt, 20 steps | 73.0071 s | 63.0738 s | 1.1575x |
| CUDA complex PhysCal | 5.8701 s | 5.2273 s | 1.1230x |

Each cohort alternates before/after, excludes one warmup and retains three
measured repetitions. CPU uses 32 samples, Rust 1.99.0, OpenBLAS 0.3.26, one
inner/BLAS thread and a fixed CPU; GPU uses 320 resident walkers on RTX 3060.
CPU and GPU timings have different workloads and scopes and must not be compared
to each other. These shared-host measurements establish these workloads, not
universal gains or a strict tensor4all/faer-main benchmark campaign.
Real CUDA L128 stays effectively unchanged (0.9974x Opt / 0.9942x short PhysCal):
its faster existing large-real factorization and standalone loop are retained.

CPU same-implementation repetitions pass. Across providers, every recorded RNG
word, consumption count/index, saved/current configuration and acceptance counter
matches. Floating-point differences begin in step zero; panel reduction and
triangular inverse change arithmetic order. Raw output differences are reported
separately from independent kernel residual/error gates; no fixture or tolerance
was changed to force trajectory agreement. GPU's final 132-test gate passes and
explicit transfer calls/bytes/synchronizations are unchanged. Reproduction,
source/lock hashes, raw timings and numerical reports are in [e2e/README.md](e2e/README.md).

Five final full-rebuild kernel samples are `cpu-shared-rebuild-sample-*-20261112.csv`.
The ratio of median reference/candidate times is 1.20/1.40/1.40x for real
n=128/256/512 and 1.79/2.43/2.83/2.96x for complex n=64/128/256/512.
Real n=64 gains only 1.05x; small-size reference dispatch is retained.
Both paths reuse scratch; the reference includes its input copy. Matrices are
the bounded strengthened-block workload in `faer_rebuild_bench`, not physical
sample matrices. CPU measurements use the final shared-factor API, replacing
the slower Pfaffian-plus-independent-LU experiment below.

## Historical exploratory probes

> Re-measured on 2026-12-10 (#773): see [remeasure-20261210/README.md](remeasure-20261210/README.md).
> On that host (AMD Ryzen 9 9955HX, colmat 0.34.0), Pfaffian plus an independent LU is faster
> than PfaPack for real n >= 128 (1.10-1.56x), so the "real rebuilds remain slower" reading
> below holds only for n <= 64 there. The shared factorization remains 1.20-1.41x (real) and
> 1.40-1.66x (complex) faster than Pfaffian plus LU.

The following sections retain earlier experiments and their limitations.
CPU: Linux x86_64, Xeon E5-2699 v3, rustc 1.99.1
(`58cf8f9c3`, LLVM 23.1.1), system OpenBLAS 0.3.26. GPU: RTX 3060 sm_86,
CUDA 12.9.2 container image `b129bd583bbe243671d4d4b9ec18cf39b00d0037cadd098197530d2d33750918`.
Sources: the implementation following `00f7106c` on `perf/faer-pfaffian`;
t4a-faer is the registry release 0.32.0.

## CPU complete rebuild probe

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 cargo run --release -p pfapack \
  --example faer_rebuild_bench --features 'faer-backend'
```

`cpu-rebuild-probe-20261111.csv` compares the existing BLAS-enabled
`dsktf2`/`zsktf2` + `utu2pfa` + `utu2inv` with sequential faer Pfaffian plus
blocked LU/inverse. Both reuse preallocated workspaces; the reference includes
its necessary input copy. Each row is one adaptive 250 ms timing interval
after a warmup, **not** a multi-sample median. The matrix is a deterministic
bounded skew matrix with strengthened 2x2 diagonal blocks (see the example).
It is not the random/graded workload of the linked upstream benchmark.

This probe predates adding the final inverse skew projection to the adapter;
rerun with final code for adoption decisions. The complex candidate gains
1.17–1.69x for n=64–512. Real full rebuilds do not show a reliable gain; small
sizes regress. Do not infer a real sampler speedup from the standalone faer
Pfaffian benchmark. At that stage, full rebuild integration was experimental
behind the non-default `mvmc-core/faer-pfaffian` feature.

`cpu-rebuild-samples-20261111.csv` repeats the probe five times with the final
skew projection included, on the same shared host while the GPU gate was also
running. Across the arithmetic means of those five samples, complex n=64–512
gains 1.14–1.69x. Real rebuilds remain slower (0.57–0.95x over n=16–512).
These data confirm that adopting the combined real rebuild by default needs
more optimization or a different inverse strategy; a standalone Pfaffian
benchmark is insufficient. Raw per-sample timings are retained rather than
presenting these shared-host probes as final E2E evidence.

## GPU panel probe

```sh
docker run --rm --gpus '"device=0"' \
  -v "$PWD:/work:ro" -w /work/benchmark/pfaffian_faer b129bd583bbe \
  bash -lc 'nvcc -std=c++17 -O3 --fmad=false -arch=sm_86 gpu_probe.cu \
    -o /tmp/mvmc-pf-panel-probe && /tmp/mvmc-pf-panel-probe'
```

The optional CUDA probe compiles the actual production helper source. It is
independent of Cargo builds/tests and adds no C reference runtime requirement.
`gpu-probe-20261111.csv` contains 32-plane batches and CUDA event timing for 40
launches, including device input copies but excluding allocation and host
transfers. It compares the old and panelized standalone-Pfaffian helpers. It
checks 30 bounded dense planes against the old helper, plus analytical
block-diagonal and zero planes. All observed differences were zero; the
assertion uses an explicit numerical bound, not bitwise equality.

Panel updates gain about 1.44–1.94x for real n=128–512 and 1.07–1.68x for
complex n=64–512 in this probe. Complex production dispatch retains the
unblocked helper below n=64. Later E2E measurements show a real L128 regression
when its structured proposal/observable matrices use the panel, so real
standalone production retains the old loop; the real dense-panel rows remain
candidate measurements, not a production speedup claim. The new helper uses the existing two
n-vectors and matrix scratch, with no added allocation, transfer or launch.
This is a CUDA port of the panel-update organization, not a faer GPU API call.

**Not yet established:** repeated medians, broad conditioning/nonfinite
coverage, resident Opt/PhysCal E2E performance and transfer counters, full
Julia GPU fixture gates, and the complete Pfaffian/inverse rebuild kernels.
At the time of that standalone probe, the complete rebuild kernels were not
changed. The additional complete-rebuild work below is validated separately.

## GPU complete-rebuild panel probe

`gpu_inverse_probe.cu` builds the actual complete-rebuild helpers. Compile it
with the same nvcc flags as the standalone probe above (substitute its source
and binary name). `gpu-rebuild-probe-20261111.csv` records RTX 3060 device 1,
16-plane batches, CUDA event times for ten launches, including device assembly
copies and excluding host transfers/allocation. Fifteen planes are bounded
dense matrices; one zero plane verifies the reference status/failure fallback.
Inverse differences and Pfaffians are checked numerically against the old
upper-LTL implementation before timing.

The complete shared panel kernel gains about 1.9x for real n=64 and 2.0–2.4x
for complex n=64–512 versus the old LTL path. The existing **real resident**
n>=128 path already uses a Julia paired factorization and is substantially
faster than the new candidate (rows `f64-current-resident`); it is retained,
along with its independent C-order cancellation fallback. Production now uses
the new kernel for real n=64..126 and complex n>=64. Complex launch geometry
reserves `44n` shared bytes and stays within 48 KiB at the supported n<=1024.
The same three global matrices are reused, with no new allocation, launch or
host round trip. The original input backup is retained through inversion;
numerical/pivot failures, overflowing reciprocals and nonfinite inverse entries
restore it and take the reference path on device. `scaled_fallback_probe.cu`
provides a negative control: with the `38f2849b` inverse header, a connected
tridiagonal n=64 input incorrectly changes reference INFO=0 to -1. The fixed
kernel preserves INFO, Pfaffian and reference nonfinite-output classes for both
real and complex storage. This preserves the existing extreme-scale contract;
it does not claim accurate inverse entries where the reference produces NaNs.

Rust tests of the production dispatch pass for real/complex n=24/26/64/128/130/256,
covering an independent CPU Pfaffian/inverse, exact zero-pivot status, zero
failed output, normwise backward residual and conditioning-scaled inverse
comparison. The production complex L128 Opt stage test passes too. Full final
GPU gates, repeated timings, transfer counters and Opt/PhysCal E2E measurements
for the final source remain pending. The earlier standalone-panel gate passed
128 tests; `validation/cuda-full-rebuild-gate.log` passed 131 tests before the
later original-input preservation fix. Targeted inverse residual and scaled
fallback tests and all-target CUDA Clippy pass after that fix; the final broad
gate passed 131 tests at the original-input-preservation source (118 library,
three CLI, one interval gate, three parity and six resident interval tests).
The separate two-device integration test passes too, for 132 total. Its first
follow-up command accidentally selected the library target and ran zero tests;
`validation/cuda-two-device-context.log` records the corrected integration
target. Validation logs identify these distinct source stages. Later performance
experiments changing inlining/dispatch must not inherit this full-source claim.

## GPU end-to-end evidence and earlier regressions

See [e2e/README.md](e2e/README.md) for matched public API measurements, raw
outputs, source manifests and transfer counters. The fixed-input-backup CUDA
kernel improves complex L128 Opt by 1.1593x and PhysCal by 1.1260x. The same
source regresses real L128 Opt and short PhysCal by roughly 7% and 5%.
Retaining the established real standalone loop removes that regression at the
measured resolution (0.9974x Opt, 0.9942x short PhysCal), with no real L128
speedup claimed. The selected-source complex timing confirms 1.1575x Opt and
1.1230x PhysCal (`selected-complex-*-20261112`). Its final broad CUDA gate
passes all 132 tests, including supplied-tape rebuilds at real
n=64/126/128/130/192; see `validation/cuda-selected-paths-gate.log`.
CPU's full-factor INFO
difference is documented under the existing clear-C-defect policy, with an
independent native-library probe and upstream report Julia-mVMC#98.

## CUDA compilation resource diagnostics

`cuda_module_resources.cpp` compiles a concatenated interval module with NVRTC
and queries the driver without launching kernels. Build inside the recorded
CUDA 12.9.2 image with:

```sh
g++ -O2 -I/usr/local/cuda/include cuda_module_resources.cpp \
  -L/usr/local/cuda/lib64 -L/usr/local/cuda/lib64/stubs \
  -Wl,-rpath,/usr/local/cuda/lib64 -lnvrtc -lcuda -o resources
./resources interval.cu
# Separate diagnostic, not RawExec::module's production contraction setting:
./resources interval.cu --no-fmad
```

Construct `interval.cu` by joining the files named by `include_str!` in
`gpu/mvmc-gpu-cuda/src/interval.rs` in their listed order, separated by newlines.
The probe uses `compute_86`, C++14 and ordinary contraction by default, matching
`RawExec::module`; `*-no-fmad.csv` disables contraction and is labelled separately.
Recorded files compare baseline `fae8eb14`, combined panel source `4fef0a87`,
that source with `separate-entry-experiment.patch`, and the noinline experiment
(only `resident_block_pfaffian` gains `__noinline__`). The separated entry lowers
its register count but does not cure the measured real E2E regression, so that
patch is retained as a reproducible experiment and is not applied to production.
The noinline experiment also does not cure the regression and is not retained
in production. Resource counts alone do not establish a performance explanation.
