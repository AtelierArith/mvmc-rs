# Resident general-orbital grand-canonical PhysCal

[Issue #822](https://github.com/AtelierArith/mvmc-rs/issues/822) remains open.
Use the dedicated GC PhysCal runner below. The standard mvmc-cuda commands still reject grand-canonical inputs.

| Stage | Library support |
| --- | --- |
| Initialization | The runner draws distinct spin-orbitals in the initial even sector. Library callers may instead supply ordered rows. |
| Proposal | General-orbital hop, pair addition and pair removal. Four supplied u32 words or four resident cuRAND XORWOW words per walker. |
| Endpoints | Fixed complex Slater table with translation projection, Gutzwiller, Jastrow and SpinJastrow. Vacuum through full filling. |
| Decision | Resident Metropolis-Hastings decision and commit. A zero candidate is rejected even for a zero draw. A decision of -1 denotes invalid data. |
| Measurement | Energy and energy norm squared, Sz and particle-number moments, OneBodyG, direct TwoBodyG and AnomalousG. |
| Outstanding | Node retries, anti-parallel and spin-projected chains, DH terms, additional interactions and observables, and dense SR. |

## Execution

Create [GeneralGcWalkers](../../gpu/mvmc-gpu-cuda/src/grand_canonical.rs)
from the initial rows. Construct [GeneralGcEndpoints](../../gpu/mvmc-gpu-cuda/src/grand_canonical/endpoints.rs)
once for the matching Expert input, prepared Slater table and ensemble size.
Rebuild the endpoint object when changing parameters. Chain each
`propose_random` or `propose_with_tape` call with `evaluate_and_commit`.
The endpoint values and decisions remain available on device. The caller
must handle a negative decision before relying on the resulting chain.

The [endpoint kernel](../../gpu/mvmc-gpu-cuda/src/grand_canonical/endpoints.cu)
reuses the resident complex CUDA gather and pivoted Pfaffian helpers.
The gather reads minus the transpose of the skew table, so the Pfaffian
already has the sign of the orbital pairing. The empty Pfaffian is one.
Each walker reuses one scratch plane for both endpoints and all translations.
The weighted Pfaffians accumulate in C order in the same kernel. The
CPU and GPU paths share the exact translation-weight cancellation test.
A proven symmetry zero masks finite vacuum and full-shell amplitudes
only after the complete sum, preserving nonfinite results as errors.
The projection difference is accumulated in integer counters and weighted
in parameter order. The Pfaffian and occupation-dependent gathers have
no direct tenferro 0.13 operation. The buffers are owned by tenferro,
and the three stages use the same raw CUDA stream.

## Verification on witch

Linux x86_64, Rust 1.99.1, GPU 1 GeForce RTX 3060, NVIDIA driver 580.196.07,
tenferro 0.13.0. Set the CUDA toolkit library path before running.

```sh
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  cargo nextest run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml \
  --locked --lib --run-ignored all --test-threads 1 --no-fail-fast \
  --retries 0 -E 'test(grand_canonical)' --success-output immediate
```

The [independent C 1.5.0 fixtures](../../tests/fixtures/gc_811/README.md)
cover 288 fixed-tape moves in the four-site general APBC case, including
eight warm-up sweeps. All 64 ordered saved configurations and occupation
masks agree. The sums of N and N² are 222 and 948. The supplied SFMT tape
uses 1,212 words including parameter initialization and the first sector,
with the next 624 words checked separately. The test downloads observations
for comparison. An analytic skew table separately checks phases, reversed
label order, full and empty endpoints, nonzero projection differences and
the zero-amplitude rules.

The resident XORWOW timing starts after a warm-up move and includes 80
moves on 64 walkers with a single final synchronization. Two runs from
seed 79 on an RTX 3060 took 4.287 and 4.278 ms and returned the same final ensemble. RawExec reports zero explicit
upload or download calls in the timed region. These counters exclude
implicit provider activity. The logical model storage is 88,280 bytes,
including 81,920 bytes of factorization scratch. The two configuration
tables, moves, probabilities, decisions and tape use another 11,776 bytes.
This excludes driver, allocator and cuRAND internals.

## General GC PhysCal

[run_general_gc_physcal](../../gpu/mvmc-gpu-cuda/src/grand_canonical/physcal.rs)
executes one indexed measurement with a prepared initial parameter file.
For example, from the repository root with the CUDA toolkit on the library path,

```sh
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
input=tests/fixtures/gc_811/general
cargo run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --locked --example mvmc_gc -- \
  "$input/namelist.def" "$input/initial.def" output-gc 8
cargo run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --locked --example mvmc_gc -- \
  "$input/namelist.def" "$input/initial.def" output-replay --c-replay
```

The numeric argument specifies the number of resident XORWOW walkers.
It must divide NVMCSample. Each walker warms up for NVMCWarmUp sweeps
and contributes an equal share of the requested total samples. A sweep
has Nsite times NVMCInterval proposals. The initialization sector follows
NGCInitNelec, defaulting to Nsite and rounding down to even. The replay
option uploads one SFMT tape after parameter initialization for the
single-chain C reference. Both modes reject an initial node. Retrying
an initial draw would require a variable-length stream.

The runner accepts a nonnegative seed, NVMCCalMode 1, NGrandCanonical 1,
general pairing and translation projection, no Lanczos or reweighting, NSplitSize 1
and NDataQtySmp 1. The Hamiltonian may contain Trans, CoulombIntra and AnomalousTerm.
The allowlist rejects other interactions and measurements before sampling.
The host prepares the fixed Slater table once. On the device each saved
walker is measured immediately in the sorted Fock basis. Normal and anomalous products
act right to left with the parity of occupied lower modes. Pair creation and annihilation
change the Pfaffian dimension by two. Changed states
use the same Pfaffian and projection routines as acceptance. The walker
stays in proposal order. Only running sums are retained.

This uses tenferro 0.13 kernel-only execution, device buffers and cuRAND
on the same stream. No dense contraction is needed. The last kernel
adds walker sums in index order, normalizes and packs the sticky error
flag into the download. The CPU output writer emits the usual indexed
data and parameter files and zvo_gc.dat.

### PhysCal verification

On the #811 general C 1.5.0 fixture the replay CLI produced the following
maximum absolute differences. The tests apply the CPU suite's absolute
plus relative tolerances (1e-14 each for number moments, 1e-13 and 1e-12
for the other tables). The largest difference is one double-precision
step in the mean squared energy. Device complex division and logarithms
can round differently from host routines in local-energy ratios.

| Table | Largest absolute difference |
| --- | ---: |
| Energy, variance and spin | 7.11e-15 |
| Particle number, square and variance | 0 |
| OneBodyG | 3.47e-17 |
| Direct TwoBodyG | 2.09e-17 |

The test-profile timer covers parsing through output with an open engine.
The same process runs both modes twice in the order shown. First runs
include setup and cache effects. The modes have different random streams
and warm-up work, so these observations do not establish a speedup.

| Mode, 64 samples total | First | Second | H2D calls / bytes | D2H calls / bytes | RawExec syncs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-chain C replay | 136.523 ms | 16.792 ms | 8 / 7340 | 1 / 576 | 2 |
| XORWOW, 8 walkers | 9.430 ms | 5.488 ms | 7 / 3192 | 1 / 576 | 2 |

The two waits are the final download and raw scope exit. No explicit
host transfer occurs inside a sweep. The counters exclude any implicit
provider activity.

The fixture's logical device allocations total 9,964 bytes for replay and
20,252 bytes for eight XORWOW walkers. The shared tables, error flag and
result use 3,228 bytes. Each walker uses 2,112 bytes including the online
sums and Pfaffian scratch. Initialization adds 16 bytes per resident
walker or one 4,624-byte SFMT tape. This excludes allocator padding,
driver state and cuRAND internals.

### Multiple translations and anomalous terms

The [projected C fixture](../../tests/fixtures/gc_822/projected/README.md)
selects all four APBC translations and includes a complex anomalous
Hamiltonian pair and seven anomalous observables. To run this case,
substitute `tests/fixtures/gc_822/projected/namelist.def` for the
namelist above and keep the same #811 general initial parameters.

All 64 saved occupations and labels agree with C, with particle sums
176 and 808 for N and N². The C replay maximum absolute differences
are 5.64e-17 for the energy table, zero for number moments, 2.09e-17
for OneBodyG and 4.17e-17 each for direct TwoBodyG and AnomalousG.
The same C tolerances apply. A separate synthetic test uses weights
`[1e16, 1, -1e16, -1]` whose exact sum is zero while a sequential
floating-point sum is -1.

| Mode, 64 samples total | First | Second | H2D calls / bytes | D2H calls / bytes | RawExec syncs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-chain C replay | 133.000 ms | 33.993 ms | 8 / 10636 | 1 / 688 | 2 |
| XORWOW, 8 walkers | 11.440 ms | 11.304 ms | 7 / 6488 | 1 / 688 | 2 |

In this fixture the fixed tables, flag and result use 6,636 bytes. Each
walker uses 2,224 bytes plus its share of the random tape. Logical device
storage totals 13,484 bytes for replay and 24,556 bytes for eight walkers.
