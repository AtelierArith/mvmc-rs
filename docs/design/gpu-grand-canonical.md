# Resident grand-canonical PhysCal and dense SR

[Issue #822](https://github.com/AtelierArith/mvmc-rs/issues/822) tracks the resident VMC and dense SR implementation.
The standard resident commands select the GC runner for NGrandCanonical=1.

| Stage | Library support |
| --- | --- |
| Initialization | The runner draws even sectors, retries nodes and respects exact spin selection rules. Library callers may instead supply ordered rows. |
| Proposal | Hop, pair addition and pair removal for general and antiparallel orbitals. Spin projection adds bridge moves. |
| Endpoints | Fixed complex Slater table with translation and Gauss-Legendre spin projection, Gutzwiller, Jastrow, SpinJastrow, real DH2 and DH4. Vacuum through full filling. |
| Decision | Resident Metropolis-Hastings decision and commit. A zero candidate is rejected even for a zero draw. A decision of -1 denotes invalid data. |
| Measurement | Energy and energy norm squared, Sz and particle-number moments, OneBodyG, direct TwoBodyG, TwoBodyGEx, NBodyG, AnomalousG and Twist. |
| Optimization | Dense SR with `run_gc_opt`, `resident-opt` or one `run_gc_sr_step`. |
| Stabilized Lanczos | [First step for one or more sites](gpu-gc-stabilized.md) via resident-physcal. |
| Exact GC refinement | Optional `gc-refinement` feature for the stabilized first step. |

## Binary parameters (#1358)

For ordinary GC, pass `-b` to `resident-opt` or `resident-physcal` directly.
GC PhysCal already uses indexed bins. The fixed-particle `--c-bins` flag
does not apply. Library calls take `GcOutput { directory, binary }`.
Both single-device and split runs use the shared CPU record writers.

Opt writes the energy and text parameter histories at NDataIdxStart,
using HEAD_out_NNN.dat and HEAD_var_NNN.dat. HEAD_SRinfo.dat is
unindexed. Dense GC SR uses the existing tenferro solve and reports
the C active count, cutoff counts, variance extrema and signed largest
update. One device reduction on the coordinator exports six doubles
(48 bytes) per step when files are requested. No active components
produce a header without a solve row. CG is outside the GC runner's scope.
The fixed-particle resident optimizer retains its separate two-column
energy log and CG diagnostics described in [resident Opt](gpu-resident-opt.md).

Opt replaces `HEAD_var_NNN.dat` with `HEAD_varbin_NNN.dat` starting at
`NDataIdxStart`, with one pre-update record per effective step. PhysCal
replaces each indexed text parameter file with one binary record. The
GC moments, other measurements and averaged restart retain their original
formats. The [C reference](../../tests/fixtures/gc_1358/README.md) covers
three optimization steps and bins 007 and 008. Stabilized Lanczos skips
parameter output in C and rejects `-b` in the resident CLI.

## Replaying a clock seed (#1196)

For ordinary GC PhysCal and dense SR, a negative RndSeed selects Unix
seconds once, following C 1.5.0 readdef.c lines 3913–3915. Both commands
print `remark: Seed = N` for this case. Set `--seed N` to replay with the
same input, walker count and generator. GC Opt also writes the resolved
seed in sampling.txt. The SFMT parameter initialization and XORWOW
generator receive the same checked UInt32 value. With `--gc-c-replay`
the SFMT stream continues after initialization. Library callers can
resolve a seed with `resolve_resident_seed` and set it on the Expert input
with `with_seed` before invoking the driver.

On witch, changing RndSeed to -1 in the gc_811 general, ap and s1 fixtures
gave six successful serial C runs (PhysCal and one Opt step). At the
printed seed 1797455953, RTX 3060 C replay agreed with all six fields of
each zvo_out record within 2.67e-15 absolute error. To repeat, copy the
fixture definitions into a fresh directory, edit modpara.def or
modpara_opt.def and run the corresponding C namelist with initial.def.
Pass the seed from that run to the corresponding CUDA command.
The regression below also replays the CUDA CLI's own clock value in a
separate process for each generator and command.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 \
  -E 'test(gc_cli_replays_the_announced_seed) | test(gc_clock_seed_is_shared)'
```

## Device memory before GC sampling (#1194)

Ordinary `resident-physcal` and dense `resident-opt` check available device
memory inside the active tenferro CUDA context before allocating walker
arrays, a replay tape or SR buffers. The [estimate](../../gpu/mvmc-gpu-cuda/src/grand_canonical/physcal/memory.rs)
counts buffers live together during measurement. For L sites the complex
endpoint scratch alone takes 16 × 2L × (2L + 2) bytes per walker. Each
Slater plane is shared and takes 16 × (2L)² bytes.

For a fixed NVMCSample, reducing `--walkers` reduces configuration,
scratch and startup storage. The sample portion of the tape and the
dense SR rows stay fixed. XORWOW reuses its column for each bin or step.
C replay uses one walker and reserves all iterations. The error reports
the largest divisor of NVMCSample that fits this lower bound and the
signed tape index limit. Zero means no smaller ensemble qualifies.
The bound excludes provider allocations, projection index tables,
solver scratch and concurrent allocations. Leave headroom.

On witch (RTX 3060, Linux x86_64, dev profile), the following runs
had 12,355,895,296 bytes free. PhysCal required at least 262,159,502,624
bytes and Opt required 262,162,498,792. Both reported 128 walkers,
exited with status 1 in under 0.4 seconds and left no output directory.
A separate CUDA regression uses ten times this warmup and verifies zero
explicit uploads. With the original general fixture and eight XORWOW
walkers, one successful PhysCal run used eight uploads (3,452 bytes),
one download (576 bytes) and two explicit synchronizations in 14.0 ms.

Run in `gpu/mvmc-gpu-cuda` with CUDA configured.

```bash
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo build --locked --bin mvmc-cuda
set -eu
root=$(mktemp -d);echo "$root"
cp ../../tests/fixtures/gc_811/general/*.def "$root"
sed -i 's/^NVMCSample .*/NVMCSample 4096/;s/^NVMCWarmUp .*/NVMCWarmUp 1000000/' "$root"/modpara{,_opt}.def
for mode in opt physcal;do
  if [ "$mode" = opt ];then set -- "$root/namelist_opt.def" "$root/out-opt" "$root/initial.def";else set -- "$root/namelist.def" "$root/initial.def" "$root/out-physcal";fi
  rc=0
  /usr/bin/time -f '%e s, %M KiB maximum RSS' target/debug/mvmc-cuda resident-$mode "$@" || rc=$?
  echo "exit=$rc";test "$rc" = 1; test ! -e "$root/out-$mode"
done
cargo nextest run --locked --run-ignored all --test-threads 1 \
  -E 'test(gc_budget_checks) | test(gc_memory_preflight) | test(general_gc_physcal_matches_c_outputs)'
```

## Fixed four-word proposals for general orbitals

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
seed 79 on an RTX 3060 took 4.290 and 4.273 ms and returned the same final ensemble. RawExec reports zero explicit
upload or download calls in the timed region. These counters exclude
implicit provider activity. The logical model storage is 88,280 bytes,
including 81,920 bytes of factorization scratch. The two configuration
tables, moves, probabilities, decisions and tape use another 11,776 bytes.
This excludes driver, allocator and cuRAND internals.

## GC PhysCal

Run `mvmc-cuda resident-physcal NAMELIST PARAMS NEW_OUTPUT_DIR`.
The parameter file uses the six diagnostics and parameter triples of
initial.def or zqp_opt.dat. The CLI writes C-format GC measurement files
using the PhysCal writer. It rejects an existing output directory and
`--green-windows`.

For XORWOW the default is one walker per requested sample. Set
`--walkers N` to save multiple samples per walker. N must divide
NVMCSample. For example, 8 walkers and NVMCSample 64 save 8 samples
per walker. The resulting random streams depend on the walker count.
Use `--gc-c-replay` alone for the CPU reference proposal stream.
The deterministic AP fixture demonstrates both calls from the repo root.

```sh
case_dir=tests/fixtures/gc_811/ap
mvmc-cuda resident-physcal "$case_dir/namelist.def" "$case_dir/initial.def" out-ap --walkers 8
mvmc-cuda resident-physcal "$case_dir/namelist.def" "$case_dir/initial.def" out-c --gc-c-replay
```

[run_gc_physcal](../../gpu/mvmc-gpu-cuda/src/grand_canonical/physcal.rs)
executes all indexed measurements with a prepared initial parameter file.
For example, from the repository root with the CUDA toolkit on the library path,

```sh
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
input=tests/fixtures/gc_811/general   # also ap or s1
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
single-chain C reference.

[Initialization and sampling](../../gpu/mvmc-gpu-cuda/src/grand_canonical/sampling.cu)
run on device. The CPU and GPU use the same ordered list of admissible
initial sectors and exact spin-symmetry check. Each sector has up to 100
attempts, or one for vacuum and full filling. An explicit sector is binding.
For positive S, initialization draws disjoint sets of doubly and singly
occupied sites. Antiparallel local proposals select sites in orbital order
and retain label order. Spin bridges can replace all labels, change the
count by four or exchange two single spins. Only a successful bridge
proposal sorts the candidate. An unavailable bridge consumes no more words.

Each walker has a cursor into its own column of a resident interleaved
tape. XORWOW generates all columns in one cuRAND operation. This changes
the general PhysCal XORWOW assignment from the old per-hop fills.
The four-word low-level proposal API is unchanged. General chains use
modulo selection. Antiparallel chains reject the short residue interval
before modulo selection. The tape reserves the maximum startup attempts,
4 words per general move, 5 per antiparallel move or max(6, 2 Nsite + 2)
per spin-projected move, plus 256 extra words per antiparallel walker for
bounded draw rejections. Only the consumed prefix defines the trajectory.
Exhaustion fails the run without writing files. Memory grows with the
requested sweep count. No host check or refill occurs inside the loop.

The runner accepts NVMCCalMode 1, NGrandCanonical 1,
general pairing with 2Sz = -1 or antiparallel pairing with 2Sz = 0,
no Lanczos, optional reweighting (#1110) and NSplitSize 1 or [2](#two-device-gc-physcal-1295).
For nonpositive NDataQtySmp, both C replay and XORWOW validate the model
and restart and produce no measurements (#1189). The CLI skips device
discovery. C 1.5.0 writes only timing files for these runs, which the
resident CLI omits. Positive counts require a representable last index.
The Hamiltonian
may contain Trans, CoulombIntra, CoulombInter, Hund, PairHop, Exchange,
InterAll, NBodyInterAll and AnomalousTerm subject to CPU GC validation.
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

### Two-device GC PhysCal (#1295)

Set `NSplitSize 2` for ordinary indexed GC measurements on two visible
GPUs with the same compute capability. Both devices use the same initial
parameters, seed and walker columns. Keep the walker count unchanged
when comparing with one GPU. Each proposal partitions the projection
planes between devices. The tenferro extension's DeviceExchange exchanges
the complex old and proposed Pfaffians in plane order before each device
computes the weighted overlaps, symmetry zeros and acceptance decision.
A single plane is evaluated locally by each device without an exchange.
Each device budgets an extra 32 bytes per walker per plane when splitting
multiple planes.

Following [C 1.5.0 MPI grouping](../../tests/fixtures/gc_822/GROUPED.md),
the measurement ranges partition the whole bin in sweep and walker order.
Each device evaluates all planes for its assigned samples. The host adds
the observable numerators and total weights before dividing, including
when one device has no saved rows. Both chains continue across bins.
[Dense GC SR](#two-device-dense-gc-sr-1301) also supports two GPUs. The stabilized GC runner uses
its own [chain grouping](gpu-gc-stabilized.md#multiple-chains-1075).

For the two RTX 3060 measurements copy `tests/fixtures/gc_811` and
`tests/fixtures/gc_822` together. In `gc_822/projected/modpara.def`
set NDataQtySmp to 2 and append `reweight 1`. Run the following from
`gc_822/projected` for NSplitSize 1 and 2 with fresh output directories.

```sh
export CUDA_VISIBLE_DEVICES=0,1 MVMC_GPU_SPLIT_METRICS=1
mvmc-cuda resident-physcal namelist.def ../../gc_811/general/initial.def replay --gc-c-replay
mvmc-cuda resident-physcal namelist.def ../../gc_811/general/initial.def walkers --walkers 8
```

The largest absolute differences in numeric file fields between one
and two devices were below 8.89 × 10⁻¹⁶ for SFMT and 7.11 × 10⁻¹⁵
for XORWOW. Per-device counts in the second bin include staged proposal
transfers, the restart check and terminal totals. Each run used four
synchronizations per device.

| Stream | Upload calls | Upload bytes | Download calls | Download bytes |
| --- | ---: | ---: | ---: | ---: |
| SFMT | 260 | 16,640 | 262 | 17,340 |
| XORWOW | 36 | 18,432 | 38 | 19,132 |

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

### Antiparallel and spin-projected chains

The #811 AP and spin-one cases exercise all six tables including NBodyG,
anomalous pairs, spin-changing factors and products that return to the
original configuration. The S=1 case uses 16 integration planes. Both
match all 64 active label lists and occupation masks. AP consumes 1,269
SFMT draws. S=1 consumes 1,552. The [sparse AP case](../../tests/fixtures/gc_822/ap_retry/README.md)
needs 59 initialization attempts and consumes 1,512 draws. Each test checks
the device cursor plus parameter draws and the following 624 SFMT words.
The same-seed XORWOW tests compare every saved label, mask and cursor
between two runs with eight walkers. These diagnostic downloads are
outside the measured public runner. The all-zero table test exercises
retry exhaustion.

| Maximum absolute difference from C | AP | S=1 |
| --- | ---: | ---: |
| Energy, variance and spin | 4.45e-16 | 3.56e-15 |
| Number moments and variance | 0 | 0 |
| OneBodyG | 4.17e-17 | 5.56e-17 |
| Direct TwoBodyG | 1.39e-17 | 3.75e-16 |
| NBodyG | 1.91e-17 | 0 |
| AnomalousG | 5.56e-17 | 2.78e-17 |

### End-to-end measurements

The test-profile timer covers parsing through file output with an open
engine. Each mode runs twice per case in the order shown. Timings include
cache and setup effects. The modes have different RNG streams and warm-up
work. Each C replay uses 9 uploads. Each eight-walker run uses 8 uploads.
There is one result download and two waits (download and raw scope exit).
Counters exclude implicit provider activity. The logical storage column
includes all device buffers including tape, scratch and online sums, and
excludes allocator padding, driver and cuRAND internals.

| Case, 64 samples total | Mode | First ms | Second ms | H2D bytes | D2H bytes | Storage bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| General | C | 158.821 | 19.359 | 9172 | 576 | 11800 |
| General | XORWOW | 12.446 | 6.884 | 3440 | 576 | 41396 |
| Four translations | C | 244.085 | 37.379 | 12504 | 688 | 15356 |
| Four translations | XORWOW | 14.324 | 14.220 | 6772 | 688 | 45736 |
| AP | C | 225.500 | 29.962 | 12908 | 1408 | 17172 |
| AP | XORWOW | 9.890 | 9.876 | 5000 | 1408 | 60460 |
| S=1 | C | 406.121 | 203.421 | 38412 | 1664 | 43180 |
| S=1 | XORWOW | 47.612 | 47.101 | 20344 | 1664 | 123484 |

## One dense SR step

Call [`run_gc_sr_step`](../../gpu/mvmc-gpu-cuda/src/grand_canonical/sr.rs)
with an open CUDA engine, an Opt namelist, initial parameters and a
`GcSampling` selection. It accepts `NSRCG=0`, `NSROptItrStep=1` and
`NSROptItrSmp=1`. It returns the pre-update energy, energy norm squared,
first two particle moments and updated complex parameters in C order.

For eight or more occupied labels the measurement kernel factors each
regular plane once. The signed minor at (i,j) equals
`-Pf(S) * inv(S)[i,j]` for the gathered skew matrix S. Both label
orders feed the original parameter accumulation loop. The factorization,
inverse and residual check cost O(n³) per plane. For a failed solve, a
weak pivot, nonfinite arithmetic or a zero Pfaffian, direct signed
minors preserve nonzero derivatives of singular components. Smaller
planes also use direct minors. This fallback costs O(n⁵).

For width W = 2 × Nsite of at least eight, GC Opt reserves another
16 × W × (W + 1) bytes per walker, shared across quadrature planes and
included in the memory preflight. Ordinary PhysCal needs no extra buffer.
The stacked derivative rows hold real and imaginary parts. The stacked
energy uses the negative imaginary part so the force contracts to
`Re(E O)` as in C. A common orbital normalization would alter relative
sector weights and is omitted.

The Gram and energy contractions use tenferro `dot_general` on device
tensors. If that CUDA provider is unavailable the resident Opt fallback
lowers the same `SrProduct` dimensions to cuBLAS. The device Opt kernels
apply C's inclusive variance cutoff and diagonal stabilization. The
tenferro extension solves with cuSOLVER Cholesky and checks both status
words before the parameter update. No per-configuration download is needed.

The `gc_dense_sr_matches_c` test compares every real and imaginary
parameter component with [mVMC 1.5.0 records](../../tests/fixtures/gc_811/README.md)
and repeats an eight-walker XORWOW run. The table reports the second
XORWOW call, from parsing through the result on an open engine on
`witch` (RTX 3060 device 0, test profile, 64 samples). Each run has 12
uploads, three downloads and seven explicit waits, including the raw Opt
product fallback on this host. Storage counts the derivative and energy
tensors, both contraction results and the derivative index and scale
tables. It excludes sampling storage, solve workspace and provider overhead.

| Case | C replay maximum parameter component error | XORWOW ms | H2D bytes | D2H bytes | SR tensor and table bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| General | 7.64e-16 | 18.031 | 4480 | 676 | 126432 |
| AP | 0 | 19.615 | 4512 | 372 | 52560 |
| S=1 | 4.45e-16 | 82.205 | 31032 | 340 | 57648 |

### Paired cofactor benchmark (#1208)

On witch (Linux x86_64, RTX 3060 device 0, Rust 1.99.1, CUDA crate test
profile), `gc_inverse_cofactors_match_signed_minors` compares complex
skew planes with forced pivot permutations against all explicit signed
minors. It also checks fallback selection for zero and weak pivots.
Run from `gpu/mvmc-gpu-cuda` with
`cargo nextest run --locked --run-ignored all --success-output immediate -E 'test(gc_inverse_cofactors)'`.

| Occupied labels | Signed minors | Shared factors and residual |
| ---: | ---: | ---: |
| 16 | 3.025 ms | 0.090 ms |
| 32 | 36.105 ms | 0.322 ms |

Each entry averages ten warmed launches of one block including the
gather and one final stream wait. Timing excludes transfers, module
compilation, allocation, parameter accumulation and the rest of the SR
step. The [16-site replay](../../tests/fixtures/gc_824/README.md#one-step-optimization-on-general16-1208)
exercises the full step on 64 samples with 12 to 26 occupied labels.
The maximum absolute error over real and imaginary components of 497
updated parameters was 2.054e-15 against serial C 1.5.0. C replay used
13 uploads (66,648 bytes), three downloads (8,020 bytes) and six explicit
waits. Eight XORWOW walkers used 12 uploads (43,636 bytes) with the same
downloads and waits.

## Multi-step dense SR

`mvmc-cuda resident-opt` dispatches `NGrandCanonical=1` inputs to
[`run_gc_opt`](../../gpu/mvmc-gpu-cuda/src/grand_canonical/sr.rs).
For a three-step example, run from the repository root on a CUDA host.

```sh
input=tests/fixtures/gc_811/general
cargo run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --locked --bin mvmc-cuda -- \
  resident-opt "$input/namelist_opt.def" gc-opt --walkers 8 --steps 3
```

With no explicit restart, Opt reads a neighboring `initial.def` if present
and otherwise uses the SFMT initialization. Supply a parameter record
after the output directory to override the default. A missing explicit
record or a malformed record fails. PhysCal still requires its fixed
parameters. Both commands apply InGutzwiller, InJastrow, InSpinJastrow,
InDH2, InDH4 and matching InOrbital, InOrbitalAntiParallel, InOrbitalParallel or
InOrbitalGeneral overrides after loading the record. Override paths are
relative to the namelist. The [C controls](../../tests/fixtures/gc_1201/README.md)
include a zero-amplitude start, two optimizations without a restart and
a restart with explicit overrides. The Rust `run_gc_opt` API accepts the
namelist path and an `InitialDef` selection.

General GC pairing with `2Sz=-1` accepts `OrbitalGeneral` or the combination
of `OrbitalAntiParallel` (alias `Orbital`) and `OrbitalParallel`. The
[split-table replay](../../tests/fixtures/gc_811/README.md#split-orbital-tables-1213)
covers both aliases, the parallel override and stabilized PhysCal. The shared
parser expands the two tables before the resident kernels run.

By default,
one XORWOW walker supplies each requested sample. Fewer walkers must
divide NVMCSample evenly. The interval in proposals must be a positive
multiple of Nsite and warmup must be divisible by the interval.
`--gc-c-replay` selects a single SFMT chain and preserves every unused
word of its uploaded tape. XORWOW uses one persistent generator and
fills a fresh fixed-size slab per update, discarding unused padding.
Its tape capacity stays independent of the number of updates.

Walker rows, operator tables, SR tensors and the generator stay on GPU.
After each solve the host receives the summary, solver status and one
shared parameter vector. It writes the pre-update history and rebuilds
the shared Slater table from the new parameters. Each subsequent step
checks every restored row. Valid rows perform one extra sweep. A row
that becomes a node retries its sector and performs the full warmup.
For finite S > 0 the runner tries the saved count, any explicit
NGCInitNelec, then admissible sectors by distance with lower counts
first. A node without a pair-function change fails the same fingerprint
check as in C. For S = 0 a newly forbidden count falls back to the
configured count or vacuum, with four particles if the translation
weights cancel the vacuum. The CPU output routines also write particle moments
and the final NSROptItrSmp means and deviations of post-update parameters
paired with their pre-update energies.

NDataQtySmp applies only to PhysCal (#1198). In Opt, NSROptItrStep
sets the number of updates and NSROptItrSmp sets the restart window.
C 1.5.0 produced the same one-step history and restart for NDataQtySmp
values -1, 0, 1 and 7 in each gc_811 Opt fixture (general, ap and s1).

The ignored CUDA test `gc_resident_opt_series_matches_c` uses 7 for
C replay, 0 and -1 for repeated XORWOW runs. It compares every
numeric column in the history, particle moments, parameter history and
restart against [C 1.5.0](../../tests/fixtures/gc_822/opt_series/README.md).
It runs three steps with 64 samples per step and a two-record window.
The table gives the range of two measurements of the second eight-walker invocation, including parsing
and output on `witch`, RTX 3060 device 0 in the test profile. SR tensors
and derivative tables retain the one-step sizes above. Tape bytes are
four bytes per word times eight walkers, including startup retries.
RawExec reports 24 uploads, eleven downloads and 21 explicit synchronizations
per invocation. The GPU was shared with other tests during these measurements.

| Case | Maximum absolute C replay error | XORWOW ms | H2D bytes | D2H bytes | Device tape bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| General | 7.11e-15 | 14.628–61.768 | 8784 | 2036 | 27392 |
| AP | 1.34e-15 | 15.909–55.775 | 7792 | 1124 | 37632 |
| S=1 | 3.56e-15 | 92.581–221.733 | 65240 | 1028 | 76672 |

When NVMCWarmUp exceeds one, a four-byte aggregate flag per later
step lets the host skip extra warmup launches if all rows were restored.
The per-row flags and cursors stay on device. The flag array costs
four bytes per walker plus four bytes. Multi-step tape capacity covers
all possible restart sectors. SFMT replay reserves that budget for each
step and advances the existing cursor only on actual draws.

`gc_restore_mixed_rows_follow_c_tape` checks the AP and S=1 active
labels and total draw counts against C after forcing a node beside a
valid walker. Changing full warmup from eight to zero preserves the
valid row and its cursor at every save.
`gc_restore_triplet_uses_nearest_permitted_sector` verifies all saved
labels after an antisymmetric update forbids the saved and requested
particle count. The [reference](../../tests/fixtures/gc_822/s1_restore/README.md)
is a C cold start with the equivalent ordered sectors and tape.

### Two-device dense GC SR (#1301)

Set `NSplitSize 2` and `NSRCG 0` for either GC sampling mode. Use the
[same device selection and proposal exchange](#two-device-gc-physcal-1295)
as PhysCal. The [C 1.5.0 MPI comparisons](../../tests/fixtures/gc_822/GROUPED_OPT.md)
cover one and two ranks, both NStore settings and restarts.

Both devices retain their chains and tapes between updates. On each step
the peer sends its suffix of unscaled derivative and energy columns
(real and imaginary stacks) and any sample weights through DeviceExchange.
A single saved sample belongs to the root and needs no gather. Both
devices budget a full dense workspace and, for a nonempty peer suffix,
a packet with one acknowledgement word and the peer columns.

Only the root computes the global means, applies square-root weights and
forms Gram and energy products with tenferro 0.14. It uses the same
factorization and solve as one GPU. The host combines the two observable
sums and their weights, writes the history and passes the resulting
parameter vector to both Slater updates before the next proposal.
No individual derivative columns are read by host code.

For the RTX 3060 check, copy each of `gc_811/{general,ap,s1}`. In
`modpara_opt.def` set NSROptItrStep 3, NSROptItrSmp 2, NStore 0,
NVMCSample 15 and reweight 1. Set NMPTrans to −4 for general orbitals.
For each split size run `resident-opt namelist_opt.def OUT --walkers 5`
and repeat with a fresh output directory and `OUT/zqp_opt.dat` as input.
Across all three inputs the maximum absolute difference in output fields
between one and two devices was below 2.67e−15 and below 3.11e−15 after
restart. The following counts cover sampling through solve on step 1
(zero based) with `MVMC_GPU_SPLIT_METRICS=1`, excluding setup.

| Input | Device | Upload calls / bytes | Download calls / bytes | Synchronizations |
| --- | --- | ---: | ---: | ---: |
| general | root | 24 / 20332 | 21 / 5816 | 9 |
| general | peer | 21 / 9500 | 19 / 15116 | 5 |
| ap | root | 8 / 6716 | 5 / 392 | 8 |
| ap | peer | 5 / 1204 | 3 / 5132 | 4 |
| s1 | root | 24 / 42148 | 21 / 20840 | 9 |
| s1 | peer | 21 / 37196 | 19 / 25100 | 5 |

## Multiple PhysCal bins

Ordinary GC PhysCal initializes the ensemble once. Each later bin reuses
the device state, fixed projection planes and RNG cursors and takes the
extra sweep from the restored rows. [The C AP fixture](../../tests/fixtures/gc_951/README.md)
checks both indexed outputs and the shared particle table. The regression
also repeats the two-bin run with eight XORWOW walkers. On witch the second
test-profile run took 53.54 ms for C replay and 13.20 ms for XORWOW.
Uploads totaled 22,892 bytes in nine calls and 5,000 bytes in eight calls,
respectively. Both downloaded 2,820 bytes in three calls with five waits.
Stabilized bins use independent indexed seeds as described in [the Lanczos driver](gpu-gc-stabilized.md#indexed-bins).

## Factored Green functions

[TwoBodyGEx](../../tests/fixtures/gc_953/README.md) uses the parser’s
resolved one-body indices. The same measurement kernel stores one local
complex value per one-body row per walker when indirect rows exist.
The indexed conjugate products share the operator loop, without an
extra contraction launch or host transfer. The C comparison uses the
one-body bounds of 1e-13 absolute and 1e-12 relative. On witch the
second test-profile run took 56.88 ms for C replay and 16.62 ms for
eight XORWOW walkers. Uploads totaled 9,332 bytes in nine calls and
3,600 bytes in eight calls. Both downloaded 704 bytes once with two waits.

## Real doublon-holon factors

[DH2 and DH4](../../tests/fixtures/gc_952/README.md) use the canonical
neighbor table packer and device index function for changed occupations
and dense SR derivatives. Integer differences feed the ordered projection
sum. The tenferro SR products and solver are unchanged. For all 64 saved
rows the device occupations match C, and the core counters evaluated on
those occupations match the C projection records. The continuation check
compares the next 624 SFMT words. The existing complex-ratio bounds apply.
The largest optimized parameter difference was 5.58e-15.

On witch in test profile C replay took 57.75 ms for PhysCal and 46.54 ms
for one dense SR step. The runs uploaded 9,408 and 10,832 bytes in nine
and thirteen calls and downloaded 576 and 932 bytes in one and three calls,
respectively. There were two and seven waits.

## Twist with fluctuating occupation

Canonical and grand-canonical runners use a shared spin-orbital and
coordinate table. GC evaluates each row in input order against the saved
occupations, taking the complex exponential before averaging. The four
output columns use the CPU formatter. [Two C spin weightings](../../tests/fixtures/gc_954/README.md)
exercise the angle and magnitude as well as the complex mean, with
1e-13 absolute and 1e-12 relative bounds. On witch the second test-profile
run took 35.92 ms for C replay and 10.70 ms for eight XORWOW walkers.
Uploads were 9,536 bytes in nine calls and 3,804 bytes in eight calls.
Each downloaded 608 bytes in one call and synchronized twice.

### Ordinary GC sample weights (#1110)

For `reweight=1` the sampler keeps the log magnitude in electron-slot
order. Measurement rebuilds in that order for the probability ratio and
uses sorted Fock order for operator signs. The ratio weights energy,
particle and spin moments, Green functions, Twist and direct SR. A failed
factorization, zero measured overlap or nonfinite weight fails the GC bin.
The GC Lanczos restriction on reweighting remains in force.

The eight-walker GC replay on RTX 3060 measured eight uploads (3676 bytes),
two synchronizations and a single result download with either setting.
The weight sum increased the download from 576 to 584 bytes.

### Long resident sweeps (#1209)

The GC sampling scope acquires one tenferro module for startup, proposals,
endpoint evaluation, commit and measurement. Reacquiring endpoint and
commit modules per move retained a pending resource for each acquisition
through the end of the scope. A 1,152-move replay exceeded the default
1,024-record budget. Borrowing functions from the same module keeps
the resource count independent of the move count.

The regression `gc_long_replay_reuses_modules_across_moves` uses
[gc_811/general](../../tests/fixtures/gc_811/README.md) with only
`NVMCInterval` set to 4. To regenerate the two reference rows from the
serial C v1.5.0 build described there, copy the general definition files
to an empty directory and run

```sh
sed -i 's/^NVMCInterval 1$/NVMCInterval 4/' modpara.def
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$VMC" -e namelist.def initial.def
cat output/zvo_out_001.dat zvo_gc.dat
```

On witch, RTX 3060, the 64-sample C replay took one raw scope, nine
uploads (23,008 bytes), one download (576 bytes) and two explicit waits.
