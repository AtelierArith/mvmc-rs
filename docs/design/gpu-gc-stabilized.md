# Resident first-step stabilized grand-canonical Lanczos

[Issue #824](https://github.com/AtelierArith/mvmc-rs/issues/824)
covers the broader stabilized estimator. This driver handles [one or more sites](gpu-resident-physcal.md#wider-stabilized-lattices-1101)
in Expert inputs with NGrandCanonical 1, NVMCCalMode 1, NLanczosMode 1,
NLanczosStep 1 and NLanczosEstimatorMode 1. It requires
positive NSplitSize. The [base seed](gpu-resident-physcal.md#stabilized-seeds-1081)
is shared across indexed bins. The CPU GC validator checks the
operator restrictions, including spin-conserving Hermitian Trans,
diagonal interactions and energy-only measurements. General complex
orbitals and antiparallel orbitals with or without spin projection
use the same driver.

Both CPU and CUDA check Hermiticity twice, first with transfer sums in
input order and again after sorting and compensated summation. The
[duplicate transfer cases](../../tests/fixtures/krylov_1134/README.md)
show why either check alone can accept an invalid input. Both compact
and streamed CUDA evaluation use the validated coefficients.

[Coincident diagonal weights](../../tests/fixtures/krylov_1138/README.md)
share the ordered ClassicDiagonal descriptors with the fixed-sector
estimator. Compact rows use CPU evaluation. Streamed rows accumulate
the occupied terms on the device before multiplying the amplitude.
Exact refinement converts each signed weight to a rational first.

## Integration

Run the command from the repository root with a new output directory.

```sh
p=tests/fixtures/gc_811/ap
mvmc-cuda resident-physcal "$p/namelist_pl.def" "$p/initial.def" out-gc-pl
```

The command writes `zvo_pl_out_001.dat` and `zvo_gc_pl_number_001.dat`
for this case. The stabilized driver uses its own SplitMix streams and rejects
`--walkers`, `--gc-c-replay` and `--green-windows`.


Pass the parsed `mvmc_core::ExpertInput` and restart path to
[`grand_canonical::GcLanczos::from_input`](../../gpu/mvmc-gpu-cuda/src/grand_canonical/lanczos.rs).
Call `run(&mut engine)` with a tenferro CUDA engine. The returned
`GcLanczosReport` supplies the indexed `pl_out` contents via
`format_report()` and the `gc_pl_number` contents in `number_report`.
The number table includes physical coefficients, conditional fixed-fit
number moments, a particle histogram and per-block sums. File placement
is the caller's responsibility.

For L sites, a key packs L up occupations followed by L down occupations.
For L ≤ 10 the compact table has 4^L slots. General pairing uses the even-parity half and
antiparallel pairing visits binomial(2L, L) balanced states before
projection. The host uses the CPU GC Hamiltonian visitor and symmetry
checks to construct ordered sparse rows for these keys. The enumerated
representation grows exponentially, so 11 or more sites use the streamed
evaluator described below. Both paths keep the original occupation mask
in traces and refinement requests.

Three complex phase/log values and three error bounds cost 96 bytes per
key (96 MiB at L=10). The uploaded model includes three doubles per key
for the projection, symmetry flag and row offset, plus a terminal offset,
the sector header, Slater planes and three doubles per nonzero entry.
The host keeps this model across bins. The final particle histogram
has 2L+1 slots, including zero-count odd sectors.

## Calculation

The [Rust power-Lanczos kernel](../../gpu/mvmc-gpu-cuda/device/src/gc/krylov.rs)
uses the shared resident complex Pfaffian elimination. Its optional
log-scale mode normalizes each pivot before multiplying phases. Reversing
the occupied axes accounts for the sign of the negated skew block.
The projection log is applied after the weighted plane sum. Hamiltonian
powers use the same ordered rows as CPU GC. One kernel launch per power
on the tenferro stream orders dependencies across thread blocks.
An ordinary sparse matrix product would lose the per-term logarithmic
scaling and the cancellation error disk. The CPU fit and jackknife
use the shared tenferro eigensolver. Cancellation error bounds
propagate through both powers and the final linear combination. A
structural zero has no associated uncertainty. An unresolved final
proposal fails with a refinement diagnostic, consistent with the
unrefined C build, unless the optional feature below is enabled.

The device uses the canonical driver's SplitMix64 primitive, pilot
scales, log-domain guide, normalized moment products and scaled sum.
GC-specific draws implement even-parity and balanced-sector proposals.
The pilot and coefficient chain share their stream. The final chain
uses its own stream and alternates the selected sector and uniform
draws at bootstrap. All three stages keep their occupation and RNG
state on the device. Up to four sites the entire guide fits in a shared
array. Larger systems evaluate the guide for visited keys. For compact tables, after fitting,
each thread combines the three powers of one key. Its first table slot
and error bound now store local energy, log amplitude and the ambiguity
flag. A resumed chain can reuse this result.

The first tenferro kernel scope returns the coefficient-chain block sums.
The shared `StabilizedFit` uses the CPU tenferro linear algebra path
for the small generalized eigenproblem and jackknife refits. The
second scope uploads the two fitted coefficients and returns only
aggregates, including the effective sample count. The error bounds,
powers and scales stay on the same CUDA engine across this boundary.
There is no per-hop host transfer.

### Pivot phase at the binary64 limit (#1391)

The [shared pivot phase routine](../../gpu/mvmc-gpu-cuda/device/src/pfaffian/scalar.rs)
normalizes each nonzero pivot before updating the Pfaffian phase. If the
components are finite but their norm overflows, it halves both components,
computes the phase at that scale and adds log(2) to the log magnitude.
Ordinary pivots keep the original arithmetic, including tiny magnitudes
below the sampler's additive floor. The operation uses registers in a
running block. The CUDA tensor operations `abs_read` and `log_read` in
tenferro 0.15 require host dispatch. No extra launch, transfer or
synchronization is needed in the factorization.

On RTX 3060, `gc_pl_base` at `649e7ffa` returned zero phase and −∞ log
magnitude at the allowed key 17 (occupied orbitals 0 and 4) in both
[four-site inputs](../../tests/fixtures/gc_811/README.md). The
[tests](../../gpu/mvmc-gpu-cuda/src/grand_canonical/lanczos_scaled_tests.rs)
replace the first Slater coefficient in a temporary restart. For an
occupied pivot z the AP file uses z at fields 16–17 (one-based). The
general file uses z/2 at fields 37–38 because the reversed entry has
the opposite sign. At z = (1.5+1.5i) × 2^1023,
the analytic phase is (1+i)/√2. The CPU log magnitude is
709.8416044112122 before projection. The single doublon adds 0.08 for
AP and zero for general. The canonical test supplies a packed plane to
`stabilized_base` because canonical restart synchronization rescales
the orbital coefficients. It checks zero and nonfinite controls as well.

Run the CPU and CUDA regressions from the repository root.

```sh
cargo nextest run --locked --cargo-profile test-fast -p mvmc-core --lib \
  -E 'test(finite_complex_pivot_keeps_phase_and_log)'
cd gpu/mvmc-gpu-cuda
cargo nextest run --locked --lib --run-ignored all --test-threads 1 \
  --no-fail-fast --retries 0 \
  -E 'test(scaled_phase) | test(gc_restarts_reach_a_finite_pivot)'
```

## Four-site baseline on witch

Use an available GPU and a CUDA toolkit library path. Example from the
repository root on Linux x86_64 with GPU 1 GeForce RTX 3060, Rust 1.99.1,
driver 580.196.07 and tenferro 0.13.0,

```sh
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  cargo nextest run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml \
  --locked --lib --run-ignored all --test-threads 1 --no-fail-fast \
  --retries 0 -E 'test(grand_canonical) | test(stabilized)' --success-output immediate
```

The [C v1.5.0 probes](../../tests/fixtures/gc_824/README.md) cover
the general APBC, antiparallel and S=1 cases in
[gc_811](../../tests/fixtures/gc_811/README.md). Each checks the three
pilot scales, eigenvector, packed S, raw K and H² totals, energy, variance,
diagnostics, coefficients and number tables. The
[projection-range references](../../tests/fixtures/stabilized_range_817/README.md)
add +400 and −400 Gutzwiller coefficients. The 64 coefficient and 64 final
samples per case match the exact occupation keys, SplitMix64 states and
draw counts on both runs. The numerical checks retain the canonical
moment bounds of 2e-12 absolute and 2e-13 relative. The number table
uses 1e-14 for each bound and exact discrete counts. The S=1 input
with hopping separately verifies a refinement-required failure in the default build.

After two diagnostic runs per case, the test-profile timer includes
Expert parsing, restart preparation, sampling, fit and both report
data sets with an open engine. It excludes device discovery, JIT
warmup, diagnostic trace downloads and file writes. These are individual
measurements on a shared GPU. The public runner uses two uploads, two
downloads and four RawExec synchronizations (download and scope exit
for each stage).

| Case | Time (ms) | H2D bytes | D2H bytes | Peak logical device bytes |
| --- | ---: | ---: | ---: | ---: |
| General APBC | 4.490 | 22264 | 3824 | 51144 |
| Antiparallel | 4.335 | 16624 | 3824 | 45504 |
| S=1, 16 spin planes | 4.320 | 24112 | 3824 | 52992 |

Peak storage includes the fixed model, 24,576 bytes for three scaled
powers and their error bounds, 512 bytes for the energy series,
752 bytes for aggregate statistics and 3,072 bytes for block matrices.
It excludes allocator padding and driver internals. Diagnostic traces
add 3,072 bytes in tests only. Compute Sanitizer memcheck and racecheck
reported zero errors and zero hazards for the two GC Lanczos CUDA tests.

## Optional exact decisions

Enable `--features gc-refinement` in the standalone CUDA workspace to use
the CPU exact rational and interval evaluator. This is separate from
ordinary GC VMC. The tenferro block fit and physical coefficient scaling
are shared. Tenferro has no exact rational Pfaffian or interval acceptance
test. The device keeps the RNG, pending step, current log amplitude, energy
and running statistics across a suspension. On resumption it commits or
rejects the saved proposal before the next draw. The resume arguments
carry the decision and, for acceptance, the refined amplitude and energy.

[The C 1.5.0 probe](../../tests/fixtures/gc_824/README.md#exact-final-chain-decisions)
checks all 24 requests for the four-site spin-one case with hopping. This includes
three exact nodes, one vacuum and two full shells. The GPU and C reject
all 24 and agree on every original uniform and both sampled streams.
Separate unit checks exercise the uppermost 53-bit uniform, zero draw,
exact-node rejection and the 65,536-bit rational resource limit.

On witch the four-site test-profile run with an open engine took 6.97 s including
first module load. Two uploads totaled 32,224 bytes. The result path
downloaded 5,344 bytes in 27 calls with 29 synchronization points. The
ordinary 3,824-byte result path needs no extra waits. A suspension adds
one extra report (752 bytes at four sites) per affected bin plus a 32-byte read per
decision. All later requests in the same bin read only the two keys,
original draw and status. Diagnostic traces are excluded from these totals.
The refinement count is available as `GcLanczosReport::refinements`.

## Indexed bins

For positive NDataQtySmp both stabilized drivers require a representable
final file index. Use `run_bins` to receive one completed report at a time.
The single-report `run` checks that exactly one bin was requested.
For zero or negative counts (#1184), the bin iterator is empty. The CLI
validates the restart and model, then returns without opening a device or
writing indexed reports. This follows the loop in C v1.5.0 vmcmain.c
(line 1528). Empty directories and timing files are outside this check.
The CLI prepares the host model once. Every bin rebuilds its device tables,
runs the pilot and both chains, and performs its own tenferro fit.
The CPU and GPU use the same seed function for the output index and
operator domain. Only completed bins produce reports. A failure stops the
run and identifies its index. See the [second-bin C comparisons](../../tests/fixtures/stabilized_967/README.md).

## Variable-size checks on witch (#983)

The [C v1.5.0 fixtures](../../tests/fixtures/gc_824/README.md#two-to-ten-sites-983)
cover two- and five-site general orbitals, six- and ten-site antiparallel
orbitals and six-site S=1 projection. Each case replays 64 coefficient
samples and 64 final samples twice. Check every occupation word,
SplitMix state and draw count exactly, with the same numerical bounds as
above for moments, coefficients and reports. The ten-site case reaches
key 1,034,742. Its short C run estimates a negative variance
(−2.55 with standard error 2.84). Retain this result for deterministic
comparison only. It does not establish statistical convergence.

The default test-profile run on RTX 3060 device 0 measured one call per
case, from parsing through report construction with an open engine.
The first two-site case includes module loading. The other cases reuse
the loaded module. Each used two uploads, two downloads and four
synchronizations. The times exclude diagnostic replay and file output.

| Case | Host preparation (ms) | Total (ms) | H2D bytes | D2H bytes |
| --- | ---: | ---: | ---: | ---: |
| General 2 | 0.53 | 87.20 | 1,008 | 3,792 |
| General 5 | 0.67 | 7.22 | 47,976 | 3,840 |
| Antiparallel 6 | 1.04 | 8.78 | 143,728 | 3,856 |
| S=1, 6 sites | 0.92 | 11.56 | 154,336 | 3,856 |
| Antiparallel 10 | 181.44 | 299.61 | 34,059,184 | 3,920 |

The separate S=1 six-site hopping input requires `gc-refinement`.
On device 1, its seven exact decisions matched the C MPFR requests,
including trial keys above 255. The run took 251.85 ms with an open
engine after preparation. It used two uploads (178,528 bytes),
ten downloads (4,864 bytes) and 12 synchronizations. Without the feature
both this case and the four-site hopping case stop at the unresolved
cancellation. Run the following from the CUDA crate for both builds.

```sh
cargo nextest run --locked --run-ignored all --no-capture -E 'test(stabilized_gc)'
cargo nextest run --locked --features gc-refinement --run-ignored all --no-capture -E 'test(stabilized_gc)'
```

## Streamed powers on 11 or more sites (#989, #1057)

One CUDA block follows the chain through the ordered Hamiltonian rows needed for
Ψ, HΨ and H²Ψ. The [bounded C evaluator](../../tests/fixtures/krylov_1140/README.md)
compares unsigned occupation words in ascending word index. For a valid
hop, subtract the removed bit and add the inserted bit in their respective
words. Every candidate starts from the same source, so sorting by those
signed changes once on the host gives the destination order for any
source mask. CUDA applies occupancy tests, fermion signs, projection
and diagonal terms on demand. The diagonal retains its place in the row.
The same resident Pfaffian and cancellation bounds serve both drivers.

The device saves three phase/log triples per coefficient sample, plus one
eight-byte scratch slot per sample for row indices and later the energy
series. It recomputes fitted amplitudes in the final chain. No allocation
scales with the 4^L joint masks. A record holds two
one-based labels and a complex coefficient. CUDA removes the source
and counts occupied orbitals below both endpoints across all words
before inserting the target. An explicit initialization flag allows
every even mask, including a fully occupied 512-site configuration.
At 17–24 sites the shared Pfaffian matrix and two vectors grow to
(48² + 2 × 48) complex doubles, or 38,400 bytes. Computation grows with
the number of reachable two-hop paths and projection planes. The [16-site C fixtures](../../tests/fixtures/gc_824/README.md#sixteen-site-mobile-inputs-989)
exercise sparse hopping and the high bit of each chain.

On witch, RTX 3060 device 1, the test-profile gc-refinement build with an
open engine and loaded module gave these individual timings for 64 samples
per chain. Total includes input preparation, pilot, shared tenferro fit and
final statistics. Both cases needed two uploads, two downloads and four
synchronizations. Neither requested refinement.

| Orbitals | Prepare (ms) | Total (ms) | Upload (bytes) | Download (bytes) |
|---|---:|---:|---:|---:|
| General 16 | 0.60 | 663.68 | 17,168 | 4,016 |
| Antiparallel 16 | 0.47 | 629.50 | 17,168 | 4,016 |

The same commands above force the streamed evaluator for the small
general, antiparallel and spin-projected fixtures. With refinement enabled,
all 24 four-site and seven six-site checkpoint requests and decisions
matched the C traces. Without it the cancellation cases returned the
expected unresolved-node diagnostic.

## 24-site C comparison (#1057)

The [general](../../tests/fixtures/gc_824/general24/README.md) and
[antiparallel](../../tests/fixtures/gc_824/ap24/README.md) chains occupy bit
47 in both stages and exercise transfers across bits 31 and 32. Two
diagnostic replays check every mask, SplitMix state and draw count against
C 1.5.0. The checks also cover the pilot scales, block moments, energy,
variance and all 49 particle-number bins.

The default test profile on witch (RTX 3060 device 0) produced the following
single-run totals with the engine open, including input preparation through
final statistics. Other CUDA tests and a separate memcheck shared the GPU
during this run. Each measurement used two uploads, two downloads, four
synchronizations and no refinement. Diagnostic replays are excluded.

| Input | Samples per chain | Prepare (ms) | Total (ms) | Uploaded bytes | Downloaded bytes |
|---|---:|---:|---:|---:|---:|
| General 24 | 16 | 1.87 | 3271 | 37,920 | 2,608 |
| Antiparallel 24 | 32 | 0.98 | 6602 | 38,000 | 4,144 |

## Full occupation words (#1061)

At 25–32 sites the occupied matrix can exceed the 48 × 48 shared buffer.
The single sampling warp then uses one complex matrix after the sample
series on the device. This reserves 16 × (2L)² bytes (64 KiB at 32 sites)
for the whole chain. The order can change at every proposal. Neither the
initial particle count nor the largest saved count bounds the workspace.

The [general](../../tests/fixtures/gc_824/general32/README.md) and
[antiparallel](../../tests/fixtures/gc_824/ap32/README.md) references
each exercise bit 63 and orders above 48 in both stages. The general
chain also returns to the shared workspace. All 65 particle bins,
pilot scales, packed moments and reports are checked against C 1.5.0.
Both diagnostic replays compare every occupation and SplitMix64 state
and draw count. The fixtures require no refinement. A separate CUDA
test resumes the final step after rejection and acceptance with masks
0x8000000000000001 and 0xffffffffffffffff, including the full bin at N=64.
The CPU test checks exact acceptance at the highest site for every L.

On witch, RTX 3060 device 1, one default test-profile run with an open
engine gave the following totals including preparation, module loading,
pilot, tenferro fit and final statistics. Diagnostic replays are excluded.
The general case ran first with a new CUDA module. The antiparallel case
reused the compilation cache. Each took two uploads, two downloads and
four synchronizations.

| Input | Samples per chain | Prepare (ms) | Total (ms) | Uploaded bytes | Downloaded bytes |
|---|---:|---:|---:|---:|---:|
| General 32 | 16 | 2.84 | 9307 | 66,664 | 2,736 |
| Antiparallel 32 | 32 | 1.55 | 7020 | 66,792 | 4,272 |

## Multiword GC occupations (#1065)

Above 32 sites the two spin populations share a contiguous array of
W = ceil(2L/64) words. Both stabilized drivers use the same CUDA bit
operations for Pauli exclusions and fermion signs. The GC sampler retains
the conditional draws for projected spin exchange and parity completion.
The largest shared matrix has order 48 through 128 sites, order 40
through 256 sites and order 24 above that. A larger occupied block uses the same device scratch region
as in #1061, sized for all 2L orbitals. At 512 sites this costs 16 MiB per chain.

The saved state at a cancellation includes both complete keys. Extra
word pairs temporarily occupy the first 2(W−1) histogram bins. The
original bins remain on device in the checkpoint and are restored before
sampling resumes. After the initial report, a decision reads 16(W+1)
bytes including the original draw and status. The CUDA resume test
checks both choices, word order, the full histogram bin at N=1024, prior
bin contents and unchanged RNG state and draw count. The CPU exact
evaluator checks word count, unused high bits and total parity.

| C 1.5.0 input | Samples per chain | Prepare (ms) | Total (ms) | Uploaded bytes | Downloaded bytes |
|---|---:|---:|---:|---:|---:|
| [Antiparallel 40](../../tests/fixtures/gc_824/ap40/README.md) | 8 | 2.92 | 14,401 | 103,792 | 2,096 |
| [General 65](../../tests/fixtures/gc_824/general65/README.md) | 8 | 8.91 | 12,414 | 272,336 | 2,496 |
| [Antiparallel 256](../../tests/fixtures/gc_824/ap256/README.md) | 8 | 45.30 | 15,468 | 4,196,800 | 5,552 |

These single test-profile runs on witch (RTX 3060 device 0, tenferro
0.14.0) include preparation through the final statistics with an open
engine. The first two used new modules and shared the GPU with other
tests. The 256-site case reused the module loaded by the resume test.
The inputs differ in filling and number of transfers. Each needed two
uploads, two downloads and four synchronizations without refinement.
Two diagnostic replays per input, excluded from timings, checked all
occupation words, RNG states and draw counts. The pilot, moments,
coefficients, reports and every histogram bin matched the C references
under the original bounds. At 256 sites the sampled electron counts
were 24–30. The highest occupied label was 511 in the coefficient
chain and 506 in the final chain.

## Multiple chains (#1075)

For each bin, `resident-physcal --chains N` runs N rank groups on one device.
The default is one. With `--mpi-ranks R`, the driver uses ceil(R / NSplitSize)
groups, including a partial last group. The [C grouped runs](../../tests/fixtures/gc_824/multichain/README.md)
cover projected sampling and refinement. Each group uses its own SplitMix64 stream, sampling
workspace and particle histogram. The GPU aligns the pilot sums to the maximum log magnitude squared across chains. It adds the rescaled sums in
chain order, then assigns samples to blocks by global chain-major index.
The same kernels reduce pilot scales and fit matrices for the canonical
driver. A block can span two chains. The host fits the reduced matrices
once with tenferro and sends the coefficients back for all final chains.

A separate report row selects the first suspended chain. Only that chain
resumes after exact evaluation. Other checkpoints and completed rows stay
on the device until the final reduction. With more than one occupation
word the request also carries both keys' remaining words.

[Five C 1.5.0 MPI cases](../../tests/fixtures/gc_824/multichain/README.md)
cover both passes, including a three-chain split across jackknife blocks
and two independent refinement streams. Run the following from
`gpu/mvmc-gpu-cuda` with and without `--features gc-refinement`.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 \
  --success-output immediate -E 'test(stabilized_gc_multichain)'
```

Single test-profile runs on witch (RTX 3060) time `run` with an open
engine and prepared input. Module loading can affect the first call.
Diagnostic replay is separate. Only the last row enables exact refinement.

| C case | Chains × samples | Evaluation | Time (ms) | Upload bytes | Download bytes | Synchronizations |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ap | 2 × 32 | table | 22.3 | 16624 | 3824 | 4 |
| general | 2 × 32 | streamed | 265.7 | 2296 | 3824 | 4 |
| s1x3 | 3 × 32 | table | 5.0 | 24112 | 3824 | 4 |
| general65 | 2 × 8 | streamed | 15288 | 272336 | 3264 | 4 |
| refine | 2 × 64 | table | 2396 | 32224 | 6368 | 61 |

## 512-site GC sampling (#1077)

For 257–512 sites, a block uses eight warps for trailing matrix updates.
Even dilute chains can propose occupations near half filling. The two
1,024-entry complex vectors and a 24 × 24 shared matrix use 41 KiB in
total. The general and antiparallel samplers share this kernel. It needs
scaled Pfaffians and cancellation bounds at each endpoint. The fit still
uses tenferro and no inverse is formed during this evaluation.

The [general512 C input](../../tests/fixtures/gc_824/general512/README.md)
has eight diagonal transfer terms. It exercises all 16 words with bit
1023 set in both stages. Two diagnostic replays check the independent
C trace, moments and all 1,025 particle bins. A separate resume test
covers 257 sites with a partial ninth word and 512 sites with a full
sixteenth word.

On witch (RTX 3060, test profile), an open engine took 106.02 s including
363 ms for preparation and excluding diagnostic replay. Another test
shared the GPU during the run. The two uploads totaled 16,781,856 bytes,
the two downloads totaled 9,648 bytes and four synchronizations were
recorded. Reproduce from `gpu/mvmc-gpu-cuda` with the following command.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 \
  --success-output immediate \
  -E 'test(stabilized_gc_multiword_general512) | test(stabilized_gc_full_word_resume)'
```

## One site (#1084)

A projected move requiring two distinct sites returns the current state
immediately. A same-spin exchange still draws the spin before returning.
This preserves the C SplitMix stream without requesting a zero-width draw.
The [C 1.5.0 fixtures](../../tests/fixtures/gc_824/README.md#one-site-cases-1084)
exercise both retained ranks, including a final chain visiting both the
vacuum and the doubly occupied state. Both the compact and streamed evaluators
use the existing tenferro fit.

On an RTX 3060 with a warm kernel cache, one projected 64-sample run took
5.22 ms compact and 15.33 ms streamed including preparation. Each made
two uploads (520 and 608 bytes respectively), two downloads (3,776 bytes
total each) and four synchronizations. These are single-run diagnostics.

## Accepted refinements (#1098)

The [four-site Laplacian case](../../tests/fixtures/gc_824/README.md#accepted-final-chain-refinements-1098)
has a finite amplitude and a vanishing local energy numerator on two
configurations. With gc-refinement enabled, unmodified C accepts all
36 ambiguous proposals. Four change the state. Both CUDA evaluators
match the C probe's current and proposed masks, uniforms and decisions
and the full trace after resumption. Without refinement this input
stops during final sampling.

On witch with RTX 3060 and a warm kernel cache, one run took 15.2 ms
compact and 68.7 ms streamed, excluding input preparation and diagnostic
trace downloads. Each made two uploads (9,208 and 1,552 bytes respectively),
39 downloads totaling 5,728 bytes and 41 synchronizations. The refined
log magnitude and local energy return as kernel arguments. The tenferro
fit stays fixed throughout the final chain.

## Two-device stabilized GC (#1312)

Use `resident-physcal NAMELIST PARAMS OUT --two-gpu --mpi-ranks 5`
with `NSplitSize 2` and two matching visible devices. The example uses
three chains, including the partial last group. Without `--two-gpu`
the grouped replay stays on one device. This applies to compact and
streamed inputs with the same optional `gc-refinement` feature.

Each GPU owns a contiguous range of global chain IDs. The two pilot
ranges are exchanged before the ordered log-scale reduction. The root
gathers the unnormalized moment matrices and performs one tenferro fit.
The peer receives those coefficients for the final stage. Upon completion
or suspension the root gathers the final rows, which include the energy
blocks, particle histograms, number moments, effective sample counts and
checkpoints. If exact refinement is required, the peer also transfers
its energy history workspace once. The root can then resume any suspended
chain in C order. There is no device exchange per proposal. Diagnostic
tests separately transfer trace words. Both GPUs keep full workspace
capacity. With just one chain both GPUs reproduce the pilot and coefficient
trajectory and divide the moment matrices by jackknife block. The root
runs the final chain.

Enable `MVMC_GPU_SPLIT_METRICS=1` and run in `gpu/mvmc-gpu-cuda` with
and without `,gc-refinement` in the feature list.

```sh
cargo nextest run --locked --features two-gpu-tests,gc-refinement --lib \
  --run-ignored all --success-output immediate --test-threads 1 \
  -E 'test(two_gpu_stabilized_gc)'
```

Two RTX 3060 cards ran the four-site AP case with 256 samples per chain,
eight warmup sweeps and two indexed bins. Raw counters per bin without
diagnostic traces or refinement include model uploads and fit transfers.

| Chains | Path | GPU | Uploads (bytes) | Downloads (bytes) | Synchronizations |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | Compact | Root | 3 (18,160) | 3 (3,832) | 5 |
| 1 | Compact | Peer | 2 (16,600) | 1 (1,536) | 2 |
| 2 | Compact | Root | 5 (21,376) | 5 (4,680) | 7 |
| 2 | Compact | Peer | 5 (17,480) | 3 (4,752) | 5 |
| 2 | Streamed | Root | 5 (7,376) | 5 (4,680) | 7 |
| 2 | Streamed | Peer | 5 (3,480) | 3 (4,752) | 5 |
| 3 | Streamed | Root | 5 (12,128) | 5 (4,680) | 7 |
| 3 | Streamed | Peer | 5 (3,480) | 3 (9,504) | 5 |
