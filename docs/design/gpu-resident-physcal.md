# Resident GPU PhysCal

`mvmc_gpu_cuda::physcal::run_gpu_phys_cal_from_namelist` computes fixed-parameter
ensemble means on CUDA, using the Julia GPU initialization and sampling contract.

```rust,ignore
use mvmc_gpu_cuda::physcal::{run_gpu_phys_cal_from_namelist, PhysCalConfig};
let result = run_gpu_phys_cal_from_namelist("namelist.def", PhysCalConfig {
    opt_para: Some("zqp_opt.dat".into()),
    walkers: Some(320),
    nsamples: Some(20),
    warmup: Some(128),
    interval: Some(128),
    seed: Some(79),
    ..Default::default()
})?;
println!("{}", result.energy);
```

The explicit `warmup` and `interval` lengths count proposals per walker.
Omitted settings follow `NVMCSample`, `NDataQtySmp`, `NVMCWarmUp` and
`NVMCInterval`; the last two use the same site-count conversion as Julia GPU.
For ordinary canonical PhysCal, `PhysCalConfig::nsamples` overrides the
file count in either direction. A nonpositive NDataQtySmp or an explicit
zero-window override leaves no measurements (#1199). The CLI checks the
input, parameters, operators and walker count, then exits successfully
without opening a device or creating an output directory. The diagnostic
API `run_gpu_phys_cal_with_diagnostics` returns `Ok(None)` without invoking
callbacks. The aggregate APIs return `no PhysCal windows to average`.

This follows the loop at C 1.5.0 vmcmain.c line 1528. With the
[lanczos2_809 real fixture](../../tests/fixtures/lanczos2_809/real),
ordinary PhysCal and Lanczos orders one and two produced only timing
files at counts -1 and 0. All three produced measurements at count 1.
The resident CLI omits the C timing files.

Each window advances all walkers, measures energy and all requested one-body,
direct two-body and product-side Green functions, then adds the ensemble mean.
The returned arrays follow the shared Rust parser's operator order and are
averaged over windows. With `TwoBodyGEx`, one-body output uses that parser's
C-compatible canonical list (deduplication plus missing constituents), which
can differ from Julia GPU's raw one-body list. Direct/product-side outputs
retain their parsed order. Fixed parameters are loaded before `In*.def` overlays,
so explicit overlays take precedence as in C PhysCal. This input rule is retained
even though Julia GPU currently loads those files in the opposite order.


## Sample reweighting (#1110)

With `reweight=1`, resident Opt and PhysCal support normal orbitals
(including BackFlow) and general orbitals without BackFlow. For each
sample C 1.5.0 stores twice the sum of the log overlap magnitude and
projection log, plus twice the real RBM log weight when present. The
estimator subtracts this saved value from the corresponding log probability
computed with fresh factors and exponentiates the difference.

The device reuses the sampler's factorization scratch. For PhysCal paths
that already refresh the chain, save the old log overlap before committing
the rebuild. This preserves the reset of the acceptance counter. Other
paths leave the live factors untouched. A failed measurement or a nonfinite
weight or energy contributes zero. Direct SR and CG scale both derivative
stacks by the square root of the weight and normalize by the weight sum
across all windows. An empty window contributes zero to the bin. A whole
bin without positive weight fails. Ordinary GC has its own [error and
measurement contract](gpu-grand-canonical.md).

The first Lanczos step on normal orbitals uses weighted support blocks
and mode 2 corrected Green functions. A guide, stabilized estimators, the
second step and FSZ Lanczos have separate restrictions. The mode 2 replay
redistributes the multiplicities of repeated C configurations across
nonuniform weights, retaining the reference moments and Green functions.

On RTX 3060, `resident_reweight_preserves_acceptance_and_rng` ran 12
walkers for 20 windows with interval 16 and seed 79. Each loop recorded
zero uploads and downloads and one synchronization. The first weighted
runs took 82.9 and 184.3 ms for real and complex L16 normal orbitals, and
81.5 and 85.1 ms for real and complex FSZ. The test checks the final
configurations, acceptance counts, rebuild counters and next 16 XORWOW
words against the unweighted run. The fixed-sample test supplies an empty
window, then weights 0, 0.25, 2 and 1.5, and checks energy moments and
SR products against independent CPU evaluations.

## Windows and second moments (#729)

One window contains one configuration from each of W walkers, after `interval`
proposals per walker. The ensemble is initialized and warmed once; successive
windows continue the same walkers. Defaults are W=`NVMCSample` and
K=`NDataQtySmp`, with `interval = NVMCInterval * Nsite` and
`warmup = NVMCWarmUp * NVMCInterval * Nsite`. A window therefore has W samples;
combine consecutive windows into larger bins when comparing with C's bins.
Windows can be correlated and are not independent restarts.

The [resident tape](gpu-resident-opt.md#command-line-optimization) holds
20 bytes per ordinary proposal per walker and is refilled in chunks
of up to 64 MiB or one ensemble hop, whichever is larger. Warmup and
interval each allow up to 2,147,483,647 proposals per walker.

On `witch` (RTX 3060 device 0), `resident_long_warmup_is_bounded` used
32,768 real FSZ walkers, four sites, path 0, 3,300 warmup sweeps and one
measurement window. The 432,537,600 warmup proposals consumed 2,162,688,000
words in 130 chunks through a 66,846,720-byte tape. Warmup and measurement
took 16.95 s with no host transfers and one synchronization. The time
including input preparation, initialization and result collection was 17.36 s.

`PhysCalResult::energy_windows` contains K `EnergyWindow` records with mean
energy (real and imaginary parts) and `energy_second_moment`. The latter is
`mean(|E_loc|²)`, following C 1.4.0 `vmccal.c:200` (`conj(e)*e`) and `:443`
(`e*e` for real energies). Its imaginary part is identically zero. For a
Hermitian Hamiltonian, the variance estimate is
`energy_second_moment - energy² - energy_imag²`. This is the second moment
over walkers, rather than the square of their mean. The overall second moment
is also returned, alongside the existing overall means.

`PhysCalConfig::window_greens = true` additionally returns
`PhysCalResult::green_windows = Some(Vec<GreenWindow>)`; otherwise it is `None`.
Each record has the same parsed operator order and real/imaginary components
as the overall Green arrays. Defaults store only three energy values per window.
Optional Green history costs `8 * K * G * lanes` extra device bytes
(`G = OneBodyG + TwoBodyG + TwoBodyGEx` rows, `lanes=1` real or `2` complex).
Returned host arrays cost `16 * K * G` bytes because both components are
provided, including zero imaginary components for real inputs. The contiguous
download buffer temporarily adds another `8 * K * G * lanes` host bytes during
result decoding. These estimates exclude the existing overall means and small
energy history. All histories share the final output allocation/download with
the overall means. No per-window transfer or stream synchronization is added.

The arithmetic mean of window values agrees with the overall mean within
`8*K*epsilon*max(1, max_window_magnitude)`, including accumulation and host
rounding (`epsilon=f64::EPSILON`). The variance is nonnegative within
`64*W*epsilon*max(1, energy_second_moment)`; a number-operator eigenstate checks
zero variance at a nonzero eigenvalue. Separate L16 real/complex and L128 tests
first check per-configuration energies against CPU C-order kernels using the
existing condition-number bound, then isolate warp-reduction rounding on the
same operator values. Green-history on/off preserves all means and energy
windows. These checks do not replace the independent RNG/tape gates.

The existing CUDA binary exposes an explicit subcommand:

```bash
cargo build --locked --release --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --bin mvmc-cuda
CUDA_VISIBLE_DEVICES=0 gpu/mvmc-gpu-cuda/target/release/mvmc-cuda \
  resident-physcal namelist.def zqp_opt.dat new-output --green-windows
```

### Indexed canonical bins (#1216)

```bash
CUDA_VISIBLE_DEVICES=0 gpu/mvmc-gpu-cuda/target/release/mvmc-cuda \
  resident-physcal namelist.def zqp_opt.dat new-output --c-bins --walkers 4
```

For fixed-particle `NVMCCalMode=1`, ordinary or classical Lanczos, opt in with `--c-bins`
or `mvmc_gpu_cuda::physcal::run_gpu_phys_cal_bins`. The C index range starts at
`NDataIdxStart` and spans `NDataQtySmp` bins. Nonpositive counts validate the
input and parameters without opening CUDA or creating the output directory.
The walker count defaults to `NVMCSample` and must be a positive divisor.
For example, 16 samples and four walkers use four consecutive windows per
bin. A start of 7 and count of 3 produce indices 007, 008 and 009.
The shared C-format writer emits indexed `out`, `var` and requested Green and
Twist files. This mode excludes `--green-windows` and library window overrides.

For binary parameters, use `resident-physcal NAMELIST PARAMS NEW_OUTPUT_DIR --c-bins -b`.
Each bin writes `HEAD_varbin_NNN.dat` in place of `HEAD_var_NNN.dat`.
The other reports keep their text formats. The header contains two native
32-bit integers, `NPara` and 1. Each parameter follows as two native doubles
in real, imaginary order, including zero imaginary parts in real models.
The [real and complex C fixtures](../../tests/fixtures/varbin_1235/README.md)
cover both indexed records. The fixed-particle PhysCal CLI rejects `-b` without
`--c-bins` before sampling. [Ordinary GC](gpu-grand-canonical.md#binary-parameters-1358) takes `-b` directly.

For classical Lanczos (`NLanczosEstimatorMode=0`), each bin gets a separate
support audit and solve. Mode 1 writes `ls_qqqq` and `ls_out`, or
`ls2_moment` and `ls2_out` for the second step. Mode 2 additionally
writes the first-step corrected Green functions. The usual restrictions
on orbitals, update paths and guiding still apply. A strict support stop
keeps the failed bin's support diagnostic. A first-step alpha failure also
keeps the ordinary measurements, any guide diagnostic and empty Lanczos
result files. Processing stops at the failing bin. Earlier results remain
intact. Stabilized estimators have their own indexed runner.

For example, run from the repository root with `mvmc-cuda` on PATH.

```sh
input=tests/fixtures/native_c_physcal_181/hubbard_lanczos1
mvmc-cuda resident-physcal "$input/inputs/namelist.def" "$input/zqp_opt.dat" run --c-bins --walkers 25
```

Here the support reports at indices 007 and 008 each cover 100 samples
across four windows. Without `--c-bins`, the resident interface pools
all requested windows in one Lanczos solve at the starting index.

Warmup runs once. The same resident XORWOW walkers, caches and RNG states
continue across bins. These files match C's bin indexing and sample count.
The trajectories follow the Julia GPU contract, so changing the walker count
can change the measurements. The CPU single-chain SFMT runner remains
available for C-order replay.

The GPU keeps one bin of observable numerators, the second energy moment,
the normalization and both spin moments. Unweighted windows have equal
size. Reweighted windows contribute raw weighted sums, including
`weight * |E|²`, and zero-weight windows contribute zero. Each bin requires
positive total weight. Only the status word and packed aggregates return
to the host per successful bin. The C writer uses the loaded parameters.
With logging enabled, `sampler_drift_gpu.dat` records one summary per
completed bin. Its bin field starts at zero, independently of
`NDataIdxStart`, as in C's `SamplerRepairSetBin`. Component repair adds
the bin ordinal before the eight counters used by the window report.
Normal BackFlow emits a Q and B row per bin. The logging switches and
defaults match the [window interface](gpu-hubbard-lanczos.md#sampling).
Diagnostics are written before the support audit and alpha solve, so a
failure retains the last measured bin's summary. The window interface
keeps its original single summary and optional window histories.

Only bin zero includes warmup. Each subsequent bin clears the eight
component counters in the first 64 bytes of the device history, preserving
per-walker references, minima, cached factors and XORWOW state. BackFlow
summaries reset with the other measurement accumulators. Both logging
paths add 64 bytes to the existing tenferro result download without
additional host transfers or synchronizations.

Tenferro 0.14's CUDA `TensorReduction::reduce_sum_read` and
`reduce_sum_squares_read` accept a tensor and axes. Both produce a new
tensor. Neither directly expresses the fused term-order energy, weighted
complex norm, per-walker factored Green products and error handling in
`physcal_reduce` and `physcal_reduce_c`. The bin path reuses these kernels
on the tenferro stream with the same walker reduction order. For general
orbitals, one extra block accumulates the spin imbalance and its square
from occupations, sharing the two-component reduction used by Twist.
Classical Lanczos reuses the ordered reduction of powers, support blocks,
weights and corrected operator products on that stream. Bin boundaries
reset the packed sums with tenferro's device zero operation. Each bin
transfers its compact moments together with its ordinary observables.
An axis sum cannot express validity filtering and support-block assignment
in accepted sample order.

### Resident window output

The default sampling lengths and seed come from the input. In every
PhysCal mode, `--seed N` overrides RndSeed with a UInt32 value. A negative
RndSeed without an override selects Unix seconds and prints the chosen
seed. See [GC replay](gpu-grand-canonical.md#replaying-a-clock-seed-1196).
`new-output` must not
exist. `energy.dat`, `green_one.dat`, `green_two.dat` and `green_two_ex.dat`
contain one real FP64 mean per line in the parsed order above.
`green_one_imag.dat`, `green_two_imag.dat` and `green_two_ex_imag.dat` contain
the corresponding imaginary means in the same order, including when window
export is disabled. `energy_imag.dat` and
`energy_second_moment.dat` contain the overall imaginary energy and second moment.
`energy_windows.dat` has a header followed by
`window energy_real energy_imag energy_second_moment` (zero-based window indices).
The optional `--green-windows` flag creates `green_one_windows.dat`,
`green_two_windows.dat` and `green_two_ex_windows.dat`, with header and rows
`window operator real imaginary`; operator indices are zero-based within each
parsed list. Without the flag these three history files are not created.

When the Expert input declares nonempty `Twist` operators, resident PhysCal uses the shared [Lattice validation](https://github.com/AtelierArith/mvmc-rs/issues/848). The device evaluates each walker’s phase from its site-spin occupations in definition order and accumulates the complex means across windows. `PhysCalResult::twist` returns these means. The CLI writes `twist.dat` with real, imaginary, magnitude and phase (radians) in Twist index order. Real and complex wavefunctions can both yield complex Twist values. Twist shares the final PhysCal download.

On RTX 3060 with CUDA 12.9.1, the paired test ran 64 walkers and 20 windows in each of the six-site normal and FSZ cases. It omitted the fixture’s unrelated NBodyG entries. Across three warmed pairs, median resident time was 10.189 ms without Twist and 10.307 ms with Twist for normal orbitals. The FSZ medians were 10.223 and 10.340 ms. The whole warmed API medians were 11.616 and 11.721 ms for normal orbitals, and 11.735 and 11.889 ms for FSZ. Each run issued zero transfers in the sampled scope and synchronized once. For the two Twist operators the existing final download grew by 32 bytes, with the same number of transfers.

`sampling.txt` records the resolved seed, walker/window counts, warmup and
interval in proposals, RNG, history flag and second-moment convention.
These documented GPU layouts differ from the CPU runner's full C-format
moment/parameter files. The CPU executable is `mvmc`. Process startup and file
output belong to CLI wall time; the warmed API benchmark excludes both.

The [#729 paired API report](../../benchmark/gpu_physcal_windows_729/README.md)
records L16/L128 timings with Green history off, unchanged transfer and
synchronization counts, and the additional 24 bytes per energy window.

For real and complex orbitals, [projected paths 4–6](gpu-resident-model-support.md#projected-update-paths-46)
are available without local spins or BackFlow. General orbitals allow paths 4 and 5.
Path 6 requires normal orbitals. These paths require `NLanczosMode=0`. Normal and general orbitals also
support `NSplitSize=2` in [indexed bins](#two-device-indexed-bins-1242).

Supported inputs are real normal orbitals, Gutzwiller/Jastrow projections,
operators whose individual pairs conserve spin, `NExUpdatePath` 0, 1 or 2 with optional local spins
(#660, see [GPU-resident Opt](gpu-resident-opt.md)), optional DH2/DH4 factors (#665), optional real or complex normal-orbital RBM factors (#667, #1037), optional OptTrans weights (#674, #1031, fixed at their input values),
`NSplitSize=1`. For the restricted first step see [Hubbard Lanczos](gpu-hubbard-lanczos.md). Complex normal orbitals (#678) follow C's
complex path with Gutzwiller/Jastrow and DH2/DH4 projections, complex QP weights and
coefficients, local spins and exchanges; `PhysCalResult` then reports the imaginary parts
in its `*_imag` fields (zeros for real inputs), and TwoBodyGEx is C's
`G1[idx0] conj(G1[idx1])`. General orbitals / FSZ (#714), real or complex,
follow C's FSZ path with Gutzwiller/Jastrow projections, OptTrans, any `2Sz` and
exchanges. Both support DH2 and DH4 (#1009, #1029), local spins and local spin flips
(`NExUpdatePath=3`, path 2 with `2Sz=-1`). Spin-flip OneBodyG, TwoBodyG and
TwoBodyGEx pairs are measured (C `calgrn_fsz.c`). `NSRCG` is accepted and ignored, as in Julia GPU
PhysCal (`ext/cuda_runners.jl:27`), because PhysCal never runs SR. Unsupported modes fail explicitly,
before any device allocation; see the
[support matrix](gpu-resident-model-support.md) (#572).
The ordinary CPU/CLI PhysCal retains its existing contract; the legacy
single-SFMT CUDA path was removed in #643. The new public API is selected by `benchmark_gpu.sh`.

The model and initialization are shared with resident GPU Opt; PhysCal omits
the sparse derivative basis and SR matrix/solver storage. Julia PhysCal uses
immediate inverse updates, whereas Opt opts into delayed updates. That
distinction is preserved. One ensemble owns its cuRAND XORWOW generator,
configurations, inverse/Pfaffian caches and observable accumulators on device.
No complete host optimizer state is constructed for a walker. Sampling and
measurement run in one stream scope without explicit intermediate uploads,
downloads or host decisions. Setup downloads initialization status, and the
final result downloads one status word and the observable means.

Numerical authority for this explicit GPU path is Julia-mVMC
`611031147f1bad9704c55084f6817feeba481b13`, with the pinned GPU manifest and
Juliaup `+1.13`. CPU/C-order execution remains C-authoritative. See the
[independent fixture provenance](../../gpu/mvmc-gpu-cuda/tests/fixtures/physcal_julia.md)
for numerical bounds, exact RNG/discrete checks and optional regeneration.
Transfer counters cover explicit raw-execution operations; they do not count
every operation inside native CUDA libraries. The benchmark report records the
full warmed API boundary, which includes Rust's internal state teardown.

## Two-device indexed bins (#1242)

Set `NSplitSize=2` in modpara and run
`CUDA_VISIBLE_DEVICES=0,1 mvmc-cuda resident-physcal namelist.def zqp_opt.dat output --c-bins`.
Use two distinct devices of the same compute capability. This path requires
real or complex normal or general orbitals, fixed particle number, at least one projection
plane and at least two walkers dividing `NVMCSample`. Use paths 0–2 or 4–6 for normal orbitals and 0–5 for general orbitals with
no sampler repair. With local spins, use path 1 or 2, or path 3 for KondoGC. If
`NLocalSpin = 2*Ne`, only path 2 is valid. Path 1 excludes local sites
from hopping. Exchanges on paths 1 and 2 preserve local single occupancy.
Path 2 supports the default exchange rule or exchange-only `InUpdateWeight`
(#1256). Real RBM requires path 0 or 1. For [projected paths 4–6](gpu-resident-model-support.md#projected-update-paths-46),
use no local spins, BackFlow or RBM. The two ranks share the same packet
width and retry rules as [two-device Opt](gpu-resident-opt.md#projected-proposals-on-two-devices-1260).
Real DH2 and DH4 factors (#1252) and real RBM factors (#1253) can be
combined with signed OptTrans (#1250). Each measurement uses the cached RBM
fields of the corresponding live walkers. The normalized restart weights stay
fixed on both samplers and both observation states. A contiguous split
may cut through an OptTrans sector. Each owned plane uses its full signed
weight before the common overlap is reduced. For direct Opt see [two-device optimization](gpu-resident-opt.md#two-device-direct-opt-1244).

With `Lattice` and `Twist` (#1262), each measurement shard evaluates the
complex phase on its own walkers. For unweighted inputs the bin writer combines the real and
imaginary means in proportion to the number of walkers on each device.
It computes magnitude and phase after combining the two means and writes
`zvo_twist_001.dat`, `zvo_twist_002.dat` and so on for the default prefix.
Direct Opt accepts the same input and leaves the observables to PhysCal.

On two RTX 3060 cards, the four-site `guide_809` input with `NLanczosMode 0`,
no guide epsilon, 33 walkers, `NVMCSample 99`, `NVMCWarmUp 2` and two bins
used a four-site chain with coordinates 0 through 3. Operator 0 used
1/16 along x for down spins and operator 1 used −1/32 for up spins,
with all other coefficients zero. With `MVMC_GPU_SPLIT_METRICS=1`
and `--walkers 33 --c-bins -b`, the second bin downloaded 6,412 bytes
per device compared with 6,380 without Twist. Both runs used 12 uploads,
14 downloads and four stream synchronizations per GPU. The largest
absolute difference from the single-device run over both bins and all
four columns was 2.23 × 10⁻¹⁶.

With `reweight 1` (#1263), each device saves its assigned walkers' sampled
log overlaps before any live refresh. The measurement state recomputes
the overlap on all planes. Each rank accumulates weighted numerators for
energy, moments, Green functions and Twist alongside the sum of weights.
The root adds both sets of sums and divides once after the last window.
A range or window with zero weight contributes zero. A whole bin without
positive weight fails. With the four-site Twist input above and the
[weighted Opt restart](gpu-resident-opt.md#reweighting-on-two-devices-1263),
the second bin still used 12 uploads and 14 downloads per GPU (6,336 and
6,412 bytes respectively), with four stream synchronizations.

Each device initializes the full chain with the same XORWOW seed and fills
the same proposal tape. On each hop each device computes its own contiguous
plane range. Both devices sum the exchanged candidates in original plane
order before applying the same decision. A zero partial sum is allowed.
Periodic and singularity recovery rebuilds refresh both full replicas.
For measurement each device refactors every plane for its own range of
saved configurations. For unweighted inputs the writer combines means
weighted by range length.

Set `MVMC_GPU_SPLIT_METRICS=1` to print raw transfer and synchronization
counts per device and bin. The exchange uses tenferro 0.14 device buffers
and streams. Its cross-device copy API would acquire both active runtime
locks and allocate a new tensor. The extension instead stages contiguous
ranges through portable pinned memory. For W walkers and Q planes, each
hop across both ranks transfers 8WQ bytes in each direction for real orbitals
and 16WQ for complex orbitals. Each rank
uses two event waits and two host submission handshakes per hop. The host
never evaluates acceptance. Each active link drains once at bin end before
releasing staging memory. Full replicas and a separate measurement state
increase memory use. Throughput depends on link latency and compute cost.

On two RTX 3060 cards with the corrected four-electron input from #809
(`NLanczosMode=0`, 17 walkers, four planes, two bins, `--c-bins -b`), the
following explicit raw calls include both sampling and measurement per GPU.

| Bin | Hops | Upload calls / bytes | Download calls / bytes | Event waits | Stream synchronizations |
| --- | ---: | ---: | ---: | ---: | ---: |
| With warmup | 132 | 132 / 35,904 | 134 / 36,164 | 264 | 4 |
| Following | 4 | 4 / 1,088 | 6 / 1,348 | 8 | 4 |

The extra two downloads return status and packed measurements (260 bytes).
Initial device setup is outside these counts.

### Two-device first Lanczos step (#1281)

For real and complex normal orbitals, `--c-bins` supports `NSplitSize 2` with
`NLanczosMode 1` or `2`, `NLanczosStep 1`, `NLanczosEstimatorMode 0`,
optional reweighting or guide sampling as described below. Use the ordinary two-device
requirements above. C restricts sampler repair to a single split.
General orbitals and BackFlow support mode 1 as described below. See also
[second-step hopping](#two-device-second-step-hopping-1294).

Both devices refresh the live sampler at the measurement boundary.
Each observation shard computes H and H² on all projection planes for
its walkers. The fused CUDA reduction indexes support blocks using
`window * walkers + first_walker + local_index` in the full ensemble.
The root combines ordinary means in proportion to the walker counts and
adds the 16 raw QQQQ entries and the M02 and M11 block sums directly.
The shared bin writer performs one support check and one fit. A strict
support failure writes only the diagnostic. A singular fit preserves the
ordinary output and empty Lanczos files and stops before the next bin.

To reproduce the RTX 3060 check, copy `tests/fixtures/guide_809` and
set `DLanczosGuideEps 0`, `NVMCSample 99`, `NDataQtySmp 2`. Run with
`NSplitSize 1` and `2` in turn using fresh output directories.

```sh
CUDA_VISIBLE_DEVICES=0,1 MVMC_GPU_SPLIT_METRICS=1 mvmc-cuda resident-physcal \
  namelist.def zqp_opt.dat out --walkers 33 --c-bins --seed 79
```

The largest absolute differences over both bins were 1.14 × 10⁻¹³ for
QQQQ and 2.05 × 10⁻¹⁴ for the three fitted output fields, rounded up.
After warmup each device used 12 uploads (6,336 bytes), 14 downloads
(6,764 bytes) and four synchronizations per bin. The existing tenferro
exchange sends the proposal planes. Only the terminal download carries
the extra 48 doubles per device for Lanczos.

#### Complex normal orbitals (#1283)

The same global block index selects the imaginary M02 sums. These use
the imaginary part of H² before conjugation. The peer transfers the
total and 16 block entries in the terminal download. The existing
tenferro exchange and fused reduction need no additional synchronization.

For the complex CLI check use `guide_809/complex` with its sibling inputs,
`TransSym ../qptransidx.def`, `NMPTrans 4`, `NLanczosMode 1` and
`NLanczosSupportMode 1`. Use the same two 99-sample bins and seed as
above. Both runs reported an inconclusive second bin in experimental
mode. The largest absolute differences were 7.11 × 10⁻¹⁵ for QQQQ,
4.89 × 10⁻¹⁵ for finite support fields and 5.56 × 10⁻¹⁶ for fitted
output. Each device used 12 uploads (12,672 bytes), 14 downloads
(13,676 bytes) and four synchronizations in the second bin.

#### Corrected Green functions (#1284)

With `NLanczosMode 2` each shard reuses the existing H² tile to compute
H G. It returns four unnormalized Q G Q terms per requested observable
in the same terminal download. The bin writer computes one alpha for
all walkers before evaluating the corrected Green functions. The CPU
endpoint tests check the right-to-left application of both hops and the
different conjugation conventions for direct and factored two-body terms.

The Rust result `mvmc_gpu_cuda::physcal::CorrectedGreen` stores `one`,
`two` and `factored` as `Vec<Complex64>` in operator order (#1420).
Read `.re` and `.im` on each entry. These fields replace the split
`Vec<f64>` pairs and the allocating `complex_values()` method. The
`complex` flag still selects the C report format. Real runs write
`0.0` in the imaginary column. Ordinary Green results are unchanged.

The host borrows interleaved complex sums with a tenferro 0.15.1 view.
It multiplies each component by the same reciprocal weight and retains
the three result vectors returned by the CPU correction. For N total
entries the writer now borrows 16N bytes of result data, saving a second
16N-byte copy during reporting. Removing the split also avoids allocating
16N bytes during correction. For the [complex C fixture](../../tests/fixtures/guide_809/complex/expected)
with 9 one-body, 11 direct and 7 factored terms, each saving is 432
bytes. These counts exclude vector metadata, allocator padding and the
unchanged temporary Q G Q blocks.

Repeat the complex check above with `NLanczosMode 2`. The largest
absolute difference across the three corrected Green files and both
bins was below 1.12 × 10⁻¹⁶. In bin two each GPU downloaded 15,404 bytes.
The 27 complex observables accounted for the additional 1,728 bytes.
Upload bytes, call counts and synchronization counts stayed the same.

#### Reweighted Lanczos bins (#1287)

Set `reweight 1` for either mode above. Each device saves the sampler
log overlap before refreshing the live and observation matrices. A row
with zero weight occupies no position in the support blocks. For example,
a window with two valid walkers on rank zero and three on rank one advances
the next window's first ordinal by five, even if both ranks filtered rows.

At the end of a bin the tenferro exchange endpoint is rebound to a pair
of count arrays. Each device sends one 32-bit valid count per window.
Both then know the global count and the position of each local range
among valid samples. Each GPU reduces its resident rows into the same
block layout. The root adds the resulting block weights, M02, M11,
weight sums, QQQQ and any Q G Q terms before running the support audit
and fit. Either rank can have zero valid rows. The filter tests use
17 walkers and seven windows, including a completely empty window and
cases where every row on one device underflows.

Repeat the real mode 1 and complex mode 2 CLI checks above with
`reweight 1`. For 33 walkers and three windows, each device added a
12-byte transfer in each direction, 216 bytes of support metadata in
the terminal download and one synchronization. The second bin used
13 uploads, 15 downloads and five synchronizations per GPU. The largest
absolute differences from one GPU were below 1.14 × 10⁻¹³ for QQQQ,
2.14 × 10⁻¹⁴ for fitted output and 1.12 × 10⁻¹⁶ for corrected Greens.
Both complex runs reported inconclusive support for the second bin.

#### Guided first step (#1289)

For real normal orbitals in mode 1, set `DLanczosGuideEps` to a positive
value and leave `reweight` off. As in C, this excludes RBM and BackFlow.
The consumer evaluates the guide floor after the two devices exchange
all candidate planes. This permits a move through an exact cancellation
of nonzero signed contributions. A configuration at such a node carries
zero measurement weight. Both measurement shards copy their sampled log
overlaps before the live refresh. The same valid-count exchange as in
reweighted bins gives the support blocks. The root sums the guide counts
and weight moments and takes the minimum weight and maximum cancellation
ratio across both ranges.

Repeat the real 33-walker check above using `DLanczosGuideEps 0.125` and
`NLanczosSupportMode 1`. Both runs counted 28 and 24 guided rows in
the two bins, respectively. The largest absolute differences were below
1.43 × 10⁻¹⁴ in the guide diagnostics and 4.09 × 10⁻¹⁴ in the fitted
results. Each device used 13 uploads (6,348 bytes), 15 downloads
(6,992 bytes) and five synchronizations in the second bin.

#### General-orbital Lanczos (#1291)

Use classical mode 1 and path 0 with [the FSZ restrictions](gpu-hubbard-lanczos.md#fsz-numerical-rejection-1006).
Fixed and free spin sectors support real and complex inputs. The free
sector permits spin-changing Transfer. Reweighting, guide sampling,
OptTrans, RBM and Twist are excluded here. See below for BackFlow.

The existing tenferro device exchange supplies valid row counts for
support blocks. The host combines checked and rejected counts across
devices before applying the 1% limit. A device with no surviving rows
can contribute to a valid bin. The first three diagnostics retain their
causes in global window and walker order, including uneven splits.

On two RTX 3060s, compare the four fixed/free and real/complex combinations
in [fsz_lanczos_809](../../tests/fixtures/fsz_lanczos_809) using the complex
orbital file for the additional complex fixed case. Set NMPTrans to −2
with identity and a one-site translation (weights 1 and 0.375, negative
wrap sign), NVMCSample to 99, NDataQtySmp to 2 and NLanczosSupportMode
to 1. Run resident-physcal with `--walkers 33 --c-bins --seed 79` for
NSplitSize 1 and 2. The largest absolute differences in finite QQQQ,
support and fitted fields were below 5.69 × 10⁻¹⁴, 1.07 × 10⁻¹⁴ and
5.78 × 10⁻¹⁵ respectively. Both runs flagged the second real fixed bin
as biased-diagnostic-only (M02 ≈ 7.679, M11 ≈ 1.876). Its fit is
unreliable. All other bins passed the experimental support check.

In bin two each device issued 13 uploads, 15 downloads and five
synchronizations. Upload/download bytes were 3,180/3,920 for real
and 6,348/7,328 for complex inputs.

#### First-step BackFlow (#1293)

Use [BackFlow on two devices](#backflow-on-two-devices-1275) with
classical mode 1 and diagonal and Transfer terms. General orbitals
require path 0 and unit weights. Normal orbitals permit reweighting.
Measurement then refactors detached configurations and leaves the live
log amplitudes and acceptance counters intact. Drift logging requires a
single split. Both orbital families pool numerical exclusions over the
whole bin, using the existing tenferro exchange of valid counts per
window to assign global support blocks.

For the two RTX 3060 comparison, use the four `*_ls.def` inputs in
[backflow_dh_1117](../../tests/fixtures/backflow_dh_1117) and their matching
parameter files. Apply the signed two-plane projection, sample count,
bin count, support mode and command options from [#1291](#general-orbital-lanczos-1291).
For both orbital families use the signed `rangebf_ap.def` from
`backflow_805/inputs`. Repeat both normal cases with `reweight 1`.

Across six cases the maximum absolute differences between one and two
devices were below 3.98 × 10⁻¹³ in QQQQ, 4.98 × 10⁻¹⁴ in finite support
fields and 8.44 × 10⁻¹⁵ in the fits. Both runs reported inconclusive
support for the second real general bin. Its fit is diagnostic only.
The other eleven bins passed the experimental check. In the second bin
each device used 13 uploads (6,348 bytes), 15 downloads (7,328 bytes)
and five synchronizations in all cases.

### Single-plane PhysCal (#1298)

With NQPFull 1 each GPU evaluates the same single plane with the ordinary
sampler. Both consume the same sequence of proposals. This removes all
per-hop transfers without duplicating terms in the wave function. The
two GPUs still measure disjoint walker ranges. In the classical second
step they exchange one FP64 energy sum each per bin before centering.
This includes [pure-spin exchange on path 2](gpu-hubbard-lanczos.md#second-step-exchange-1024).
The [single-plane direct Opt driver](gpu-resident-opt.md#single-plane-direct-opt-1302) uses the same sampler.

The [C MPI comparison](../../tests/fixtures/lanczos2_809/GROUPED.md)
covers the empty projection rank. GPU tests replay the 512 saved C rows
for each spin case across 64 windows and check the strict stop for real
exchange. Ordinary tests check CPU proposals, supplied and generated
tapes, two bins and continued random streams on uneven walker ranges.

For the RTX 3060 comparison copy the real, complex, spin and spin_complex
cases from [lanczos2_809](../../tests/fixtures/lanczos2_809). Set
NVMCSample to 99 and NDataQtySmp to 2. For real and complex use
NLanczosMode 0, NLanczosStep 1 and reweight 1. Keep the spin cases at
step 2 with experimental support. Compare NSplitSize 1 and 2 using
`resident-physcal namelist.def zqp_opt.dat OUTPUT --walkers 33 --c-bins --seed 79`.
Maximum absolute differences were below 1.78 × 10⁻¹⁵ in ordinary output,
1.16 × 10⁻¹⁴ in the centered matrix and 7.04 × 10⁻¹⁴ in solver output.
The second real spin bin reported a support mismatch on both runs.
Its fit is diagnostic only. The other three spin bins passed.

Per device in the second bin, all proposal exchange counts were zero.
The following totals include the bin reduction and result download.

| Case | Upload calls / bytes | Download calls / bytes | Synchronizations |
| --- | ---: | ---: | ---: |
| Real | 0 / 0 | 2 / 44 | 3 |
| Complex | 0 / 0 | 2 / 52 | 3 |
| Spin | 1 / 8 | 3 / 1,404 | 4 |
| Complex spin | 1 / 8 | 3 / 1,412 | 4 |

### Two-device second-step hopping (#1294)

For real or complex normal orbitals use `NSplitSize 2` and `--c-bins`
with the [classical second-step hopping controls](gpu-hubbard-lanczos.md#second-step-hopping-1023).
This requires path 0, mode 1, no BackFlow, no guide weights and no reweighting.
For pure-spin exchange use [a single plane](#single-plane-physcal-1298) and path 2.

Each device keeps three complex powers per local sample. At the end of
the bin the existing tenferro device exchange sends one FP64 energy sum
in each direction using the first two moment slots. Both devices compute
the same shift before centering their rows. Each Gram contribution uses
the global sample count. The host retains one shift and adds the Gram
and diagnostic contributions before the shared support check and solve.
The device maps each support block boundary to a local row count by
counting full windows and the portion of the last window owned by the
shard. This preserves the original block membership for uneven splits.

The `two_gpu_lanczos_second` tests replay the 256 saved C configurations
in [projected](../../tests/fixtures/lanczos2_809/projected) across 32
windows. They also compare CPU powers through H³, signed real and
complex projections, generated and supplied proposals, RNG continuation,
multiple bins and the strict support stop.

For the RTX 3060 CLI run use the real and complex cases from
[lanczos2_809](../../tests/fixtures/lanczos2_809). Take the first three
translations of the projected case with weights 1, 0.5 and −0.25.
Set NMPTrans to 3, NVMCSample to 99, NDataQtySmp to 2 and
NLanczosSupportMode to 1. Compare NSplitSize 1 and 2 with
`resident-physcal namelist.def zqp_opt.dat OUTPUT --walkers 33 --c-bins --seed 79`.
Maximum absolute differences were below 2.28 × 10⁻¹³ in the Gram entries,
8.89 × 10⁻¹⁵ in support fields and 4.22 × 10⁻¹⁵ in the solver output.
Both first bins had inconclusive support on one and two devices. Their
fits are diagnostic only. Both second bins passed the experimental check.

Each device used 13 uploads, 15 downloads and five synchronizations in
the second bin, including the additional 8 bytes each way for centering.

| Input | Owned planes | Upload bytes | Download bytes |
| --- | ---: | ---: | ---: |
| Real | 1 | 6,344 | 4,572 |
| Real | 2 | 3,176 | 7,740 |
| Complex | 1 | 12,680 | 7,748 |
| Complex | 2 | 6,344 | 14,084 |

### Complex normal orbitals on two devices (#1267)

For indexed PhysCal each rank sends both FP64 components of every owned
candidate Pfaffian. The consumers apply the complex projection weights in
the original plane order before deciding a move. The sampler updates only
the owned inverses between full rebuilds. The detached measurement states
refactor all planes. Real and imaginary components of the first moment and
the second moment of the energy are reduced separately. The second moment
uses the squared modulus of each sample. See [complex direct Opt](gpu-resident-opt.md#complex-normal-orbitals-on-two-devices-1269)
for the matching optimization driver.

The test `two_gpu_complex_signed_three_windows_both_tapes_and_indexed_bins`
uses three planes, an antiperiodic sign and two unequal walker ranges.
It compares supplied and generated proposals with one GPU and evaluates
overlaps, energy and Green functions with the CPU complex implementation.
It also checks indexed output on repeated runs. The CPU evaluation uses
the sampled configurations, so this does not imply C/SFMT trajectory parity.

To reproduce the CLI measurement on two RTX 3060s, copy
`gpu/mvmc-gpu-cuda/tests/fixtures/complex/hubbard_complex_L16` to a
scratch directory. Set `NMPTrans -2` and `NSPGaussLeg 1`. Generate the
restart before changing the boundary sign.

```sh
export CUDA_VISIBLE_DEVICES=0,1 MVMC_GPU_SPLIT_METRICS=1
mvmc-cuda resident-opt namelist.def opt --seed 79 --walkers 33 --steps 2 --warmup 8 --interval 4
```

In `qptransidx.def` change row `1 0 3 1` to `1 0 3 -1`. Set
`NVMCCalMode 1`, `NVMCSample 99`, `NDataQtySmp 2`. Run with
`NSplitSize 1` and `NSplitSize 2` in turn, using a fresh output
directory for each run. Repeat both with `reweight 1`.

```sh
mvmc-cuda resident-physcal namelist.def opt/zqp_opt.dat out --c-bins --walkers 33 --seed 79
```

The largest absolute difference between one and two devices across
both bins and both weighting modes was below 1.53e-16 in the three Green
files and 2.85e-14 overall. On each GPU the second bin used 48 uploads
(25,344 bytes), 50 downloads (25,764 bytes), 96 event waits and four
stream synchronizations in both weighting modes.

For the warp kernel, use the L128 fixture with `NSPGaussLeg 3`,
`NVMCWarmUp 0`, `NVMCSample 3`, three walkers and seed 79. Generate
the restart with one Opt step, one warmup hop and one interval hop.
Change only the calculation mode and split size for indexed PhysCal.
For six planes and 128 hops the largest absolute Green difference was
below 5.22e-14. The second moment differed by 9.10e-11 at a scale of
1.09e4 (relative difference below 8.4e-15).

### General orbitals on two devices (#1271)

Real and complex FSZ measurements retain the spin-orbital labels
`site + spin * Nsite` in the saved configurations. For free spin
(`2Sz=-1`) an accepted move can change the spin. The indexed reduction
computes the first and second moments of `n_up - n_down` on the device.
Path 3 selects hopping, exchange and local spin flips with probabilities
1/2, 1/4 and 1/4 for the default KondoGC input. Pure spins require path 2.
Projected paths 4 and 5 exclude local spins and RBM and retain the C
retry cap. Path 6 requires normal orbitals. See also
[two-device FSZ optimization](gpu-resident-opt.md#general-orbitals-on-two-devices-1273).

The `two_gpu_fsz` tests compare supplied and generated packets, labels,
acceptance counts, the next XORWOW words and measurements with a single
GPU. CPU replay independently evaluates proposals and sampled rows,
including Green operators, the energy second moment and both spin moments.
Signed complex OptTrans, fixed `2Sz=2` and KondoGC use nine walkers
split into four and five, three windows per bin and two bins.

For the CLI check copy each of `kondo_fsz_kgc`, `kondo_fsz_2sz2`,
`heisenberg_fsz_L16`, `hubbard_fsz_L16` and `hubbard_fsz_complex_L16`
from `gpu/mvmc-gpu-cuda/tests/fixtures/fsz`. From each scratch directory
create a restart on one GPU.

```sh
export CUDA_VISIBLE_DEVICES=0,1 MVMC_GPU_SPLIT_METRICS=1
mvmc-cuda resident-opt namelist.def opt --walkers 33 --steps 2 --warmup 8 --interval 4 --seed 79
```

Set `NVMCCalMode 1`, `NVMCSample 99` and `NDataQtySmp 2`. Run with
`NSplitSize 1` and `NSplitSize 2` using separate output directories.

```sh
mvmc-cuda resident-physcal namelist.def opt/zqp_opt.dat out --c-bins --walkers 33 --seed 79
```

On two RTX 3060s the largest absolute difference was 1.33e-11 or less
for the energy second moment near 84 in the second real Hubbard bin.
The split observer refactors detached configurations while the unweighted
single-device observer uses incremental inverses. Repeating that input
with `reweight 1` on both runs, which refactors both sets of observations,
gave a maximum absolute difference below 2.85e-14 across the indexed files.

In the second bin each GPU used 48 uploads, 50 downloads, 96 event waits
and four stream synchronizations. KondoGC transferred 12,672 bytes up and
12,836 down. Complex Hubbard transferred 25,344 up and 25,796 down.

### BackFlow on two devices (#1275)

Ordinary indexed bins support real and complex BackFlow on both orbital
families. Use one spin-quadrature point.
The existing BackFlow restrictions still apply, including no RBM or
projected moves, reweighting only on normal orbitals and OptTrans only
for a single general-orbital sector. [Split direct Opt](gpu-resident-opt.md#backflow-on-two-devices-1277) supports the same inputs. For Lanczos, see [first-step BackFlow](#first-step-backflow-1293).

BackFlow uses complex device storage for real inputs too. The proposal
kernel gathers the occupation-dependent matrix for each owned plane and
restores the old labels and occupations before the exchange. On acceptance
each device refactors all planes for the new state. Before measurement
each device copies both positions and spin occupations of its walker
range to its local observation state. The occupation copy stays on the
device. It must precede factorization since the BackFlow matrix reads
occupations before the observation kernel computes its counts.

The `two_gpu_backflow` tests use independent CPU replay and a single GPU
for signed normal and FSZ inputs. They also compare repeated indexed files
with DH2 and DH4 for real and complex inputs. The sticky error test injects
a failure before a later window with and without reweighting.

To reproduce on two RTX 3060s, copy the fixture directories below from
`tests/fixtures`, retaining `backflow_fsz_809` next to
`backflow_opttrans_809`. Set `NVMCSample 99` and `NDataQtySmp 2` in
each listed control file. Run each case with `NSplitSize 1` and
`NSplitSize 2`, using a fresh output directory each time.

| Directory | Controls | Namelist | Parameters |
| --- | --- | --- | --- |
| backflow_805/inputs | modpara_ap.def | namelist_ap_complex.def | complex.dat |
| backflow_opttrans_809 | modpara_phys.def | namelist_phys.def | initial.dat |

```sh
export CUDA_VISIBLE_DEVICES=0,1 MVMC_GPU_SPLIT_METRICS=1
mvmc-cuda resident-physcal "$namelist" "$parameters" out --c-bins --walkers 33 --seed 79
```

Repeat the first case with `reweight 1`. Across all three comparisons the
largest absolute Green difference was below 1.12e-16. The largest absolute
difference overall was below 1.37e-12 in the fourth energy output field
near 831 for general orbitals. In the second bin each GPU used 12 uploads,
14 downloads, 24 event waits and four stream synchronizations. The
four-plane normal case transferred 12,672 bytes up and 12,916 down with
either weighting mode. The two-plane general case transferred 6,336 up
and 6,580 down.

### Multiple windows per indexed bin (#1248)

Use `--walkers W` with `--c-bins` or `--c-bins -b`. Each bin contains
`NVMCSample / W` windows. Both ranks warm up once before the first window
of the first bin. After each interval the measurement state refactors every
plane for the rank's local walkers. The live samplers retain their incremental
inverses except at the normal recovery and periodic rebuild points. Spin
projection and SpinJastrow additionally refresh both live samplers at each
window, as in the single-device runner.

The same device buffers accumulate energy, its second moment, spin moments
and Green functions across all windows. A failure in any window remains
visible at the terminal status check. Each device returns a single packed
result per successful bin. The writer weights the accumulated sums by
the two walker counts and divides by the number of windows. For odd W
the second rank owns one additional walker in every window.

To reproduce the memory comparison, copy
`benchmark/cpu_scaling_l128/inputs/phys` to a scratch directory and set
`NSplitSize 2`, `NVMCSample 129` and `NDataQtySmp 2` in modpara.def. Run
from that directory with the CUDA libraries configured.

```sh
export CUDA_VISIBLE_DEVICES=0,1 MVMC_GPU_SPLIT_METRICS=1
for w in 129 43; do
  mvmc-cuda resident-physcal namelist.def zqp_opt.dat "out$w" \
    --seed 79 --walkers "$w" --c-bins
done
```

On Linux with two RTX 3060 cards the largest observed process memory
was the same on each device. Polling `nvidia-smi` with 100 ms sleeps may
miss short peaks. Transfer counts are per device for the second bin,
after warmup. The two layouts have different walker trajectories.

| Walkers × windows | MiB per GPU | Upload calls / bytes | Download calls / bytes | Event waits | Stream synchronizations |
| --- | ---: | ---: | ---: | ---: | ---: |
| 129 × 1 | 928 | 128 / 528,384 | 130 / 536,620 | 256 | 4 |
| 43 × 3 | 406 | 384 / 528,384 | 386 / 536,620 | 768 | 4 |

Run the supplied-tape, bin and partition checks together with
`--features two-gpu-tests --lib --run-ignored all -E 'test(two_gpu_)' --test-threads 1`.

## Two-device partition validation (#1236)

This optional
hardware test checks the two work distributions used by C 1.5.0 on two
physical CUDA devices. It opens a tenferro engine per device and requires
distinct UUIDs and PCI addresses. The command fails on a single GPU.

```sh
CUDA_VISIBLE_DEVICES=0,1 cargo nextest run --locked \
  --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --lib --features two-gpu-tests \
  --run-ignored only -E 'test(two_gpu_physcal_partitions_match_cpu)' --success-output final
```

The test replays the first 17 saved configurations from
`tests/fixtures/guide_809/corrected/four/state.txt` with the matching restart
and ordinary PhysCal (`NLanczosMode=0`). It compares each result with both
the Rust C-order CPU path and a full batch on GPU 0.

* For the sampling overlap (`vmcmake_real.c:90`), both devices receive the
  same ordered labels. Each builds two of the four translation planes.
  The test checks individual Pfaffians and signed weighted partial overlaps
  before adding the two device contributions on the host.
* For measurement (`vmccal.c:261–289`), each device rebuilds all four planes.
  C's partition assigns the first eight configurations to GPU 0 and the
  remaining nine to GPU 1. The test checks exact label order, per-sample
  energy and all three Green families, plus the device means and second
  energy moment for each batch.

The 4×4 Pfaffians and four-term sums use absolute and relative tolerances
of `1e-13` for factorization and addition order. The CPU preflight bounds
the Frobenius condition number below 60 and the full overlap magnitude
above 3. The fresh-inverse error scale `16 × 4 × 60 × ε ≈ 8.5e-13`
motivates `1e-12` absolute and relative bounds for the observables.
The test prints explicit raw-execution transfers and synchronizations
for setup, replay, measurement, and diagnostics. Measurement itself must
use one scope with no host transfers. Each device has its own worker thread and
diagnostics return to the host. Distributed RNG, collective updates,
and concurrent sampling remain outside this test.

## Stabilized Power-Lanczos

Run `mvmc-cuda resident-physcal NAMELIST PARAMS NEW_OUTPUT_DIR` with
`NVMCCalMode=1`, `NLanczosMode=1` and `NLanczosEstimatorMode=1`.
The CLI routes this input to the canonical
[CanonicalLanczos driver](../../gpu/mvmc-gpu-cuda/src/stabilized.rs).
It writes only `<CDataFileHead>_pl_out_NNN.dat` using the shared CPU
formatter. It processes bins in order starting at `NDataIdxStart`.
Green windows are unavailable.

For the ordinary canonical Hamiltonian, CPU and CUDA share the
[C model preparation](../../tests/fixtures/krylov_1133/README.md).
Sort directed transfers by site and spin and normalize the site order of
undirected pairs. Sum duplicate coefficients with compensation in sorted
order, discard zeros and require exact conjugate reverse transfers.
The bounded evaluator merges [coincident diagonal weights](../../tests/fixtures/stabilized_809/README.md)
before amplitude scaling and inserts their sum at the source configuration.
For [mobile hops and spin exchange](../../tests/fixtures/krylov_1142/README.md),
CPU and CUDA compare changes to occupation words starting at word zero.
The first differing unsigned word determines the destination order.
Thus a diagonal contribution can fall between two off-diagonal terms.
Independent Ls operators retain their separate input order.

[Streamed power reuse](../../tests/fixtures/krylov_1142/README.md#reusing-completed-powers-on-rtx-3060-1145)
uses a per-block table cleared at the start of each chain launch. Thread
zero checks all occupation words and the completed degree before reusing
a column. Hash collisions can evict an entry. A miss traverses the same
ordered row. Scaling, coefficients and RNG remain outside the table.
Independent Ls operators bypass the table.

The driver accepts balanced normal orbitals on two or more sites for mobile
electrons or pure spins. Each bin uses one chain
by default. The `--chains N` option combines N chains in a single fit.
Alternatively, `--mpi-ranks R` computes the number of chains from the
[C group layout](../../tests/fixtures/stabilized_809/multichain/README.md)
as ceil(R / NSplitSize). Both options default to one GPU without starting MPI. The
compact and streamed paths use the full set of spin, fixed translation
and OptTrans planes, including antiperiodic signs and complex restart
weights (#1041). The second step for pure spins requires one plane.
Above 20 sites, both mobile and spin chains generate endpoint amplitudes
on demand. At smaller sizes, mobile chains also switch to that path when
one spin population has more than 1,024 possible masks. Independent
operators also stream when the estimated row tables exceed 512 MiB (#1185). Compact spin
chains store one row per balanced up-spin mask. The [24-site mobile](../../tests/fixtures/stabilized_809/mobile24/README.md)
and [20-site spin](../../tests/fixtures/stabilized_809/spin20/README.md)
checks use independent C 1.5.0 chains. Grand-canonical inputs share the
[indexing and memory limits](#wider-stabilized-lattices-1101).
Orders one and two use the physical Hamiltonian. An independent operator
requires order one. The chains use C's
domain-separated generators. See [tested inputs, sampling controls and
timings](../../tests/fixtures/stabilized_809/MOMENTS.md) for details.

### Two-device stabilized canonical Lanczos (#1296)

Use `resident-physcal NAMELIST PARAMS OUT --two-gpu --mpi-ranks 4`
with `NSplitSize 2` and two matching visible devices. This example gives
two chains. A partial final MPI group still counts as one chain. The
flag also accepts an explicit `--chains N` in place of `--mpi-ranks`.
Ordinary canonical and GC modes exclude this flag. See also [two-device stabilized GC](gpu-gc-stabilized.md#two-device-stabilized-gc-1312).

C 1.5.0 [vmcmain.c](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/mVMC/vmcmain.c#L259-L261)
assigns projection ranges within each chain, also for independent
operators (lines 827–828). Here every occupied configuration retains
the full ordered projection sum. This keeps its scale and absolute error
radius recurrence intact. The compact path splits the occupation
table into contiguous ranges, including when there is only one chain.
The peer transfers its completed base rows once per bin. The root forms
the sparse powers and runs the sampler. Both devices hold the full model
and table storage.

With two or more streamed chains each GPU evaluates a
contiguous group with global chain IDs for RNG and block placement.
Both combine the pooled pilot scales before resuming their chains.
The root reduces the block matrices in chain order and applies the CPU
tenferro `StabilizedFit` once for the bin. Both devices receive those
coefficients before the final stage. The root combines the ordered final
rows, including effective samples and independent row counts. No chain
changes device during a bin. The implementation uses tenferro-ext
`DeviceExchange` between stages and keeps all sample data on device
outside diagnostic tests.

With one streamed chain (#1309), both devices replay the full pilot and
Markov chain in lockstep RNG order. They divide whole jackknife blocks
for the coefficient matrices and final energy sums. The root uses its
full series for the effective sample count, and counts independent row
terms once. The two exchanges transfer only the peer’s completed moment
blocks and energy sums with one scalar each in reverse. There is no
per-proposal communication. This duplicates sampling and endpoint
evaluation, so it provides no guaranteed speedup.
For the C mobile65 fixture on two RTX 3060 cards, the peer sent 384
bytes of coefficient moments and 32 bytes of energy sums. It received
eight bytes per exchange. Both GPUs used two event waits per exchange.

Run from `gpu/mvmc-gpu-cuda` with `MVMC_GPU_SPLIT_METRICS=1` and
`cargo nextest run --locked --features two-gpu-tests --lib --run-ignored all -E 'test(two_gpu_stabilized)' --success-output immediate --test-threads 1`.
The [MPI fixtures](../../tests/fixtures/stabilized_809/multichain/README.md)
cover spin exchange, two spin quadrature planes, independent LsTrans,
three chains sharing jackknife blocks and wide streamed occupations.
On two RTX 3060s the 36-key compact case transferred 2,304 bytes from
the peer and eight in reverse per bin. With two streamed chains and
order two, each device sent 296 bytes for pilot pooling. The peer then
sent 6,912 bytes for the moments and 296 for the final report with
eight bytes returned per exchange. Each transfer pair used two event
waits per device. Diagnostic traces add a separate test-only transfer.

### Stabilized seeds (#1081)

For both stabilized ensembles, `--seed N` overrides `RndSeed`. CUDA accepts
unsigned 32-bit values including zero. Without an override, a negative
file value selects the current Unix time in seconds once during setup
(C 1.5.0 readdef.c, line 3913). The CPU and CUDA CLIs print the chosen
base in `remark: Seed = N`. Reuse that value with `--seed N` to replay
the run. The resident library exposes it through `base_seed()`.

Each output index and operator mode derives its own seed from that
base. The SplitMix64 streams mix in the chain index and stage separately.
The CPU MPI root broadcasts the clock value before adding the group
offset for SFMT initialization. Only the shared base enters the stabilized
sampler, so the group index contributes exactly once.

### Stabilized proposal counts (#1089)

C 1.5.0 vmcmain.c computes a sweep as NVMCInterval × Nsite and the
warm-up as NVMCWarmUp × sweep. Both values must fit in an unsigned
64-bit word. Each stabilized CUDA chain counts down the warm-up, then
one sweep per saved sample. This avoids forming the product of the
sample count and sweep length. The total number of saved samples
across chains still has to fit a signed 32-bit device index.

A GC refinement checkpoint keeps the remaining count as raw bits
and the sample index in a separate word. A resumed proposal consumes
the pending decision once, including any measurement due on that step.
This adds eight device bytes per GC chain and no transfers.

### Stabilized final bootstrap (#1097)

After the coefficient fit, the canonical final sampler tries up to
1,024 initial configurations using a separate RNG stream. If none has
finite log density the bin fails before warm-up. No energy series is
available in that case. The compact and streamed kernels propagate the
failure through the effective-sample slot, including across chain
reductions. The [eight-site C inputs](../../tests/fixtures/stabilized_809/sparse8/README.md)
exercise both exhaustion and a successful start on attempt 496.

## Wider stabilized lattices (#1101)

Above 512 sites both streamed drivers compile a kernel for the actual
site count L. They store each occupation in ceil(2L/64) words. A complex
Slater plane takes 8L² doubles, so signed 32-bit indexing bounds L at
16,383 even for one plane. Plane count, device and host memory, and CUDA
kernel resources can impose much lower limits. Each chain also needs up
to 64L² bytes of device scratch. Dilute GC inputs can still propose large
intermediate occupations.

The two shared complex vectors hold up to 1,024 entries each. For higher
occupied orders the destructive Pfaffian evaluation stores them in the
first two eliminated matrix columns. Each trailing update excludes those
columns. This preserves pivot order, phase and log magnitude without
transferring either vector. The CPU fit uses tenferro. These endpoints
do not need the inverse that colmat computes in the CPU sampler rebuild.

On witch (Linux x86_64, RTX 3060, device 1), the following single runs
checked C 1.5.0 traces, moments and final reports. Both chains in each
case reached spin orbital 1025. Each run made two uploads, two downloads
and four synchronizations. The GC timer includes generating and loading
the input. The canonical timer starts after preparation.

| Input | Seconds | Upload bytes | Download bytes |
| --- | ---: | ---: | ---: |
| [mobile513](../../tests/fixtures/stabilized_809/mobile513/README.md) | 22.838 | 16,853,112 | 1,064 |
| [general513](../../tests/fixtures/gc_824/general513/README.md) | 74.199 | 16,847,472 | 9,664 |

A separate 1,025-site endpoint test evaluates a matrix of order 2,048
with 512 skew blocks. It checks phase and log magnitude against the
analytic Pfaffian 8^512. This tests scratch reuse in isolation. Full
Monte Carlo runs at that size remain unverified.

```sh
cd gpu/mvmc-gpu-cuda
cargo nextest run --locked --run-ignored all --test-threads 1 --success-output immediate \
  -E 'test(stabilized_mobile513) | test(stabilized_gc_multiword_general513) | test(stabilized_wide_dense_endpoint) | test(stabilized_gc_full_word_resume)'
```

## Slater batches for stabilized Lanczos (#1103)

The two drivers pack one contiguous complex column-major batch of shape
`[2L, 2L, NQP]` and then a vector of complex weights in projection order.
The layout test reads the mixed upload through a tenferro 0.14
`TypedTensorView` with a leading real/imaginary component axis. The host
writes each value directly from the existing CPU accessor to the upload
buffer, including the real restart projection when applicable. This avoids
a second full host batch. Consecutive CUDA threads gather occupied rows
of one column in descending order. The reversal, negation and projected
sum retain their original order. The device still needs a scaled Pfaffian
with log magnitude and phase. The tenferro fit and upload boundaries
are unchanged.

## Stabilized CLI checks (#824)

These single-bin examples exercise `NLanczosEstimatorMode=1` on witch
(Linux x86_64, RTX 3060, tenferro 0.14.0, default features). Each uses 64
samples per chain. Wall time covers one fresh dev-profile process from
startup through file output and shutdown after one warm-up invocation.
The transfer counts come from a separate test of the same CLI handler
on the same inputs. Each case issued two uploads, two downloads and
four explicit synchronizations through tenferro-ext. Counters exclude
implicit provider and CUDA library operations.

| Fixture | Driver | Wall time | Upload bytes | Download bytes |
| --- | --- | ---: | ---: | ---: |
| stabilized_809/mobile16 | Canonical order one | 1.25 s | 17,128 | 3,368 |
| krylov_1167/compact | Independent order one | 0.43 s | 560 | 3,368 |
| gc_824/ap1 | Grand canonical order one | 0.29 s | 520 | 3,776 |

The CPU tenferro solver fits the reduced matrices between the coefficient
and final chains. The device retains the sampled configurations. The test
compares all energy reports and the GC particle report with C 1.5.0.
Separate checks compare [orders one and two, scaled moments, subnormal
products and exact RNG traces](../../tests/fixtures/stabilized_809/MOMENTS.md),
[chain reductions](../../tests/fixtures/krylov_1183/README.md) and
[GC refinement](gpu-gc-stabilized.md#accepted-refinements-1098).
See [wide lattice limits](#wider-stabilized-lattices-1101) for the
difference between representable indices and tested inputs.

For nonpositive NDataQtySmp, model and restart checks still apply. The
drivers skip sample partitioning and the CLI exits before CUDA discovery.
With one or more bins the C block partition rules apply.

Run from `gpu/mvmc-gpu-cuda` with the CUDA environment configured.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
cargo build --locked --bin mvmc-cuda
set -eu
root=$(mktemp -d)
echo "$root"
for case in stabilized_809/mobile16 krylov_1167/compact gc_824/ap1; do
  dir=../../tests/fixtures/$case
  list=namelist.def
  if [ "$case" = gc_824/ap1 ]; then list=namelist_pl.def; fi
  for rep in warm timed; do
    /usr/bin/time -f "$case $rep %e s" target/debug/mvmc-cuda resident-physcal \
      "$dir/$list" "$dir/initial.def" "$root/${case##*/}-$rep"
  done
done
CUDA_VISIBLE_DEVICES=1 cargo nextest run --locked --run-ignored all \
  --test-threads 1 --success-output immediate -E 'test(stabilized_cli_measures)'
```
