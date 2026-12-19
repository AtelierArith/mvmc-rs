# Power-Lanczos on resident CUDA

For the classical second step, see [normal hopping models](#second-step-hopping-1023).

## First step

The standalone `mvmc-cuda resident-physcal NAMELIST PARAMS NEW_OUTPUT_DIR`
runner accepts `NLanczosMode=1` or `2` for real and complex normal orbitals with Transfer,
CoulombIntra, CoulombInter, Hund, PairHop, Exchange and spin-conserving
InterAll. Real inputs support Gutzwiller, Jastrow, DH2 and DH4 factors, OptTrans, spin and
momentum projection. Complex inputs use the restrictions below. The measurement requires `NLanczosStep=1`,
`NLanczosEstimatorMode=0`, `DLanczosGuideEps>=0` and the same
Hamiltonian on both sides. Only real normal mode 1 accepts a positive guide epsilon.
Use one split except for [two-device real and complex normal first-step bins](gpu-resident-physcal.md#two-device-first-lanczos-step-1281),
[general-orbital mode 1 bins](gpu-resident-physcal.md#general-orbital-lanczos-1291), and [BackFlow mode 1](gpu-resident-physcal.md#first-step-backflow-1293).
Sampler repair defaults on for real normal unguided mode 1 with path 1 and one split. Other paths
reject repair. Normal BackFlow has separate measurement logging. The runner accepts update
paths 0–2 and 4–6 subject to the local-spin and sector rules below.
For real and complex general orbitals, mode 1 supports path 0 and spin-changing Transfer
terms as described below. BackFlow has the narrower mode 1 contract below. Complex normal
orbitals support RBM in both first-step modes (#1039). The sampler keeps
the hidden fields on device. Products of Hamiltonian and observable terms
reuse the same resident ratios and full endpoint kernels as ordinary
PhysCal. Neither general orbitals nor BackFlow support RBM.

The four-site RBM regressions use 256 C sample labels, with new complex
visible biases, a hidden bias and site-dependent couplings. They rebuild
the Pfaffian and the full RBM weight at every endpoint. Mode 1 checks
pair hopping, H, H² and the cubic moment. Mode 2 checks the optimized
coefficient and corrected one-body, two-body and factored observables.
See the [C counter discrepancy](../NUMERICAL_COMPARISONS.md#complex-rbm-in-first-step-lanczos-1039).

A measurement window contains one sample per walker. A call combines
all windows into one bin at `NDataIdxStart`. The output directory contains
the ordinary resident measurements plus three common files. The examples
use the default `CDataFileHead` prefix `zvo`.

- `zvo_ls_support_NNN.dat` records the C support audit, including when
  strict mode stops before solving for alpha.
- `zvo_ls_qqqq_NNN.dat` contains the 16 normalized moments in C order.
- `zvo_ls_out_NNN.dat` contains energy, normalized variance and alpha.

Strict mode (0, the default) requires a passing support audit. Fewer than
32 samples are inconclusive. Experimental mode (1) warns and continues.
Both modes stop on any [C 1.5.0 coefficient failure](../../tests/fixtures/krylov_1151/README.md)
and leave empty estimate and moment files. The shared CPU solver uses
the count of valid samples in the bin for the rank check, even with
guide weights. A passing support audit alone cannot guarantee a solution.

The [five C support cases](../../tests/fixtures/krylov_1147/README.md)
exercise the production CUDA moment and block reduction with supplied
first-step powers. A nonfinite block standard error can make the audit
invalid even when all the local powers and moment totals are finite.
Both modes report that status before deciding whether to solve.

## Sampling

Path 1 resolves `MVMC_SAMPLER_REPAIR` and `MVMC_SAMPLER_DRIFT_LOG` with
the CPU parser. Either switch takes 0 or 1. Logging follows repair by
default. For a completed bin, `sampler_drift_gpu.dat` aggregates the
warmup and measurement counts over all walkers. Its eight fields count
accepts with refresh, refreshed components, the three triggers (which
can overlap), zero or nonfinite proposed amplitudes, direct recoveries
and rollbacks. This GPU summary omits C's individual event records.
[Indexed bins](gpu-resident-physcal.md#indexed-canonical-bins-1216)
prefix each row with its zero-based bin number and include warmup only
in the first row. BackFlow uses the same bin numbering for Q and B.

C 1.5.0 closes the bin in `vmccal.c` before testing support. To reproduce,
copy the inputs and restart from `tests/fixtures/lanczos2_809/real`.
Set `NLanczosStep 1`, `NExUpdatePath 1` and `NVMCSample 16`. Run
`vmc.out namelist.def zqp_opt.dat` with one OpenMP and BLAS thread.
Strict mode stops with inconclusive support and retains Q, Z and R in
`sampler_drift_r0000.dat`. The GPU CLI likewise retains the eight counters
on support refusal and coefficient failure (#1157).

The tenferro device copy appends the 64 counter bytes to the result.
The RTX 3060 test `lanczos_repair_logging_keeps_tape_and_batches_counters`
runs 32 walkers for 20 windows. Logging off and on both require zero
host transfers and one synchronization in the loop. Result collection
uses two downloads and three synchronizations in either case, with
876 bytes without logging and 940 bytes with logging.

Repair uses one uniform word and the C half-log comparison. Each walker
stores four doubles per projection component on the tenferro stream.
After a rank update, compare the normalized Pfaffian magnitude with
1,000 times its reference, and the proposed magnitude with 1,000 times
its old value and its running minimum. A nonpositive reference also
selects the component. The block refactors only selected planes, keeping
the pre-repair reference and resetting the minimum to the new value.
Full factorization resets both. On a nonfinite repaired log overlap the
block directly refactors the proposal. Only a successful factorization
with zero total overlap rolls back both the configuration and tables.
Both direct recovery and rollback reset the accepted-move counter for
the periodic rebuild to zero, as in C 1.5.0 vmcmake_real.c. A recovered
acceptance still counts toward the total accepted moves.
A failed factorization stops the run even for finite total overlap.

For the first Lanczos step, the initial candidate check also tests the
rounding bound for each diagonal dot product of A and its inverse.
With u = 2⁻⁵³, a bound n u / (1 − n u) times the sum of absolute products
of at least one cannot resolve the unit diagonal. Use the existing
initialization retry in this case. This can consume additional initial
RNG packets compared with the ordinary resident path. In the four-site
fixture at seed 79, walker 4 otherwise starts at [1, 0, 0, 1], where a
direct expansion cancels to zero but elimination gives log magnitude
−33.964. The corrupted rank update first changes the decision at move 4.

## Near-zero guide

For positive `DLanczosGuideEps`, let P be the signed sum of weighted
Pfaffians and A the sum of the absolute values of those same terms.
Initialization, proposals and rebuilds use G = max(|P|, √ε A). A walker
can cross P = 0 if G is positive. The acceptance test compares one XORWOW
uniform to exp(2 (ΔlogProj + (log Gnew − log Gold))) and rejects nonfinite
ratios as in C 1.5.0 `vmcmake_real.c`. The proposal packet is unchanged.

The ordered projection runs inside each resident walker block, on the
tenferro CUDA stream. The proposed Pfaffians live in block-local storage.
A separate tenferro tensor reduction would need global staging and a
kernel boundary inside the move loop. Its reduction order could also
change whether cancelling terms give an exact zero.

Measurement saves the sampled log G before refactoring. The importance
weight uses the refactored log |P| and the stored sampling density,
including the projection term on both sides. Zero-amplitude rows contribute
no weight. The bin normalizes by the total positive weight even when it is
tiny. The additional `zvo_nzguide_NNN.dat` records epsilon, sample count,
floor hits, exact zeros, skips, weight sum, squared-weight sum, minimum
weight and maximum A/|P|. Support blocks partition valid rows in sample
order. Three doubles per sample stay on the device until the final block
reduction. See the [C fixtures](../../tests/fixtures/guide_809/README.md).

## Measurement

Each window refactors the occupied planes on the device. Write H = D + T
with D the diagonal density terms and T the sum of one- and two-pair
actions. H² has a D times local-energy term, a D evaluated after each
action times its Green ratio, and all ordered products of two actions.
The implementation evaluates the final configuration directly, including when the intermediate amplitude
vanishes. It uses the existing CUDA Green-function evaluator and its
invalid-plane fallback. This can reassociate sums relative to the CPU
rank-update path.

The pair table is tiled to at most 65,536 operators and 1,048,576 FP64
values (or one column when there are more walkers). Two powers per walker
remain on the device. The CUDA kernel reduces moments and block sums in
window-major, walker-minor order. Unguided real normal orbitals add 48 doubles
(384 bytes) per run. Complex normal orbitals add 65 doubles (520 bytes). Guided and FSZ runs also return the diagnostic and support
summaries and one weight total per window. The shared CPU support analysis and Lanczos solver
operate on these summaries. The tenferro CUDA stream owns the allocations
and orders the launches. The ordered reduction includes block selection
and uses no additional host synchronization.

The support report uses M02 (the mean local second power) followed by
M11 (the mean squared local energy). Their zero-based QQQQ indices are
10 and 3 respectively. Both unit-weight and guided block sums use this
report order, including the signed difference M02 − M11 (#1002).

## Corrected Green functions

With `NLanczosMode=2`, the three additional files are
`zvo_ls_cisajs_NNN.dat` (OneBodyG), `zvo_ls_cisajscktalt_NNN.dat`
(TwoBodyG) and `zvo_ls_cisajscktaltex_NNN.dat` (TwoBodyGEx). Ordinary
measurements remain available. The CPU and GPU runners share the final
alpha contraction and file writers, including empty files on alpha failure.

For each operator G, the device evaluates H G by computing D after G
and composing every action in T with G. Pairs act right to left.
Products of two pairs use the existing two-pair evaluator. Three- and
four-pair strings use the variable-length Pfaffian path. Both evaluate the final
configuration directly, including when the intermediate overlap is zero.
TwoBodyGEx selects the two canonical one-body indices on each walker.

The tenferro CUDA stream reuses the H² tile. The only extra walker table
holds H G for one-body and direct requests. A dense matrix product over
the one-body table would compute all pairs, including unrequested ones.
The indexed CUDA reduction forms just the requested pairs in walker order.
It returns four sums per output in the existing final download.
See the [C 1.5.0 replay inputs](../../tests/fixtures/guide_809/corrected/README.md)
for intermediate nodes and same-spin exchanges.

## Checks

Run from the repository root with CUDA available.

```sh
cargo nextest run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --locked \
  --run-ignored all -E 'test(lanczos)' --no-capture
```

The supplied-tape checks compare walker powers and all moments to a CPU
Laplace expansion over the final electron labels for a four-site chain
and a six-site antiperiodic chain with eight spin planes. The two cases
exercise diagonal transfers, Pauli zeros, multiple tiles and projection.
The four-site, 32-walker, 20-window test took 6.6 ms on a warm RTX 3060
in a local development build, including result transfer. Setup through
result used 27 uploads (5,068 bytes), four downloads (884 bytes) and
13 synchronizations including one initial retry. The measurement itself had no explicit transfers.
The A100 and C MPI benchmark comparison
remains open in [#747](https://github.com/AtelierArith/mvmc-rs/issues/747).

### Guided replay and traffic (#979)

The guided tests replay 256 saved C configurations for each of the base,
tiny-weight and cancellation inputs. The cancellation bin has two exact
zeros and 254 support rows. As in C, a bin with exact zeros or numerical
skips emits a warning against using its Lanczos moments. A separate tape
test checks transitions through a node and the next 32 RNG words.

On witch (RTX 3060, Linux x86_64, Cargo test profile), the four-site
`lanczos_guide_repeats_resident_windows` run with 32 walkers, 24 warmup
moves, six moves per window and 20 windows took 1.89 s on the first call
and 9.64 ms with the engine warm. Both calls include input setup through
result transfer. The tenferro raw execution counters recorded 27 uploads
(7,596 bytes), three downloads (1,256 bytes) and 11 synchronizations per
call. The saved-sample measurement check observed no host transfers.

### Corrected Green replay and traffic (#981)

The corrected measurement test replays three C bins of 256 samples each
and compares ordinary and corrected values, all 16 moments, energy,
variance and alpha. A tile width of 53 splits the transfer sum inside an
operator. The second test checks repeated configurations and corrected
values over 20 windows.

On witch (RTX 3060, Linux x86_64, Cargo test profile), the four-site
`lanczos_corrected_keeps_windows_resident_and_repeats` test with 32 walkers,
24 warmup moves and six moves per window took 1.29 s on its first call
and 16.05 ms on its second. This covers model preparation through result
transfer within an open runtime. Both calls used 28 uploads (8,492 bytes),
three downloads (1,800 bytes) and 11 synchronizations. The measurement
loop used one synchronization and no explicit host transfers.

### Intersite density terms (#991)

The resident energy table expands CoulombIntra, CoulombInter and Hund
into one, four and two density products per term, respectively. Transfers
start after this entire prefix. The first-step evaluator regroups the
products in C input order, using total densities for CoulombInter and
same-spin products with coefficient −J for Hund. It updates both
occupations of each affected site before evaluating D after a transfer
or a one- or two-pair Green operator. The onsite-only transfer path
retains its incremental update.

The CUDA kernels read the existing operator and occupation arrays on
the tenferro stream. The diagonal calculation accesses only the sites
of each requested interaction. It needs no additional device table or
host transfer.

The [C 1.5.0 fixtures](../../tests/fixtures/guide_809/intersite/README.md)
cover two sets of 256 saved configurations. The two-electron case tests
positive guide weights. The four-electron case has nonzero Hund
contributions and checks all three corrected Green outputs. The supplied
tape tests additionally exercise both powers at each walker with and
without spin projection. On RTX 3060 each measurement scope had zero
uploads, zero downloads and one synchronization.

### Ordered products for PairHop, Exchange and InterAll (#993)

The same product kernel emits T T for the second power and T G for
corrected observables. The right operator acts first. An expanded
Exchange has two spin orientations, and PairHop includes both directions.
The diagonal after a two-pair action accounts for the net changes from
both pairs, even when several indices refer to the same site.

Each product uses a seven-integer header. When a tile can contain three
or four pairs it reserves another eight integers per product. No full
table of products is uploaded. The existing variable-length Green
evaluator checks Pauli exclusions from right to left and evaluates a
Pfaffian on the resulting electron labels, preserving their permutation
sign. The tenferro CUDA stream orders tile construction, evaluation and
reduction. A dense product of individual Green ratios would miss paths
through zero-amplitude intermediates.

The [C 1.5.0 replay cases](../../tests/fixtures/guide_809/double_hops/README.md)
combine 17 transfers with 12 two-pair actions. The tests use tiles of
23 products, splitting rows in both three- and four-pair regions. They
compare guided and corrected moments, including a projected node, and
the three corrected Green outputs. A separate supplied-tape check
recomputes powers by Laplace expansion for projected and unprojected
inputs and for a Hamiltonian containing only pair hopping.

## Combined projection factors (#995)

The [four-site C 1.5.0 cases](../../tests/fixtures/guide_809/projected/)
combine DH2 and DH4 with three OptTrans sectors and four fixed planes
per sector. The sampler reuses the resident DH counter updates, and the
Green evaluator applies the same factors at each product endpoint.
The existing tenferro stream carries these operations without extra
per-move transfers. The signed plane sum retains its evaluation order
because cancellation affects guide weights near projected nodes.

The guided replay checks all 16 two-electron configurations against C
and follows the GPU proposal packets through acceptance and rejection.
The corrected replay uses four electrons. A separate supplied-tape test
checks sampler repair and both powers against full endpoint recomputation.

## Local spins (#997)

C 1.5.0 requires exchange-only sampling (path 2) when all electrons
are localized. Mixed local and mobile systems allow path 1 (hops and
exchanges) or 2. Hops exclude localized sites at both ends. Exchanges
swap opposite spins on two singly occupied sites.

With sampler repair enabled on path 1, exchanges use the existing
rank-two inverse update. This keeps both the proposed and updated
Pfaffians available for the drift check. The usual Julia GPU local-spin
refactor on acceptance would trigger the repair failure branch for a
singular plane. Outside repair the local-spin refactor stays in use.
Both branches run on the resident tenferro stream.

The [C 1.5.0 spin and Kondo cases](../../tests/fixtures/guide_809/local/README.md)
cover guided and corrected measurements. The supplied-tape test checks
every proposal against direct endpoint overlaps, compares the subsequent
XORWOW words and checks the first two powers. A 66-electron test forces
selective repair on a local-to-mobile exchange and compares the resulting
inverses with independent CPU factorizations.

## Projected updates (#1001)

Paths 4 and 5 forbid double occupancy. Path 4 needs a hole, while
path 5 also supports exchanges at full filling. Path 6 moves pairs
between doubly occupied and empty sites. These paths exclude local spins.

For H² and HG, C 1.5.0 checks the sector after the complete right
operator acts. A spin exchange or pair hop can preserve the sector even
if the first half alone would violate it. Conversely, a later action
cannot restore a term rejected at that boundary. The CUDA reduction
checks the touched occupations once per right operator in each tile.
The final-state Green evaluator shares the same occupation rule for
long products. No test uses a vanishing wavefunction as a sector flag.
The tenferro stream already holds the operator and occupation buffers,
so this check needs no additional device allocation or transfer.

The [C 1.5.0 reference runs](../../tests/fixtures/guide_809/sector/README.md)
cover all three paths in guided and corrected modes. The tests compare
1,536 saved configurations, force tiles to split operator rows, and
check H² again after dropping the forbidden single hops on paths 5
and 6. Separate guided tests replay every move with the device XORWOW
packets and check the next 64 words of the stream.

On the path 5 corrected input, the C SFMT sample passes the support
check. The independent resident XORWOW run with the same input and
seed 2468 stops at strict support. Replaying its 128 warmup and four
measurement proposals per walker yields identical final labels and
the same subsequent RNG words. Neither alternating spin configuration
appears among the 256 final walkers. Direct endpoint expansion on those
walkers gives M02 ≈ 0.328093 and M11 ≈ 0.00793829. The independent CPU
support analysis also rejects this sample. The CLI writes the diagnostic
and stops before solving for alpha.

## General orbitals (#1005)

Real and complex FSZ inputs use mode 1, path 0 and at most one spin quadrature
point. They allow Transfer (including local and intersite spin flips),
CoulombIntra, CoulombInter and Hund. The shared C 1.5.0 checks exclude
a positive guide epsilon, Twist, reweighting and OptTrans. Both scalar types
support Gutzwiller, Jastrow, DH2 and DH4 projections (#1029). The one-hop and
two-hop terms include the DH change of the final occupation. The
candidate rebuild check still uses the bare Pfaffian ratio.

FSZ stores each source and destination as a spin-orbital index. In the
diagonal part of H², the occupation change therefore follows each
endpoint's own spin. The existing Green evaluator handles the ordered
Transfer products. The same tenferro stream handles both operations
without a per-action transfer or additional factorization workspace.
The [C cases](../../tests/fixtures/fsz_lanczos_809/README.md) include
fixed and free spins. The packet tests independently expand the
four-electron Pfaffian to check each walker's first and second powers.

## FSZ numerical rejection (#1006)

As in C `lslocgrn_fsz.c`, a bare projected ratio above 1e-12 in magnitude
triggers a rebuild check before applying Gutzwiller or Jastrow factors.
The device reuses the resident Pfaffian and inverse scratch space for
the intermediate configuration. A singular rebuild rejects the row.
At a node the endpoint product can still contribute to H², so the kernel
keeps the direct endpoint calculation.

As in `vmccal_fsz.c`, invalid initial planes and nonfinite local energies
do not enter the checked count. A failed candidate rebuild or nonfinite
local vector excludes the row from energy, Green functions and support
blocks. The device accumulates counts across the bin, including windows
with no accepted rows. The host checks the totals once before reporting.
Zero checked rows or more than 1% rejected stops measurement. The
[C fault injection](../../tests/fixtures/fsz_lanczos_809/README.md) checks
that 1/100 warns and retains 99 rows while 1/99 stops.
With two devices the same threshold applies to the combined bin (#1291).

## Complex general orbitals (#1011)

The transfer products use complex coefficients and interleaved FP64
Green values. The first and second powers retain their phases. The
moment reduction conjugates the left factor and returns the 16 real
parts printed by C. The support check also needs the imaginary part
of M02, whereas M11 is the squared magnitude of the local energy.
The final download therefore adds 17 doubles for Im M02 across the bin
and up to 16 blocks. The shared CPU support analyzer uses both components
when computing the block error and score.

The tenferro stream owns the tiled buffers and runs the existing complex
Green and Pfaffian kernels. The ordered reduction partitions accepted
samples after candidate checks. No host transfer is needed between
windows. The [complex_free replay](../../tests/fixtures/fsz_lanczos_809)
uses 64 labelled C configurations in one or 16 windows and deliberately
splits transfer products across tiles. It checks the energy, both Green
components, moments, estimate and strict support diagnostics. In this
case Im M02 is approximately -0.42916814. A separate two-plane test
checks an imaginary one-hop ratio, a nodal return hop and a singular
candidate. A nonfinite imaginary component of H² rejects the sample.

## Complex normal orbitals (#1013)

The complex first step uses the same tiled transfer products and support
analysis as complex general orbitals. Every walker contributes unit
weight. The device can assign support blocks during the moment reduction
because the sample count is known before the first window. The left
factor of QQQQ is conjugated. The support statistic M02 uses H² directly,
so it has the opposite imaginary sign to QQQQ element 10.

Mode 2 accumulates four complex sums per requested Green operator
on the tenferro stream. As in C `lslocgrn.c`, OneBodyG and TwoBodyGEx
conjugate the left factor. Direct TwoBodyG leaves it unchanged.
The existing CPU routine applies alpha and the CLI writes both components.
The indexed reduction visits only requested pairs and preserves walker
order, including across window boundaries.

Complex inputs support Gutzwiller, Jastrow, DH2 and DH4 factors and local
spins. OptTrans can combine several signed sectors with complex weights
(#1031). Positive guide epsilon and sampler repair remain excluded.
For paths 4–6 the device checks the intermediate sector before including
a return hop in H² or H G.

The [C 1.5.0 replay](../../tests/fixtures/guide_809/complex/README.md)
includes phased hopping, complex InterAll, PairHop, Exchange, Hund and
intersite repulsion. It checks 256 labelled configurations in both
modes. The [four-translation fixture](../../tests/fixtures/lanczos2_809/README.md)
independently checks energy and the unshifted second-order support
statistics shared with the second step.

## BackFlow (#1015)

Real and complex BackFlow use mode 1 with diagonal and Transfer terms.
Normal orbitals allow reweighting. General orbitals require path 0 and
unit weights. Both use one spin-quadrature point. A moved electron can
change every occupied pairing, so the existing BackFlow gather and
Pfaffian routines evaluate the whole endpoint on the tenferro stream.
The candidate check reuses the detached factorization buffers after
the tiled products finish. It preserves the sampling inverse and, for
reweighting, the log amplitude saved by the sampler.

The canonical normal path checks every allowed hop by rebuilding the
candidate. With a single positive identity translation on the default
normal path, or for general orbitals, only a bare Pfaffian ratio above
1e-12 in magnitude requires this check. At a node the ordered two-hop
product may still contribute. Singular rebuilds and nonfinite local
vectors remove the row from all observables before normalization.
The C bin rejection threshold applies across windows. Real general
orbitals also enforce the C imaginary tolerance of 1e-10 + 1e-9 |Re|
for H and H² before retaining their real parts.

Tests replay [normal](../../tests/fixtures/backflow_805/README.md)
and [general](../../tests/fixtures/backflow_fsz_809/README.md) C samples.
Replacing three unit-weight rows A,B,B by A,A,B with weights 0.5,0.5,2
preserves each reference sum and changes the effective sample count.
The replay checks both properties across 32 windows.

With the default 64-walker XORWOW stream the normal complex example
stops at strict support (score about 7.034). CPU replay of the same
proposal packets verifies the configurations, acceptance counts,
continuation of the RNG stream, both powers and the support decision.
The saved C/SFMT configurations pass strict support. The normal real
example explicitly requests experimental diagnostics and its estimate
must not be used as a physical benchmark.

### BackFlow measurement drift (#1020)

For normal BackFlow PhysCal with `NSplitSize=1`, the GPU CLI follows the
[C 1.5 logging switches](../BACKFLOW.md) and writes `sampler_drift_gpu.dat`
in the output directory. The Q row summarizes the absolute difference
between the saved and measured log weights across all walkers and windows.
The B row counts candidate rebuild failures and nonfinite local vectors.
These two summaries survive a rejection or strict support stop. Per-event
CPU diagnostics and sampler component repair are outside this GPU report.

The existing tenferro stream orders the measurement and the next update.
Reweighted runs reuse the detached factorization. Unit-weight Lanczos saves
the sampled log amplitudes on device before the committed rebuild. Ordinary
unit-weight PhysCal with logging enabled uses the same detached factor stage
as reweighting, preserving the live chain. One warp reduces counts and the
maximum over each window. The eight FP64 fields occupy 64 extra bytes in
the final output transfer.

The 20-window antiperiodic test checks configurations, subsequent XORWOW
words and energy with logging on and off, both with and without reweighting.
The loop has one synchronization and no host transfers. Result collection
downloads the status word and combined output. Tests also replay native
complex packets on CPU, inject known log-weight shifts and distinguish
singular rebuilds from exact cancellation at an invertible projection.

## Second-step hopping (#1023)

For NSplitSize 2 see [two-device centering and support blocks](gpu-resident-physcal.md#two-device-second-step-hopping-1294).

Use `NLanczosStep=2`, `NLanczosMode=1`, `NLanczosEstimatorMode=0`,
`NExUpdatePath=0` and `reweight=0` for real or complex normal orbitals
with diagonal interactions and spin-conserving Transfer. The same restrictions
on the ordinary resident model still apply.

The runner keeps the first two powers and evaluates the third on the
original walker. Writing the Hamiltonian as D + T with diagonal D, it
reuses single and double hopping products for every term containing D.
For T³ the existing ordered N-body evaluator applies the three hops
right to left and factors the endpoint. Two intermediate nodes can
therefore contribute a nonzero return path. Work scales cubically with
the number of transfers. Tiling bounds the temporary product table.

The device retains three complex powers per sample (48 bytes) across
windows. Before centering it accumulates M02, M11, M03 and M12 globally
and in up to 16 ordinal blocks. It shifts by the real mean energy of the
entire bin, then forms the 4 by 4 Gram matrix in sample order. The final
transfer includes 169 extra doubles for the shift, moments and support sums.
The CPU applies the common support checks and calls the same solver as CPU
PhysCal. Its moment transform and quadratic forms use tenferro broadcast
products. LAPACK SYGV or HEGV supplies the generalized eigenpair and the
status used to retry with regularization. The ordinary tenferro 0.14 eigh
interface accepts only one matrix. The device Gram reduction retains the
sample order used for cancellation-sensitive entries before the rank test.

The CLI writes `zvo_ls_support_NNN.dat` before the strict support decision.
On success it also writes `zvo_ls2_moment_NNN.dat` and `zvo_ls2_out_NNN.dat`.
The [C 1.5.0 cases](../../tests/fixtures/lanczos2_809/README.md) cover
real, complex and translated inputs. Each replay uses 256 saved samples
as one window and again as 32 windows. Separate checks cover a diagonal
Hamiltonian, a triangular hopping cycle through two nodes, and 20-window
XORWOW repeatability on the native sampler.

## Second-step exchange (#1024)

For two GPUs see [single-plane PhysCal](gpu-resident-physcal.md#single-plane-physcal-1298).

For pure spins, use the same second-step settings with `NExUpdatePath=2`,
one electron per site, all sites local and `NQPFull=1`. Real and complex
normal orbitals support diagonal terms including Hund and off-diagonal
Exchange. The C second-step contract excludes PairHopping, InterAll and
exchange on mobile sites.

Each exchange contributes two fermion pairs. A cubic term can therefore
require six pairs in the existing device operator table. The diagonal
energy after two exchanges uses both updated spin occupations. The same
endpoint evaluation, support checks and compact solver as for hopping
apply even when an intermediate configuration has zero amplitude.

The [real](../../tests/fixtures/lanczos2_809/spin) and
[complex](../../tests/fixtures/lanczos2_809/spin_complex/README.md)
C replays each cover 512 samples in one window and in 64 windows.
The real case reports a support mismatch. Strict mode stops after the
support report and the experimental result is a biased diagnostic only.
The complex case passes the support check. Separate native sampler tests
check XORWOW repeatability and endpoint powers through order three.

## Projected 8×8 AP/P square on RTX 3060 (#747)

The test `lanczos_repair_tape_square_ap_p` uses the
[fixed L8 input](../../gpu/mvmc-gpu-cuda/tests/fixtures/antiperiodic/README.md)
with 64 electrons, 32 QP planes and all 512 hopping terms. It selects
first-step Lanczos and experimental support reporting. Run from
`gpu/mvmc-gpu-cuda` with CUDA configured.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 \
  --success-output immediate -E 'test(lanczos_repair_tape_square_ap_p)'
```

Seed 79 initializes 32 walkers with no warmup. Each walker receives one
five-word proposal. CPU replay and CUDA accepted the same 13 moves with
repair disabled and enabled. The smallest log-acceptance margin was 0.110.
The CPU rebuilds each allowed first-hop configuration from its electron
labels and evaluates its local energy to obtain the second power. The
device uses tiled two-hop operators. The test also checks all 16 moments,
the four pairs of block anchors and the final solve. The measurement
scope had zero uploads or downloads and one terminal synchronization.

| Quantity | CPU C-order endpoints | RTX 3060 endpoints |
|---|---:|---:|
| Energy | −70.854514673327 | −70.854514673339 |
| Normalized variance | 0.08858083597254 | 0.08858083597264 |
| Alpha | 0.15636537365463 | 0.15636537365540 |

Both support audits passed. Both paths use the same host solver. These
are deterministic checks of a short supplied tape. They do not establish
equilibrated means, A100 performance or statistical agreement with a C run.

## Empty Hamiltonian and first-step failure (#1336)

C 1.5.0 (`fbe4d1da`) accepts a Hamiltonian with no terms. For an
independent check, overlay the definitions from
[`guide_809/corrected`](../../tests/fixtures/guide_809/corrected)
on the [base input](../../tests/fixtures/guide_809), remove the Trans
and CoulombIntra declarations, and keep the base `zqp_opt.dat`.
Use two bins of 256 samples with strict support. Test modes 1 and 2,
with and without the three Green requests. Run the C executable with
`-e namelist.def zqp_opt.dat` and one or two MPI ranks matching
NSplitSize. For CUDA use `resident-physcal namelist.def zqp_opt.dat OUT
--c-bins --walkers 64` with the same split size.

In all eight cases on Linux x86_64 with MPICH 4.2.0 and on RTX 3060,
the first bin passes support and the singular alpha solve stops the run.
The ordinary result retains zero energy and second moment, undefined
normalized variance and any requested Green functions. The Lanczos
result files are empty. Rust stops before opening bin two. C can truncate
the next bin when MPI_Abort returns on MPICH
([upstream report and standalone reproducer](https://github.com/tmisawa/Julia-mVMC/issues/144)).
The CUDA tests matching `empty_hamiltonian` check these boundaries.

## Empty Hamiltonian and second-step failure (#1337)

For the same input use `NLanczosMode 1` and `NLanczosStep 2`. Without
Green requests, the single-rank C 1.5.0 run passes support and reports
a non-positive diagonal in the shifted overlap (LAPACK info 0). The
ordinary `out`, `var` and support files survive alongside zero-byte
`ls2_out` and `ls2_moment` files. CPU and indexed CUDA runs preserve
those files and stop before bin two. A strict support stop
retains the diagnostic and the files described below. CPU runs without an output
directory also perform the solve and return the same error.

## Strict support stops in indexed output (#1365)

C v1.5.0 (`fbe4d1da`, `InitFilePhysCal` in `src/mVMC/initfile.c`) opens
the indexed files before checking support. On a strict mismatch or
inconclusive result the CPU CLI and CUDA `--c-bins` retain the support
report. The ordinary results and requested Green files are empty. So
are the step-one `ls_out` and `ls_qqqq` or step-two `ls2_out` and
`ls2_moment` files. Mode 2 also opens three corrected Green files.
A positive guide epsilon leaves an empty `nzguide` file. With `-b`,
`varbin` contains just two native integers (parameter count and 1).
A subsequent bin is not opened. Non-indexed resident output keeps its
separate diagnostic contract.

To reproduce on Linux with MPICH 4.2.0, copy each fixture into a fresh
directory with an empty `output` subdirectory. Run C
`vmc.out -e namelist.def zqp_opt.dat` with one rank, one OpenMP thread
and one OpenBLAS thread. Repeat in another directory with `-b` before
`-e`. Inspect file lengths with `wc -c output/*` and the header with
`od -An -td4 output/*varbin*`.

- In `tests/fixtures/guide_809`, set `NVMCSample 31`. The header is 17, 1.
- For mode 2, overlay the `corrected/*.def` files on the original
  guide fixture and set `NVMCSample 8`. The same header and six empty
  Green files were observed.
- In `tests/fixtures/lanczos2_809/spin`, set `NLanczosSupportMode 0`.
  The 512-sample support mismatch leaves both step-two files empty.
