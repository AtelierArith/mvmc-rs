# Scaled CUDA Power-Lanczos checks for #824

## Reference

The six `.moments` files and three additional `.state` files
come from C mVMC 1.5.0, commit `fbe4d1daeb152874e498d52a53259f3c6c0b290c`.
The diagnostic target is `src/mVMC/power_lanczos_stabilized.c` with SHA-256
`38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998`.

The [moment probe](../../../c_toolbox/stabilized_809/moments.sed)
enumerates the 36 two-up, two-down keys before the pilot using a separate
snapshot. It consumes no RNG draws. After the full GEVP it dumps the
basis scales, the fitted eigenvector and the packed matrix totals. The
[trace probe](../../../c_toolbox/stabilized_809/trace.sed) records the
sampled keys, SplitMix64 state and draw counts. C produced the same
`zvo_pl_out_001.dat` as the unmodified reference in all six cases and
the same three previously recorded real traces.

Use a private serial build as in the [ordinary fixture](README.md).
On Linux x86_64 `witch` we used GCC 13.3.0, OpenBLAS 0.3.26, one thread,
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`. Replace the
single translation unit in the build. The diagnostic loop assumes exactly
four sites, two particles per spin and no local-spin sites.

```sh
probe="$repo/c_toolbox/stabilized_809"
src="$work/src/mVMC/power_lanczos_stabilized.c"
sed -f "$probe/moments.sed" -f "$probe/trace.sed" "$src" > "$src.probe"
mv "$src.probe" "$src"
cmake --build "$work/gcc" --target vmc.out
```

Prepare fresh inputs for `real2`, `complex1`, `complex2` and `projected2` as in the
[ordinary fixture](README.md). Prepare `projection-high` and
`projection-low` with the [range recipe](../stabilized_range_817/README.md).
Run in each input directory with `case_name` set to its name.

```sh
mkdir output
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$work/gcc/src/mVMC/vmc.out" namelist.def zqp_opt.dat 2> trace
grep -E '^(amplitude|scales|coeff |moment)' trace > "$case_name.moments"
grep '^trace ' trace | cut -d' ' -f2- > "$case_name.state"
```

## Data and checks

For step order 1 or 2 let d be the order plus one. Every C record is
held back for comparison. The driver receives only the Expert inputs.

Each `amplitude` gives the low occupation word followed by d+1 triples for
Ψ through HᵈΨ. Each triple is the real and imaginary unit phase and the
natural log of the magnitude. This preserves log amplitudes below −800
and above 800. For comparison we undo the on-site projection on Ψ.
For each higher power we scale both vectors by the peak C magnitude.
This checks the complex residuals even near nodes where cancellation
makes a direct phase or log comparison ill-conditioned.

The `coeff` row
gives d complex entries of the reference eigenvector in the scaled basis,
before conversion to physical coefficients. The d+1 `scales` values
are pilot log basis scales. Each `moment` row gives the four complex
numerators Sᵢⱼ, Kᵢⱼ, Kⱼᵢ and (H²)ᵢⱼ summed over 16 blocks, in packed
upper-triangular row order. The C report supplies all 11 fields, including
jackknife uncertainty,
autocorrelation time, effective samples and GEVP diagnostics.
The `.state` files use the [existing trace layout](README.md#rng-trace).
Checks use the original 2e-12 absolute plus 2e-13 relative bound on
each real and imaginary component. A moment includes 256 log-normalized
products. The tolerance covers rounding the log-scale differences and
summing the contributions, with the absolute term covering cancellation.
Each trace triple is checked exactly on both runs.

## Device scope

The public [canonical driver](../../../gpu/mvmc-gpu-cuda/src/stabilized.rs)
accepts a stabilized PhysCal namelist and an optimized-parameter file.
The original fixtures use two electrons of each spin, normal real or complex orbitals,
one to four translations, Gutzwiller projection, spin-conserving Trans
and CoulombIntra. The fixtures below use one serial bin with
32 warmup sweeps, interval one and 256 samples. For example,
from the repository root on Linux with a configured CUDA toolkit run

```sh
work=$(mktemp -d)
cp tests/fixtures/lanczos2_809/real/{*.def,zqp_opt.dat} "$work"
sed -i 's/^NLanczosStep.*/NLanczosStep 2/' "$work/modpara.def"
echo 'NLanczosEstimatorMode 1' >> "$work/modpara.def"
CUDA_VISIBLE_DEVICES=1 cargo run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml \
  --locked --profile test --example stabilized_four_site -- \
  "$work/namelist.def" "$work/zqp_opt.dat"
```

The host builds the Slater planes using the existing CPU setup. The first
kernel evaluates all balanced occupation keys (36 in the original fixtures) with the resident complex
Pfaffian routine. The shared elimination returns a phase and log magnitude
by normalizing each pivot. The kernel adds the complete on-site
projection to the log magnitude once. Adding each site's exponent to
the Pfaffian separately introduced an extra rounding at +400. The
next kernels apply the sparse Hamiltonian in sorted Fock order.
CPU and CUDA share the canonical row visitor for the sign of each
term. The GPU accumulates scaled values with a barrier between powers.

The measurement kernel computes pilot
scales and guide densities and accumulates the full column-major S, K
and H² matrices for 16 blocks. Each product subtracts the guide in log
space before exponentiation. A dense outer product of the original
amplitudes can overflow.

The [shared tenferro CPU fit](../../../crates/mvmc-core/src/lanczos/stabilized.rs)
accepts the block matrices, checks the raw K, fits the equilibrated
eigenproblem and repeats the fit 16 times leaving out one block at a
time for the jackknife. This reuses the CPU Hermitian eigensolver,
contractions and rank checks at dimension two or three. The only data
returned to the device are the fitted coefficients.

The final kernel runs the final chain, evaluates the energy at each
sample, and computes the initial positive sequence using one lane per lag.
It returns 16 block sums and the effective sample count. The same host
statistics code as in the CPU runner combines these sums and the fitted
second moment. The validation trace and scales are retrieved for checks.
Across the sampling kernels the RNG makes 2,688 proposals. The [CLI checks](../../../docs/design/gpu-resident-physcal.md#stabilized-cli-checks-824)
exercise amplitude construction from Expert inputs. Both canonical and
[grand-canonical drivers](../../../docs/design/gpu-gc-stabilized.md#indexed-bins)
support multiple bins.

```sh
CUDA_VISIBLE_DEVICES=1 cargo nextest run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml \
  --locked --lib --run-ignored all --test-threads 1 --no-fail-fast --retries 0 \
  -E 'test(stabilized)' --success-output immediate
```

### Observations on witch

Linux x86_64, Rust 1.99.1, CUDA driver 580.196.07, GeForce RTX 3060
(device 1), test profile, NVRTC with FMA contraction disabled. These are
warm wall times from one call of `FourSiteLanczos::run` following two
diagnostic passes. They include allocation, model upload, both chains,
the tenferro CPU fit and the returned statistics. They exclude device
opening, text parsing and host preparation.

| Case | Time (ms) | Upload (bytes) | Download (bytes) | Max absolute error in energy, variance and errors |
| --- | ---: | ---: | ---: | ---: |
| real2 | 6.28 | 1696 | 7208 | 5.33e-15 |
| complex1 | 5.64 | 1680 | 3368 | 1.78e-15 |
| complex2 | 6.32 | 1696 | 7208 | 3.91e-14 |
| projected2 | 6.28 | 4816 | 7208 | 3.56e-15 |
| projection-high | 6.42 | 1696 | 7208 | 3.50e-13 |
| projection-low | 6.39 | 1696 | 7208 | 3.56e-14 |

Each call recorded two uploads, two downloads and four synchronizations
in tenferro RawExec. The transfers cover the packed model, 16 blocks of
three d-by-d complex matrices, d complex fit coefficients and 37 result
doubles. Implicit provider operations are excluded. The example's 11
output fields also passed the C bounds on all six inputs. The two
diagnostic passes additionally downloaded the 512 triples and the power
table. All triples matched C on both passes. Compute Sanitizer memcheck
and racecheck reported zero errors and zero hazards.

## Variable sampling schedules

The driver shares the CPU block selection used by the tenferro fit.
The largest divisor of NVMCSample from 4 to 16 that gives at least two
samples per block determines the jackknife partition. Invalid partitions
fail before CUDA. NVMCInterval must be positive and NVMCWarmUp nonnegative.
The sweep length and warm-up proposal count must each fit an unsigned
64-bit counter. The [device schedule](../../../docs/design/gpu-resident-physcal.md#stabilized-proposal-counts-1089)
uses one interval per saved sample. The pilot uses at most 256 warm-up proposals and 256
observations. The coefficient and final chains use the requested lengths.
A device buffer of eight bytes per sample is reused for the coefficient
keys and final energy series. The initial positive sequence is evaluated
in tiles of 256 lags, including a zero partner for an odd final lag.

The two sampling fixtures are unmodified C mVMC 1.5.0 output from
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` on Linux x86_64 with GCC,
OpenBLAS, one thread, `-O3 -fno-fast-math -ffp-contract=off`. Follow
[the real2 instructions](README.md) and set NVMCSample, NVMCWarmUp,
NVMCInterval respectively to (45, 0, 3) and (480, 100, 2). Save
`output/zvo_pl_out_001.dat` as `sampling45.dat` or `sampling480.dat`.
The first run has 15 blocks and the second 16. Run
`stabilized_variable_sampling_matches_c` with ignored CUDA tests enabled.

## Independent first-step operators

For the same four-site sector the driver accepts the two independent
operators from [the C fixtures](README.md). Use the real order-one case
with InterAll in place of CoulombIntra and supply LsTrans or LsInterAll.
The shared canonical visitor produces ordered sparse rows once during
setup. Each entry contains the occupation key and a complex weight.
On the device, H′ first produces the second basis vector H′Ψ. The physical
H then acts on both Ψ and H′Ψ. Both columns retain their phase and log
magnitude. The guide uses the two basis vectors without a pilot chain.
Independent bootstrap, coefficient and final streams use C's separate
domain constants. The shared fit receives the same S, K and H² blocks.

The output adds the exact number of physical row terms applied to the
two columns at the sampled keys. The C references give 3,864 for LsTrans
and 3,576 for LsInterAll. The test also checks the ten other numerical
fields, exact retained rank, solver residual and transfer counts.

On witch (RTX 3060 GPU 0, optimized test build with concurrent GPU
tests), the second calls took 7.29 and 7.26 ms respectively including the
tenferro fit. The two uploads totaled 16,192 and 12,016 bytes respectively,
including the sparse row tables. Both calls downloaded 3,368 bytes in
two transfers and synchronized four times. The maximum absolute errors
over all fields were 8.53e-14 and 1.43e-13 respectively.

## Balanced sectors and compact tables

The canonical driver uses fixed-population masks and sparse signed
operator rows. The compact mobile table allows 1,024 masks per spin and 1,048,576 pairs. Larger mobile sectors use the streamed evaluator below.
Pure spin systems use one mask per configuration (up to 184,756 at 20 sites).
Above 20 sites both paths stream. Independent operators can select streaming
earlier when their estimated row tables exceed 512 MiB (#1185).
Normal orbitals, equal nonzero spin populations below full filling, mobile
electrons or pure local spins are required. Nonpositive NDataQtySmp yields no bins. Mixed
local spins, PairHop, backflow, RBM and spin-flip proposals are
excluded. Pure-spin inputs can declare [exchange-only update weights](multichain/README.md) (#1083). Signed OptTrans sectors are supported (#1041). The pure-spin
second step requires exactly one full projection plane. The compact table reuses the core diagonal and projection counters at setup.
The GPU constructs the Pfaffians and powers, samples both chains and returns
block sums to the same tenferro fit used on CPU.

The reports six.dat, eight.dat and spin.dat are unmodified output files
zvo_pl_out_001.dat from serial C mVMC 1.5.0 at
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` on Linux x86_64, GCC
`-O3 -fno-fast-math -ffp-contract=off`, OpenBLAS and OpenMP single-threaded.
To reproduce, copy the inputs from the directories below under tests/fixtures
into separate empty directories and create output/ in each.

* For six use complex_uhf/hubbard_chain_real/input and for eight use
  native13_initialization/inputs/HubbardTetragonal. Only the input definitions
  are reused. Remove BodyG lines in namelist.def, set NVMCCalMode and
  NLanczosMode to 1, and append NLanczosStep 2 in modpara.def.
* For spin use lanczos2_809/spin without those changes.
* Append NLanczosEstimatorMode 1 in modpara.def in each case, then run
  `vmc.out namelist.def initial.def` for the two Hubbard cases or
  `vmc.out namelist.def zqp_opt.dat` for spin.

The CUDA regression checks the header, rank and all eleven fields, then
compares every sampled key, RNG state and draw count across two device runs.
For six sites the condition number is 1627.78. A perturbation of four machine
epsilons times the largest overlap eigenvalue in the smallest eigenvalue
changes the condition by about 4 εξ² where ξ is the condition number.
The condition difference was 6.89e-10. All other entries use the original
comparison policy, including variance and the GEVP residual.

On witch (shared RTX 3060, test profile) one call to run with the engine and
host model prepared took 186.3 ms for six, 29.3 ms for spin and 160.6 ms
for eight, including the first module load for six. Each used two uploads,
two downloads and four synchronizations. Upload/download bytes were
186040/4616, 8200/7208 and 3218616/4616 respectively.

## Orbital scaling and subnormal products

Use the real order-two input described above on Linux x86_64. The GCC
and OpenBLAS environment is the same as for six.dat. Generate three
restart files from lanczos2_809/real/zqp_opt.dat with GNU awk, replacing
the first field of each orbital triple. Run from tests/fixtures/stabilized_809.

```sh
for k in 600 -600 -mixed; do
  awk -v k="$k" '{n=k=="-mixed"?13:10; e=n==13?-600:k; for(i=n;i<=NF;i+=3) $i=sprintf("%.18e",$i*(2^e)); print}' \
    ../lanczos2_809/real/zqp_opt.dat > "orbitals$k.def"
done
```

For each restart run `vmc.out -e namelist.def orbitals$k.def` in a
separate input directory. Repeat with the trace probe above. Both uniform
rescalings give real2.dat and all 512 triples in state.txt. C parameter.c
rescales the canonical Slater entries by D_AmpMax divided by their largest
magnitude. Altering an already prepared table would bypass that operation
and change the pilot floor relative to the powers.

The mixed case preserves entry (0,0) and scales the rest by 2^-600.
Save zvo_pl_out_001.dat and the two trace streams as orbitals-mixed.dat
and orbitals-mixed.state. For key 204 both spins occupy sites 2 and 3.
The product of pivots falls below the smallest positive binary64 subnormal.
The CUDA test checks that its log remains finite, compares every trace
triple and uses the original report bounds for all eleven fields.
The maximum absolute report differences were 8.53e-14 for uniform
rescaling and 6.75e-14 for the mixed case on witch.

## Ten-site checks for #970

Before #975, at ten sites the device allocated 96 MiB for the powers and 24 MiB for
density and local energy. The original model added 16 MiB for diagonal data, 8 MiB
plus one double per operator offset table, 24 bytes per sparse term and
the weighted Slater planes. The two cases below have 63,504 and 100
balanced configurations. Both use the shared tenferro fit on the CPU.
The CUDA kernels retain the indexed sparse row traversal and the
resident Pfaffian routine. The table grows fourfold per additional site.

Use the same C 1.5.0 commit, source hash, compiler flags and single-threaded
OpenBLAS setup as above. Copy the files under
`tests/fixtures/native_c_physcal_181/hubbard_chain_lanczos1/inputs`
and its sibling `zqp_opt.dat` into a fresh directory per case. Only the
input and restart are reused. Remove the BodyG lines from namelist.def.
Set NVMCSample to 256, NLanczosStep and NLanczosEstimatorMode to 1,
and Ncond to 10 for ten or 18 for ten-high. Create output/ and run
`vmc.out namelist.def zqp_opt.dat`. Store output/zvo_pl_out_001.dat as
the corresponding .dat file. Use the [trace procedure](README.md#rng-trace)
to save each .state file. Both probe reports matched the ordinary reports.

For ten-high.moments use the moment probe above with the four-site loop
replaced by one evaluation at key 523775, the first balanced key.
The following generates the endpoint and fit probes from the repository
root. Apply each separately to a clean copy of the same source, rebuild
and run on ten-high. Concatenate the amplitude line from the first
stderr stream and the scales, coeff and moment lines from the second.

```sh
probe=c_toolbox/stabilized_809/moments.sed
sed -n '1p;3s/!= 4/!= 10/p;4s/for (.*) {/{ uint64_t key = 523775;/p;6,14p' "$probe" > endpoint.sed
sed -n '15,$p' "$probe" > fit.sed
```

For nine electrons per spin the reversed occupied axes already supply
the CPU orientation factor of −1. Applying it twice flipped the phase
of all three values while leaving the sampled probabilities unchanged.
After correction the first endpoint has three negative phases. Its
first log magnitude is −15.515158994678035 on CUDA and
−15.515158994678034 in C. Across the three logs the maximum absolute
difference was 3.56e−15. All 512 triples matched C on each of two GPU
passes at each filling.

The ten-high overlap has unit-diagonal correlation 0.99992450535726
and condition number κ = 26490.946. The pilot scales differed by at most
8.89e−16, the raw H² totals by 8.15e−10 on a scale of 312236 and the
fitted coefficients by 1.59e−12. All use the original moment bounds.
The C final variance estimate is negative (−7.70434). Subtracting the
squared final energy from the fitted second moment gave a difference
of 1.57e−9. For this fixture alone, use εκ times the squared energy
for the variance and its jackknife error, where ε is binary64 epsilon.
For the autocorrelation and effective count, scale the relative εκ
estimate by the cancellation factor (|c₀|+|c₁|)/|c₀+c₁| ≈ 44 for
comparable scaled basis terms. Use the six-site 4εκ² condition bound
and require a GEVP residual below 1e−12. The energy, energy error and
imaginary components retain the original bounds.

On witch with an RTX 3060, run the following from gpu/mvmc-gpu-cuda.

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  cargo nextest run --locked --run-ignored all --no-capture --retries 0 \
  -E 'test(stabilized_compact_sectors_match_c)'
```

Before #975 one test-profile run measured 677.33 ms for ten (including first module
load) and 27.54 ms for ten-high. Both timings cover model upload through
the returned statistics, excluding host model preparation and diagnostics.
RawExec recorded two uploads, two downloads and four synchronizations per
case, with 42,151,592 and 25,226,792 bytes uploaded respectively and
3,368 bytes downloaded each. Compute Sanitizer memcheck reported no errors.

## Compact balanced tables for #975

For mobile electrons with N sites and M electrons of each spin, let B = binomial(N, M).
The driver checks N ≤ 16 and B ≤ 1024 before building the B² rows.
This includes all half-filled cases up to 12 sites, and fillings such
as two electrons per spin on 16 sites. Mobile half filling on 16 sites is
handled by the streamed evaluator. The list of B masks and a reverse map of
length 2ᴺ share the model upload. The compact row is the ascending
rank of the up mask plus B times the rank of the down mask. The CPU
prepares sparse destinations in that numbering. CUDA keeps the original
unsigned occupation words for the C trace, including bit 31.

Each power uses a separate launch on the same tenferro stream. Threads
work on independent rows, preserving the CPU visitor order and the
phase and log sum within each row. For the independent first step the
first launch builds H′Ψ and the next applies H to both columns.
The existing tenferro solver still consumes the reduced block matrices.

For the two larger C 1.5.0 fixtures, use the same serial build and
reference pin as in the ten-site section. Copy the .def files from
the directories below to separate scratch directories.

| Case | Directory from repository root | Ncond | Seed |
| --- | --- | ---: | ---: |
| twelve | tests/fixtures/stdface/kagome_hubbard/expected | 12 | 123456789 |
| sixteen | benchmark/hubbard_chain/inputs/hubbard_chain_L16 | 4 | 1 |

Remove BodyG lines from namelist.def. Set Ncond as above, NVMCSample
to 256, and NSPGaussLeg, NMPTrans, NSROptItrStep and NSROptItrSmp to 1.
Run `vmc.out namelist.def` with an empty output/ directory. Save the
restart using `sed 's/ *$//' output/zqp_opt.dat > "$case_name.def"`.
With a new empty output/ directory set NVMCCalMode and NLanczosMode
to 1 and append NLanczosStep 1 and NLanczosEstimatorMode 1. Run
`vmc.out namelist.def "$case_name.def"` and save output/zvo_pl_out_001.dat
as the .dat file. Use the trace probe above for the .state file.
The unmodified C and probe reports matched. The validation command
in the ten-site section runs these four cases and compares 512 triples
twice per case. The sixteen-site fixture samples 50 words with bit 31 set.

The test-profile command above on witch (RTX 3060) produced these
single-run measurements. Setup includes parsing the prepared input and
building rows on the host. Run time includes allocations, both sampling
chains, transfers, the CPU tenferro fit and returned statistics. The
first case includes the initial module load. The timings exclude the
two additional diagnostic executions. Other tests shared this host.

| Case | Rows | Setup (ms) | Run (ms) | Upload bytes | Power and density workspace bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| ten | 63504 | 246.19 | 2691.16 | 18520072 | 7620480 |
| ten-high | 100 | 1.03 | 22.20 | 71640 | 12000 |
| twelve | 853776 | 7963.23 | 930.66 | 557021848 | 102453120 |
| sixteen | 14400 | 103.05 | 48.34 | 3467768 | 1728000 |

Each run used two uploads, two downloads totaling 3,368 bytes and
four explicit synchronizations. The last column counts 12 doubles per
row for the powers and three for the density and complex local energy,
excluding sparse operators and the per-sample series. At ten sites this
previously took 125,829,120 bytes for either filling. The twelve-site
case took 2886.16 ms in an earlier trial with the same compact tables
but one CUDA block for all sparse powers. Host row preparation remains
the dominant cost for that input. The maximum absolute report errors
for twelve and sixteen were 3.98e−13 and 5.11e−15 respectively.

## Pure spin sectors for #977

For NExUpdatePath 2 with NLocalSpin = Nsite = 2 Ne, the down mask is
the complement of the up mask. The supported diagonal and exchange
operators preserve single occupancy. The host checks every destination
before storing the row and rejects endpoints outside this subspace.
A 16-site chain now has 12,870 rows instead of the 165,636,900 entries
in the unrestricted product of the two balanced mask lists. The powers,
density and local energy take 1,544,400 bytes together. The rank table,
sparse rows, samples and Slater planes are additional. Measurement
retains the full unsigned occupation word for the RNG checks. Both
orders use the same tenferro fit as the mobile cases.

Use the C 1.5.0 revision, build and serial environment in the reference
section. Copy the inputs and zqp_opt.dat from
`tests/fixtures/native_c_physcal_181/spin_chain_lanczos1` into two
working directories, putting the files from inputs/ alongside the
restart. Remove the BodyG entries from namelist.def, set NVMCSample
to 256 and append NLanczosEstimatorMode 1. The two inputs differ as
follows.

* For spin16 append NLanczosStep 1. Keep NSPGaussLeg 4 and NMPTrans −1.
* For spin16-order2 append NLanczosStep 2, set NSPGaussLeg and NMPTrans
  to 1 and remove CoulombInter from namelist.def. Its contribution is
  constant at single occupancy (−5.6). Both implementations use the
  reduced operator in this case. C requires one plane and rejects
  the original 256-term operator because 1 + 256 + 256² + 256³ exceeds
  the ten-million-node ceiling in create_limits. The reduced operator
  has 128 terms.

Run `vmc.out namelist.def zqp_opt.dat` with an empty output/ directory.
Save output/zvo_pl_out_001.dat as the .dat file. Repeat using the trace
probe for .state, then the fit probe from the ten-site section for
.moments. Both probes reproduced the ordinary report. Run the compact
sector regression above. It checks both spin cases twice, including all
512 configuration, stream state and draw-count triples in each case.

On witch (RTX 3060, test profile), the first-order run used 87.42 ms
for host setup and 280.50 ms for the resident run including initial
module load. The second-order case used 85.65 ms and 58.54 ms. Both
returned the matrices to the existing CPU tenferro fit with two uploads,
two downloads and four synchronizations overall. Upload and download
bytes were 6,273,320 and 3,368 for order one, 6,224,136 and 7,208 for
order two. The diagnostic passes are excluded from these figures.

In order one the pilot log scales differed from C by at most 1.78e−15,
the raw moments by 7.74e−12 on a scale of 3,170 and the coefficients by
5.40e−13. The normalized overlap condition number was 6,793.57.
As for ten-high, apply 4εκ² to the condition number and εκ times the
squared energy to the variance and its error. The measured differences
were 6.41e−9, 6.90e−13 and 1.31e−13 respectively. The fit residual
was below 1e−12. Retain the original bounds on the energy and
autocorrelation diagnostics. All eleven order-two fields met the
original bounds with maximum absolute difference 1.74e−12.

## Streamed canonical powers for #985

For B > 1024 the ordinary mobile driver uploads Slater planes, weights, ordered
operator strings from the shared CPU visitor and projection and potential terms.
Each block follows one chain. It evaluates a proposed configuration by walking
the nonzero paths through H in depth-first order. Since [#1142](../krylov_1142/README.md),
the diagonal is visited at the source position in unsigned word order.
The streamed driver can reuse the parent Pfaffian for the diagonal. Compact
rows store the diagonal as a sparse entry and keep one log projection per key.
The CPU tenferro fit consumes the same
block matrices. Device storage for four complex phase/log triples and a guide
per saved sample costs 104 bytes per sample, independent of B². Work per
proposal grows with the number of reachable paths up to depth two or three.
Dense hopping graphs can therefore be slow.

The [sparse 16-site half-filled case](mobile16/README.md) tests the high bit
of the down-spin mask. On RTX 3060 both orders reproduced all 128 saved
configuration, RNG state and draw-count triples per order. The maximum absolute
block-moment differences were 1.48e-12 and 5.12e-13. Each production run
used two uploads (16,968 or 16,984 bytes), two downloads (3,368 or 7,208
bytes) and four synchronizations, including the CPU fit boundary. Diagnostic
trace and sampled-amplitude downloads are separate. The four-site complex
case also exercises streaming by lowering the table threshold in the test.

From gpu/mvmc-gpu-cuda run
`cargo nextest run --locked --run-ignored all --no-capture -E 'test(stabilized_streamed)'`.

## Streamed independent first step for #987

For B > 1024 or when the independent row tables exceed the dispatch
budget below, the real independent driver uploads H and H′ together.
The bootstrap and coefficient streams use the independent domains and zero
log scales. The sampler evaluates Ψ and H′Ψ on proposals. Only saved states
require HΨ and HH′Ψ. Both images follow H in its original term order and
count nonzero row terms before combining destinations. The shared tenferro
eigensolver and contractions operate on the same block sums as before.

On witch (RTX 3060), the [16-site case](mobile16/README.md) matched 128 C
triples and 634 physical row terms. Maximum absolute differences were
3.42e-13 or less for the moments and 9.24e-14 or less for the report.
One warmed production call in the streamed test took 397 ms including the
fit and final sampling, with two uploads (17,872 bytes), two downloads
(3,368 bytes) and four synchronizations. This excludes input preparation
and diagnostic downloads. The same test filter above also forces streaming
for the four-site LsTrans and LsInterAll cases, checking 512 C triples each.

### Independent row storage (#1185)

Before enumerating any configurations, the CUDA driver bounds the two
compact operator tables by `8 × (2 × (K + 1) + 3 × K × T)` bytes. Here
K = B² and T counts all Trans, InterAll, LsTrans and LsInterAll entries.
Each operator needs K + 1 offsets and each applicable term emits at most
one triple per key. Saturating arithmetic sends arithmetic overflow and
estimates above 512 MiB to the streamed evaluator. This conservative
threshold leaves space for the other device arrays on a 12 GiB RTX 3060.
It applies only to table selection. Streaming preserves input order and
multiplicity in H, as in C 1.5.0 `power_lanczos_independent_driver.c`
lines 498–517. H′ still groups equal destinations.

For example, six electrons per spin on twelve sites give K = 924².
Repeating a nonzero diagonal up-spin transfer at site zero 1,700 times
produces 725,709,600 physical triples across the sector (17,417,030,400
bytes). The host regression checks the estimate without allocating that
table. The FP64 counter check uses twice the maximum physical row length
times the total sample count across chains. Streaming bounds that length
by the number of packed physical strings before Pauli exclusions.

On RTX 3060 device 1 both paths reproduced the four-site C reports
with maximum absolute errors of 8.53e-14 for LsTrans and 5.78e-15 for
LsInterAll. The two compact uploads totaled 13,072 and 8,752 bytes
respectively. Streaming reduced those totals to 2,976 and 2,352 bytes.
Both paths downloaded 3,368 bytes in two calls with four synchronizations
per run, excluding diagnostic replay.

```sh
cd gpu/mvmc-gpu-cuda
cargo nextest run --locked --lib --run-ignored all -E \
  'test(independent_row_bounds) | test(stabilized_independent_dispatch) | test(independent_operators_match_c)'
```

## Signed OptTrans and complex restart weights (#1041)

[opttrans/namelist.def](opttrans/namelist.def) reuses the four-site
[projected input](../lanczos2_809/projected/namelist.def). It sets
`NLanczosEstimatorMode 1` and `NMPTrans -4`. Fixed translations acquire
a minus sign on wrapping. The three optimized permutations come from
[the guide fixture](../guide_809/projected/opttrans.def), with negative
signs at (sector, site) pairs (1, 3) and (2, 0). The complex restart
appends weights 1, −0.21875 + 0.125i and 0.3125 − 0.25i. Each sector
uses four fixed planes, giving twelve terms per amplitude.

The unmodified serial C mVMC 1.5.0 executable generated `opttrans2.dat`.
The moment and trace probes above reproduced the report byte for byte
and generated `opttrans2.moments` and `opttrans2.state` on Linux x86_64
with GCC 13.3.0, OpenBLAS 0.3.26 and the flags in the reference section.
The C revision and source checksum are unchanged. The C `-o` switch
activates OptTrans. To verify from the repository root, set `plain` and
`probe` to absolute paths to the unmodified and instrumented executables.

```sh
set -eu
root=$PWD/tests/fixtures
tmp=$(mktemp -d)
mkdir -p "$tmp/stabilized_809" "$tmp/lanczos2_809"
cp -R "$root/stabilized_809/opttrans" "$tmp/stabilized_809/"
cp -R "$root/lanczos2_809/projected" "$tmp/lanczos2_809/"
cd "$tmp/stabilized_809/opttrans"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir output
"$plain" -o namelist.def zqp_opt.dat
cmp output/zvo_pl_out_001.dat "$root/stabilized_809/opttrans2.dat"
mv output plain-output
mkdir output
"$probe" -o namelist.def zqp_opt.dat 2> trace
cmp output/zvo_pl_out_001.dat "$root/stabilized_809/opttrans2.dat"
grep -E '^(amplitude|scales|coeff |moment)' trace | cmp - "$root/stabilized_809/opttrans2.moments"
grep '^trace ' trace | cut -d' ' -f2- | cmp - "$root/stabilized_809/opttrans2.state"
```

The 36 amplitude records cover Ψ through H³Ψ. Both sampled chains have
256 states. In independent C reruns at the same seed, removing the two
imaginary restart components changed 140 of the 512 occupation words.
Setting just the optimized mapping signs to +1 changed 365 words.
Setting just the fixed mapping signs to +1 changed 400 words.

On Linux x86_64 witch, RTX 3060 device 0, optimized Cargo test profile,
the compact run took 9.81 ms and forced streaming took 95.85 s.
Both measurements cover the resident run including the tenferro fit,
excluding setup and diagnostic downloads. The compact model uploaded
18,616 bytes in two calls. The streamed model uploaded 13,496 bytes in
two calls. Both downloaded 7,208 bytes in two calls and synchronized
four times. The four-site production dispatch uses the compact table.
Streaming here explicitly tests the large-sector evaluator by recomputing
endpoints through H³ for every sampled configuration.

Run from `gpu/mvmc-gpu-cuda` with the CUDA toolkit on the library path.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
cargo nextest run --locked --run-ignored all --test-threads 1 \
  --no-fail-fast --retries 0 --success-output immediate \
  -E 'test(stabilized_opttrans) | test(stabilized_moments_match_c) | test(stabilized_streamed_complex_matches_c)'
```

## Real declarations and complex restart entries (#1042)

The [real restart inputs](real_restart/namelist.def) use the four-site
`lanczos2_809/real` case with `NLanczosEstimatorMode 1` and an identity
OptTrans sector. The first Slater coefficient has imaginary part 0.875
(field 11 of the original restart, counting from one). The last triplet
is the OptTrans coefficient and its unused error field.

On Linux x86_64 witch, the serial C 1.5.0 executable and probes from the
reference section above gave the following results.

- `real_weight.dat` ends in `1 0 0`. The report, moments and two chains
  reproduce `real2.dat`, `real2.moments` and `state.txt`.
- `imaginary_weight.dat` ends in `1 0.5 0`. Unmodified C exits with status
  1 and an empty report. Changing the fixed weight to 0.8 − 0.4i cancels
  the imaginary part of the full weight. This restores the original chain
  words and gives energy −3.1162145483447214.
- `large_slater.dat` replaces field 11 by 16 in the original restart
  **without** OptTrans. Normalization uses the complex modulus before
  selecting the real Slater plane. The C diagnostic row starts with
  `amplitude 53 1 0 -2.9493902909993333`. Dropping the imaginary part
  before normalization would yield log magnitude 1.8446163192773299.

To reproduce, set `plain` and `probe` as above. Run from the repository root.

```sh
set -eu
root=$PWD/tests/fixtures
tmp=$(mktemp -d)
mkdir -p "$tmp/stabilized_809" "$tmp/lanczos2_809"
cp -R "$root/stabilized_809/real_restart" "$tmp/stabilized_809/"
cp -R "$root/lanczos2_809/real" "$tmp/lanczos2_809/"
cd "$tmp/stabilized_809/real_restart"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir output
"$probe" -o namelist.def real_weight.dat 2> trace
cmp output/zvo_pl_out_001.dat "$root/stabilized_809/real2.dat"
grep -E '^(amplitude|scales|coeff |moment)' trace | cmp - "$root/stabilized_809/real2.moments"
grep '^trace ' trace | cut -d' ' -f2- | cmp - "$root/stabilized_809/state.txt"
mv output real-output
mkdir output
status=0
"$plain" -o namelist.def imaginary_weight.dat || status=$?
test "$status" = 1
test ! -s output/zvo_pl_out_001.dat
sed -i '6c0 0.8 -0.4' ../../lanczos2_809/real/qptransidx.def
"$probe" -o namelist.def imaginary_weight.dat 2> cancelled
grep '^trace ' cancelled | cut -d' ' -f2- | cmp - "$root/stabilized_809/state.txt"
cp "$root/lanczos2_809/real/qptransidx.def" ../../lanczos2_809/real/
grep -v '^OptTrans ' namelist.def > large.def
"$probe" large.def large_slater.dat 2> large
grep '^amplitude 53 ' large
```

## Wide canonical masks (#1055)

Through 32 sites the balanced driver uses one 64-bit word. Bits 0 through
23 and 24 through 47 represent the two spin populations at 24 sites.
At #1055 each endpoint was uploaded as a single power of two
that binary64 represents exactly. The device counts crossings with a
64-bit population count. At 24 sites the potential uses two separate 24-bit
masks. The larger shared Pfaffian matrix and its two vectors require
38,400 bytes for the 24-site specialization. Inputs through 16 sites retain
their original shared matrix size.

The compact path indexes up-spin masks in numerical order. It uses
184,756 rows for [20 spins](spin20/README.md). Above 20 sites the driver
selects streaming before constructing a rank table. This also applies
when the mobile sector has more than 1,024 masks per spin. At half
filling on [24 sites](mobile24/README.md) there are 2,704,156 masks
per spin. The regression stores just 16 sampled columns and visits the
operator endpoints in C order. It tests hopping to and from bit 47.

On witch with an RTX 3060, Linux x86_64 and tenferro 0.14, both streams
matched the C occupations, SplitMix64 state and draw count for every
sample. The 20-spin compact and forced streaming paths each matched the
same reference. The maximum absolute discrepancies in the packed moment
entries were 6.54e-13 for mobile24 and 1.43e-14 or less for spin20.

| Streamed run | Samples per chain | Upload bytes | Download bytes | Wall time |
| --- | ---: | ---: | ---: | ---: |
| mobile24 | 16 | 37,576 | 1,832 | 719 ms |
| spin20, forced streaming | 64 | 26,096 | 3,368 | 1,720 ms |

Each run used two uploads, two downloads and four explicit synchronizations.
The timings cover one call to `CanonicalLanczos::run` including the CPU
tenferro fit, excluding model preparation and diagnostic replay. The
artifact cache was warm and other tests shared the GPUs. These are
observations for the sparse inputs above. A dense second-order operator
can require many more endpoint evaluations.

From `gpu/mvmc-gpu-cuda` on a CUDA host with NVRTC, run

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 --success-output immediate \
  -E 'test(stabilized_mobile24) | test(stabilized_spin20)'
```

## Full 64-bit canonical occupations (#1059)

The streamed evaluator supports 32 sites. Up spins use bits 0–31 and
down spins use bits 32–63. The potential splits these into two unsigned
32-bit masks after constructing the full mask in 64 bits. The combined
occupation stays integral through both chains and all diagnostics.

At 25–32 sites the shared workspace has a 48 × 48 complex matrix and
two 64-entry vectors. Every term preserves the occupied matrix order.
Above 48 electrons, a single block reuses one device matrix after the
saved powers for all endpoints and both chains. For 52 electrons this
costs an extra 52² × 16 = 43,264 bytes. The 32-site half-filled model
has 601,080,390 masks per spin. No rank table is built.

All three C 1.5.0 inputs use 16 samples in each chain. The first and
last coefficient samples exercise both directions of hopping or exchange
between down-spin bits 32 and 63. The tests compare those endpoint powers,
the pilot, block sums, fitted coefficients and final report. Every sampled
occupation, SplitMix64 state and draw count matches C exactly.

| Input | Upload bytes | Download bytes | Wall time | Maximum absolute moment error |
| --- | ---: | ---: | ---: | ---: |
| [Half filling](mobile32/README.md) | 66,376 | 1,832 | 991 ms | 1.364e-12 |
| [52 electrons](dense32/README.md) | 66,376 | 1,832 | 2,539 ms | 4.841e-14 |
| [Pure spin](spin32/README.md) | 66,032 | 1,832 | 1,755 ms | 1.865e-14 |

Each row records one warm-cache test-profile call to CanonicalLanczos::run
on witch, Linux x86_64, RTX 3060 device 1 with tenferro 0.14.0. It includes
the CPU fit and excludes preparation and replay. Each run used two uploads,
two downloads and four synchronizations. Reproduce in gpu/mvmc-gpu-cuda with

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 --success-output immediate \
  -E 'test(stabilized_tests::wide)'
```

## Multiword canonical occupations (#1063)

The canonical CUDA path supports [two or more sites](../../../docs/design/gpu-resident-physcal.md#wider-stabilized-lattices-1101). Above 20 sites the host
skips the binomial coefficient as well as the rank map. A sampled
configuration has ceil(2L/64) words, up spins first, without padding
between spins. The optional trace appends the SplitMix64 state and draw
count to each configuration. The trace and endpoint probes now emit
every C word in order. The single-word fixture format is unchanged.

The host uploads one-based orbital labels. Zero pads an absent second
move. CUDA counts occupied orbitals below both endpoints after removing
the source and before inserting the destination. This includes the
population of every preceding word. Gutzwiller classes use a sequence
of 32-bit chunks. The device first totals all chunks for a class, then
applies its parameter once. An additional CPU comparison exercises
unaligned down spins, Jastrow, spin Jastrow, DH2, DH4 and diagonal
interactions for 256 occupation patterns at 67 sites.

The 33–64 and 65–128 site kernels keep matrices through order 48 in
shared memory. The 129–256 site kernel reserves two 512-entry vectors
and keeps matrices through order 40 there. For 257–512 sites, two
1,024-entry complex vectors occupy 32 KiB. A matrix through order 24
uses another 9 KiB. Larger matrices reuse one
device allocation behind the saved powers. The block fit still uses
the CPU tenferro solver. No per-hop transfers are needed.

| C 1.5.0 input | Electrons | Samples per chain | Upload bytes | Download bytes | Wall time | Maximum absolute moment error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [64 pure spins](spin64/README.md) | 64 | 16 | 262,648 | 1,832 | 22.83 s | 3.908e-14 |
| [65 mobile sites](mobile65/README.md) | 64 | 8 | 271,784 | 1,064 | 14.03 s | 2.842e-12 |
| [256 mobile sites](mobile256/README.md) | 16 | 8 | 4,199,360 | 1,064 | 14.06 s | 6.395e-14 |

Each row records the first test-profile call to CanonicalLanczos::run
on witch, Linux x86_64, RTX 3060 device 1, tenferro 0.14.0. Timings
include first module loading and the fit, excluding input preparation
and diagnostic replay. Each call made two uploads, two downloads and
four explicit synchronizations. These sparse cases test the occupation
layout and numerical path. The 256-site case has low filling and does
not measure half-filled square-lattice performance.

Both chains agree exactly with C on all occupation words, RNG state
and draw count. The two saved endpoint powers, pilot, moments, fit and
report use the existing componentwise bounds. From gpu/mvmc-gpu-cuda run

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 --success-output immediate \
  -E 'test(stabilized_tests::wide) | test(stabilized_streamed_potential)'
```

## Half-filled canonical chain (#1067)

The [256-electron input](half256/README.md) exercises a full 256 × 256
occupied matrix. It uses one down-spin bond and a diagonal transfer,
with both directions of hopping present in the final trace. It measures
dense endpoint work on a sparse Hamiltonian. It does not represent the
cost of a square lattice with a bond at every site.

For 64 or more electrons, eight warps cooperate on one endpoint within
one block. Smaller matrices retain one warp. The pivot search breaks
ties by first index and each trailing entry keeps its original operation
order. Thread zero computes the density and the final energy sum. Two
barriers around each shared read prevent the next broadcast from
overwriting a value still needed by another warp. A 128-point ramp
checks the lag pairs through (46,47), which require the second warp
to see the same mean as the first.

The tenferro 0.14 session owns the module and buffers and the host uses
tenferro for the fit. The endpoint needs a phase and sum of pivot logs,
without an inverse. The CPU colmat 0.36 pfaffian_inverse interface returns
a materialized Pfaffian and inverse and does not expose these pivot logs.

From gpu/mvmc-gpu-cuda, run the production timing and diagnostic replay
with the same CUDA environment as above.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 --success-output immediate \
  -E 'test(stabilized_half256) | test(stabilized_ess_uses)'
```

On witch (Linux x86_64, RTX 3060 device 0, tenferro 0.14.0, test
profile, OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1), the first
CanonicalLanczos::run took 577.49 s with 32 threads and 308.45 s with
256 threads, a 1.87× speedup on this input. The 32-thread run used
the parent production code at d14c91d3 plus the new input and test.
Both timings include the fit and first module load. They exclude input
preparation and the second, diagnostic pass. These are single observations
on the same card. Device 1 independently ran the 256-thread case in
318.53 s. Each run uploaded 4,198,736 bytes in two calls, downloaded
1,064 bytes in two calls and synchronized explicitly four times.

The one- and eight-warp runs gave the same maximum absolute difference
from C in the saved log powers (1.705e-13), summed moments (6.617e-14)
and fitted coefficients (1.243e-14), with identical occupations and
SplitMix64 state and draw counts at all 16 samples. The [leave-one-out
analysis](half256/README.md#leave-one-out-sensitivity) explains the
variance uncertainty comparison.

## Multiple CUDA chains per canonical bin (#1071)

Use `resident-physcal --chains N` for N independent streams at each
stage. The default is one. Each CUDA block represents one C MPI rank
group. It draws from that group's SplitMix stream.
A chain contributes `NVMCSample` samples for the fit and as many for
the final estimate. The device indices require the total count per
stage to fit in a signed 32-bit integer.

The compact path shares the endpoint table. The streamed path gives
each chain a separate scratch matrix and saved columns. For the ordinary
basis, the device saves the pilot configuration and RNG state, combines
the scaled sums in chain order using one common maximum per power and
resumes each chain at the new scale. [Pilot controls](../krylov_1183/README.md)
cover empty powers, unequal chains and weak contributions.
The independent first step has no pilot. Each chain writes partial
matrices and energies for the blocks it intersects in the concatenated
sample order. CUDA reduces these and the individual effective counts
in chain order. The fit uses the same tenferro CPU solver as the
single-chain path. All kernels run in the tenferro session. Neither
the pilot barrier nor the reductions require a host transfer.

The [C 1.5.0 MPI comparison](multichain/README.md) covers 608
configurations. Every occupation word, RNG state and draw count
matched. Each four-site case ran with both compact and streamed
endpoints. The 65-site case also tests a three-word checkpoint with
eight warps per chain. With three chains, two jackknife blocks straddle
chain boundaries. In the 65-site case, 16 samples across two chains
give eight blocks. Reducing the per-chain sample count alone would
give only four.

The following test-profile observations on witch (Linux x86_64,
RTX 3060 device 0, tenferro 0.14.0) time the production call only.
Each includes module lookup and the fit. The cases ran in table order
in a single process, compact before streamed, and may reuse cached
modules. Every call made two uploads, two downloads and four explicit
synchronizations. The transfer columns are bytes per call to the runner.

| Input | Compact time | Streamed time | Upload compact / streamed | Download |
| --- | ---: | ---: | ---: | ---: |
| real2 | 103.2 ms | 1.689 s | 7,176 / 2,056 | 7,208 |
| spin1 | 3.61 ms | 103.4 ms | 1,880 / 1,744 | 3,368 |
| LsTrans | 3.27 ms | 111.9 ms | 13,360 / 2,992 | 3,368 |
| real2x3 | 3.83 ms | 1.709 s | 7,176 / 2,056 | 7,208 |
| mobile65 | — | 19.685 s | — / 271,784 | 1,832 |

Run from gpu/mvmc-gpu-cuda with the CUDA libraries available.

```sh
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  cargo nextest run --locked --run-ignored all --test-threads 1 --success-output immediate \
  -E 'test(stabilized_multichain) | test(stabilized_cli_chains)'
```

## 512-site canonical sampling (#1077)

The [mobile512 input](mobile512/README.md) has 16 electrons, eight
samples per pass and hopping across seven word boundaries and the end of
the lattice. Both passes visit orbital 1023. With [two MPI rank groups](multichain/README.md) the pilot checkpoint contains 16 occupation words
followed by the SplitMix64 state and draw count. Its stride follows the
actual lattice size, including when the kernel has a larger capacity.

On witch (RTX 3060, test profile), the prepared single-chain driver took
6.07 s and the two-chain run took 29.07 s. These individual runs include
module loading and use different cache states. Both uploaded 16,787,392
bytes in two calls, downloaded twice and synchronized four times. The
single-chain report and block sums used 1,064 bytes and the two-chain
case used 1,832 bytes. Diagnostic replay independently compared every
word, state and draw count with C 1.5.0. Maximum absolute report errors
were 2.554e-15 and 4.441e-15 respectively.

A separate analytical endpoint test occupies 511 orbitals of each spin
and evaluates a skew matrix with 511 independent pairs. Its Pfaffian
is 8^511. The GPU checks phase and log magnitude using a global matrix
of order 1,022. This checks the workspace at maximum balanced filling.
It does not measure a dense 512-site Monte Carlo run.

Run from `gpu/mvmc-gpu-cuda` on a CUDA host.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 \
  --success-output immediate \
  -E 'test(stabilized_512_dense) | test(stabilized_mobile512) | test(stabilized_multichain_matches_c_mpi)'
```

## Simulated MPI rank groups (#1079)

For stabilized bins, `--mpi-ranks R` assigns one CUDA block per group of
`NSplitSize` ranks. The last group may be shorter. A three-rank input
with `NSplitSize=2` uses two streams, just like `--chains 2`. The device
stores neither per-rank walkers nor duplicate projection tables.

C 1.5.0 partitions the plane indices in vmcmain.c. Each group gathers
the ordered components in bounded_krylov_collective.c before summation.
The CUDA chain already evaluates every plane in that order, so it can
use the complete QP table once. The chain index controls the random
stream. The tenferro fit takes the same reduced matrices for any layout
with the same group count.

The [canonical reference](multichain/README.md) covers two-plane real
second steps, an independent operator, exchange and mobile cases.
The [GC reference](../gc_824/multichain/README.md) includes a 16-plane
spin projection and 56 exact decisions. Group leaders provide the
reference stream. See both recipes for the checks on the other ranks.

These individual RTX 3060 runs on witch use a prepared input and open
engine. Timings include the first call to the driver in each case and
exclude diagnostic replay. Only the last row enables gc-refinement.
All cases use two uploads and split size two.

| Case | Chains | Evaluation | Time (ms) | Upload bytes | Download bytes | Downloads | Synchronizations |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| real2qp | 2 | table | 4.46 | 8216 | 7208 | 2 | 4 |
| real2qp | 2 | streamed | 2669 | 3096 | 7208 | 2 | 4 |
| LsTrans | 2 | streamed | 114 | 2992 | 3368 | 2 | 4 |
| GC s1x3 | 3 | streamed | 95.9 | 16952 | 3824 | 2 | 4 |
| GC refine | 2 | table | 3774 | 32224 | 6368 | 59 | 61 |

Run in `gpu/mvmc-gpu-cuda` with and without `--features gc-refinement`.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 \
  --success-output immediate \
  -E 'test(stabilized_multichain_matches_c_mpi) | test(stabilized_gc_multichain) | test(stabilized_cli_) | test(stabilized_gc_cli_)'
```

## Exchange-only update weights (#1083)

The [two-chain spin cases](multichain/README.md) declare `Exchange 7`.
The shared validator enforces path 2 and rules out local and pair flips
for normal orbitals. The dedicated stabilized sampler uses no extra
selector draw. Both implementations agree on all 128 saved triples per
order (occupation, SplitMix64 state and draw count), including rejected
steps in the cumulative counts.

Single test-profile runs on witch (RTX 3060) used an open engine with
prepared inputs and previously loaded modules. Times include the
tenferro fit and exclude the diagnostic replays. Each run required two
uploads, two downloads and four synchronizations.

| Order | Evaluation | Time (ms) | Uploaded bytes | Downloaded bytes |
| --- | --- | ---: | ---: | ---: |
| 1 | table | 3.79 | 1880 | 3368 |
| 1 | streamed | 104.76 | 1744 | 3368 |
| 2 | table | 3.70 | 1896 | 7208 |
| 2 | streamed | 354.30 | 1760 | 7208 |

From `gpu/mvmc-gpu-cuda` run

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 \
  --success-output immediate \
  -E 'test(stabilized_multichain_matches_c_mpi) | test(stabilized_exchange_weights)'
```
