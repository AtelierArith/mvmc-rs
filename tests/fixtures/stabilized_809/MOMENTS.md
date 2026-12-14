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
second kernel applies the sparse Hamiltonian in sorted Fock order.
CPU and CUDA share the canonical row visitor for the sign of each
term. The GPU accumulates scaled values with a barrier between powers.

The third kernel computes pilot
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

The fourth kernel runs the final chain, evaluates the energy at each
sample, and computes the initial positive sequence using one lane per lag.
It returns 16 block sums and the effective sample count. The same host
statistics code as in the CPU runner combines these sums and the fitted
second moment. The validation trace and scales are retrieved for checks.
Across the sampling kernels the RNG makes 2,688 proposals. Generating Krylov
amplitudes from arbitrary inputs, grand-canonical
sampling and multi-bin execution remain open. The resident-physcal CLI uses this driver for the supported stabilized inputs.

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
The sum of warm-up and sampling proposals per chain must fit a signed
32-bit counter. The pilot uses at most 256 warm-up proposals and 256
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

## Balanced sectors on two through eight sites

The canonical driver uses a dense table of 4^Nsite keys and sparse signed
operator rows. The eight-site limit keeps the largest table at 65,536 keys.
Normal orbitals, equal nonzero spin populations below full filling, mobile
electrons or pure local spins, positive NDataQtySmp and a fixed seed are required. Mixed
local spins, PairHop, backflow, RBM, OptTrans and weighted proposals are
excluded. The host reuses the core diagonal and projection counters at setup.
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
