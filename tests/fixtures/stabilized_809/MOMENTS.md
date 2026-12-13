# Scaled CUDA Power-Lanczos checks for #824

## Reference

The five `.moments` files and the two additional complex `.state` files
come from C mVMC 1.5.0, commit `fbe4d1daeb152874e498d52a53259f3c6c0b290c`.
The diagnostic target is `src/mVMC/power_lanczos_stabilized.c` with SHA-256
`38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998`.

The [moment probe](../../../c_toolbox/stabilized_809/moments.sed)
enumerates the 36 two-up, two-down keys before the pilot using a separate
snapshot. It consumes no RNG draws. After the full GEVP it dumps the
basis scales, the fitted eigenvector and the packed matrix totals. The
[trace probe](../../../c_toolbox/stabilized_809/trace.sed) records the
sampled keys, SplitMix64 state and draw counts. C produced the same
`zvo_pl_out_001.dat` as the unmodified reference in all five cases and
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

Prepare fresh inputs for `real2`, `complex1` and `complex2` as in the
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

For step order 1 or 2 let d be the order plus one. In each case the
only input record type uploaded from a fixture is `amplitude`.

Each `amplitude` gives the low occupation word followed by d+1 triples for
Ψ through HᵈΨ. Each triple is the real and imaginary unit phase and the
natural log of the magnitude. This preserves log amplitudes below −800
and above 800.

All other records are held back for comparison. In particular, `coeff`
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

The CUDA validation driver uses two kernels. The first computes pilot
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

The second kernel runs the final chain, evaluates the energy at each
sample, and computes the initial positive sequence using one lane per lag.
It returns 16 block sums and the effective sample count. The same host
statistics code as in the CPU runner combines these sums and the fitted
second moment. The validation trace and scales are retrieved for checks.
Across both kernels the RNG makes 2,688 proposals. Generating Krylov
amplitudes from arbitrary inputs, independent operators, grand-canonical
sampling and public PhysCal integration remain open.

```sh
CUDA_VISIBLE_DEVICES=1 cargo nextest run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml \
  --locked --lib --run-ignored all --test-threads 1 --no-fail-fast --retries 0 \
  -E 'test(stabilized)' --success-output immediate
```

### Observations on witch

Linux x86_64, Rust 1.99.1, CUDA driver 580.196.07, GeForce RTX 3060
(device 1), test profile, NVRTC with FMA contraction disabled. The table
reports the second pair of launches per case, including the tenferro CPU
fit, and the first pair including allocation, input upload and result
retrieval. The first case also includes module setup with a warm compiler
cache. A separate uncached run took 3.52 s for that case. Timing excludes
opening the device, parsing the text and checking the returned statistics.

| Case | Chains and fit (ms) | With setup and results (ms) | Max absolute error in energy, variance and errors | Max absolute error in coefficients |
| --- | ---: | ---: | ---: | ---: |
| real2 | 6.10 | 163.22 | 3.56e-15 | 2.34e-15 |
| complex1 | 5.57 | 5.81 | 3.56e-15 | 1.20e-15 |
| complex2 | 6.09 | 6.31 | 3.20e-14 | 1.67e-15 |
| projection-high | 6.15 | 6.24 | 1.80e-13 | 3.89e-16 |
| projection-low | 6.14 | 6.25 | 3.20e-14 | 1.67e-16 |

Each fit downloads 16 blocks of three d-by-d complex matrices once
(3,072 or 6,912 bytes) and uploads d complex coefficients once (32 or
48 bytes). The two raw scopes including these transfers recorded three
synchronizations. Compared to the supplied-coefficient test in #930, the
extra transfers allow fitting and 16 jackknife solves while keeping all
per-sample arrays on the GPU.

Including setup and result retrieval, RawExec recorded two uploads
totaling 24,608 or 24,624 bytes, three downloads totaling 15,656 or 19,496
bytes and seven synchronizations. These counts include the full validation
trace and exclude implicit provider operations. All 512 triples per case
matched C on both passes. The largest absolute differences in moment
components and report diagnostics were 2.28e-13 and 1.23e-12 respectively.
Compute Sanitizer memcheck and racecheck reported zero errors and zero
hazards.
