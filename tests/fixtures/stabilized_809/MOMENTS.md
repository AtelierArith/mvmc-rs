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
input to the GPU comprises only the following records.

- `amplitude` gives the low occupation word followed by d+1 triples for
  Ψ through HᵈΨ. Each triple is the real and imaginary unit phase and the
  natural log of the magnitude. This preserves log amplitudes below −800
  and above 800.
- `coeff` gives d complex entries of the fitted eigenvector in the
  scaled basis, before conversion to physical coefficients.

All other records are held back for comparison. The d+1 `scales` values
are pilot log basis scales. Each `moment` row gives the four complex
numerators Sᵢⱼ, Kᵢⱼ, Kⱼᵢ and (H²)ᵢⱼ summed over 16 blocks, in packed
upper-triangular row order. The C report supplies the complex energy and
variance. The `.state` files use the [existing trace layout](README.md#rng-trace).
Checks use the original 2e-12 absolute plus 2e-13 relative bound on
each real and imaginary component. A moment includes 256 log-normalized
products. The tolerance covers rounding the log-scale differences and
summing the contributions, with the absolute term covering cancellation.
Each trace triple is checked exactly on both runs.

## Device scope

The CUDA driver evaluates pilot and coefficient guide densities, makes
2,688 proposals over three phases, accumulates the four packed moments,
evaluates the final wave function and its Hamiltonian image, and computes
the energy and variance. Products subtract the guide in log space before
exponentiation. A dense outer product of the original amplitudes can
overflow. The validation driver uses tenferro raw execution on one CUDA
stream with explicit ordered reductions for the tiny packed matrices.
The bounded table and fitted coefficients isolate the sampling and
measurement algorithms. Generating Krylov amplitudes from arbitrary
inputs, fitting the GEVP, jackknife refits, independent operators,
grand-canonical sampling and public PhysCal integration remain open.

```sh
CUDA_VISIBLE_DEVICES=1 cargo nextest run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml \
  --locked --lib --run-ignored all --test-threads 1 --no-fail-fast --retries 0 \
  -E 'test(stabilized)' --success-output immediate
```

### Observations on witch

Linux x86_64, Rust 1.99.1, CUDA driver 580.196.07, GeForce RTX 3060
(device 1), test profile, NVRTC with FMA contraction disabled. The table
reports the second resident launch in each case, plus the first launch
including device allocation, upload and result retrieval. The first case
also pays for NVRTC compilation. Timing excludes opening the device and
parsing the checked-in text.

| Case | Resident (ms) | With setup and results (ms) | Max absolute error in energy or variance | Max absolute error in moments |
| --- | ---: | ---: | ---: | ---: |
| real2 | 3.78 | 3459 | 0 | 1.14e-13 |
| complex1 | 3.57 | 3.86 | 3.56e-15 | 2.85e-14 |
| complex2 | 3.76 | 4.02 | 3.89e-16 | 1.14e-13 |
| projection-high | 3.79 | 4.03 | 1.62e-13 | 1.14e-13 |
| projection-low | 3.80 | 4.05 | 8.89e-16 | 2.28e-13 |

The resident scope recorded zero transfers and one synchronization.
Including setup and retrieval, RawExec recorded one upload of 24,624
bytes, two downloads totaling 12,544 bytes for order one or 12,736 for
order two, and five synchronizations. These counts include the full
validation trace and exclude implicit provider operations. All 512
triples per case matched C on both passes. Compute Sanitizer memcheck
and racecheck reported zero errors and zero hazards.
