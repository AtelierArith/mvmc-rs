# Stabilized power Lanczos, C mVMC 1.5.0

Source fbe4d1daeb152874e498d52a53259f3c6c0b290c, Linux x86_64,
GCC 13.3, OpenBLAS 0.3.26, serial, one OpenMP and BLAS thread. Build
the unmodified gcc executable as in [the second-step cases](../lanczos2_809/README.md).
Use a fresh directory per case. Copy the .def files and zqp_opt.dat from
the corresponding lanczos2_809 subdirectory. Replace NLanczosStep with
the suffix 1 or 2 and append NLanczosEstimatorMode 1. Run

```sh
mkdir output
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$work/gcc/src/mVMC/vmc.out" namelist.def zqp_opt.dat
```

Each .dat file is output/zvo_pl_out_001.dat. For LsTrans and LsInterAll,
start with real1, replace the CoulombIntra entry with InterAll interall.def
using the file here, and append either LsTrans trans.def or LsInterAll interall.def.
The CLI test reconstructs these inputs. The largest equilibrated condition
number is 59. Check all 11 or 12 fields with absolute 2e-12 and relative
2e-13 for the small eigensystems and jackknife differences, exact rank and
operator counts, and a separate residual bound of 1e-12.

## RNG trace

For real2, state.txt gives the low occupation word, SplitMix64 state and
draw count at each of 256 coefficient and then 256 final measurements.
To reproduce, in the extracted build tree apply the two diagnostic writes
to src/mVMC/power_lanczos_stabilized.c (original SHA-256
38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998).
Use the same flags as the unmodified binary, including -O3 -DNDEBUG
-fopenmp -fno-fast-math -ffp-contract=off. The edited translation unit
replaces only the matching object. In a disposable build from the
build150.sh recipe, the earlier SFMT probe is inactive without its
environment switch.

```sh
sed -i -f c_toolbox/stabilized_809/trace.sed "$work/src/mVMC/power_lanczos_stabilized.c"
cmake --build "$work/gcc" -j8 --target vmc.out
cd "$real2"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$work/gcc/src/mVMC/vmc.out" namelist.def zqp_opt.dat 2> log
grep '^trace ' log | cut -d' ' -f2- >state.txt
```

## MPI comparison

For the optional two-rank checks, build C with MPI enabled and GC
refinement disabled. Use the same MPI implementation and ABI for both
executables. From the Rust root with uv and GNU timeout available, run

```sh
cargo build -p mvmc-cli --profile test-fast --features mpi --locked
c_toolbox/stabilized_809/compare_mpi.sh "$c_mpi_vmc" "${CARGO_TARGET_DIR:-target}/test-fast/mvmc"
```

The original 26 runs use NSplitSize 1 and 2, including the three
grand-canonical inputs with refinement off. Linux x86_64 with MPICH 4.2.0
gave maximum absolute differences of 7.78e-15 for energy and 2.51e-12
for the effective sample count. Ranks, applied term counts and particle
histograms matched exactly. The script also runs the eight
[extreme-range comparisons](../stabilized_range_817/README.md#mpi-comparison).

## CUDA canonical chain replay (#824)

`real2_log_weights.txt` supplies the pilot (0), coefficient (1) and final (2)
log densities at all 36 balanced four-site configurations. The second field
is the low occupation word. The test evaluator indexes these C densities
on the GPU, independently of the 512 expected states in `state.txt`. It
tests proposals, decisions and stream consumption. It does not validate
amplitude evaluation, matrix construction or fitting.

Use the unmodified C 1.5.0 translation unit and SHA-256 above. In a private
source copy, replace only the returns from `coefficient_step` and
`final_step` using the diagnostic script below. Rebuild with the same CMake
configuration, flags and libraries as the RNG trace. Run the real2 case
with a fresh output directory. The Linux x86_64 run used GCC 13.3, OpenBLAS
0.3.26 and one thread. The resulting report matched `real2.dat`. The CUDA
test used Rust 1.99.1 and an RTX 3060.

```sh
sed -f "$repo/c_toolbox/stabilized_809/weights.sed" "$original" > "$src/src/mVMC/power_lanczos_stabilized.c"
cmake --build "$build" --target vmc.out
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$build/src/mVMC/vmc.out" namelist.def zqp_opt.dat 2> trace
grep -E '^(guide|final) ' trace | awk '{
  phase = NR <= 384 ? 0 : (NR <= 1536 ? 1 : 2)
  print phase, $3, $4
  print phase, $5, $6
}' | LC_ALL=C sort -u | sort -n -k1,1 -k2,2 > real2_log_weights.txt
test "$(wc -l <real2_log_weights.txt)" -eq 108
```

The pilot uses 128 warm-up transitions and 256 single transitions.
Both measurement chains use 128 warm-up transitions and four per sample.

The [scaled measurement checks](MOMENTS.md) also compute the guide and
final densities, Krylov amplitudes and moment blocks on the device from Expert inputs.
The shared tenferro CPU fit supplies the coefficients and jackknife
uncertainty. All 11 report fields are compared against C.

## Diagonal cancellation across operators (#1137)

Use a fresh real2 input prepared above and add the following before running
the unmodified C executable and then the trace build.

```bash
sed -i '2s/17/21/' trans.def
for i in 0 1 2 3; do
    echo "$i 1 $i 1 18014398509481984 0"
done >>trans.def
echo 'Hund hund.def' >>namelist.def
head -5 coulombintra.def | sed 's/CoulombIntra/Hund/g;2s/4/6/' >hund.def
for i in 0 1 2 3; do
    for ((j=i+1; j<4; j++)); do
        echo "$i $j -18014398509481984"
    done
done >>hund.def
```

Each configuration has two down electrons and two aligned pairs, one
of each spin. The four new transfers contribute −2 × 2⁵⁴ in total and
the six Hund terms contribute +2 × 2⁵⁴. All new keys are distinct.
Adding opposite shifts to both spin sectors would round away the original
0.17 up-spin transfer on site zero during model compaction.

The C bounded engine sorts the surviving terms by destination and
canonical operator order, then compensates the sum of coincident weights
before multiplying the amplitude (bounded_krylov_engine.c, merge_neighbors).
Previously the Rust evaluator multiplied each diagonal transfer individually
and summed the potential separately. The large terms erased small weights
and the CLI rejected the resulting anti-Hermitian input at the 0.25 bound.
The C runs on Linux x86_64 with GCC 13.3 and OpenBLAS 0.3.26 reproduced
all 11 real2.dat fields and all 512 occupation, RNG state and draw-count
records in state.txt. The same comparisons and bounds apply.

From gpu/mvmc-gpu-cuda run
`cargo nextest run --locked --run-ignored all --success-output immediate -E 'test(coincident_diagonal_replays_c)'`.
One RTX 3060 replay after diagnostics took 15.44 ms compact and 12.87 s
forced streamed. Uploads totaled 6744 and 2448 bytes respectively. Both
paths used two uploads, two downloads (7208 bytes) and four synchronizations.
