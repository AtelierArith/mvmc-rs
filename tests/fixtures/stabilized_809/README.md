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
