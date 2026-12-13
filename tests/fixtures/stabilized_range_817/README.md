# Stabilized Power-Lanczos projection range

Both canonical second-step cases use C mVMC 1.5.0
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` on Linux x86_64 with GCC
13.3.0 and OpenBLAS 0.3.26. Use the serial GCC build described in
[the ordinary-range fixture](../stabilized_809/README.md).

Copy the definitions from [the ordinary real case](../lanczos2_809/real)
to a fresh directory. Append `NLanczosEstimatorMode 1` to
`modpara.def`. Set `projection` to `400` for projection-high and
`-400` for projection-low. This is the seventh field of the restart.

```sh
awk -v projection="$projection" '{ $7=projection; print }' "$base/zqp_opt.dat" > zqp_opt.dat
mkdir output
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$work/gcc/src/mVMC/vmc.out" namelist.def zqp_opt.dat
```

Each `.dat` comes from `output/zvo_pl_out_001.dat`. Repeat using the
[existing RNG trace procedure](../stabilized_809/README.md#rng-trace) to
produce each `.state` file. The original C source SHA-256 and compiler
flags are given there. Each trace has 512 rows.

With two doublons the projection contributes `exp(±800)`. In Rust's
original canonical path, evaluating this factor in binary64 produces
infinity or zero before multiplication into the projected Pfaffian.
The high case aborts with a nonfinite Krylov amplitude. The low case
completes and agrees on the reported energy, despite losing the
nonzero amplitudes of the two-doublon configurations.

## Grand-canonical first step

Copy the definitions from [gc_811](../gc_811/README.md). Use `ap` with
`namelist_pl.def` and `projection=400` for gc-projection-high. Use
`general` with `namelist_pl.def` and `projection=-400` for
gc-projection-low. Remove the `Trans` entry from the general namelist so
the Hamiltonian is diagonal. In both cases apply the same seventh-field
rewrite to `initial.def`. For gc-refined-projection-low, use `s1` with
`namelist_refine.def` and `projection=-400`. Build with
`MVMC_GC_REFINEMENT=ON` and MPFR 4.2.1/GMP 6.3.0 as in the GC reference
instructions. C reports 35 refinement calls, zero refined acceptances, and
four exact zeros at 128 bits. The trace patch applies to both builds.
Each GC trace has 128 rows.

## MPI comparison

Run [the original MPI comparison](../stabilized_809/README.md#mpi-comparison)
with C and Rust linked to the same MPI provider. The script adds the four
range cases without refinement at NSplitSize 1 and 2. All 34 comparisons
passed on the Linux x86_64 host `witch`, with GCC 13.3.0, Rust 1.99.1
`test-fast`, OpenBLAS 0.3.26, and the MPICH 4.2.3 wheel from
[PyPI](https://pypi.org/project/mpich/4.2.3/). OMP, BLAS, Rayon and the
inner Rust thread budget were set to one.

Across both split sizes, the maximum absolute energy difference was
3.32e-13 for the range cases and 7.78e-15 for the ordinary cases. Ranks,
operator counts and GC particle histograms matched exactly. The largest
ESS difference was 5.08e-11 on projection-high at NSplitSize 2, where the
integrated autocorrelation time differed by 1.96e-13. ESS is derived from
`N/(2*tau)`, so the range comparison applies the original tolerance to
`tau` and independently checks the product `tau*ESS = N/2` to rounding
precision. Ordinary-case comparisons retain the same ESS bound.

## Serial overhead at ordinary amplitudes

Linux x86_64 `witch`, Xeon E5-2699 v3, Rust 1.99.1, OpenBLAS 0.3.26.
Both builds use `test-fast` and `mvmc-cli/gc-refinement`. Compare
`4e325d0a` with `ed04c7f2`. Start with the unchanged
`lanczos2_809/real` restart and enable the stabilized estimator for the
canonical case. Use the unchanged `gc_811/ap` first-step stabilized input
for GC. Set `NVMCSample` to 65,536 and 2,048 respectively.

Pin both binaries to CPU 16, set OMP, BLAS, Rayon and the Rust inner
thread budget to one, and alternate the order of the two builds.
After one warmup per binary and input, take the median of nine runs
using a fresh output directory each time.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 MVMC_RS_INNER_THREADS=1
/usr/bin/time -f '%e %U' taskset -c 16 "$executable" -e "$namelist" "$restart" --out-dir "$output"
```

| Input | Before wall / user CPU (s) | Scaled wall / user CPU (s) |
| --- | ---: | ---: |
| Canonical real, second step | 1.41 / 0.51 | 1.64 / 0.58 |
| GC antiparallel, first step | 3.29 / 1.08 | 3.33 / 1.23 |

The host was also compiling the development-container image during these
runs. The pinned process used about 14% more user CPU time in both cases.
