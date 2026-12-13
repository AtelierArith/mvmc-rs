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
