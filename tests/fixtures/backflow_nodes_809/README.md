# BackFlow thresholds and sector distribution (#809)

The standalone [probe](../../../c_toolbox/backflow_809/nodes.c) calls the
unmodified v1.5.0 `BFLogAcceptance` header and the reference Pfapack and
LAPACK routines used in `CalculateBFCanonicalPf_real` and
`BFStableFactor_real`. There is no source extraction. The six rows in
`decisions.txt` contain the projection log ratio, candidate log magnitude,
committed log magnitude, uniform draw and C decision.

The first two rows use a nearly rank-one 2 by 2 occupied block. Increasing
one entry of the all-threes matrix by one ulp produces distinct finite
values for the skew trial and prepared LU logarithms. At the same draw the
former passes and the latter fails. Rows 3 and 4 straddle log(0.5)/2.
Rows 5 and 6 exercise rounding to the x86 extended significand before
subtracting the previous log. The sampler tests also inject proposal and
inverse failures as in upstream `test/python/runtest_bf_failure.py`.

## Reproduce on x86_64 Linux

Use the [C 1.5.0 checkout](../backflow_805/README.md) with commit
`fbe4d1daeb152874e498d52a53259f3c6c0b290c`, Pfapack `ebaa11b7`,
the Linux dev container with GCC and GFortran 13.3.0, OpenBLAS 0.3.26
and one thread. The Fortran library uses Release `-O3 -DNDEBUG`. The
probe requires a 64-bit long double significand. Input SHA-256 digests follow.

```text
9a0318d69acbcfeb9e50de891163074c97d3b55ad9ddca0129dab27fc26dbf15  src/mVMC/include/backflow_acceptance.h
dea3eda5fad9689609c20f27452e9260427a7efaacccae95d937c617a383016a  src/pfapack/fortran/zskpfa.f
```

```sh
work=$(mktemp -d)
c_toolbox/physcal_native/build150.sh /tmp/c150 "$work"
gcc -O2 -ffp-contract=off -I"$work/src/mVMC/include" c_toolbox/backflow_809/nodes.c \
  "$work/gcc/src/pfapack/fortran/libpfapack.a" -lopenblas -lgfortran -lm -o "$work/nodes"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$work/nodes" > "$work/decisions.txt"
diff -u tests/fixtures/backflow_nodes_809/decisions.txt "$work/decisions.txt"
```

## MPI profile

The grouped test `grouped_backflow_matches_c_sampler_and_rng_on_each_rank`
runs under `scripts/run_explicit_mpi_gates.sh`. It checks saved configurations,
counters, draw counts and all 624 next words against C on each of 2 and 4 ranks.
Real identity and fluctuating FSZ include empty ranges. The complex
antiperiodic run distributes four sectors.

The following measurements use Rust 1.100.1, test-fast, default features
plus MPI, MPICH 4.2.0, Linux x86_64 and one thread per rank. They compare
`cf2d9a8c` with the changes here. The CLI PhysCal time includes 100,064
attempts, 16 saved samples and measurements. Values are medians of three
alternating runs, rounded by the CLI to 0.01 s. Each run reported 49,956
hop attempts and 50,108 exchanges. Splitting work reduced occupied-block
factorizations per rank, while collective overhead increased wall time on
this small case.

| Ranks | Sectors per trial per rank before | After | Seconds before | After |
| --- | --- | --- | --- | --- |
| 1 | 4 | 4 | 0.22 | 0.24 |
| 2 | 4 | 2 | 0.24 | 0.31 |
| 4 | 4 | 1 | 0.25 | 0.33 |

```sh
cargo build -p mvmc-cli --locked --profile test-fast --features mpi
work=$(mktemp -d)
cp -r tests/fixtures/backflow_805/inputs "$work"
export RAYON_NUM_THREADS=1 MVMC_RS_INNER_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 1 2 4; do
  sed -i "s/NSplitSize .*/NSplitSize $n/;s/NVMCWarmUp .*/NVMCWarmUp 25000/" "$work/inputs/modpara_ap.def"
  mpiexec -n "$n" "$CARGO_TARGET_DIR/test-fast/mvmc" -e "$work/inputs/namelist_ap_complex.def" \
    "$work/inputs/complex.dat" --out-dir "$work/run$n"
done
```
