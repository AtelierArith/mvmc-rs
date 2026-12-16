# RBMDiff operand order (#1129)

The standalone test driver extracts C mVMC v1.5.0
[`src/mVMC/rbm.c` lines 323–382](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/mVMC/rbm.c#L323-L382)
at commit `fbe4d1daeb152874e498d52a53259f3c6c0b290c`. The script checks
the full source SHA-256
`bbe4a1ab7d6f3ab0cbaa41d6ffabe10f729ce5bc560a22802a6939e287fbd870`.
Run from the workspace root with an unmodified C checkout.

```sh
c_toolbox/rbm_1129/generate.sh /absolute/path/to/mVMC \
  > tests/fixtures/rbm_1129/diff.tsv
```

The probe supplies the coefficient maps, saved counters and occupations.
It tests only `RBMDiff` and needs no sampling, MPI, Julia, Rust or BLAS.
Generated on Linux x86_64 with glibc 2.39 and GCC 13.3.0 using
`-std=c11 -O3 -fno-fast-math -ffp-contract=off -fopenmp -lm` and one
OpenMP thread.
