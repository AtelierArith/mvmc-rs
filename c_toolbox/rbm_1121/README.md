# Serial hidden-factor products (#1121)

This standalone kernel probe uses C mVMC v1.5.0
[`src/mVMC/rbm.c` lines 125–184](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/mVMC/rbm.c#L125-L184).
The revision is `fbe4d1daeb152874e498d52a53259f3c6c0b290c` and the full file's
SHA-256 is `bbe4a1ab7d6f3ab0cbaa41d6ffabe10f729ce5bc560a22802a6939e287fbd870`.
The script checks this hash, extracts `LogRBMRatio`, adds `static` linkage
and supplies the four globals. Run from the repository root with a clean
upstream checkout.

```sh
c_toolbox/rbm_1121/generate.sh /absolute/path/to/mVMC \
    >tests/fixtures/rbm_1121/log_ratio.tsv
```

Generation used Linux x86_64, glibc 2.39 and GCC 13.3.0 with
`-std=c11 -O3 -fno-fast-math -ffp-contract=off -fopenmp -lm`.
One OpenMP thread with dynamic teams disabled retains the private block
subtotal. The probe uses no sampling, MPI, BLAS, Julia or Rust. It avoids
the uneven work partition in [Julia-mVMC#138](https://github.com/tmisawa/Julia-mVMC/issues/138).
For a portability check on the same host, Clang 18.1.3 with
`-O3 -ffp-contract=off -fopenmp -rtlib=compiler-rt -lm -latomic` reproduced
the grouped/scalar distinction. The largest component difference was
4.45e-16 in the phase case.
