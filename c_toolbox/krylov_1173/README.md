# Independent Lanczos jackknife (#1173)

Use C mVMC v1.5.0 at fbe4d1daeb152874e498d52a53259f3c6c0b290c.
Set src to its source root and run from the Rust repository root.

```bash
set -eu
out=$(mktemp)
c_toolbox/krylov_1173/generate.sh "$src" >"$out"
diff -u tests/fixtures/krylov_1173/fit.tsv "$out"
```

The script verifies sources.sha256 relative to src/mVMC. The probe includes
the complete power_lanczos_independent_driver.c and links the unmodified
krylov_gevp_solver.c. It calls solve_matrix for the full fit and each
omission, then standard_error and jackknife_se. The variance error uses
the driver's hypot formula. This is a serial solver check on synthetic
blocks. There is no sampling or MPI.

Reference environment was Linux x86_64, GCC 13.3.0, OpenBLAS 0.3.26
with one thread. The script uses C11, -O3 -fno-fast-math -ffp-contract=off
-ffunction-sections -fdata-sections -DMVMC_ENABLE_POWER_LANCZOS_P5_CORE
-DMVMC_ENABLE_POWER_LANCZOS_BOUNDED_ENGINE -DBLAS_EXTERNAL -D_lapack
-Wl,--gc-sections -lopenblas -lm. Rust 1.99.1 uses the existing tenferro
solver for the corresponding tests.
