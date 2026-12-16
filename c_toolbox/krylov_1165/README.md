# Independent final-chain probe (#1165)

Use mVMC v1.5.0 at fbe4d1daeb152874e498d52a53259f3c6c0b290c
and the serial [GCC build](../../tests/fixtures/lanczos2_809/README.md).
Set src to the pristine source root and build to the CMake build root.
Run from the Rust workspace root.

```bash
set -eu
out=$(mktemp -d)
c_toolbox/krylov_1165/generate.sh "$src" "$build" "$out"
diff -ru --exclude=README.md tests/fixtures/krylov_1165 "$out"
```

The generator verifies sources.sha256 relative to src/mVMC and inserts
diagnostics before lines 358, 385, 644 and 655 in a private copy of the complete
power_lanczos_independent_driver.c. It recompiles that object and relinks
with CMake's original flags and objects. The unmodified executable and the
instrumented executable must agree on exit code and output file, including
empty reports on failure. The script also checks the failure message.

The reference environment was Linux x86_64, GCC 13.3, OpenBLAS 0.3.26,
one OpenMP and BLAS thread, no MPI or GEMMT, -O3 -DNDEBUG -fopenmp
-fno-fast-math -ffp-contract=off. MVMC_GC_REFINEMENT=OFF and ON produced
identical fixtures.
