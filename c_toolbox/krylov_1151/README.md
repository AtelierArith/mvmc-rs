# C 1.5.0 first-step Lanczos solver probe (#1151)

Use an unmodified upstream mVMC v1.5.0 checkout (commit
`fbe4d1daeb152874e498d52a53259f3c6c0b290c`). Set `src` to its root
and run from the Rust repository root.

```bash
set -eo pipefail
for mode in solve alpha; do
    c_toolbox/krylov_1151/generate.sh "$src" "$mode" |
        diff -u "tests/fixtures/krylov_1151/$mode.tsv" -
done
```

The script checks the two SHA-256 hashes in sources.sha256, relative to
src/mVMC. The driver includes physcal_lanczos.c in full (lines 1–380)
and the original header. The release functions CalculateEne and
CalculateEneByAlpha occupy lines 278–315 and 317–333 respectively.
The reference build used Linux x86_64, GCC 13.3.0, C11, -O3, -Wall,
-Wextra, -Werror, -Wno-unused-parameter, -fno-fast-math,
-ffp-contract=off and libm. No MPI, Rust, BLAS or Julia runtime is used.

For every solve row the driver calls CalculateEne and both
PhysCalLanczos_real and PhysCalLanczos_fcmp in NLanczosMode 1 with
temporary output files. The complex input adds an imaginary part of
one to each entry to verify real projection. The driver checks the
return codes and the selected LS text in the release format. A failed
solve must write neither LS nor QQQQ data. Expected stderr diagnostics
are captured by the script. The alpha rows call CalculateEneByAlpha
directly. Additional assertions isolate failures of each root and
exercise equal energies with distinct alphas.

These synthetic inputs test the solver and its writers. The driver
passes the total sample count directly, without generating samples,
running split processes or validating moment realizability.
