# First-step support audit in C mVMC 1.5.0 (#1147)

Set `src` to an unmodified checkout of upstream mVMC v1.5.0
(`fbe4d1daeb152874e498d52a53259f3c6c0b290c`). Run from the Rust root.

```bash
set -o pipefail
c_toolbox/krylov_1147/generate.sh "$src" | diff -u tests/fixtures/krylov_1147/order.tsv -
c_toolbox/krylov_1147/generate.sh extern/mVMC-develop | diff -u tests/fixtures/krylov_1147/order.tsv -
```

Both commands reproduced the [fixture](../../tests/fixtures/krylov_1147/README.md)
on Linux x86_64 with GCC 13.3.0. The pinned develop reference
(`98478590`) and v1.5.0 have identical SHA-256 hashes for the two files
checked by `sources.sha256` under `src/mVMC`.

The script extracts these inclusive lines of `physcal_lanczos2.c` into a
temporary translation unit and uses the original `include/physcal_lanczos2.h`.

- 1–5 and 14 include the standard headers and the Lanczos API.
- 19–38 define the row layout and decision thresholds.
- 57–354 provide the residual, diagnostic initialization, real and complex
  recorders, block analysis and status names.

The driver calls the real recorder with unit weight and three powers,
then analyzes the rows with the third anchor disabled. GCC uses
`-std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -Iinclude`
and links libm. This standalone kernel check exercises no sampling,
MPI collection, mode handling or alpha solve. Cargo tests use the recorded
rows without invoking C, BLAS or a reference executable for generation.
