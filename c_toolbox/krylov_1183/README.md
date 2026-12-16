# Stabilized pilot scales (#1183)

Use C mVMC v1.5.0 at fbe4d1daeb152874e498d52a53259f3c6c0b290c.
Set src to its source root. Run from the Rust workspace root.

```bash
set -eu
out=$(mktemp)
c_toolbox/krylov_1183/generate.sh "$src" >"$out"
diff -u tests/fixtures/krylov_1183/pilot.tsv "$out"
```

The script verifies sources.sha256 relative to src/mVMC and extracts
power_lanczos_stabilized.c lines 1227–1236 (log_sum_add), 1318–1322
(partial rescaling) and 1329–1342 (final log mean and scale). The harness
supplies one power at a time and combines chain leaders in ascending order.
It simulates the max and sum reductions of power_lanczos_sampling.c
lines 171–188 and 209–227. This is a standalone arithmetic check.
It performs no sampling or MPI calls.

Generated on Linux x86_64 with GCC 13.3.0, C11, -O3 -ffp-contract=off
-fno-fast-math -Wall -Wextra -Werror and -lm. The kernel uses no BLAS.
Rust 1.99.1 uses the same scalar recurrence, which needs ordered
updates to a peak and a sum. The downstream tenferro fit is unchanged.

In separate CLI checks against the [canonical C MPI cases](../../tests/fixtures/stabilized_809/multichain/README.md)
and [GC C MPI cases](../../tests/fixtures/gc_824/multichain/README.md),
Rust 1.100.1 in the Linux development container ran real2qp, LsTrans and ap with NSplitSize 2 and three or four
ranks. The first topology tests a one-rank last group. All six energy
reports agreed with the C headers, ranks and available term counts.
Maximum absolute numeric differences were 1.60e-14, 7.11e-15 and
1.43e-14 respectively.
