# CPU permutation and upper-triangle solve audit (#1565)

Linux x86_64, Intel Xeon E5-2699 v3, Rust 1.101.0 release, tenferro 0.17
serial CPU engine, no external BLAS or Julia process. Measurements on a shared
host at local revision 48e13b55. Both probed source files match 0ab00755
from #1561. The optional patch exposes both private routes in local
test builds. Run in a clean checkout from the repository root.

```sh
git apply --check benchmark/cpu_layout_audit/probe.patch
git apply benchmark/cpu_layout_audit/probe.patch
cargo nextest run --release --locked --lib -p mvmc-core -p mvmc-gpu \
  -E 'test(1565)' --test-threads 1 --success-output immediate
git apply -R benchmark/cpu_layout_audit/probe.patch
```

## Inverse permutation

Elapsed µs for the whole batch, median of nine alternating-order measurements
after one warmup. Includes the index transformation and result allocation.
The indexed lower bound starts with host indices and contiguous host storage.
Every route is checked against the plane-specific mapping on small integer
labels (one relative epsilon for the one-hot arithmetic). This times the
final permutation only, excluding factorization and pivot swaps.

| dtype | n | planes | Two one-hot products | Two gathers | Host indexed |
|---|---:|---:|---:|---:|---:|
| f64 | 32 | 8 | 92 | 243 | 18 |
| c64 | 32 | 8 | 227 | 235 | 24 |
| f64 | 128 | 2 | 621 | 812 | 62 |
| c64 | 128 | 2 | 1980 | 817 | 92 |
| f64 | 256 | 2 | 4625 | 3049 | 290 |
| c64 | 256 | 2 | 16753 | 3239 | 496 |
| f64 | 512 | 2 | 34020 | 12275 | 1295 |
| c64 | 512 | 2 | 130826 | 12544 | 2400 |

Gather wins here already at 256 real and 128 complex. At 256 real the
macOS probe in #1555 favored one-hot. Keep the shared 512 real and 256
complex cutovers pending full factorization measurements across architectures.
The tensor-native CPU reference exercises portable tensor operations. The
faster host loop needs host-accessible storage and indices. Keep it as a
comparison only. Leave pivot swaps and Pfaffian signs unchanged.

## Cholesky and both triangular solves

Median µs of 15 alternating-order calls after warmup. Inputs have diagonal
2, upper off-diagonal 0.5/n, NaNs in the unused lower triangle and a unit RHS.
Inputs are restored outside the timer. The solve includes mirroring or the
transpose view, factor allocation and copy, substitutions and result publication.
The known solution is constant and the condition number below 2. The bound
8n epsilon allows linear accumulation and substitution error.

| n | Mirror upper | Transpose view |
|---:|---:|---:|
| 32 | 15.5 | 15.1 |
| 128 | 148 | 150 |
| 256 | 613 | 668 |
| 512 | 3464 | 3641 |

Retain the current mirror route and failure reporting. The view does not
remove factor storage and gave no consistent full-solve improvement. The
ordinary SR tests cover failing minors and unchanged RHS on failure.
