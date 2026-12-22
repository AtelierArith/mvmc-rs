# Full skew rebuild near cancellation

This standalone check exercises the C 1.5.0 real and complex full factorization,
Pfaffian and inverse helpers. Cargo does not use this directory. No MPI or
Monte Carlo steps run here.

## Reproduction

Use Linux with Bash, Git, GNU coreutils, GCC, G++, gfortran and the LP64
OpenBLAS development package. Run from the workspace root.

```sh
git clone --depth 1 --branch v1.5.0 https://github.com/issp-center-dev/mVMC.git /tmp/mVMC-1.5.0
git -C /tmp/mVMC-1.5.0 submodule update --init -- src/pfapack
bash c_toolbox/pfaffian_condition/run.sh /tmp/mVMC-1.5.0 > /tmp/condition.txt
```

The driver verifies SHA-256 digests of the upstream sources in `SHA256SUMS`.
It extracts the copyright notice and kernel definitions from
[`src/mVMC/matrix.c` lines 1–27 and 38–111](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/mVMC/matrix.c#L38-L111).
PfaPack is pinned to `ebaa11b722dbb5f1ddc62da607592d2e301c0c4a`. The C++
inverse and Pfaffian code, BLAS declarations, Fortran wrappers and PfaPack
kernels are compiled directly from that checkout. See `run.sh` for the source
list and flags. The build runs in a temporary directory.

## Expected values

Expand along row 0, which only couples to column 3. The remaining four
indices give `Pf = (1 × 4) − (1 × z) + (−2 × 2) = −z`. Disjoint unit
pairs leave the result unchanged. For the stored negative inverse B,
the same expansion gives `z B[1,2] = −4` and `B[0,3] = 1`.
These are zero-based column-major coordinates.

The probe crosses the real and complex colmat dispatch sizes at 128 and 64.
Each of eight sizes uses eight powers of two as the scale t, with real input
(kind 0), real-valued complex input (kind 1) and `z = t + i t/2` (kind 2).
An extra real case at each size uses `t = 6 × DBL_EPSILON`. The resulting
200 rows include the status, Pfaffian components, relative Pfaffian error,
largest magnitude in B and maximum entry of `I + A B`.

The pivot cancellation in the upper order is exact for the powers of two.
The scaled cofactors require a division and complex multiplication. Allow
eight binary64 epsilons relative to each analytical value for these checks.
The residual can be large in absolute terms when B contains entries of
order `1 / |z|`. Accumulate in extended precision and scale its bound by
`n max(|Aij|) max(|Bij|)`, where the largest input entry has magnitude 4.
This backward-error check supplements the direct Pfaffian and cofactor checks.

All 200 checks passed on Linux x86_64 with GCC, G++ and gfortran 13.3.0,
`-O2 -fno-fast-math -ffp-contract=off` and OpenBLAS 0.3.26 with one thread.
