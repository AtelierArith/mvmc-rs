# Full skew rebuild near cancellation and overflow

This standalone check exercises the C 1.5.0 real and complex full factorization,
Pfaffian and inverse helpers. Cargo does not use this directory. No MPI or
Monte Carlo steps run here.

## Reproduction

Use Linux with Bash, Git, GNU coreutils, GCC with `__float128` support,
G++, gfortran and the LP64 OpenBLAS development package. Run from the
workspace root.

```sh
git clone --depth 1 --branch v1.5.0 https://github.com/issp-center-dev/mVMC.git /tmp/mVMC-1.5.0
git -C /tmp/mVMC-1.5.0 submodule update --init -- src/pfapack
bash c_toolbox/pfaffian_condition/run.sh /tmp/mVMC-1.5.0 > /tmp/condition.txt
bash c_toolbox/pfaffian_condition/run.sh /tmp/mVMC-1.5.0 --growth
bash c_toolbox/pfaffian_condition/run.sh /tmp/mVMC-1.5.0 --support
bash c_toolbox/pfaffian_condition/run.sh /tmp/mVMC-1.5.0 --reciprocal
bash c_toolbox/pfaffian_condition/run.sh /tmp/mVMC-1.5.0 --quotient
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

## Normal complex reciprocal (#1475)

`--quotient` uses the [upper pivot probe](../pfaffian_zskr2/README.md#normal-complex-pivot-1475)
in the full complex solver. Independent unit pairs pad the first four
rows to orders 6, 64, 128 and 130. On the GNU/Linux host described above
all ten checks passed. With δ = 0 the solver leaves the sentinel Pfaffian
−37 intact and returns INFO 1 at order 4. For larger orders it reports the
first zero separator at row n−2, since a later paired pivot is also zero.
`B01` on error shows workspace contents only.

At δ = 2⁻²⁴ all paired pivots are nonzero. Separator recovery succeeds,
the Pfaffian is δp, and the signed inverse has B01 = 1/δ. Check the
Pfaffian and the scaled cofactor within eight binary64 epsilons relative,
allowing rounding in the final product and solve.

## Growth in an intermediate entry (#1451)

The `--growth` mode runs the same upstream helpers on the 10×10 input
from [Julia-mVMC#150](https://github.com/tmisawa/Julia-mVMC/issues/150).
The nonzero strict upper entries are `A01=2`, `A23=A45=A67=1`, `A89=4`,
`A09=2` and `A06=A68=h`. Row 1 forces the first pair and row 7 forces
the pair (6, 7). The unique matching gives Pfaffian 8. The probe checks
all 100 entries of the negative inverse using the signed cofactors in
the report. Kind 0 is real, kind 1 uses complex arithmetic on real inputs
and kind 2 multiplies row and column 0 by i, giving Pfaffian 8i.

Run each input both directly and with rows and columns 0 and 6 halved.
For the latter, multiply the resulting Pfaffian by four and apply the
same row and column factors to the returned inverse. Allow 16 binary64
epsilons times the larger of 1 and the magnitude of each expected entry
for the short products and complex divisions. Only the unscaled extreme
case may return a failure code. A successful return must pass the
analytical checks in every case.

On the same Linux toolchain, both forms passed for `h=1` and `h=2^1023`.
With `h=1.5 × 2^1023`, the unscaled full update forms `h + h/2`. The
real helper returned 5 and both complex cases returned 6. All three
scaled solves gave the predicted Pfaffian and inverse.

## Structural zeros on a direct solve (#1454)

The `--support` mode reproduces [Julia-mVMC#152](https://github.com/tmisawa/Julia-mVMC/issues/152)
using the same unmodified full helpers. Let `x = (1 − 2^-49) × 2^e` and
`h = 1.5 × 2^e`. At each exponent, use the six-dimensional example in
[the numerical policy](../../docs/NUMERICAL_COMPARISONS.md#inverse-entries-forced-to-zero-1454).
The phase in kind 2 multiplies row and column 0 by i. The Pfaffian is
4x in kinds 0 and 1 and 4ix in kind 2. Row 1 forces both B05 and B50 to
be zero for either sign of the inverse.

The output includes the two magnitudes and the single-product residual
`|(AB)15| = x |B05|`. A successful invocation checks the helper return
code, the Pfaffian against the forced product within 16 binary64 epsilons
and the finiteness of the diagnostics. It records the residual separately
so a corrected provider can produce zero. Normal Rust tests use the exact
zeros and analytical cofactors.

## Subnormal complex reciprocals (#1458)

`--reciprocal` reproduces [Julia-mVMC#153](https://github.com/tmisawa/Julia-mVMC/issues/153)
on a 2×2 skew matrix with upper entry `z = x + i y`, `x = 2^-1024`.
`rot=1` replaces z by i z. The Pfaffian equals z and the stored negative
inverse has `B01 = 1/z`. The probe computes `expected` in binary128 and
rounds each component to binary64. `finite` and `valid_out` indicate
whether both components of the reference and returned B01 respectively
are finite. `status` is the upstream helper's return code.

On the Linux toolchain above, all ten rows returned status 0 and the
correct Pfaffian at both `-O2` and `-O0`. Both orientations gave these
results.

| y | finite | valid_out | Interpretation |
|---|---:|---:|---|
| `2^-1049`, `2^-1050` | 1 | 1 | Finite controls |
| `2^-1051 + 2^-1074` | 1 | 0 | The largest component fits, but C returned NaNs |
| `2^-1051`, 0 | 0 | 0 | True overflow, also returned as NaNs |

The probe permits the reported failure at the affected neighbor and
also accepts a corrected result. It checks the Pfaffian within one
subnormal step on success and checks finite signed products `z B01`
and `−z B10` against one within eight binary64 epsilons. A true
overflow must give an error status or a nonfinite B01.
