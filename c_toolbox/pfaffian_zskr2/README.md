# Cancellation in the complex upper rank-2 update (#1422)

The strict upper triangle of this 4 × 4 skew matrix is
`(1, 1, -2, 2, z, 4)` in row order. The Pfaffian is exactly `-z`.
The first pivot equals 4. In `zskr2.f` line 172 the update of entry
(1,2) is `(1 - 1) - z/4`. Computing `1 + (-1 - z/4)` loses the real
part when `Re z = 2^-52`. The second case adds `Im z = 2^-53`.

`probe.f90` calls the complete PfaPack routines from the mVMC release
trees. It checks `ZSKTF2` and `ZSKTRF` in upper full mode and
`ZSKPFA` in upper Pfaffian mode. These small inputs exercise unblocked
kernel dispatch. The probe runs independently of Cargo, MPI and sampling.
The Rust regression uses the analytical result.

## Reproduction

Run from the repository root in Bash. Set `ref` to a checkout of either
release with its pinned PfaPack submodule initialized.

```bash
ref=extern/mVMC-1.4.0
src="$ref/src/pfapack/fortran"
files=("$src"/{zskpfa,zsktrf,zlasktrf,zsktf2,zskr2,zskr2k,zsktrd,zlasktrd,zsktd2,zskmv}.f)
sha256sum "${files[@]}"
out=$(mktemp -d)
for opt in 0 2; do
    gfortran -O"$opt" -ffp-contract=off c_toolbox/pfaffian_zskr2/probe.f90 \
        "${files[@]}" -lopenblas -o "$out/probe" || exit 1
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$out/probe" || exit 1
done
```

On Linux x86_64, Xeon E5-2699 v3, gfortran 13.3.0, OpenBLAS 0.3.26,
both builds of both releases returned INFO=0 and `Pf = -z` for every
entry point. The full factorizations kept pivot indices 1, 2, 3, 4.

## Zero update columns (#1435)

[`zero_columns.f90`](zero_columns.f90) checks two independent pairs.
Their only nonzero upper entries are `A(1,2) = 2^1000` and
`A(3,4) = z * 2^-1030`. The last pivot's reciprocal overflows.
Both `dskr2.f` and `zskr2.f` skip the update at line 168 when both
source entries are zero, preserving the finite Pfaffian `z * 2^-30`.
The check covers the Pfaffian alone. The inverse exceeds binary64 range.

The real 10 × 10 case also exercises a finite reciprocal after an
intermediate overflow. In zero-based indices, the paired upper entries
are 2, 1, 1, 1, 4. The other nonzero entries are A09 = 2 and
A06 = A68 = H, with H = 1.5 × 2^1023. Rows 1 and 7 force the matching
and the exact Pfaffian is 8. The first update forms H + H/2 in A06.
The next paired pivot is 1. All columns with both coefficients zero
must skip the product of this infinite entry with zero. This check
exercises the partial factorization used by DSKPFA. Both releases at
both optimization levels below returned INFO=0 and a Pfaffian of 8.

Set `ref` to the mVMC 1.5.0 checkout and run from the repository root.

```bash
src="$ref/src/pfapack/fortran"
files=("$src"/{d,z}{skpfa,sktrf,lasktrf,sktf2,skr2,skr2k,sktrd,lasktrd,sktd2,skmv}.f)
sha256sum "${files[@]}"
out=$(mktemp -d)
for opt in 0 2; do
    gfortran -O"$opt" -ffp-contract=off c_toolbox/pfaffian_zskr2/zero_columns.f90 \
        "${files[@]}" -lopenblas -o "$out/probe" || exit 1
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$out/probe" || exit 1
done
```

On the same Linux host with gfortran 13.3.0 and OpenBLAS 0.3.26,
both builds returned INFO=0 and the expected Pfaffian for `DSKPFA`
with `z = 1` and `ZSKPFA` with `z = 1` and `z = 1+i`.

## FSZ reciprocal (#1445)

[`fsz_divide.f90`](fsz_divide.f90) isolates the first nonempty
`ZSKTF2` update on an upper triangle with `A(1,2) = delta - 1`,
`A(1,4) = 1` and `A(2,3) = A(3,4) = p`. Here `delta = 2^-24`.
The scaled unit entry records the reciprocal and the Pfaffian is
`delta * p`. Run from the repository root for either release.

```bash
src="$ref/src/pfapack/fortran"
out=$(mktemp -d)
for opt in 0 2; do
    gfortran -O"$opt" -ffp-contract=off c_toolbox/pfaffian_zskr2/fsz_divide.f90 \
        "$src"/{zsktf2,zskr2}.f -lopenblas -o "$out/probe" || exit 1
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$out/probe" || exit 1
done
```

Both builds of both releases on the GNU/Linux host above gave
`0.161984783004028104 - 0.0560864554368138840i` for the reciprocal
of the first recorded FSZ pivot. The second case, `p = 5 + 19i`,
gave `Pf = delta * p`. With the scaled Julia quotient the first
update leaves an imaginary term of `-2^-55` in `A(1,2)`. This
amplifies the relative error in both the Pfaffian and the inverse
cofactor to about `2^-31`. The Rust regression checks the analytical
result on GNU/Linux. Other platforms use their own division runtimes.

## Normal complex pivot (#1475)

The same `fsz_divide.f90` command now repeats p = 5+19i with δ = 0.
With gfortran 13.3.0 at both optimization levels, ZSKTF2 reports INFO 1
and a zero product. For δ = 2⁻²⁴ it reports INFO 0 and Pf = δp.
The [full inverse probe](../pfaffian_condition/README.md#normal-complex-reciprocal-1475)
and the [three-hop probe](../lanczos_child/README.md#normal-complex-pivot-1475)
test the callers.

Cases 4 and 5 use A01 = δ−2 and A12 = 2p (zero-based). Cases 6
and 7 use A01 = δ−(1+4i) and A12 = −71+39i = (1+4i)p. The latter
ratio has both lanes nonzero and exercises the ordinary GNU quotient
independently of the Rust exact axis-ratio correction. Both optimization
levels give the same INFO and analytic Pfaffian δp as the A12 = p cases.

To inspect the evaluated expression on GNU/Linux, run the following
after setting `src` and `out` as in the previous section.

```bash
gfortran -O2 -fno-fast-math -ffp-contract=off -fdump-tree-optimized \
    -c "$src/zsktf2.f" -o "$out/zsktf2.o"
nm -u "$out/zsktf2.o"
grep -B36 'zskr2 (' "$out"/zsktf2*.optimized
```

GNU Fortran emits Smith division inline at `zsktf2.f:250`. It does not
call the C compiler's complex division runtime. In the imaginary-dominant
branch the ratio r is 5/19 and the denominator d is 19 + 5r. Computing
the two divisions (r/d, −1/d) gives a real component of
`0x1.a874b9b3113e6p-7`. The squared-modulus formula gives
`0x1.a874b9b3113e5p-7`. This one-step difference leaves −i·2⁻⁵⁵ in
the leading pivot after cancellation.

## Sources

Both mVMC 1.4.0 (`e83aa6cb1e37bfc4876848787ed2f61721a7e972`) and
1.5.0 (`fbe4d1daeb152874e498d52a53259f3c6c0b290c`) use PfaPack
`ebaa11b722dbb5f1ddc62da607592d2e301c0c4a`. These SHA-256 hashes
match both trees. Each source is compiled in full.

```text
77c6fe01d770d0243f8b6f5ae3c09fd4e78049e7c45198a1c39144e03f7fa50d  dskpfa.f
aeda208bcacdbda11ee2a184a840ee3719e576607a0a5bc25d04ff20e96aa5c9  dsktrf.f
513b02cee54cfaf9ec9ad1c979407c9727458069f8a91ba500f6a0fae0643771  dlasktrf.f
ea1591aa942377add5cd42597c282d1f282700251fa4b825f026cad1c6c2f65b  dsktf2.f
57bf85cfabc22055af6c95d5765200ef5c27c9b5dff074da264fc76bbf3a56f2  dskr2.f
48b4e55e1722d979349763ac711975082fc0006907105f30df95bf649bb1964a  dskr2k.f
e664bc876845b65f95ff047f8d1b2b35242e454eb9599620818748646c7b825e  dsktrd.f
d5ebbd2b6b0e9a0461430c38b69fe173fc0ca4b6659771a9acb0d37dfc2e7c66  dlasktrd.f
fca5aa917296a7e6d6c6fa408382d71e9b6b231595e907a5fc99b0e44748064f  dsktd2.f
e853ddfe185ca2dba83b4cb356828a07db2fa41353871d4f28022106ec134dc2  dskmv.f
dea3eda5fad9689609c20f27452e9260427a7efaacccae95d937c617a383016a  zskpfa.f
6335d352b368f9561b9f75114df2e78dd8be4c7c6beda597dc024efec2349b0c  zsktrf.f
302b5f52686846ad90338abf2630b7207309ce1a28d30c55dad13af88e2b76fc  zlasktrf.f
f418a9c878434d0f441336b2b1b9016a16548fccb20bc924de2f5a15782d0d62  zsktf2.f
c1cc1cf9753a2f16d2551cab0e52490ccc873ff26f84727b45a5e51dd9d095d7  zskr2.f
a984e56cc46129d5635ad5e975f35a2511ad05ce40a31bb0f6f86bafcaa3ad78  zskr2k.f
118ad1c8e81ab1288b715c3d4d4948367437603e426b04ad8f36635441d20646  zsktrd.f
94416be501c0fb3a918ac56fe62d613c1ba021789152dcce5a40085d1407db1b  zlasktrd.f
92a3f7a16c3fa2d0b1009e5eb11a83d8128175dc139017d616b057a8fee6c8f7  zsktd2.f
5791ca318d8b8d4d2b3a34945a728889060f2db09f3bb45de435a8e9f3f9cf7e  zskmv.f
```
