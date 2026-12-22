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

## Sources

Both mVMC 1.4.0 (`e83aa6cb1e37bfc4876848787ed2f61721a7e972`) and
1.5.0 (`fbe4d1daeb152874e498d52a53259f3c6c0b290c`) use PfaPack
`ebaa11b722dbb5f1ddc62da607592d2e301c0c4a`. These SHA-256 hashes
match both trees. Each source is compiled in full.

```text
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
