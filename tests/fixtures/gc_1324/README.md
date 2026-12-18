# GC complex cofactors (#1324)

The [standalone probe](../../../c_toolbox/gc_1324/cofactors.c) calls
`GCComponentRebuild` and `GCComponentGradient` in
[mVMC v1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
with the bundled PFAPACK revision `ebaa11b722dbb5f1ddc62da607592d2e301c0c4a`.
It compiles the upstream files intact. This checks the component kernels
in isolation. [#811](../gc_811/README.md) covers end-to-end dense SR.

The three cases use occupied labels `[2,0,3,1]` and a complex skew 4×4
Slater matrix. The first is regular, the second has rank two, and the
third restores rank four with a weak pivot. Each block starts with C's
state and the real and imaginary parts of the Pfaffian. Sixteen complex
pairs follow in C row traversal order. A zero Pfaffian can have nonzero
cofactors. The weak case uses signed minors despite a nonzero Pfaffian.

Generated on Linux x86_64, GCC/G++/GFortran 13.3.0 and single-threaded
OpenBLAS 0.3.26 with `-O3 -fno-fast-math -ffp-contract=off`. The
[build script](../../../c_toolbox/gc_1324/run.sh) uses external BLAS and
section garbage collection to link just the required routines.
To reproduce from the repository root, use a fresh reference checkout.

```sh
git clone --branch v1.5.0 https://github.com/issp-center-dev/mVMC.git /tmp/mvmc150
git -C /tmp/mvmc150 submodule update --init src/pfapack
c_toolbox/gc_1324/run.sh /tmp/mvmc150 >tests/fixtures/gc_1324/cofactors.txt
```

Upstream SHA-256 digests relative to `src/`

```text
0104f363fbcf4c47b0ba455ba908ebcd185144e18e59346915d8d84e1d642b41  mVMC/gc_component.c
95237cb5468c1765c1639fec616d2cdf5a93a5ca2a2b56d4cba095eb14cb41ef  mVMC/absolute_pfaffian.c
a847b55676bb43a83cb4886c85b7003a91381d0df63e6d6638827cb8d3ef1cc1  mVMC/gc_size.c
d2b954765728a864a3729ac62016eec20c03f75b706b2c19eb8497774a3ea5dd  ltl2inv/ltl2inv.cc
d35ebf7af8d9e06dba8f7f95aaf692bbefbccb778f2c6a5c2acf94c3b7b87e14  ltl2inv/pfaffian.tcc
010e51401a1119e4785af8e48d58891063b039a9a0eaab86e36b44580a86b315  common/pfapack_c.f90
6335d352b368f9561b9f75114df2e78dd8be4c7c6beda597dc024efec2349b0c  pfapack/fortran/zsktrf.f
302b5f52686846ad90338abf2630b7207309ce1a28d30c55dad13af88e2b76fc  pfapack/fortran/zlasktrf.f
f418a9c878434d0f441336b2b1b9016a16548fccb20bc924de2f5a15782d0d62  pfapack/fortran/zsktf2.f
c1cc1cf9753a2f16d2551cab0e52490ccc873ff26f84727b45a5e51dd9d095d7  pfapack/fortran/zskr2.f
a984e56cc46129d5635ad5e975f35a2511ad05ce40a31bb0f6f86bafcaa3ad78  pfapack/fortran/zskr2k.f
```
