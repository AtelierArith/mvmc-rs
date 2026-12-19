# Native grand-canonical binary parameter histories (#1358)

These little-endian records come from unmodified C mVMC v1.5.0
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` with its pinned submodules.
Linux x86_64, GCC 13.3.0, Release, MPICH 4.2.0 (single process),
OpenBLAS 0.3.26, one thread. The executable SHA-256 was
`cba7c09233f1780a6c15752e70d1435a5d4e9224492148d4abdd13a6b630bd56`.
The [AP input](../gc_811/ap) has 19 complex parameters.

| File | Header (NPara, records) | SHA-256 |
|---|---|---|
| zvo_varbin_001.dat | 19, 3 | cf3b045d56c6f4c107dbdaff3428a619d3b9177bfeb31e089ab1765af95d120f |
| zvo_varbin_007.dat | 19, 1 | 6e791be413a775bf90e0e5c385cbe5322ed04795493865d72975048636711bf1 |

C opens the files in `src/mVMC/initfile.c` lines 73–80 and 109–116.
Each record holds native double pairs, real then imaginary. In
`src/mVMC/vmcmain.c`, lines 1409 and 1628 invoke `outputData`, which
writes the parameters at line 1668. The optimization record precedes
the corresponding update. Both measurement bins have the same fixed
parameters, so only the first is checked in.

To regenerate from the repository root with an initialized C release
at `$source`, run the following in the Linux developer environment.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
dst="$PWD/tests/fixtures/gc_1358"
CC=gcc CXX=g++ cmake -S "$source" -B "$work/build" -DBLA_VENDOR=OpenBLAS \
    -DUSE_GEMMT=OFF -DGIT_SUBMODULE_UPDATE=OFF -DTesting=OFF -DMVMC_GC_REFINEMENT=OFF
cmake --build "$work/build" -j8 --target vmc.out
cp tests/fixtures/gc_811/ap/*.def "$work/"
cd "$work"
sed -i -e 's/NDataIdxStart  1/NDataIdxStart  7/' -e 's/NDataQtySmp    1/NDataQtySmp    2/' modpara.def
sed -i -e 's/NSROptItrStep 1/NSROptItrStep 3/' -e 's/NSROptItrSmp 1/NSROptItrSmp 2/' modpara_opt.def
for list in namelist.def namelist_opt.def; do
    build/src/mVMC/vmc.out -b -e "$list" initial.def
done
cmp output/zvo_varbin_007.dat output/zvo_varbin_008.dat
cp output/zvo_varbin_00[17].dat "$dst/"
```
