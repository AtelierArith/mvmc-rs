# Restoring S=1 after a pure-triplet update

This is an unmodified serial mVMC v1.5.0 cold start, using the
[#811 spin-one input](../../gc_811/README.md) with an antisymmetric
pairing table. Its NGCInitNelec of -1 orders allowed sectors by
distance from four particles, with the smaller count first. This is
the same initial draw order as restoring a four-particle node after
the pairing becomes antisymmetric, with NGCInitNelec set to four.
Both exclude the old sector and try two before six.

The CUDA test supplies the old row, original fingerprint, updated
parameters and the C tape at the same point after initialization.
The reference checks ordered active labels for all 64 saved rows.
See #811 for the source hashes at fbe4d1da, GCC 13.3.0, OpenBLAS
0.3.26 and build flags on Linux x86_64. After building the reference
in `$work`, run this in the repository root.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MVMC_GC_STATE_DUMP=state
dst=$PWD/tests/fixtures/gc_822/s1_restore
tmp=$(mktemp -d)
mkdir -p "$dst"
awk '{
    for (i=0;i<4;i++) for(j=0;j<4;j++) {
        $(10+3*(4*i+j))=(j>i)-(j<i)
        $(11+3*(4*i+j))=0
    }
    print
}' tests/fixtures/gc_811/s1/initial.def > "$dst/initial.def"
cp tests/fixtures/gc_811/s1/*.def "$tmp/"
(cd "$tmp" && "$work/gcc/src/mVMC/vmc.out" -e namelist.def "$dst/initial.def" >run.log)
cp "$tmp/state.rank0" "$dst/state.txt"
```
