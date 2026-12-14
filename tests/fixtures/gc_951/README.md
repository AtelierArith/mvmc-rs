# Two indexed GC measurements with one continuous stream

An unmodified serial mVMC v1.5.0 run used the [#811 AP input](../gc_811/README.md)
with a starting index of seven and two bins. See the linked provenance
for the pinned revision fbe4d1da, source hashes, GCC 13.3.0, OpenBLAS 0.3.26
and build flags on Linux x86_64. The second bin restores the previous saved
row and performs one extra sweep. The particle moments share one file.
After building the C reference in `$work`, run this from the repository root.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tmp=$(mktemp -d)
dst=$PWD/tests/fixtures/gc_951
mkdir -p "$dst"
cp tests/fixtures/gc_811/ap/*.def "$tmp/"
sed -i -e 's/NDataIdxStart  1/NDataIdxStart  7/' -e 's/NDataQtySmp    1/NDataQtySmp    2/' "$tmp/modpara.def"
(cd "$tmp" && "$work/gcc/src/mVMC/vmc.out" -e namelist.def initial.def >run.log)
for file in "$tmp"/zvo_gc.dat "$tmp"/output/*_00[78].dat; do
    [[ $file == *_time_* ]] && continue
    sed 's/[[:space:]]*$//;/^$/d' "$file" > "$dst/${file##*/}"
done
```
