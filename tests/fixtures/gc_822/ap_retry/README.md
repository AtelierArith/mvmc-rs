# Antiparallel initial-node retries

Use the [#811 AP namelist](../../gc_811/ap/namelist.def) and replace only
the initial parameters. The up-down orbital matrix has a unit entry at
(0,0) and (1,1) and vanishes elsewhere. Thus the four-particle start is a
node unless each spin occupies sites 0 and 1. With seed 91807 the first
two SFMT draws initialize the single active complex orbital. The first
58 attempts are nodes. Attempt 59 selects ordered labels [1,0,4,5].
The C trajectory consumes 1,512 words through the last saved row.

The state dump is from unmodified serial mVMC v1.5.0. The #181 probe
reproduced the dump and supplied the draw count and following 624
words. See [#811 provenance](../../gc_811/README.md) for the pinned
revision, source hashes, GCC 13.3.0, OpenBLAS 0.3.26 and build flags on
Linux x86_64. Only active labels before the first separator are compared.

After building the two binaries in `$work` as documented there, run
the following from the repository root.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MVMC_GC_STATE_DUMP=state
dst=$PWD/tests/fixtures/gc_822/ap_retry
tmp=$(mktemp -d)
for build in gcc probe; do
    mkdir "$tmp/$build"
    cp tests/fixtures/gc_811/ap/*.def "$tmp/$build/"
    (cd "$tmp/$build" && "$work/$build/src/mVMC/vmc.out" -e namelist.def "$dst/initial.def")
done
cmp "$tmp/gcc/state.rank0" "$tmp/probe/state.rank0"
cp "$tmp/gcc/state.rank0" "$dst/expected/state.txt"
grep -E '^(draws|next624) ' "$tmp/probe/state_dump_000.txt" > "$dst/expected/rng.txt"
```
