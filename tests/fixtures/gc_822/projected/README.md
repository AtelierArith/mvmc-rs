# General GC translation projection and anomalous pairs

The [#811 general fixture](../../gc_811/README.md) supplies the APBC chain
and initial parameters. This input selects all four translation planes
with NMPTrans = -4 and adds the #811 AP anomalous Hamiltonian and Green
definitions to general pairing. It exercises equal-spin pair creation,
reversed fermion order, annihilation, vacuum and full filling.

The numerical files and state dump come from the unmodified serial
mVMC v1.5.0 executable, commit fbe4d1daeb152874e498d52a53259f3c6c0b290c.
The #181 SFMT probe reproduced the five numerical files and state dump
and matched the original general fixture's 1,212 draws and next 624 words.
Only the first N ordered labels of each state are active. Blank lines
and trailing whitespace in numerical files are omitted.

Linux x86_64, GCC/G++/GFortran 13.3.0, OpenBLAS 0.3.26, one thread,
Release `-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`, MPI
and GEMMT disabled. The #811 README lists source hashes for measurement
and sampling. Additional SHA-256 hashes in src/mVMC follow.

```text
0104f363fbcf4c47b0ba455ba908ebcd185144e18e59346915d8d84e1d642b41  gc_component.c
66ad8f7dc917b29b3ef7f02c8adae94f6b06efa67722b7653e73fdfc18abb012  gc_exact_sum.c
95237cb5468c1765c1639fec616d2cdf5a93a5ca2a2b56d4cba095eb14cb41ef  absolute_pfaffian.c
```

After building the C binaries in `$work` as described for #811,
regenerate from the repository root with Bash.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MVMC_GC_STATE_DUMP=state
dst=$PWD/tests/fixtures/gc_822/projected/expected
tmp=$(mktemp -d)
mkdir -p "$tmp/gc_822"/{gcc,probe}
cp -r tests/fixtures/gc_811 "$tmp/"
for build in gcc probe; do
    cp "$dst"/../*.def "$tmp/gc_822/$build/"
    (cd "$tmp/gc_822/$build" && "$work/$build/src/mVMC/vmc.out" -e namelist.def ../../gc_811/general/initial.def)
done
cd "$tmp/gc_822/gcc"
cmp state.rank0 ../probe/state.rank0
cp state.rank0 "$dst/state.txt"
for f in zvo_gc.dat output/zvo_{out,cisajs,cisajscktalt,anomalousg}_001.dat; do
    cmp "$f" "../probe/$f"
    sed 's/[[:space:]]*$//;/^$/d' "$f" > "$dst/${f##*/}"
done
grep -E '^(draws|next624) ' ../probe/state_dump_000.txt | cmp - ../../gc_811/general/expected/rng.txt
```
