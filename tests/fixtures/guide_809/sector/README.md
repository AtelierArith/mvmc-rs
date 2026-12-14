# Projected sectors in first-step Lanczos (#1001)

Each directory contains a standalone four-site input and C measurements.
The [projected update cases](../../projected_update_809/README.md)
supply the t-J transfer matrix for all paths, the t-J interactions for
paths 4 and 5, and the pair interaction and last five two-body Green rows
for path 6. The exchange on bond (0, 1) is set to 0.3125 in both t-J
models to avoid an ill-conditioned Lanczos fit at full filling.
All cases use the [guide input](../README.md)'s four translations,
one Gutzwiller parameter and one spin quadrature point. Path 4 uses its
two-electron restart. Paths 5 and 6 use the [four-electron restart](../corrected/four/zqp_opt.dat).

* Path 4 has two electrons and two holes. A hop into an occupied site
  is forbidden. Hops into holes contribute to the Hamiltonian.
* Path 5 has four electrons with exactly one per site. C attempted
  564 hops and accepted none in each run. Spin exchanges are allowed.
* Path 6 has two doublons. Pair hopping is allowed. The final direct
  Green row moves a complete pair and has a nonzero corrected value.
  A single hop that splits a pair is forbidden.

All six runs passed strict support checks. The 256 saved occupations
per case obey the sector restriction. Mode 1 uses guide epsilon 0.125
and reports 65, 76 and 2 floored samples for paths 4, 5 and 6 respectively.
Mode 2 measures one-body, direct two-body and factored two-body Green
functions with the guide off.

## Projection between operators

The transfer matrix contains both directions of each nearest-neighbor
hop for both spins. The one-body file includes both directions for
spin up on (0, 1). In 77, 158 and 29 of the corrected samples for
paths 4, 5 and 6 respectively, an up electron at 0 can hop to 1 under
the Pauli rule but the new configuration would violate the sector.
The reverse hop would restore the original state. Such a sequence must
not contribute to H² or to a Hamiltonian acting on a Green operator.

At full filling on path 5 and in the paired sector on path 6, all
off-diagonal one-body Green measurements vanish. The script below
also removes the entire transfer matrix in a separate run for each
of these cases and checks that C measurements are unchanged.

## Reproduction

The unmodified serial C mVMC 1.5.0 executable at
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` generated the measurements on
Linux x86_64 with GCC 13.3.0, OpenBLAS 0.3.26 and
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.
The [#805 probe](../../backflow_805/README.md) captured configurations,
projection counts, move counters, SFMT draw count and the next 624
words. Set `vmc` and `probe` to absolute paths as in the base case.
Run in Bash from the Rust root.

```bash
set -eu
dst="$PWD/tests/fixtures/guide_809/sector"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for dir in "$dst"/{4,5,6}/{guided,corrected}; do
  trial=$(mktemp -d)
  echo "$dir $trial"
  cd "$trial"
  cp "$dir"/*.def "$dir/zqp_opt.dat" .
  "$vmc" -e namelist.def zqp_opt.dat >c.log 2>&1
  mv output original
  "$probe" -e namelist.def zqp_opt.dat >probe.log 2>&1
  sed -e 's/[[:space:]]*$//' -e '/^$/d' state_dump_000.txt > "$dir/state.txt"
  for f in original/zvo_{out,ls_*,nzguide,cisajs*}_001.dat; do
    test -f "$f" || continue
    name=${f#original/}
    cmp "$f" "output/$name"
    sed -e 's/[[:space:]]*$//' -e '/^$/d' "$f" >"$dir/$name"
  done
  if [[ "$dir" != "$dst/4/"* ]]; then
    mv output instrumented
    sed -i '/^ *Trans /d' namelist.def
    "$vmc" -e namelist.def zqp_opt.dat >no-transfer.log 2>&1
    for f in "$dir"/zvo*.dat; do
      cmp "original/${f##*/}" "output/${f##*/}"
    done
  fi
done
```
