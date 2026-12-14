# Double hops for first-step Lanczos (#993)

These cases extend the [intersite Hamiltonian](../intersite/README.md)
with PairHop between 0 and 1, Exchange between 2 and 0, and four
Hermitian pairs in InterAll. The pairs cover opposite-spin and same-spin
double hops on four distinct sites, a repeated down-spin orbital at site
2, and an up-spin density at 1 multiplying a down-spin hop.

* `guided` uses the [two-electron guide](../README.md) with epsilon
  0.125. The full probe state and guide statistics match `../expected`.
* `corrected` uses the [four-electron measurement](../corrected/README.md)
  in mode 2. Both directions of every interaction occur in the samples.
  Counting allowed actions on all 256 saved occupations gives 5 and 53
  pair moves from 0 and 1, and 25 and 19 exchanges with the up-spin
  electron at 0 and 2 respectively. Applying the four operators of each
  InterAll row from right to left, rejecting creation on occupied orbitals
  and annihilation on empty ones, gives 28, 18, 39, 7, 88, 26, 65 and 23
  allowed actions in file order.
* `nodal` uses the two-electron cancellation projection in mode 2.
  Same-spin double hops on distinct sites vanish with one electron per
  spin. Opposite-spin double hops still act in both directions.

All three runs passed C strict support checks. Both mode 2 cases reuse
the electron indices and ordinary Green measurements from
`../corrected/four` and `../corrected/nodal` respectively. The script
checks the reused data and captures all three corrected Green files.

## Reproduction

The serial C mVMC 1.5.0 executable at
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` supplied the measurements,
with the [#805 probe](../../backflow_805/README.md) for saved samples.
The Linux x86_64 run used GCC 13.3.0, OpenBLAS 0.3.26 and
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`. Set `vmc`
and `probe` to absolute paths as in the guided case. Run in Bash from
the repository root.

```bash
set -eu
dst="$PWD/tests/fixtures/guide_809/double_hops"
work=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for kind in guided corrected nodal; do
  mkdir "$work/$kind"
  cd "$work/$kind"
  cp "$dst"/../*.def "$dst"/../zqp_opt.dat "$dst"/../intersite/*.def "$dst"/*.def .
  base="$dst/../expected"
  if test "$kind" != guided; then
    cp "$dst"/../corrected/*.def .
    if test "$kind" = corrected; then
      base="$dst/../corrected/four"
      cp "$base"/{modpara.def,greentwo.def,zqp_opt.dat} .
    else
      base="$dst/../corrected/nodal"
      cp cancel_qptransidx.def qptransidx.def
      cp "$dst"/../cancel.dat zqp_opt.dat
    fi
  fi
  printf 'CoulombInter coulombinter.def\nHund hund.def\n' >>namelist.def
  printf 'PairHop pairhop.def\nExchange exchange.def\nInterAll interall.def\n' >>namelist.def
  "$vmc" -e namelist.def zqp_opt.dat >c.log 2>&1
  mv output original
  "$probe" -e namelist.def zqp_opt.dat >probe.log 2>&1
  grep '^ele_idx ' state_dump_000.txt >ele_idx
  grep '^ele_idx ' "$base/state.txt" >expected_idx
  cmp ele_idx expected_idx
  mkdir -p "$dst/$kind"
  for f in original/zvo_{out,ls_*}_001.dat; do
    name=${f#original/}
    cmp "$f" "output/$name"
    sed -e 's/[[:space:]]*$//' -e '/^$/d' "$f" >"$dst/$kind/$name"
  done
  if test "$kind" = guided; then
    files=(zvo_nzguide_001.dat)
    sed -e 's/[[:space:]]*$//' -e '/^$/d' state_dump_000.txt >normalized
    cmp "$base/state.txt" normalized
  else
    files=(zvo_cisajs{,cktalt,cktaltex}_001.dat)
  fi
  for f in "${files[@]}"; do
    cmp "original/$f" "output/$f"
    sed -e 's/[[:space:]]*$//' -e '/^$/d' "original/$f" >normalized
    cmp "$base/$f" normalized
  done
done
```
