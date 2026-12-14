# Intersite terms for first-step Lanczos (#991)

These two measurements add the same four CoulombInter and three Hund
couplings to the [guided case](../README.md) and the [four-electron
corrected case](../corrected/README.md). Both signs occur in each file.
The pairs (0, 1) and (1, 3) appear in opposite orientations across the
two files and (2, 0) in the same orientation. The original on-site U
and 17 transfer rows remain in place.

* `guided` uses the original two-electron input with
  `DLanczosGuideEps 0.125`. There is only one electron of each spin,
  so the same-spin Hund terms vanish. The intersite Coulomb terms change
  the weighted energy and moments. The full state dump and the guide
  statistics match `../expected/state.txt` and `../expected/zvo_nzguide_001.dat`.
* `corrected` uses `NLanczosMode 2` and the four-electron restart.
  Both interactions contribute with two electrons per spin. The saved
  electron indices and all three ordinary Green files match
  `../corrected/four`. The three corrected Green files here include
  the intersite contributions.

Each case passed the C strict support check for all 256 samples. Only
the outputs that change are stored here. The script checks equality of
the reused files after normalizing whitespace.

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
dst="$PWD/tests/fixtures/guide_809/intersite"
work=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for kind in guided corrected; do
  mkdir "$work/$kind"
  cd "$work/$kind"
  cp "$dst"/../*.def "$dst"/../zqp_opt.dat "$dst"/{coulombinter,hund}.def .
  if test "$kind" = corrected; then
    cp "$dst"/../corrected/*.def .
    cp "$dst"/../corrected/four/{modpara.def,greentwo.def,zqp_opt.dat} .
    base="$dst/../corrected/four"
  else
    base="$dst/../expected"
  fi
  printf 'CoulombInter coulombinter.def\nHund hund.def\n' >>namelist.def
  "$vmc" -e namelist.def zqp_opt.dat >c.log 2>&1
  mv output original
  "$probe" -e namelist.def zqp_opt.dat >probe.log 2>&1
  grep '^ele_idx ' state_dump_000.txt >ele_idx
  grep '^ele_idx ' "$base/state.txt" >expected_idx
  cmp ele_idx expected_idx
  if test "$kind" = guided; then
    sed -e 's/[[:space:]]*$//' -e '/^$/d' state_dump_000.txt >normalized
    cmp "$base/state.txt" normalized
  fi
  mkdir -p "$dst/$kind"
  for f in original/zvo_{out,ls_*}_001.dat; do
    name=${f#original/}
    cmp "$f" "output/$name"
    sed -e 's/[[:space:]]*$//' -e '/^$/d' "$f" >"$dst/$kind/$name"
  done
  if test "$kind" = guided; then
    files=(zvo_nzguide_001.dat)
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
