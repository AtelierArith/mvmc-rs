#!/usr/bin/env bash
set -eu
vmc=$(realpath "$1")
fixtures=$(realpath "$(dirname "$0")/../../tests/fixtures/gc_811")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for case in general ap s1; do
  dir="$fixtures/$case"
  sed -E 's/^NLanczosMode +0/NLanczosMode 1\nNLanczosEstimatorMode 1/' \
    "$dir/modpara.def" > "$dir/modpara_pl.def"
  sed -E '/(BodyG|Anomalous|PairHop|Exchange|InterAll)/d; s/modpara.def/modpara_pl.def/' \
    "$dir/namelist.def" > "$dir/namelist_pl.def"
  if [[ $case = s1 ]]; then sed -i "/^Trans /d" "$dir/namelist_pl.def"; fi
  mkdir "$work/$case"
  (
    cd "$work/$case"
    cp "$dir"/*.def .
    "$vmc" -e namelist_pl.def initial.def
    mkdir -p "$dir/expected_pl"
    cp output/zvo_{gc_pl_number,pl_out}_001.dat "$dir/expected_pl/"
  )
done
if [[ $# -gt 1 ]]; then
  refined=$(realpath "$2")
  dir="$fixtures/s1"
  sed '/^TransSym/a Trans trans.def' "$dir/namelist_pl.def" > "$dir/namelist_refine.def"
  cd "$work/s1"
  cp "$dir/namelist_refine.def" .
  if "$vmc" -e namelist_refine.def initial.def > log 2>&1; then exit 1; fi
  grep 'stage=final-warm-up .*amplitude_state=numeric_zero' log
  "$refined" -e namelist_refine.def initial.def
  mkdir -p "$dir/expected_refine"
  cp output/zvo_{gc_pl_number,pl_out}_001.dat "$dir/expected_refine/"
fi
