#!/usr/bin/env bash
# Run from the repository root with an external C v1.5.0 checkout and a fresh output path.
set -euo pipefail

src=$(realpath "${1:?expected path to C v1.5.0}")
dst=$(realpath -m "${2:?expected a new output directory}")
repo=$PWD
mkdir "$dst"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

c_toolbox/physcal_native/build150.sh "$src" "$work"

cp -r "$repo/tests/fixtures/backflow_805/inputs" "$work/parity"
cd "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd parity
for suffix in "" _complex _opt _opt_complex _ap_complex _nbody_complex _plain_complex _ls _ls_complex _opt_multi_complex; do
  case "$suffix" in _plain_complex) init=plain.dat ;; *complex) init=complex.dat ;; *) init=init.dat ;; esac
  target=expected$suffix
  ../gcc/src/mVMC/vmc.out -e namelist$suffix.def "$init" >run$suffix.log
  mv output "$target"
  case "$suffix" in
    *opt*) ;;
    *)
      ../probe/src/mVMC/vmc.out -e namelist$suffix.def "$init" >probe$suffix.log
      for file in output/{zvo_out*,zvo_cis*,zvo_ls*}.dat; do
        test -f "$file" || continue
        cmp "$file" "$target/${file##*/}"
      done
      mv state_dump_000.txt "$target/state.txt"
      mv output "probed$suffix"
      ;;
  esac
done
cmp probed_nbody_complex/zvo_NBodyG_001.dat expected_nbody_complex/zvo_NBodyG_001.dat
cmp probed_plain_complex/zvo_NBodyG_001.dat expected_plain_complex/zvo_NBodyG_001.dat
for file in expected_complex/{state.txt,zvo_cis*.dat}; do
  cmp "$file" "expected_nbody_complex/${file##*/}"
done

for dir in expected*; do
  mkdir "$dst/$dir"
  for file in "$dir"/{zvo_out_001.dat,zvo_cis*.dat,zvo_NBodyG*.dat,zvo_ls*.dat,zqp*opt.dat,state.txt}; do
    if test -f "$file"; then
      sed -e 's/[[:space:]]*$//' -e '/^$/d' "$file" > "$dst/$file"
    fi
  done
  awk 'NR>1{print $1,$2,$3,$4,$5,$6,$7}' "$dir"/zvo_time_001.dat > "$dst/$dir/time.txt"
done
cmp "$dst/expected_complex/time.txt" "$dst/expected_nbody_complex/time.txt"
rm "$dst/expected_nbody_complex/"{state.txt,zvo_cis*.dat,time.txt}
