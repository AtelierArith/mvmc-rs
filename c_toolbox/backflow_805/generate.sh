#!/usr/bin/env bash
# Run from the repository root with an external C v1.5.0 checkout and a fresh output path.
set -euo pipefail

src=$(realpath "${1:?expected path to C v1.5.0}")
dst=$(realpath -m "${2:?expected a new output directory}")
repo=$PWD
mkdir "$dst"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

revision=fbe4d1daeb152874e498d52a53259f3c6c0b290c
git -C "$src" archive "$revision" | tar -x -C "$work"
for dep in src/StdFace src/pfapack; do
  pin=$(git -C "$src" rev-parse "$revision:$dep")
  git -C "$src/$dep" archive "$pin" | tar -x -C "$work/$dep"
done

build() {
  CC=gcc CXX=g++ cmake -S "$work" -B "$work/$1" \
    -DCMAKE_DISABLE_FIND_PACKAGE_MPI=ON -DBLA_VENDOR=OpenBLAS -DUSE_GEMMT=OFF \
    -DGIT_SUBMODULE_UPDATE=OFF -DTesting=OFF -DMVMC_GC_REFINEMENT=OFF
  cmake --build "$work/$1" -j8 --target vmc.out
}

build gcc
# Only context changed in vmcmain.c. Reuse the SFMT state probe from #181.
sed -e 's/^   int rank;$/   int correctedInfo;/' \
    -e 's/^     WeightAverageWE(comm_parent);$/     if(FlagLanczosGuide) WeightAverageNearZeroGuide(comm_parent);/' \
    -e 's/^     WeightAverageGreenFunc/     const size_t lanczosSampleCount = WeightAverageGreenFunc/' \
    "$repo/c_toolbox/physcal_native/state_dump.patch" | patch -F0 -d "$work" -p1
build probe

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
