#!/usr/bin/env bash
# Build v1.5.0 and its SFMT probe in an empty working directory.
set -euo pipefail
src=$(realpath "${1:?expected a C v1.5.0 checkout with StdFace and pfapack}")
work=$(realpath "${2:?expected an empty directory for the extracted sources and builds}")
repo=$(cd "$(dirname "$0")/../.." && pwd)
if [[ -n $(ls -A "$work") ]]; then
  echo "Expected an empty build directory" >&2
  exit 1
fi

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
