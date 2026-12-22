#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "${1:?Pass the path to mVMC 1.5.0}/src")
(cd "$src" && sha256sum --check --quiet "$here/SHA256SUMS")

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
sed -n '1,27p;38,111p' "$src/mVMC/matrix.c" > full.inc
flags=(-O2 -fno-fast-math -ffp-contract=off -ffunction-sections)
gcc -std=c11 -I. -I"$src/mVMC/include" "${flags[@]}" -c "$here/probe.c"
g++ -DBLAS_EXTERNAL "${flags[@]}" -I"$src/common" -I"$src/common/deps" \
    -c "$src/ltl2inv"/{ltl2inv,ilaenv_lauum}.cc
gfortran "${flags[@]}" -c "$src/common/pfapack_c.f90" "$src/ltl2inv/ilaenv_wrap.f90" \
    "$src/pfapack/fortran"/{d,z}{sktrf,lasktrf,sktf2,skr2,skr2k}.f
gfortran -Wl,--gc-sections ./*.o -lopenblas -lstdc++ -o probe
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./probe "${@:2}"
