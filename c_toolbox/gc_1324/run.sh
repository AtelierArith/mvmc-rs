#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "${1:?pass mVMC v1.5.0 root}/src")
probe=$(realpath "$(dirname "$0")/cofactors.c")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
flags=(-O3 -fno-fast-math -ffp-contract=off -ffunction-sections)
gcc -I"$src/mVMC" "${flags[@]}" -I"$src/mVMC/include" -c "$probe" "$src/mVMC"/{gc_size,absolute_pfaffian}.c
g++ -DBLAS_EXTERNAL "${flags[@]}" -I"$src/common" -I"$src/common/deps" -c "$src/ltl2inv/ltl2inv.cc"
gfortran "${flags[@]}" -c "$src/common/pfapack_c.f90" "$src/pfapack/fortran"/{zsktrf,zlasktrf,zsktf2,zskr2,zskr2k}.f
gfortran -Wl,--gc-sections ./*.o -lopenblas -lstdc++ -o probe
OPENBLAS_NUM_THREADS=1 ./probe
