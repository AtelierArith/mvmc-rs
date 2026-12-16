#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?provide the mVMC v1.5.0 source root}/src/mVMC"
sha256sum -c "$here/sources.sha256" >&2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
gcc -std=c11 -O3 -fno-fast-math -ffp-contract=off -ffunction-sections -fdata-sections \
    -DMVMC_ENABLE_POWER_LANCZOS_P5_CORE -DMVMC_ENABLE_POWER_LANCZOS_BOUNDED_ENGINE \
    -DBLAS_EXTERNAL -D_lapack -I. -Iinclude -I../common \
    "$here/probe.c" krylov_gevp_solver.c -Wl,--gc-sections -lopenblas -lm -o "$tmp/probe"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$tmp/probe"
