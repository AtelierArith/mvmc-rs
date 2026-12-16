#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
src=$1/src/mVMC
(cd "$src" && sha256sum -c "$here/sources.sha256" >&2)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -std=c11 -O2 -fno-fast-math -ffp-contract=off -ffunction-sections -fdata-sections \
    -DMVMC_ENABLE_POWER_LANCZOS_BOUNDED_ENGINE -DMVMC_ENABLE_POWER_LANCZOS_P5_CORE \
    -I"$src" -I"$src/include" -I"$src/../common" "$here/probe.c" \
    "$src/krylov_matrix_measurement.c" "$src/krylov_streaming_statistics.c" \
    -Wl,--gc-sections -lm -o "$tmp/probe"
"$tmp/probe"
