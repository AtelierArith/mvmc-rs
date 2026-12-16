#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src=$(realpath "${1:?path to C mVMC 1.5.0}/src/mVMC")
sha="$PWD/sources.sha256"
(cd "$src" && sha256sum -c "$sha" >&2)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
sed -n '2365,2389p' "$src/readdef.c" >"$work/check.inc"
gcc -std=c11 -O3 -fno-fast-math -ffp-contract=off \
    -DMVMC_ENABLE_POWER_LANCZOS_BOUNDED_ENGINE -I"$src/include" -I"$work" \
    probe.c "$src/classic_krylov_model.c" -lm -o "$work/probe"
"$work/probe" | tr ' ' '\t'
