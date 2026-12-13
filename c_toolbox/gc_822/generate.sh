#!/usr/bin/env bash
set -euo pipefail
reference=$(realpath "${1:?provide the C mVMC v1.5.0 checkout}")
repo=$(cd "$(dirname "$0")/../.." && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
src="$reference/src/mVMC"
sed -n '197,225p;397,412p' "$src/vmcmake_gc.c" > "$build/proposals.inc"
cc -std=c11 -O2 -ffp-contract=off -I "$src" -I "$build" \
    "$repo/c_toolbox/gc_822/fixture.c" "$src/gc_config.c" "$src/gc_antiparallel.c" \
    -lm -o "$build/gc_proposals"
"$build/gc_proposals"
