#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source_file="${1:?absolute path to mVMC v1.5.0}/src/mVMC/rbm.c"
echo "bbe4a1ab7d6f3ab0cbaa41d6ffabe10f729ce5bc560a22802a6939e287fbd870  $source_file" | sha256sum -c - >&2
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
sed -n '125,184p' "$source_file" | sed 's/^inline /static inline /' >"$work/ratio.inc"
gcc -std=c11 -O3 -fno-fast-math -ffp-contract=off -fopenmp -I"$work" probe.c -lm -o "$work/probe"
OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE "$work/probe"
