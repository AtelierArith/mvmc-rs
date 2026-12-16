#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?provide the mVMC v1.5.0 source root}/src/mVMC"
sha256sum -c "$here/sources.sha256" >&2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed -n '1227,1236p' power_lanczos_stabilized.c >"$tmp/local.inc"
sed -n '1318,1322p' power_lanczos_stabilized.c >"$tmp/rescale.inc"
sed -n '1329,1342p' power_lanczos_stabilized.c >"$tmp/finish.inc"
gcc -std=c11 -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
    -I"$tmp" "$here/probe.c" -lm -o "$tmp/probe"
"$tmp/probe"
