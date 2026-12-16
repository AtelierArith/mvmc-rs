#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?provide mVMC v1.5.0 source root}/src/mVMC"
sha256sum -c "$here/sources.sha256" >&2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
gcc -std=c11 -O3 -Wall -Wextra -Werror -Wno-unused-parameter -fno-fast-math -ffp-contract=off \
    -Iinclude -I. "$here/probe.c" -lm -o "$tmp/probe"
"$tmp/probe" "${2:?choose solve or alpha}" 2>"$tmp/log" || { cat "$tmp/log" >&2; exit 1; }
