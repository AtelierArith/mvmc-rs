#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?provide C mVMC 1.5.0 source root}/src/mVMC"
sha256sum -c "$here/sources.sha256" >&2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed -n '1,5p;14p;19,38p;57,354p' physcal_lanczos2.c >"$tmp/support.c"
gcc -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
    -Iinclude "$tmp/support.c" "$here/probe.c" -lm -o "$tmp/probe"
LC_ALL=C "$tmp/probe"
