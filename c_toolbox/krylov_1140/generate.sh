#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?provide C mVMC 1.5.0 source root}/src/mVMC"
sha256sum -c "$here/sources.sha256" >&2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
{
    sed -n '1,88p;158,189p' bounded_krylov_engine.c
    sed -n '197,202p' krylov_fock_reference.c
    sed -n '603,739p' bounded_krylov_engine.c
    cat "$here/probe.c"
} > "$tmp/probe.c"
gcc -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
    -DMVMC_ENABLE_POWER_LANCZOS_BOUNDED_ENGINE -Iinclude "$tmp/probe.c" -o "$tmp/probe"
"$tmp/probe"
