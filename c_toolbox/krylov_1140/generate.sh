#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?provide C mVMC 1.5.0 source root}/src/mVMC"
sha256sum -c "$here/sources.sha256" >&2
driver="$here/probe.c"
extra=()
if [[ ${2:-} == fixed ]]; then
    sha256sum -c "$here/../krylov_1142/sources.sha256" >&2
    driver="$here/../krylov_1142/probe.c"
    extra=(classic_krylov_model.c -lm)
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
{
    sed -n '1,88p;158,189p' bounded_krylov_engine.c
    sed -n '197,202p' krylov_fock_reference.c
    sed -n '603,739p' bounded_krylov_engine.c
    cat "$driver"
} > "$tmp/probe.c"
gcc -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
    -DMVMC_ENABLE_POWER_LANCZOS_BOUNDED_ENGINE -Iinclude "$tmp/probe.c" "${extra[@]}" -o "$tmp/probe"
"$tmp/probe"
