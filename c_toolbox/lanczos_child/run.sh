#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "${1:?pass the mVMC 1.5.0 checkout}/src" && pwd)
(cd "$src" && sha256sum --check "$here/SHA256SUMS")
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
extract_child() {
    local name=$1 first=$2 last=$3
    local file="mVMC/$name.c"
    {
        sed -n '1,27p' "$src/$file"
        printf '/* %s lines %s–%s, SHA-256 %s */\n' "$file" "$first" "$last" \
            "$(awk -v f="$file" '$2 == f { print $1 }' "$here/SHA256SUMS")"
        sed -n "${first},${last}p" "$src/$file"
    } > "$out/$name.inc"
}
extract_child locgrn_real 350 451
extract_child locgrn 341 443
extract_child locgrn_fsz 2018 2119
f="$src/pfapack/fortran"
routines=("$f"/{d,z}{skpfa,sktrf,lasktrf,sktf2,skr2,skr2k,sktrd,lasktrd,sktd2,skmv}.f)
for opt in 0 2; do
    gcc -std=c11 -O"$opt" -ffp-contract=off -I"$out" -I"$src/mVMC/include" \
        -c "$here/probe.c" -o "$out/probe.o"
    gfortran -O"$opt" -ffp-contract=off "$out/probe.o" "$src/common/pfapack_c.f90" \
        "${routines[@]}" -lopenblas -o "$out/probe"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$out/probe"
done
