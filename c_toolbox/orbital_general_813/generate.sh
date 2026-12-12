#!/usr/bin/env bash
# Run from the Rust repo root with a clean v1.5.0 source tree as argument.
set -euo pipefail
reader="$1/src/mVMC/readdef.c"
echo "13d6c20d98613d6d6ee9177e06cfa759fa3013b437d5090b668ce5b2ad6f81e6  $reader" | sha256sum -c - >&2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# LineTailIsWhitespace, ReadBuffIntCmpFlg and CountLineTokens through
# GetInfoOrbitalGeneralAP inclusive (v1.5.0 fbe4d1da).
sed -n '154,163p;/^char \*ReadBuffIntCmpFlg(FILE/,/^}/p;5677,5965p' "$reader" > "$tmp/reader.inc"
gcc -std=c11 -O0 -I"$tmp" c_toolbox/orbital_general_813/probe.c -o "$tmp/probe"
while read -r name nsite ap _; do
    read -r row
    read -r indices
    read -r signs
    read -r flags
    if [[ $ap == 1 ]]; then
        if result=$(printf '%s' "$row" | tr '|' '\n' | "$tmp/probe" "$nsite"); then
            echo "$name $result"
        else
            [[ $? == 1 ]] || exit 2
            echo "$name rejected"
        fi
    fi
done < <(tail -n +2 tests/fixtures/orbital_general/c_general_reader.txt)
