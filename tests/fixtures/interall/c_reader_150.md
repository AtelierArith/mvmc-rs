# Canonical Expert InterAll reader in mVMC 1.5.0

`c_reader_150_delta.txt` records changes to the 463 independent payloads in
`c_reader.txt`. Each record starts with the original case name, followed by
`reject` or the replacement C output in the original encoding. All other
records retain the original expected results. Linux x86_64, glibc, GCC 13.3.0.
No BLAS, Julia or solver execution is involved in this standalone reader check.

The v1.5.0 canonical C reader rejects 102 previously accepted cases. Six more
cases differ on Linux because glibc consumes the exponent marker and sign in
an incomplete exponent such as `1e+`, then reads the next coefficient.
The older fixture was generated with Apple clang and the 1.4.0 reader.
The oracle uses canonical mode, so `GCAntiEnabled` is false.

Run from the repository root with `src` pointing to
`src/mVMC/readdef.c` at upstream v1.5.0 (`fbe4d1da`).
The SHA-256 check verifies the extraction boundaries before compiling.
Only the existing bounded test driver is reused.

```bash
set -eu
echo "13d6c20d98613d6d6ee9177e06cfa759fa3013b437d5090b668ce5b2ad6f81e6  $src" | sha256sum -c -
dir=$(mktemp -d)
cp c_toolbox/interall_reader.c "$dir"
{
    echo '#include <limits.h>
#include <errno.h>
#define GCAntiEnabled(...) 0'
    sed -n '165,185p;418,421p;3353,3413p;3955,3967p;5407,5446p' "$src"
} > "$dir/interall_reader_upstream.inc"
cc -std=c11 -O0 -ffp-contract=off "$dir/interall_reader.c" -o "$dir/reader"
grep -v '^#' tests/fixtures/interall/c_reader.txt |
while read -r name sites sz accepted width; do
    read -r payload
    read -r old
    echo "$payload" | xxd -r -p > "$dir/input"
    "$dir/reader" "$sites" "$sz" "$dir/input" > "$dir/out" 2>/dev/null
    read -r valid n status < "$dir/out"
    if [[ $valid == 1 && $status == 0 ]]; then
        rows=$(tail -n +2 "$dir/out" | paste -sd '|')
        if [[ $accepted != 1 || $rows != "$old" ]]; then
            echo "$name $rows"
        fi
    elif [[ $accepted == 1 ]]; then
        echo "$name reject"
    fi
done > tests/fixtures/interall/c_reader_150_delta.txt
```
