#!/usr/bin/env bash
# Regenerate only the v1.5.0 loading expectations, retaining the C SFMT fixtures.
set -euo pipefail
reader="$1/src/mVMC/parameter.c"
echo "19045b6b9d1dd31e9a648d77e524eeba17043af70ff68a7bfcbda9ca662e29f2  $reader" | sha256sum -c - >&2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed -n '99,195p' "$reader" > "$tmp/reader.inc"
gcc -std=c11 -O0 -ffp-contract=off -I"$tmp" c_toolbox/restart_813/probe.c -o "$tmp/probe"
# Historical record fixtures have a single payload line with no row boundaries.
# Restore one line per vector and set only real-correlation imaginary parts to 0.
awk 'NR%4==2 {name=$1; n=$2+$3+$4+$5; g=$2?2:0; j=$2?3:0}
     NR%4==3 {print name,n,g,j,$0}' tests/fixtures/initial_records/c_records.txt > "$tmp/list"
awk 'NR%6==2 {name=$1; mode=$6; n=6; for(i=7;i<=NF;++i)n+=$i}
     NR%6==4 && mode!="init" {gsub(/[|]/," ");print name,n,2,0,$0}' tests/fixtures/rbm/c_parameters.txt >> "$tmp/list"
while read -r name n gutz jast payload; do
    echo "$name"
    awk -v w=$((6+3*n)) -v r=$((gutz+jast)) '{
        if(NF%w)exit 2;
        for(i=1;i<=NF;i++){
            k=(i-1)%w;
            if(k>=6 && k<6+3*r && k%3==1)$i=0;
            printf "%s%s",$i,k==w-1?"\n":" "
        }
    }' <<< "$payload" > "$tmp/restart"
    tr '\n' '|' < "$tmp/restart"
    echo
    "$tmp/probe" "$n" "$gutz" "$jast" "$tmp/restart"
done < "$tmp/list"
