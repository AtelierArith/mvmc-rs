#!/usr/bin/env bash
set -euo pipefail
src="${1:?C v1.5.0 checkout}/samples/GrandCanonical"
dst="${2:?new fixtures directory}"
mkdir "$dst"
for case in general ap s1; do
    source_dir="$src/APBC_chain/expert"
    if [[ "$case" == ap ]]; then source_dir="$src/AntiParallel"; fi
    if [[ "$case" == s1 ]]; then source_dir="$src/FiniteSpin/S1"; fi
    dir="$dst/$case"
    mkdir "$dir"
    for file in "$source_dir"/*.def; do
        sed 's/[[:space:]]*$//' "$file" > "$dir/${file##*/}"
    done
    sed -i -E 's/^NVMCCalMode .*/NVMCCalMode 1/;s/^NSROptItrStep .*/NSROptItrStep 1/;s/^NSROptItrSmp .*/NSROptItrSmp 1/;s/^NVMCWarmUp .*/NVMCWarmUp 8/;s/^NVMCInterval .*/NVMCInterval 1/;s/^NVMCSample .*/NVMCSample 64/' "$dir/modpara.def"
    sed 's/^NVMCCalMode 1/NVMCCalMode 0/' "$dir/modpara.def" >"$dir/modpara_opt.def"
    if [[ "$case" == s1 ]]; then sed -i "s/^DSROptStepDt .*/DSROptStepDt 0.002/" "$dir/modpara_opt.def"; fi
    sed -E '/(OneBodyG|TwoBodyG|NBodyG|AnomalousG)/d;s/modpara.def/modpara_opt.def/' "$dir/namelist.def" >"$dir/namelist_opt.def"
    if [[ "$case" == ap ]]; then sed -i "22s/^0 0$/0 1/" "$dir/orbitalidx.def"; fi
done
