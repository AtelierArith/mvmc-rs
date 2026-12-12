#!/usr/bin/env bash
# Generate C v1.5.0 PhysCal results and verify that the SFMT probe preserves them.
set -euo pipefail
vmc=$(realpath "${1:?expected unmodified vmc.out}")
probe=$(realpath "${2:?expected state probe vmc.out}")
dst=$(realpath "${3:?expected input directory from inputs.py}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for case in real complex projected spin; do
    cd "$work"
    cp -r "$dst/$case" "$case"
    cd "$case"
    if [[ $case == spin ]]; then
        sed 's/NLanczosSupportMode 1/NLanczosSupportMode 0/' modpara.def > strict.def
        sed 's/modpara.def/strict.def/' namelist.def > strict-list.def
        if "$vmc" -e strict-list.def zqp_opt.dat >strict.log 2>&1; then
            echo "Expected the strict support check to reject the nodal state" >&2
            exit 1
        fi
        grep 'power-Lanczos support mismatch' strict.log
        mv output strict-output
    fi
    "$vmc" -e namelist.def zqp_opt.dat >vmc.log
    mv output plain
    "$probe" -e namelist.def zqp_opt.dat >probe.log
    mkdir "$dst/$case/expected"
    for file in zvo_{out,ls_support,ls2_out,ls2_moment}_001.dat; do
        cmp "plain/$file" "output/$file"
        cp "plain/$file" "$dst/$case/expected/"
    done
    cp state_dump_000.txt "$dst/$case/expected/state.txt"
    if [[ $case == spin ]]; then
        cp strict-output/zvo_ls_support_001.dat "$dst/$case/expected/strict_support.dat"
    fi
done
