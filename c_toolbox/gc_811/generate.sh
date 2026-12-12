#!/usr/bin/env bash
# Run after inputs.sh, pointing to the unmodified C binary and #181 probe.
set -euo pipefail
vmc=$(realpath "${1:?unmodified vmc.out}")
probe=$(realpath "${2:?probe vmc.out}")
dst=$(realpath "${3:?input directory}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for case in general ap s1; do
    for suffix in "" _opt; do
        dir="$work/$case$suffix"
        target="$dst/$case/expected$suffix"
        mkdir "$dir" "$target"
        cp "$dst/$case"/*.def "$dir"
        cd "$dir"
        MVMC_GC_STATE_DUMP=state "$vmc" -e "namelist$suffix.def" initial.def >run.log
        if [[ -z $suffix ]]; then
            mkdir probe
            cp ./*.def probe
            (cd probe && "$probe" -e namelist.def initial.def >run.log)
            cmp zvo_gc.dat probe/zvo_gc.dat
            cp state.rank0 "$target/state.txt"
            grep -E '^(draws|next624) ' probe/state_dump_000.txt > "$target/rng.txt"
        else
            cmp state.rank0 "$dst/$case/expected/state.txt"
            test -s output/zqp_opt.dat
        fi
        for file in zvo_gc.dat output/{zvo_out_001,zqp_opt,zvo_cis*,zvo_anomalousg*,zvo_NBodyG*}.dat; do
            test -f "$file" || continue
            if [[ -z $suffix ]]; then cmp "$file" "probe/$file"; fi
            sed 's/[[:space:]]*$//;/^$/d' "$file" > "$target/${file##*/}"
        done
    done
done
