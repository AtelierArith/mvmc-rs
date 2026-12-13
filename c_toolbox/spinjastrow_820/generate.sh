#!/usr/bin/env bash
# Generate C 1.5.0 results from the checked-in SpinJastrow inputs.
set -euo pipefail
vmc=$(realpath "${1:?unmodified C vmc.out}")
probe=$(realpath "${2:?C vmc.out with the existing #181 state probe}")
out=$(realpath -m "${3:?output directory}")
root=$(cd "$(dirname "$0")/../.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$scratch/fixtures"/{lanczos2_809,gc_811}
cp -R "$root/tests/fixtures/lanczos2_809/real" "$scratch/fixtures/lanczos2_809/"
cp -R "$root/tests/fixtures/gc_811/general" "$scratch/fixtures/gc_811/"
cp -R "$root/tests/fixtures/spinjastrow_820" "$scratch/fixtures/"
for case in normal fsz gc normal-opt gc-opt; do
    (
        cd "$scratch/fixtures/spinjastrow_820/$case"
        mkdir output
        MVMC_GC_STATE_DUMP=state "$vmc" -e namelist.def initial.dat
        mkdir -p "$out/$case/expected"
        files=(output/zvo_out_001.dat)
        case "$case" in
            fsz) files+=(output/{zvo_cisajs_001,zvo_cisajscktalt_001}.dat) ;;
            gc) files+=(zvo_gc.dat output/{zvo_cisajs_001,zvo_cisajscktalt_001}.dat) ;;
            normal-opt) files+=(output/{zqp_opt,zqp_spinjastrow_opt}.dat) ;;
            gc-opt) files+=(zvo_gc.dat output/zqp_opt.dat) ;;
        esac
        for file in "${files[@]}"; do
            sed 's/[[:blank:]]*$//;/^$/d' "$file" > "$out/$case/expected/${file##*/}"
        done
        case "$case" in
            normal|fsz)
                "$probe" -e namelist.def initial.dat
                grep -E '^(ele_idx|ele_proj_cnt|ele_spn|counter|draws|next624) ' \
                    state_dump_000.txt > "$out/$case/state.txt"
                ;;
            gc)
                "$probe" -e namelist.def initial.dat
                awk '/^SAMPLE / { for (i=1;i <= $3+3;i++) printf "%s%s", $i, i == $3+3 ? ORS : OFS }' \
                    state.rank0 > "$out/$case/state.txt"
                grep -E '^(draws|next624) ' state_dump_000.txt > "$out/$case/rng.txt"
                ;;
        esac
    )
done
