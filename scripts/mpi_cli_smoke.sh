#!/usr/bin/env bash
# Live MPICH smoke test of the MPI-enabled CLI (issues #613, #785); build it first
# (`cargo build -p mvmc-cli --features mpi`). For 2 and 4 ranks, Opt and PhysCal on a real and
# a complex input must exit 0 on every rank, print no error or panic, and write zvo_out*.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "usage: $0 PATH_TO_MPI_CLI" >&2
    exit 2
fi
binary=$(realpath "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
launcher=${MVMC_MPI_LAUNCHER:-/opt/mpich/bin/mpirun}
test -x "$binary"
test -x "$launcher"
out=$(mktemp -d "${TMPDIR:-/tmp}/mvmc-mpi-smoke.XXXXXXXX")
trap 'rm -rf "$out"' EXIT
physcal="$root/tests/fixtures/native_c_physcal_181"
for ranks in 2 4; do
    for mode in opt phys-real phys-cmp; do
        label="$ranks-$mode"
        case "$mode" in
            opt) args=("$root/tests/fixtures/issue347_varbin/opt_inputs/namelist.def" --nsteps 1 --nsmp 1) ;;
            phys-real) args=("$physcal/hubbard_chain_real/inputs/namelist.def"
                             --physcal "$physcal/hubbard_chain_real/zqp_opt.dat") ;;
            phys-cmp) args=("$physcal/heisenberg_chain_cmp/inputs/namelist.def"
                            --physcal "$physcal/heisenberg_chain_cmp/zqp_opt.dat") ;;
        esac
        set +e
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 MVMC_RS_INNER_THREADS=1 \
            timeout --kill-after=5s 60s "$launcher" -n "$ranks" "$binary" "${args[@]}" \
            --out-dir "$out/result-$label" > "$out/$label.log" 2>&1
        status=$?
        set -e
        if [[ "$status" != 0 ]] || grep -Eq '^error|panicked' "$out/$label.log" \
            || ! compgen -G "$out/result-$label/zvo_out*.dat" > /dev/null; then
            printf 'failed: %s status=%s\n' "$label" "$status" >&2
            cat "$out/$label.log" >&2
            exit 1
        fi
        printf '%s: passed\n' "$label"
    done
done
