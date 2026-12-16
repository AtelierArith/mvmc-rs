#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
src=$(realpath "${1:?C mVMC source tree}/src/mVMC")
build=$(realpath "${2:?CMake build directory}/src/mVMC")
out=$(realpath "${3:?existing destination directory}")
inputs=$(realpath "${4:-$repo/tests/fixtures/lanczos2_809/real}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$src"
sha256sum -c "$here/sources.sha256"
gcc -std=c11 -O3 -ffunction-sections -fdata-sections -ffp-contract=off -fno-fast-math \
    -DMVMC_ENABLE_POWER_LANCZOS_P5_CORE -DMVMC_ENABLE_POWER_LANCZOS_BOUNDED_ENGINE \
    -Iinclude "$here/controls.c" absolute_pfaffian.c krylov_final_state.c \
    -Wl,--gc-sections -lm -o "$tmp/control"
"$tmp/control" >"$out/controls.tsv"

# Record pending and committed SplitMix states around the original sampler call.
sed -e '1i#include <stdio.h>' \
    -e '166i\  fprintf(stderr,"step %llu %llu %llu %llu %.17g ",(unsigned long long)rng->state,(unsigned long long)rng->draws,(unsigned long long)current_words[0],(unsigned long long)proposal_words[0],proposal.uniform);' \
    -e '170i\  fprintf(stderr,"%d %llu %llu ",status,(unsigned long long)proposal.rng_after.state,(unsigned long long)proposal.rng_after.draws);' \
    -e '179i\    fprintf(stderr,"%llu %llu\\n",(unsigned long long)rng->state,(unsigned long long)rng->draws);' \
    -e '188i\  fprintf(stderr,"%llu %llu\\n",(unsigned long long)rng->state,(unsigned long long)rng->draws);' \
    krylov_final_state_chain.c >"$tmp/krylov_final_state_chain.c"
sed -e '1i#include <stdio.h>' \
    -e '938i\  fprintf(stderr,"%d %d ",proposal.final_state.amplitude.state,proposal.final_state.hamiltonian_amplitude.state);' \
    krylov_final_state.c >"$tmp/krylov_final_state.c"

cd "$build"
cp CMakeFiles/vmc.out.dir/link.txt "$tmp/link"
for file in krylov_final_state_chain krylov_final_state; do
    gcc -I"$src" $(sed -nE 's/^C_(DEFINES|INCLUDES|FLAGS) = (.*)/\2/p' CMakeFiles/vmc.out.dir/flags.make) \
        -c "$tmp/$file.c" -o "$tmp/$file.o"
    sed -i "s@CMakeFiles/vmc.out.dir/$file.c.o@$tmp/$file.o@" "$tmp/link"
done
sed -i "s@-o vmc.out@-o $tmp/probe.out@" "$tmp/link"
bash "$tmp/link"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for order in 1 2; do
    mkdir "$tmp/$order"
    cd "$tmp/$order"
    cp "$inputs"/*.def "$inputs/zqp_opt.dat" .
    sed -i '/CoulombIntra/d' namelist.def
    sed -i "s/^NLanczosStep.*/NLanczosStep $order/" modpara.def
    echo 'NLanczosEstimatorMode 1' >>modpara.def
    head -5 "$inputs/trans.def" | sed '2cNTransfer 4' > trans.def
    for i in 0 1 2 3; do
        weight=-0.5
        if (( i < order )); then weight=1.5; fi
        echo "$i 0 $i 0 $weight 0" >>trans.def
    done
    cp trans.def "$out/trans$order.def"
    for exe in "$build/vmc.out" "$tmp/probe.out"; do
        mkdir output
        code=0
        "$exe" -e namelist.def zqp_opt.dat >stdout 2>stderr || code=$?
        test "$code" -eq 1
        grep -qF 'Error: stabilized power-Lanczos failed: amplitude failure.' stderr
        test -f output/zvo_pl_out_001.dat && test ! -s output/zvo_pl_out_001.dat || exit 1
        mv output "$(basename "$exe").output"
    done
    awk '/^step / {if (NF!=13) exit 1; sub(/^step /,""); gsub(/ /,"\t"); print}' stderr >"$out/order$order.tsv"
    tail -1 "$out/order$order.tsv" | awk '$8==5 && $1==$11 && $2==$12 {ok=1} END {exit !ok}'
done
