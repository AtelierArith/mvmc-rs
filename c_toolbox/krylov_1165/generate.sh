#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
base="$repo/tests/fixtures/lanczos2_809/real"
src=$(realpath "${1:?mVMC 1.5.0 source root}/src/mVMC")
build=$(realpath "${2:?CMake build root}/src/mVMC")
out=$(realpath "${3:?existing empty destination directory}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$src"
sha256sum -c "$here/sources.sha256"
if [[ ${4:-} == 1166 ]]; then sha256sum -c "$here/../krylov_1166/sources.sha256"; fi
f=power_lanczos_independent_driver
sed -e '1i#include <stdio.h>' \
    -e '358i\    fprintf(stderr,"eval %llu %d %d %d %d %d %d %d ",(unsigned long long)words[0],snapshot->amplitude.q[0].state,snapshot->amplitude.q[1].state,snapshot->amplitude.r[0].state,snapshot->amplitude.r[1].state,snapshot->phi.state,snapshot->h_phi.state,status);' \
    -e '644i\        fprintf(stderr,"terms %llu\\n",(unsigned long long)physical_row_terms);' \
    -e '655i\            fprintf(stderr,"boot %llu %llu %d %d -\\n",(unsigned long long)final_rng.state,(unsigned long long)final_rng.draws,status,final_origin_is_node);' \
    -e '385i\        fprintf(stderr,"step %llu %llu %d %d %.17g\\n",(unsigned long long)rng->state,(unsigned long long)rng->draws,status,proposal_is_node,draw.uniform);' \
    "$f.c" >"$tmp/$f.c"
cd "$build"
gcc -I"$src" $(sed -nE 's/^C_(DEFINES|INCLUDES|FLAGS) = (.*)/\2/p' CMakeFiles/vmc.out.dir/flags.make) \
    -c "$tmp/$f.c" -o "$tmp/$f.o"
sed -e "s@CMakeFiles/vmc.out.dir/$f.c.o@$tmp/$f.o@" -e "s@-o vmc.out@-o $tmp/probe.out@" \
    CMakeFiles/vmc.out.dir/link.txt > "$tmp/link"
bash "$tmp/link"
cd "$out"
cp "$repo/tests/fixtures/krylov_1160/trans1.def" ls.def
sed '/^NLanczosStep/cNLanczosStep 1' "$base/modpara.def" >modpara.def
echo 'NLanczosEstimatorMode 1' >>modpara.def
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cases=(scaled mixed clean hollow same resolved)
if [[ ${4:-} == 1166 ]]; then
    source "$here/../krylov_1166/cases.sh"
    cases=(clean split spectator zero directed asymmetric)
elif [[ ${4:-} == 1167 ]]; then
    cases=(scaled mixed near_scaled near_mixed compact balanced)
fi
for name in "${cases[@]}"; do
    mkdir "$out/$name"
    cd "$out/$name"
    awk '$1=="ModPara" {print "ModPara ../modpara.def"; next}
         $1!="Trans" && $1!="CoulombIntra" {print $1,"../../lanczos2_809/real/"$2}' \
        "$base/namelist.def" >namelist.def
    echo 'LsTrans ../ls.def' >>namelist.def
    restart="$base/zqp_opt.dat"
    case "$name" in
        compact|balanced)
            x=0
            if [[ "$name" == balanced ]]; then x=1; fi
            source "$here/../krylov_1167/two_site.sh"
            restart=initial.def ;;
        near_mixed|mixed|clean|resolved|split|spectator|zero|directed|asymmetric)
            echo 'InterAll interall.def' >>namelist.def
            head -5 ../ls.def | sed '2cNInterAll 3' >interall.def
            cat >>interall.def <<'END'
1 0 1 0 2 0 2 0 2 0
1 0 1 0 3 0 3 0 2 0
2 0 2 0 3 0 3 0 2 0
END
            if [[ "$name" == mixed || "$name" == near_mixed || "$name" == resolved ]]; then
                sed -i '2cNInterAll 5' interall.def
                echo '0 0 0 0 2 0 2 0 1 0' >>interall.def
                echo '0 0 0 0 2 0 2 0 -1 0' >>interall.def
                if [[ "$name" == resolved ]]; then sed -i '9s/1 0$/2 0/' interall.def; fi
                if [[ "$name" == near_mixed ]]; then sed -i '10s/-1 0$/-1.0000000000000002 0/' interall.def; fi
            fi ;;
        near_scaled|scaled)
            echo 'Trans trans.def' >>namelist.def
            sed '6s/1.5/1/;7,9s/-0.5/-1/' ../ls.def >trans.def
            if [[ "$name" == near_scaled ]]; then sed -i '7,9s/-1 0$/-1.0000000000000002 0/' trans.def; fi ;;
        hollow)
            echo 'Trans trans.def' >>namelist.def
            sed '2s/4/1/;6s/1.5/-1/;7,9d' ../ls.def >trans.def ;;
        same) echo 'Trans ../ls.def' >>namelist.def ;;
    esac
    if [[ ${4:-} == 1166 && "$name" != clean ]]; then
        merge_case "$name"
    fi
    # Run in a private input tree. Relative paths match those in the fixtures.
    mkdir -p "$tmp/lanczos2_809" "$tmp/inputs/$name"
    ln -sfn "$base" "$tmp/lanczos2_809/real"
    cp ../*.def "$tmp/inputs/"
    cp ./*.def "$tmp/inputs/$name/"
    cd "$tmp/inputs/$name"
    for exe in "$build/vmc.out" "$tmp/probe.out"; do
        mkdir output
        code=0
        "$exe" -e namelist.def "$restart" >stdout 2>stderr || code=$?
        echo "$code" >output/status.txt
        case "$name" in
            mixed|scaled|asymmetric|balanced|near_mixed|near_scaled)
                test "$code" -eq 1
                reason='nonfinite value'
                if [[ "$name" == asymmetric ]]; then reason='non-Hermitian model'; fi
                grep -qF "Error: independent power-Lanczos failed: $reason." stderr
                test -f output/zvo_pl_out_001.dat
                test ! -s output/zvo_pl_out_001.dat ;;
            *) test "$code" -eq 0 ;;
        esac
        mv output "$(basename "$exe").output"
    done
    for file in status.txt zvo_pl_out_001.dat; do
        cmp "vmc.out.output/$file" "probe.out.output/$file"
        if [[ -s vmc.out.output/$file ]]; then cp "vmc.out.output/$file" "$out/$name/"; fi
    done
    if [[ ${4:-} == 1167 ]]; then
        awk '/^terms / {print $2}' stderr >"$out/$name/terms.txt"
        test -s "$out/$name/terms.txt"
    fi
    if [[ "$name" == asymmetric ]]; then continue; fi
    if [[ ${4:-} == 1166 && "$name" != clean && "$name" != directed ]]; then
        cmp "$tmp/inputs/clean/stderr" stderr
        cmp "$out/clean/zvo_pl_out_001.dat" "$out/$name/zvo_pl_out_001.dat"
    fi
    awk '/^eval / {n++; if(NF!=15)exit 1; $1=n; if(n<=10) print; last=$0}
         END {if(n>10)print last; if(!n)exit 1}' OFS='\t' stderr >"$out/$name/trace.tsv"
done
