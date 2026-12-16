#!/usr/bin/env bash
# Regenerate #1138 from the serial Linux v1.5.0 build described in gc_811.
set -euo pipefail
work=$(realpath "${1:?provide C source directory containing gcc/}")
repo=$(cd "$(dirname "$0")/../.." && pwd)
dst="$repo/tests/fixtures/krylov_1138"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
probe="$repo/c_toolbox/stabilized_809"
src="$work/src/mVMC/power_lanczos_stabilized.c"
echo "38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998  $src" | sha256sum -c -
sed -n '/E_coeff with the GEVP/,$p' "$probe/moments.sed" >"$tmp/totals.sed"
sed -f "$tmp/totals.sed" -f "$probe/trace.sed" "$src" >"$tmp/probe.c"
cd "$work/gcc/src/mVMC"
gcc -I"$work/src/mVMC" $(sed -nE 's/^C_(DEFINES|INCLUDES|FLAGS) = (.*)/\2/p' CMakeFiles/vmc.out.dir/flags.make) -c "$tmp/probe.c" -o "$tmp/probe.o"
sed -e "s@CMakeFiles/vmc.out.dir/power_lanczos_stabilized.c.o@$tmp/probe.o@" -e "s@-o vmc.out@-o $tmp/probe.out@" CMakeFiles/vmc.out.dir/link.txt > "$tmp/link"
bash "$tmp/link"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for case_name in ap general; do
    root="$repo/tests/fixtures/gc_811/$case_name"
    out="$dst/$case_name"
    mkdir -p "$tmp/$case_name" "$out"
    cd "$tmp/$case_name"
    cp "$root"/*.def .
    awk 'NR>5 && $1==$3 {$5="18014398509481984"}1' "$root/trans.def" >trans.def
    if [[ -f "$root/hund.def" ]]; then
        sed '2cNHund 5' "$root/hund.def" >hund.def
    else
        head -5 trans.def | sed '2cNHund 4' >hund.def
        echo 'Hund hund.def' >>namelist_pl.def
    fi
    for i in 0 1 2 3; do echo "$i $i -18014398509481984"; done >>hund.def
    cp trans.def hund.def "$out/"
    awk -v prefix="../../gc_811/$case_name/" '$1!="Trans" && $1!="Hund" {$2=prefix $2}1' namelist_pl.def >"$out/namelist_pl.def"
    "$work/gcc/src/mVMC/vmc.out" -e namelist_pl.def initial.def >reference.log 2>reference.err
    mv output reference
    "$tmp/probe.out" -e namelist_pl.def initial.def >run.log 2>trace
    for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
        cmp "reference/$f" "output/$f"
        cp "reference/$f" "$out/"
    done
    grep -E '^(scales|coeff |moment)' trace > "$out/trace.moments"
    grep '^trace ' trace | cut -d' ' -f2- > "$out/trace.state"
    test "$(wc -l < "$out/trace.state")" -eq 128
done
