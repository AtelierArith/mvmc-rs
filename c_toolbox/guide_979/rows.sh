#!/usr/bin/env bash
# Run with the absolute C v1.5.0 source root and serial Unix Makefiles build.
# See tests/fixtures/guide_809/README.md for provenance and expected columns.
set -euo pipefail
fixture=$(cd "$(dirname "$0")/../../tests/fixtures/guide_809" && pwd)
src=$(cd "${1:?C source root}/src/mVMC" && pwd)
build=$(cd "${2:?C build directory}" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
(cd "$src" && sha256sum --check <<'HASHES'
d4b2f4b3d1ad197a614e24d9bcf6edb589a8ddee1491af71cc95c00640a00bfe  vmcmain.c
361a4da71af2f64fa7c786fb41da350f066cb33b755a0b15e014d6174a1d1e00  vmccal.c
502a69076608be8477819bf22f63b949e98f3d61bf2acef1d37784e7d801ceda  near_zero_guide.c
55c602deeced93a21427e9baf42005d75615f8d3b55007883a898dbea4af2aa0  include/vmcmain.h
HASHES
)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if (( $# == 2 )); then
  cases=(guide cancel)
  awk '{$25=$10; print}' "$fixture/zqp_opt.dat" > "$fixture/cancel.dat"
  awk 'NR==7 {$2=-1} NR==8 || NR==9 {$2=0} {print}' "$fixture/qptransidx.def" > "$fixture/cancel_qptransidx.def"
else
  # Optional projected input and destination, see guide_809/projected/README.md.
  cases=(projected)
  projected=$(cd "${3:?Projected input directory}" && pwd)
  rows=${4:?Absolute path to output rows}
fi
cat >"$work/rows.inc" <<'END'
  if (!FlagLanczosGuide || Nsite!=4 || Nsize!=2 || NProj<1) abort();
  for(int i=0; i<4; i++) for(int j=0; j<4; j++) {
    int pair[2]={i,j}, occ[8]={0}, cnt[NProj];
    occ[i]=occ[4+j]=1;
    MakeProjCnt(cnt,occ);
    double p=LogProjVal(cnt);
    NearZeroGuide g;
    if(CalculateMAll_real(pair,qpStart,qpEnd) ||
       NearZeroGuideEvaluate(QPFullWeight,PfM_real,qpStart,qpEnd,
                             LanczosGuideSqrtEps,MPI_COMM_SELF,&g)) abort();
    double s=2*(p+g.log_guide);
    double w=g.abs_ip ? NearZeroGuideWeight(g.log_abs_ip,p,s) : 0;
    fprintf(stderr,"row %d %d %.17g %.17g %.17g %.17g %d %.17g %.17g %.17g %.17g\n",
            i,j,g.abs_ip,g.abs_sum,g.log_abs_ip,g.log_guide,g.floored,
            p,s,w,g.abs_ip ? g.abs_sum/g.abs_ip : 0.);
  }
END
cd "$build/src/mVMC"
d=CMakeFiles/vmc.out.dir
cp -R "$src" "$work/mVMC"
sed "400r $work/rows.inc" "$src/vmccal.c" >"$work/mVMC/vmccal.c"
mapfile -t flags < <(sed -n 's/^C_[A-Z]* = //p' "$d/flags.make" | tr " " "\n" | sed '/^$/d')
cc -I"$work/mVMC/include" "${flags[@]}" -I"$work/mVMC" -c "$work/mVMC/vmcmain.c" -o "$work/probe.o"
sed "s|$d/vmcmain.c.o|$work/probe.o|; s| -o vmc.out | -o $work/probe |" "$d/link.txt" | grep "$work/probe " | bash
for case in "${cases[@]}"; do
  mkdir "$work/$case"
  cd "$work/$case"
  args=()
  if test "$case" = projected; then
    cp "$projected"/*.def "$projected/zqp_opt.dat" .
    args=(-o)
  else
    cp "$fixture"/*.{def,dat} .
    rows="$fixture/expected/${case}_rows.dat"
  fi
  if test "$case" = cancel; then
    cp cancel_qptransidx.def qptransidx.def
    cp cancel.dat zqp_opt.dat
  fi
  "$build/src/mVMC/vmc.out" "${args[@]}" -e namelist.def zqp_opt.dat >original.log 2>&1
  mv output original
  "$work/probe" "${args[@]}" -e namelist.def zqp_opt.dat >probe.log 2>&1
  for f in zvo_{out,ls_out,ls_qqqq,ls_support,nzguide}_001.dat; do
    cmp "original/$f" "output/$f"
  done
  grep '^row ' probe.log | cut -d' ' -f2- >"$rows"
  test "$(wc -l < "$rows")" -eq 16
done
