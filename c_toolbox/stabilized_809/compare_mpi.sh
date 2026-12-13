#!/usr/bin/env bash
# Compare C 1.5.0 and Rust with two MPI ranks, one or two chains.
set -euo pipefail
cbin=$(realpath "${1:?expected the C 1.5.0 MPI vmc.out}")
rustbin=$(realpath "${2:?expected the Rust MPI mvmc}")
work=$(mktemp -d)
echo "MPI run in $work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for split in 1 2; do
 for name in real1 real2 complex1 complex2 spin1 spin2 projected1 projected2 LsTrans LsInterAll general ap s1 range-high range-low gc-range-high gc-range-low;do
  d=$work/$name-$split
  mkdir -p "$d"
  case $name in
  general|ap|s1|gc-range-*)
    case $name in
      gc-range-high) base=ap; projection=400;;
      gc-range-low) base=general; projection=-400;;
      *) base=$name; projection=;;
    esac
    cp tests/fixtures/gc_811/$base/*.def "$d"
    if [[ -n $projection ]]; then
      awk -v p="$projection" '{$7=p; print}' "tests/fixtures/gc_811/$base/initial.def" > "$d/initial.def"
    fi
    if [[ $name == gc-range-low ]]; then
      sed -i '/^[[:space:]]*Trans[[:space:]]/d' "$d/namelist_pl.def"
    fi
    sed -i -E "s/^NSplitSize +[0-9]+/NSplitSize $split/" "$d/modpara_pl.def"
    continue;;
  Ls*) base=real; step=1;;
  range-*) base=real; step=2;;
  *) base=${name%?}; step=${name: -1};;
  esac
  cp tests/fixtures/lanczos2_809/$base/{*.def,zqp_opt.dat} "$d"
  sed -i -E "s/^NSplitSize +[0-9]+/NSplitSize $split/; /^NLanczosStep/d" "$d/modpara.def"
  printf 'NLanczosStep %s\nNLanczosEstimatorMode 1\n' "$step" >> "$d/modpara.def"
  if [[ $name == range-* ]]; then
   projection=400
   if [[ $name == range-low ]]; then projection=-400; fi
   awk -v p="$projection" '{$7=p; print}' "tests/fixtures/lanczos2_809/$base/zqp_opt.dat" > "$d/zqp_opt.dat"
  fi
  if [[ $name = Ls* ]]; then
   cp tests/fixtures/stabilized_809/interall.def "$d"
   sed -i 's/CoulombIntra  coulombintra.def/InterAll interall.def/' "$d/namelist.def"
   file=trans.def
   if [[ $name = LsInterAll ]]; then file=interall.def;fi
   echo "$name $file" >> "$d/namelist.def"
  fi
 done
done
for d in "$work"/*-*; do
 (
 cd "$d"
 args=(-e namelist.def zqp_opt.dat)
 if [[ -f namelist_pl.def ]]; then args=(-e namelist_pl.def initial.def); fi
 timeout 45 "${MPIEXEC:-mpiexec}" -n 2 "$cbin" "${args[@]}" >c.log 2>&1
 timeout 45 "${MPIEXEC:-mpiexec}" -n 2 "$rustbin" "${args[@]}" --out-dir new-rust >rust.log 2>&1
 )
done
uv run --no-project python - "$work" <<'COMPARE'
from pathlib import Path
import sys
import math
root=Path(sys.argv[1])
cases=sorted(d for d in root.glob('*-*') if d.is_dir())
assert len(cases)==34,len(cases)
for d in cases:
 err=[]
 names=['zvo_pl_out_001.dat']
 if d.name.startswith(('general-','ap-','s1-','gc-range-')):names.append('zvo_gc_pl_number_001.dat')
 for name in names:
  x,y=[(d/p/name).read_text().splitlines() for p in ['new-rust','output']]
  assert len(x)==len(y)
  compare_tau = name == 'zvo_pl_out_001.dat' and d.name.startswith(('range-', 'gc-range-'))
  if compare_tau:
   # ESS = N / (2*tau). Check the identity separately and compare tau
   # at the original bound, before the reciprocal amplifies its error.
   total = int(next(field.split('=')[1] for field in y[0].split() if field.startswith('final_samples=')))
   for rows in [x, y]:
    tau, ess = map(float, rows[-1].split()[6:8])
    assert math.isclose(tau * ess, total / 2, rel_tol=4 * sys.float_info.epsilon), (d, tau, ess, total)
  for a,b in zip(x,y):
   if a.startswith('#') and not a.startswith('# c0_re='):
    assert a==b,(a,b)
    continue
   for k,(u,v) in enumerate(zip(a.split(),b.split(),strict=True)):
    if u==v:
     err.append(0.)
     continue
    if a.startswith('# c0_re='):
     assert u.split('=')[0]==v.split('=')[0]
     u,v=[w.split('=')[1] for w in [u,v]]
    delta=abs(float(u)-float(v))
    err.append(delta)
    if a.startswith(('hist','block')) or k in [8,11]:
     assert delta==0,(d,a,b)
    elif not (compare_tau and k == 7):
     assert delta<=2e-12+2e-13*abs(float(v)),(d,k,u,v)
 print(d.name,'E',err[0],'max',max(err),'column',err.index(max(err)))
COMPARE
