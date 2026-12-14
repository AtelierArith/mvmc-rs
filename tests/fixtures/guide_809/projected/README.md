# DH2, DH4 and OptTrans for first-step Lanczos (#995)

The [double-hop cases](../double_hops/README.md) retain the four weighted
translations and add three OptTrans permutations under C's `-o` switch.
The restart weights (1, −0.21875, 0.3125) differ from the definition
file's weights. The last permutation is not a translation. The resulting
12 terms enter both the signed overlap and the guide's absolute sum.

DH2 uses the two adjacent sites. DH4 adds the neighbors at offsets ±2,
which coincide on a four-site ring and count twice. One Gutzwiller
parameter, six DH2 and ten DH4 parameters precede the 16 orbital entries
and three OptTrans weights. All are real. `guided` has one electron per
spin and a guide floor active on 103 of 256 saved samples. `corrected`
has two per spin and includes all three ordinary and corrected Green
measurements. Both pass the strict support check.

To check sensitivity, rerun each C case with one group of real restart
fields set to zero. The table shows the first column of `zvo_out_001.dat`
rounded to six decimals. Field numbers include the first two triples
and start at one. Each rerun resamples with the original seed.

| Fields set to zero | Guided | Corrected |
| --- | ---: | ---: |
| None | −1.525024 | 0.142250 |
| DH2 (10 to 25 by 3) | −1.588093 | 0.185663 |
| DH4 (28 to 55 by 3) | −1.620734 | 0.128120 |
| Nonidentity OptTrans (109, 112) | −1.613969 | −0.086403 |

## Reproduction

The unmodified serial C 1.5.0 executable at
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` supplied the measurements.
The [#805 probe](../../backflow_805/README.md) captured the state and
reproduced all stored measurement files before whitespace cleanup.
The run used Linux x86_64, GCC 13.3.0, OpenBLAS 0.3.26 and
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.

Set `vmc` and `probe` as in the [base case](../README.md). Also set
`source_root` and `build` to the absolute C source and serial Unix
Makefiles build directories. The [#979 probe](../../../../c_toolbox/guide_979/rows.sh)
uses the 17 projection counters and emits the same 11 columns as the
base case for all 16 fixed configurations. Run in Bash from the Rust root.

```bash
set -eu
dst="$PWD/tests/fixtures/guide_809/projected"
rows="$PWD/c_toolbox/guide_979/rows.sh"
work=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for kind in guided corrected; do
  mkdir "$work/$kind"
  cd "$work/$kind"
  cp "$dst"/../{,intersite/,double_hops/}*.def "$dst"/*.def .
  base="$dst/.."
  if test "$kind" = corrected; then
    cp "$dst"/../corrected/*.def .
    base="$dst/../corrected/four"
    cp "$base"/{modpara.def,greentwo.def} .
  fi
  printf 'CoulombInter coulombinter.def\nHund hund.def\n' >>namelist.def
  printf 'PairHop pairhop.def\nExchange exchange.def\nInterAll interall.def\n' >>namelist.def
  printf 'DH2 dh2.def\nDH4 dh4.def\nOptTrans opttrans.def\n' >>namelist.def
  awk '{
    for(i=1;i<=9;i++) printf "%s ",$i
    for(i=1;i<=16;i++) printf "%.17g 0 0 ",(i%2?1:-1)*(i<=6?i/256:i*i/2048)
    for(i=10;i<=NF;i++) printf "%s ",$i
    print "1 0 0 -0.21875 0 0 0.3125 0 0"
  }' "$base/zqp_opt.dat" >zqp_opt.dat
  "$vmc" -o -e namelist.def zqp_opt.dat >c.log 2>&1
  mv output original
  "$probe" -o -e namelist.def zqp_opt.dat >probe.log 2>&1
  cp zqp_opt.dat "$dst/$kind/"
  sed -e 's/[[:space:]]*$//' -e '/^$/d' state_dump_000.txt > "$dst/$kind/state.txt"
  for f in original/zvo_{out,ls_*,nzguide,cisajs*}_001.dat; do
    test -f "$f" || continue
    name=${f#original/}
    cmp "$f" "output/$name"
    sed -e 's/[[:space:]]*$//' -e '/^$/d' "$f" >"$dst/$kind/$name"
  done
done
"$rows" "$source_root" "$build" "$work/guided" "$dst/guided/guide_rows.dat"
```
