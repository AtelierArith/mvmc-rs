# First-step Lanczos with localized spins (#997)

Each directory contains a standalone four-site Expert input and the
corresponding serial C 1.5.0 measurements. Both models use the
[four-electron restart](../corrected/four/zqp_opt.dat), one Gutzwiller
parameter, four translations, the [intersite terms](../intersite/)
and four exchange bonds. There are two electrons per spin including
localized electrons.

* `spin` has four localized spins, `Ncond 0` and `NExUpdatePath 2`.
  The sole transfer term is a diagonal field at site 0.
* `kondo` has localized spins at 0 and 1, `Ncond 2` and
  `NExUpdatePath 1`. Both spins hop between 2 and 3, with on-site
  repulsion on those two sites.

The C parser requires path 2 when all electrons are localized. It
rejects path 0 when there are local spins. Positive `DLanczosGuideEps`
requires mode 1, so only the mode 2 cases request corrected Green
functions. Their direct and factored two-body definitions use the same
density and exchange rows. All four runs passed the strict support
check and all 256 saved configurations per run have exactly one electron
on each local site.

| Input | Hops accepted / proposed | Exchanges accepted / proposed | Guide floors |
| --- | ---: | ---: | ---: |
| spin/guided | 0 / 0 | 613 / 1152 | 61 |
| spin/corrected | 0 / 0 | 267 / 1152 | — |
| kondo/guided | 282 / 575 | 307 / 577 | 94 |
| kondo/corrected | 147 / 592 | 97 / 560 | — |

## Reproduction

The unmodified C mVMC 1.5.0 binary at
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` generated the measurements
on Linux x86_64 with GCC 13.3.0, OpenBLAS 0.3.26 and
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.
The [#805 probe](../../backflow_805/README.md) recorded the saved
configurations, projection counts, move counters, draw count and next
624 SFMT words. All stored numerical files were compared between the
two C runs before whitespace cleanup. Set `vmc` and `probe` to absolute
paths as in the [base case](../README.md). Run in Bash from the Rust root.

```bash
set -eu
dst="$PWD/tests/fixtures/guide_809/local"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for dir in "$dst"/{spin,kondo}/{guided,corrected}; do
  trial=$(mktemp -d)
  echo "$dir $trial"
  cd "$trial"
  cp "$dir"/*.def "$dir/zqp_opt.dat" .
  "$vmc" -e namelist.def zqp_opt.dat >c.log 2>&1
  mv output original
  "$probe" -e namelist.def zqp_opt.dat >probe.log 2>&1
  sed -e 's/[[:space:]]*$//' -e '/^$/d' state_dump_000.txt > "$dir/state.txt"
  for f in original/zvo_{out,ls_*,nzguide,cisajs*}_001.dat; do
    test -f "$f" || continue
    name=${f#original/}
    cmp "$f" "output/$name"
    sed -e 's/[[:space:]]*$//' -e '/^$/d' "$f" >"$dir/$name"
  done
done
```
