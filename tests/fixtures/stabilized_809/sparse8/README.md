# Eight-site final bootstrap exhaustion (#1097)

There are four up and four down electrons on eight mobile sites, giving
4,900 balanced configurations. The only nonzero pairing entries are
F(i,i) = 1 for sites 0 through 3. Only occupation `0x0f0f` (3855)
has a nonsingular occupied block. It contains four doubly occupied sites.
With on-site repulsion 0.25 and no hopping, HΨ = Ψ, so the coefficient
fit has rank one and the exact energy is 1.

Both seeds start the coefficient stage at 3855. The final stage uses a
separate RNG stream and draws up to 1,024 uniform configurations.
The following counts end at the last attempted start, before warmup.

| RndSeed | Attempts | Final RNG draws | Last occupation | C result |
| ---: | ---: | ---: | ---: | --- |
| 3624 | 1024 | 13117 | 45509 | Exit 1, empty report and [stderr diagnostic](failure.txt) |
| 5824 | 496 | 6374 | 3855 | Exit 0, [control report](control.dat) |

The first run must stop before final sampling. Otherwise a constant
series of zeros at nodes could be mistaken for a valid chain. The
second run produces eight identical energies of 1 and ESS = 8.

## Reproduction

The unmodified [C mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
executable produced both files on Linux x86_64 (Xeon E5-2699 v3,
GCC 13.3.0, OpenBLAS 0.3.26). The serial Unix Makefiles build used
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off` without MPI
or GEMMT. Set `srcroot` and `build` to the absolute source and build
directories as in the [build instructions](../../gc_824/README.md#regeneration).
Run from the Rust repository root in Bash.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
fixture="$PWD/tests/fixtures/stabilized_809/sparse8"
for seed in 3624 5824; do
  mkdir "$work/$seed"
  cp "$fixture"/*.def "$work/$seed"
  (
    cd "$work/$seed"
    sed -i "s/^RndSeed .*/RndSeed $seed/" modpara.def
    status=0
    "$build/src/mVMC/vmc.out" -e namelist.def initial.def >c.log 2>c.err || status=$?
    if [[ $seed == 3624 ]]; then
      test "$status" = 1
      test -f output/zvo_pl_out_001.dat
      test ! -s output/zvo_pl_out_001.dat
      grep '^Error:' c.err > "$fixture/failure.txt"
    else
      test "$status" = 0
      cp output/zvo_pl_out_001.dat "$fixture/control.dat"
    fi
  )
done
```

## Verifying the RNG counts

Continue in the same shell. The diagnostic build replaces just the
stabilized driver object to print the coefficient start and all final
bootstrap draws. It leaves the original source and executable unchanged.

```bash
set -eu
d=$(mktemp -d)
src="$srcroot/src/mVMC/power_lanczos_stabilized.c"
echo "38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998  $src" | sha256sum -c -
sed '1816a\
    fprintf(stderr, "start %llu\\n", (unsigned long long)words[0]);
2010a\
      fprintf(stderr, "trial %zu %llu %llu\\n", attempt + 1, (unsigned long long)words[0], (unsigned long long)final_rng.draws);
' "$src" > "$d/probe.c"
(
  cd "$build/src/mVMC"
  obj=CMakeFiles/vmc.out.dir
  gcc -I"$srcroot/src/mVMC" $(sed -nE 's/^C_(DEFINES|INCLUDES|FLAGS) = (.*)/\2/p' "$obj/flags.make") \
      -c "$d/probe.c" -o "$d/probe.o"
  sed -e "s@$obj/power_lanczos_stabilized.c.o@$d/probe.o@" \
      -e "s@-o vmc.out@-o $d/probe.out@" "$obj/link.txt" | bash
)
for seed in 3624 5824; do
  (
    cd "$work/$seed"
    status=0
    "$d/probe.out" -e namelist.def initial.def >probe.log 2>trace || status=$?
    echo "$seed exit $status"
    grep '^start ' trace
    grep '^trial ' trace | tail -n1
    awk '$1=="trial" && $3==3855 {hits++} END {print "hits", hits+0}' trace
  )
done
```
