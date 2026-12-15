# Grand-canonical antiparallel pairing on 24 sites (#1057)

The first-order stabilized input extends [ap16](../README.md) to 24
mobile sites with 32 samples in each chain. It uses automatic initial
particle number, seed 4321, eight warmup sweeps, U(i) = 1.25 + i/16,
a Gutzwiller parameter of −0.19 and one identity translation. For each
spin there are two bidirectional hops. Sites 7 and 8 have amplitude
0.25 and sites 0 and 23 have amplitude 0.375. For down spins the two
pairs occupy bits (31,32) and (24,47).

For each ordered up/down site pair (i,j), k = 24i + j. The restart
contains six zeros, the Gutzwiller triple and 576 complex orbital triples
in increasing k, each with the following real and imaginary parts and
a third field of zero.

```text
((13 k² + 41 k + 17) mod 97 − 48) / 64
(( 5 k² + 71 k + 37) mod 89 − 44) / 128
```

## C reference

The unmodified serial [C mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
executable produced both files in `expected_pl` without refinement. The
probe reproduced them and wrote [pilot scales, coefficients and matrix
sums](../ap24.moments) and [both sampling traces](../ap24.state). Each
trace row gives the 48-bit occupation mask, SplitMix64 state and draw
count. Rows 1–32 are coefficient samples and rows 33–64 are final samples.

| Check | Coefficient | Final |
| --- | ---: | ---: |
| Bit 47 occupied | 10 | 9 |
| Exactly one of bits 31,32 occupied | 15 | 12 |
| Exactly one of bits 24,47 occupied | 17 | 13 |
| Of those, odd population in bits 25–46 | 13 | 9 |
| Last draw count | 9633 | 7951 |

The final particle counts from the masks agree with the C histogram.
For particle numbers 20, 22, 24, 26, 28 and 30 the counts are 3, 6, 11,
8, 3 and 1. All other bins are empty.

## Regeneration

Use the [serial build](../README.md#regeneration) and the unmodified C
source at the revision above. Generation used Linux x86_64, GCC 13.3.0,
OpenBLAS 0.3.26, one thread, no MPI, GEMMT or MPFR/GMP support and
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`. Run from the
Rust root with `srcroot` set to the absolute C source root and `build`
to the absolute Unix Makefiles build directory. The probe replaces only
the stabilized driver object.

```bash
set -eu
probe="$PWD/c_toolbox/stabilized_809"
dst="$PWD/tests/fixtures/gc_824"
tmp=$(mktemp -d)
src="$srcroot/src/mVMC/power_lanczos_stabilized.c"
echo "38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998  $src" | sha256sum -c -
sed -n '/E_coeff with the GEVP/,$p' "$probe/moments.sed" > "$tmp/totals.sed"
sed -f "$tmp/totals.sed" -f "$probe/trace.sed" "$src" > "$tmp/probe.c"
cd "$build/src/mVMC"
d=CMakeFiles/vmc.out.dir
gcc -I"$srcroot/src/mVMC" $(sed -nE 's/^C_(DEFINES|INCLUDES|FLAGS) = (.*)/\2/p' "$d/flags.make") \
    -c "$tmp/probe.c" -o "$tmp/probe.o"
sed -e "s@$d/power_lanczos_stabilized.c.o@$tmp/probe.o@" \
    -e "s@-o vmc.out@-o $tmp/probe.out@" "$d/link.txt" > "$tmp/link"
bash "$tmp/link"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$tmp"
cp "$dst/ap24/"*.def .
"$build/src/mVMC/vmc.out" -e namelist_pl.def initial.def >c.log 2>&1
mv output reference
./probe.out -e namelist_pl.def initial.def >probe.log 2>trace
for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
    cmp "reference/$f" "output/$f"
    cp "reference/$f" "$dst/ap24/expected_pl/"
done
grep -E '^(scales|coeff |moment)' trace > "$dst/ap24.moments"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/ap24.state"
```
