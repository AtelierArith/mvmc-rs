# Grand-canonical antiparallel pairing on 256 sites (#1065)

This first-order stabilized case has seed 3593, an explicit initial
particle number of 24, no warmup and eight samples per chain at interval
one. Each occupation spans eight unsigned 64-bit words. Words 0–3 store
up spins and words 4–7 store down spins, low sites first. Each word starts
with its lowest orbital at bit zero.

The transfer table contains a bidirectional down-spin hop between sites
0 and 255 (orbitals 256 and 511) with amplitude 0.25. The diagonal
down-spin transfer parameters at sites 252–255 are −0.25, −0.5, −0.75
and −1. Both chains visit the last word in every sample. Bit 511 is set
in six coefficient samples. The highest occupied bit in the final chain
is 506.

## Inputs

The [mobile256](../../stabilized_809/mobile256/README.md) cyclic table
uses the same index order. Here the header has `ComplexType 1`. For
each i from 0 through 255, then each j from 0 through 255, emit
`i j k 1` with k = (j + 256 − i) mod 256. Append the 256 lines `k 1`
in increasing order. The regeneration script below creates the full
65,536-pair table in its temporary directory.

The restart starts with six zeros and one Gutzwiller triple (−0.19, 0, 0).
For each k in order it then supplies the following real and imaginary
parts followed by zero. The small magnitudes keep the final particle
population low.

```text
((13 k² + 41 k + 17) mod 97 − 48) / 2048
(( 5 k² + 71 k + 37) mod 89 − 44) / 4096
```

## C reference

The unmodified serial [C mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
executable produced both files in `expected_pl` without refinement.
The probe reproduced those reports and recorded [pilot log scales, complex
coefficients and packed matrix sums](../ap256.moments). The first eight
[trace rows](../ap256.state) are coefficient samples and the last eight
are final samples. Each row ends with the SplitMix64 state and cumulative
draw count after the eight occupation words.

| C trace check | Coefficient | Final |
| --- | ---: | ---: |
| Particle range | 24–30 | 24–28 |
| Highest word nonzero | 8 | 8 |
| Last draw count | 82471 | 67189 |

Every sampled mask has equal up and down populations. The final masks
reproduce all 513 histogram bins. Six samples have N = 24, one has
N = 26 and one has N = 28.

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
cp "$dst/ap256/"*.def .
awk 'BEGIN {
  b = "===================="
  print b; print "NOrbitalIdx 256"; print "ComplexType 1"; print b; print b
  for (i=0; i<256; i++)
    for (j=0; j<256; j++) print i, j, (j+256-i)%256, 1
  for (k=0; k<256; k++) print k, 1
}' > orbitalidx.def
echo "e05997539e9e40d7ff300bde4c14c660a45acc8c1b814a64bcb4d9aa7192dd2d  orbitalidx.def" | sha256sum -c -
"$build/src/mVMC/vmc.out" -e namelist_pl.def initial.def >c.log 2>&1
mv output reference
./probe.out -e namelist_pl.def initial.def >probe.log 2>trace
for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
    cmp "reference/$f" "output/$f"
    cp "reference/$f" "$dst/ap256/expected_pl/"
done
grep -E '^(scales|coeff |moment)' trace > "$dst/ap256.moments"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/ap256.state"
```
