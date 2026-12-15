# General grand-canonical pairing on 513 sites (#1101)

This first-order stabilized case uses a single identity translation,
seed 171876, four initial particles, no warmup and eight samples per stage
at unit interval. The Hamiltonian has eight diagonal transfer terms.
The short C run retains rank two with condition number 3.97 and reports
a negative variance estimate (−0.129). This fixture checks the sampling
path and the estimator on a small sample.

The [trace](../general513.state) has eight coefficient rows followed by
eight final rows. Each row holds 17 unsigned 64-bit occupation words,
SplitMix64 state and cumulative draw count. The low bit of word w is
orbital 64w. Up spins occupy bits 0–512, down spins bits 513–1025.
The [moments](../general513.moments) contain the pilot log scales, two
complex coefficients and packed sums in the [serial format](../README.md).

| Check | Coefficient | Final |
| --- | ---: | ---: |
| Population range | 4–10 | 10–26 |
| Bit 1025 occupied | 5 | 8 |
| Last draw count | 290612 | 283422 |

## Pairing table

The generated `orbitalidx.def` lists all 525,825 pairs of orbitals i < j
in upper triangular row order. Site and spin are the remainder and
quotient of division by 513. Each pair uses sign +1 and separation
index k = j − i − 1. The file ends with 1,025 optimization flags.
The checked-in restart begins with six zeros, one global Gutzwiller triple
(−0.19, 0, 0), then one triple per k, in increasing order.

```text
real       ((13 k² + 41 k + 17) mod 97 − 48) / 4096
imaginary  (( 5 k² + 71 k + 37) mod 89 − 44) / 8192
third      0
```

## Regeneration

The unmodified [C mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
serial executable produced both `expected_pl` reports. The diagnostic
executable reproduced both reports while recording the state and
moments. Linux x86_64 used GCC 13.3.0 and OpenBLAS 0.3.26 with one
thread, `-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`,
without MPI, GEMMT or refinement.

Start with the [serial Unix Makefiles build](../README.md#regeneration).
Set `srcroot` and `build` to the absolute source and build directories.
Run from the Rust repository root in Bash.

```bash
set -eu
probe="$PWD/c_toolbox/stabilized_809"
dst="$PWD/tests/fixtures/gc_824"
tmp=$(mktemp -d)
echo "$tmp"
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
cp "$dst/general513/"*.def .
awk '
BEGIN {
  b = "===================="
  print b; print "NOrbitalIdx 1025"; print "ComplexType 1"; print b; print b
  for (i=0; i<1026; i++)
    for (j=i+1; j<1026; j++)
      print i%513, int(i/513), j%513, int(j/513), j-i-1, 1
  for (k=0; k<1025; k++) print k, 1
}
' > orbitalidx.def
echo "1886ef61ee913c5ddfac259b490e99e182e043e9b07a7fb04a9852e168401d32  orbitalidx.def" | sha256sum -c -
"$build/src/mVMC/vmc.out" -e namelist_pl.def initial.def >c.log 2>&1
mv output reference
./probe.out -e namelist_pl.def initial.def >probe.log 2>trace
for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
    cmp "reference/$f" "output/$f"
    cp "reference/$f" "$dst/general513/expected_pl/"
done
grep -E '^(scales|coeff |moment)' trace > "$dst/general513.moments"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/general513.state"
```
