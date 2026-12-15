# Grand-canonical antiparallel pairing on 32 sites (#1061)

This first-order stabilized input extends [ap24](../ap24/README.md) to
32 mobile sites. It retains the automatic initial particle number, seed
4321, eight warmup sweeps, 32 samples per chain, one identity translation
and a Gutzwiller parameter of −0.19. The on-site repulsion at site i is
(1.25 + i/16)/64. Each spin hops in both directions between sites 0 and
31 with amplitude 0.375 and between sites 1 and 30 with amplitude 0.25.
The outer bonds act on bits (0,31) for up spins and (32,63) for down spins.
Bits 31 and 32 belong to different spin sectors.

The orbital amplitudes are four times the ap24 initialization formula
to favor dense particle sectors. For each ordered up/down pair (i,j),
k = 32i + j. The restart has six zeros and the Gutzwiller triple followed
by 1,024 triples of the following real and imaginary parts and zero.

```text
((13 k² + 41 k + 17) mod 97 − 48) / 16
(( 5 k² + 71 k + 37) mod 89 − 44) / 32
```

## C reference

The unmodified serial [C mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
executable produced both files in `expected_pl` without refinement. The
probe reproduced both reports. [Each trace row](../ap32.state) gives the
unsigned 64-bit occupation mask, SplitMix64 state and draw count. Rows
1–32 are coefficient samples and rows 33–64 are final samples.

| Check | Coefficient | Final |
| --- | ---: | ---: |
| Particle range | 50–56 | 50–58 |
| Bit 31 occupied | 24 | 31 |
| Bit 32 occupied | 26 | 27 |
| Bit 63 occupied | 21 | 28 |
| Exactly one of bits 31 and 32 occupied | 14 | 6 |
| Down hop between sites 0 and 31 allowed | 9 | 9 |
| Of those, odd population in bits 33–62 | 4 | 5 |
| Last draw count | 14324 | 12117 |

All 64 samples have equal up and down counts. The final masks reproduce
all 65 C histogram bins. Counts at N = 50, 52, 54, 56 and 58 are 4, 7,
10, 9 and 2 respectively. The remaining bins are empty.
For each row, subtracting `draws × 0x9e3779b97f4a7c15` from the state
modulo 2⁶⁴ recovers the same initial state throughout each chain,
`0xba07670909ec9234` and `0x165c1075ae955b88` respectively.

[The moment file](../ap32.moments) gives three pilot log scales, two
complex coefficients and the packed upper triangles of S, K, the
reverse Hamiltonian and H². With r = exp(scale₁ − scale₀), the scaled
second basis vector is r times H acting on the first. We checked
S₀₁ = r K₀₀, S₁₁ = r² (H²)₀₀ and K₁₁ = r (H²)₀₁ against the recorded
complex sums. The absolute discrepancies were below 2 × 10⁻¹⁵.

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
cp "$dst/ap32/"*.def .
"$build/src/mVMC/vmc.out" -e namelist_pl.def initial.def >c.log 2>&1
mv output reference
./probe.out -e namelist_pl.def initial.def >probe.log 2>trace
for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
    cmp "reference/$f" "output/$f"
    cp "reference/$f" "$dst/ap32/expected_pl/"
done
grep -E '^(scales|coeff |moment)' trace > "$dst/ap32.moments"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/ap32.state"
```
