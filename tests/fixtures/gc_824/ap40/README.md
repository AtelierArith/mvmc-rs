# Grand-canonical antiparallel pairing on 40 sites (#1065)

This first-order stabilized case extends [ap32](../ap32/README.md) to
40 mobile sites. It starts at 72 particles and takes eight samples per
chain after two warmup sweeps. Seed 4360 exercises bit 79, odd fermion
parity across the word boundary and more than 64 particles on both chains.

The translation is the identity. The Gutzwiller value is −0.19 and the
repulsion at site i is (1.25 + i/16)/64. Both spins hop between sites
0 and 39 with amplitude 0.375. Down spins also hop between sites 23
and 24 with amplitude 0.25, across the boundary between bits 63 and 64.
Both directions appear in the transfer file.

The restart has six zeros, the Gutzwiller triple and 1,600 orbital
triples. Each ordered up/down pair (i,j) has index k = 40i + j and
the following real and imaginary components followed by zero.

```text
((13 k² + 41 k + 17) mod 97 − 48) / 16
(( 5 k² + 71 k + 37) mod 89 − 44) / 32
```

## C reference

The unmodified serial [C mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
executable produced both files in `expected_pl` without refinement. The
probe reproduced both reports. [Each trace row](../ap40.state) lists
two unsigned occupation words in low-to-high order, the SplitMix64
state and the cumulative draw count. The first word contains all 40
up-spin bits and the first 24 down-spin bits. The second word contains
the remaining 16 down-spin bits. Rows 1–8 are coefficient samples and
rows 9–16 are final samples.

| Check | Coefficient | Final |
| --- | ---: | ---: |
| Particle range | 66–70 | 68–70 |
| Bit 63 occupied | 8 | 7 |
| Bit 64 occupied | 8 | 8 |
| Bit 79 occupied | 3 | 3 |
| Down hop between sites 23 and 24 allowed | 0 | 1 |
| Down hop between sites 0 and 39 allowed | 5 | 8 |
| Of those, odd population in bits 41–78 | 1 | 3 |
| Last draw count | 4601 | 4422 |

All 16 samples have equal up and down counts. The final masks reproduce
all 81 C histogram bins. Three samples have 68 particles and five have
70. For each row, subtracting `draws × 0x9e3779b97f4a7c15` from the state
modulo 2⁶⁴ recovers the same initial state throughout each chain,
`0x0c058141d140b210` and `0x5b9e0f79c735f575` respectively.

[The moment file](../ap40.moments) gives three pilot log scales, two
complex coefficients and the packed upper triangles of S, K, the
reverse Hamiltonian and H². With r = exp(scale₁ − scale₀), the scaled
second basis vector is r times H acting on the first. We checked
S₀₁ = r K₀₀, S₁₁ = r² (H²)₀₀ and K₁₁ = r (H²)₀₁ against the recorded
complex sums. The absolute discrepancies were below 5 × 10⁻¹⁶.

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
cp "$dst/ap40/"*.def .
"$build/src/mVMC/vmc.out" -e namelist_pl.def initial.def >c.log 2>&1
mv output reference
./probe.out -e namelist_pl.def initial.def >probe.log 2>trace
for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
    cmp "reference/$f" "output/$f"
    cp "reference/$f" "$dst/ap40/expected_pl/"
done
grep -E '^(scales|coeff |moment)' trace > "$dst/ap40.moments"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/ap40.state"
```
