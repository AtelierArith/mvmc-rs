# Grand-canonical 65-site first Lanczos step (#1065)

The 130 spin orbitals span three 64-bit words. Up spins occupy global
bits 0–64 and down spins occupy bits 65–129. For each spin, a transfer
parameter of +0.375 couples sites 0 and 64 in both directions. An up
hop crosses the first word boundary and a down hop crosses the second.

The table counts allowed Hamiltonian hops on the sampled masks.
Each occupied matrix has order N, the population of the mask.

| Chain | N range | Bit 129 occupied | 0→64 | 64→0 | 65→129 | 129→65 |
|---|---:|---:|---:|---:|---:|---:|
| Coefficient | 46–68 | 2 | 1 | 3 | 4 | 1 |
| Final | 40–60 | 3 | 5 | 2 | 2 | 1 |

The seed is 21, with automatic initial sector selection, two warmup
sweeps, unit interval, eight samples per chain and four blocks.
Each row of [general65.state](../general65.state) gives the three
unsigned occupation words in increasing orbital order, then the
SplitMix64 state and draw count. The eight coefficient samples precede
the eight final samples. [general65.moments](../general65.moments)
contains the pilot log scales, two complex coefficients in the scaled
basis and the [packed matrix entries](../../stabilized_809/MOMENTS.md).

Site i has on-site repulsion 1.25 + i/16. The identity translation and
global Gutzwiller parameter −0.19 match [general32](../general32/README.md).
The pairing parameters use one eighth of that case's scale to sample
moderate populations. The 8,385 complex parameters start with the 65 × 65
up/down pairs in row order, followed by strictly upper triangular up/up
and down/down pairs. Parameter k, starting at zero, has the following
components.

```text
real      ((13 k² + 41 k + 17) mod 97 − 48) / 512
imaginary (( 5 k² + 71 k + 37) mod 89 − 44) / 1024
```

## Reproduction

The serial C mVMC 1.5.0 build at `fbe4d1daeb152874e498d52a53259f3c6c0b290c`
used GCC 13.3.0 and OpenBLAS 0.3.26 on Linux x86_64 (witch), with one
thread, no MPI, GEMMT or refinement, and the flags
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.
Use the [serial Unix Makefiles build](../README.md) and set `$work` to
the absolute directory containing `src` and `gcc`. Run the following Bash
commands from the Rust root. The unmodified executable supplies the
two expected reports. The probe replaces one object to capture traces
and moments, and must reproduce both reports.

```bash
set -eu
probe="$PWD/c_toolbox/stabilized_809"
dst="$PWD/tests/fixtures/gc_824"
tmp=$(mktemp -d)
src="$work/src/mVMC/power_lanczos_stabilized.c"
echo "38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998  $src" | sha256sum -c -
sed -n '/E_coeff with the GEVP/,$p' "$probe/moments.sed" > "$tmp/totals.sed"
sed -f "$tmp/totals.sed" -f "$probe/trace.sed" "$src" > "$tmp/probe.c"
cd "$work/gcc/src/mVMC"
d=CMakeFiles/vmc.out.dir
gcc -I"$work/src/mVMC" $(sed -nE 's/^C_(DEFINES|INCLUDES|FLAGS) = (.*)/\2/p' "$d/flags.make") \
    -c "$tmp/probe.c" -o "$tmp/probe.o"
sed -e "s@$d/power_lanczos_stabilized.c.o@$tmp/probe.o@" \
    -e "s@-o vmc.out@-o $tmp/probe.out@" "$d/link.txt" > "$tmp/link"
bash "$tmp/link"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$tmp"
cp "$dst"/general65/*.def .
"$work/gcc/src/mVMC/vmc.out" -e namelist_pl.def initial.def >reference.log 2>reference.err
mv output reference
./probe.out -e namelist_pl.def initial.def >run.log 2>trace
for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
    cmp "reference/$f" "output/$f"
    cp "reference/$f" "$dst/general65/expected_pl/$f"
done
grep -E '^(scales|coeff |moment)' trace > "$dst/general65.moments"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/general65.state"
```
