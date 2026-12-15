# Grand-canonical 32-site first Lanczos step (#1061)

This extends [general24](../general24/README.md) to all 64 bits of a
single occupation word. C mVMC 1.5.0 restricts grand-canonical Lanczos
transfers to spin-conserving hops. Sites 0 and 31 are coupled in both
directions with transfer parameter +0.375 for each spin. The up-spin
bond connects bits 0 and 31, the down-spin bond connects bits 32 and 63.
This exercises both sides of the 32-bit boundary and the top bit.

The counts below use [general32.state](../general32.state). A hop is
allowed when the source is occupied and the destination is empty.
Each occupied matrix has order N, the population of the sampled mask.

| Chain | N range | N > 48 | Bit 63 occupied | 0→31 | 31→0 | 32→63 | 63→32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coefficient | 44–54 | 7 | 8 | 3 | 7 | 4 | 3 |
| Final | 40–52 | 6 | 11 | 7 | 1 | 5 | 1 |

The seed is 11, with automatic initial sector selection, four warmup
sweeps, unit interval, 16 samples per chain and eight blocks. The 32
rows in the state file list mask, SplitMix64 state and draw count,
coefficient chain first. [general32.moments](../general32.moments)
contains the pilot log scales, two complex coefficients in the scaled
basis and the [packed matrix entries](../../stabilized_809/MOMENTS.md).

Site i has on-site repulsion 1.25 + i/16. The identity translation and
global Gutzwiller parameter −0.19 match general24. To sample higher
particle counts, the pairing parameters use twice its scale. The 2,016
complex parameters start with the 32 × 32 up/down pairs in row order,
followed by strictly upper triangular up/up and down/down pairs.
Parameter k, starting at zero, has the following components.

```text
real      ((13 k² + 41 k + 17) mod 97 − 48) / 64
imaginary (( 5 k² + 71 k + 37) mod 89 − 44) / 128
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
cp "$dst"/general32/*.def .
"$work/gcc/src/mVMC/vmc.out" -e namelist_pl.def initial.def >reference.log 2>reference.err
mv output reference
./probe.out -e namelist_pl.def initial.def >run.log 2>trace
for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
    cmp "reference/$f" "output/$f"
    cp "reference/$f" "$dst/general32/expected_pl/$f"
done
grep -E '^(scales|coeff |moment)' trace > "$dst/general32.moments"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/general32.state"
```
