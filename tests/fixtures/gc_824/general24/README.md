# Grand-canonical 24-site first Lanczos step (#1057)

This case extends [general16](../README.md) to 48 spin orbitals. The two
spins hop between sites 0 and 23 with transfer parameter +0.375. Down
spins also hop between sites 7 and 8 with transfer parameter −0.25.
The latter bond connects bits 31 and 32, while the longer down-spin bond
connects bits 24 and 47.

The counts below use the occupied masks in [general24.state](../general24.state).
An allowed hop has a filled source and an empty destination. The counts
describe Hamiltonian terms on the sampled states, not sampler proposals.

| Chain | Bit 47 occupied | 24→47 | 47→24 | 31→32 | 32→31 |
|---|---:|---:|---:|---:|---:|
| Coefficient | 7 | 8 | 4 | 7 | 1 |
| Final | 9 | 5 | 4 | 6 | 1 |

The seed is 4321, with automatic initial sector selection, eight warmup
sweeps, unit interval, 16 samples per chain and eight blocks. The final
chain visits all even particle counts from 22 to 34. The 32 rows in
the state file list mask, SplitMix64 state and draw count, coefficient
chain first. [general24.moments](../general24.moments) contains the
pilot log scales, two complex coefficients in the scaled basis and the
[packed matrix entries](../../stabilized_809/MOMENTS.md).

Site i has on-site repulsion 1.25 + i/16. The identity translation and
global Gutzwiller parameter −0.19 are unchanged from general16. The 1,128
complex pairing parameters start with the 24 × 24 up/down pairs in row
order, followed by strictly upper triangular up/up and down/down pairs.
Parameter k, starting at zero, has the following components.

```text
real      ((13 k² + 41 k + 17) mod 97 − 48) / 128
imaginary (( 5 k² + 71 k + 37) mod 89 − 44) / 256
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
cp "$dst"/general24/*.def .
"$work/gcc/src/mVMC/vmc.out" -e namelist_pl.def initial.def >reference.log 2>reference.err
mv output reference
./probe.out -e namelist_pl.def initial.def >run.log 2>trace
for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
    cmp "reference/$f" "output/$f"
    cp "reference/$f" "$dst/general24/expected_pl/$f"
done
grep -E '^(scales|coeff |moment)' trace > "$dst/general24.moments"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/general24.state"
```
