# Mobile 65-site first Lanczos step (#1063)

Each spin has 32 electrons. An occupation spans three unsigned 64-bit
words in increasing orbital order. Up spins occupy bits 0–64 and down
spins occupy bits 65–129. Only the two lowest bits of the third word
are used. The transfer parameter between sites 0 and 64 is +0.75 for
up spins and −1.25 for down spins in both directions. An up hop crosses
the first word boundary and a down hop crosses the second. Each crosses
31 occupied orbitals of its own spin. The on-site repulsion is 1.

Seed 399 exercises both word boundaries in opposite directions at the
two coefficient endpoints. Among the four endpoint orbitals (bits 0,
64, 65 and 129), the first snapshot occupies 64 and 65 and the last
occupies 0 and 129. The table counts allowed Hamiltonian hops on the
sampled occupations.

| Chain | 0→64 | 64→0 | 65→129 | 129→65 |
|---|---:|---:|---:|---:|
| Coefficient | 4 | 3 | 3 | 4 |
| Final | 5 | 1 | 2 | 1 |

The input extends [mobile32](../mobile32/README.md) with one identity
translation, one global Gutzwiller value of −0.25 and 4,225 real orbital
values. For each ordered pair in index order (65i + j), update
a = (16807 a) mod 2147483647 from an initial a = 983 and take
((a mod 2048) − 1024) / 1024. The restart has six leading zeros
followed by one triple (value, 0, 0) per parameter.

## C reference and reproduction

The serial C mVMC 1.5.0 executable at
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` produced `order1.dat`
on Linux x86_64 (witch) with GCC 13.3.0 and OpenBLAS 0.3.26.
The build used `-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`
without MPI or GEMMT. The [trace probe](../../../../c_toolbox/stabilized_809/trace.sed)
records the three words, SplitMix64 state and draw count in `order1.state`
for eight coefficient samples followed by eight final samples.
The [endpoint probe](../../../../c_toolbox/stabilized_809/endpoints.sed)
captures the first and last coefficient samples in `order1.powers`.
Each row starts with the three words, then triples (real phase, imaginary
phase, log magnitude) for Ψ, HΨ and H²Ψ. The pilot scales, complex
coefficients and three packed rows of S, K, K† and H² are in
[order1.moments](../MOMENTS.md). The run uses two warmup sweeps,
unit interval and four blocks.

Use the [serial Unix Makefiles build](../../gc_824/README.md) with
`$work` the absolute path containing `src` and `gcc`. From the Rust
root run the commands below in Bash. The probe replaces only the
stabilized driver object. The two executables must agree on the report.

```bash
set -eu
probe="$PWD/c_toolbox/stabilized_809"
dst="$PWD/tests/fixtures/stabilized_809/mobile65"
tmp=$(mktemp -d)
src="$work/src/mVMC/power_lanczos_stabilized.c"
echo "38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998  $src" | sha256sum -c -
sed -n '/E_coeff with the GEVP/,$p' "$probe/moments.sed" > "$tmp/totals.sed"
sed -f "$tmp/totals.sed" -f "$probe/trace.sed" -f "$probe/endpoints.sed" "$src" > "$tmp/probe.c"
cd "$work/gcc/src/mVMC"
d=CMakeFiles/vmc.out.dir
gcc -I"$work/src/mVMC" $(sed -nE 's/^C_(DEFINES|INCLUDES|FLAGS) = (.*)/\2/p' "$d/flags.make") \
    -c "$tmp/probe.c" -o "$tmp/probe.o"
sed -e "s@$d/power_lanczos_stabilized.c.o@$tmp/probe.o@" \
    -e "s@-o vmc.out@-o $tmp/probe.out@" "$d/link.txt" > "$tmp/link"
bash "$tmp/link"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$tmp"
cp "$dst"/*.def .
"$work/gcc/src/mVMC/vmc.out" -e namelist.def initial.def >c.log 2>&1
mv output reference
./probe.out -e namelist.def initial.def >probe.log 2>trace
cmp reference/zvo_pl_out_001.dat output/zvo_pl_out_001.dat
cp reference/zvo_pl_out_001.dat "$dst/order1.dat"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/order1.state"
grep '^endpoint ' trace | cut -d' ' -f2- > "$dst/order1.powers"
grep -E '^(scales|coeff |moment)' trace > "$dst/order1.moments"
```
