# Mobile 24-site first Lanczos step (#1055)

The 12 up and 12 down electrons occupy bits 0–23 and 24–47 respectively.
Both spins hop between sites 0 and 23. The two directions of each bond
carry the same real transfer parameter, +0.75 for up and −1.25 for down.
The on-site repulsion is 1. Every allowed endpoint hop crosses 11
occupied orbitals of its own spin. For the 16 coefficient samples, the
down spin can hop from site 0 to 23 on four masks and back on nine.
The first mask has only bit 24 occupied among these two down-spin bits.
The last mask has only bit 47 occupied. The endpoint powers thus exercise
both directions of a hop involving the high bit.

The input adapts the [24-site benchmark](../../../../benchmark/hubbard_chain/inputs/hubbard_chain_L24).
It has one identity translation, one global Gutzwiller value of −0.25
and 576 independent real orbital values. For each ordered pair in
index order (24i + j), update a = (16807 a) mod 2147483647 from an
initial a = 983 and take ((a mod 2048) − 1024) / 1024. The restart has six
leading zeros followed by one triple (value, 0, 0) per parameter.

## C reference and reproduction

The serial C mVMC 1.5.0 executable at
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` produced `order1.dat`
on Linux x86_64 (witch) with GCC 13.3.0 and OpenBLAS 0.3.26.
The build used `-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`
without MPI or GEMMT. The [16-site probe](../mobile16/README.md)
records the occupancy, SplitMix64 state and draw count for the
coefficient and final chains in `order1.state` (16 samples each).
`order1.powers` contains the first and last coefficient masks followed
by triples (real phase, imaginary phase, log magnitude) for Ψ, HΨ
and H²Ψ. The pilot scales, complex coefficients and three packed rows
of S, K, K† and H² are in [order1.moments](../MOMENTS.md).
The run uses six warmup sweeps, unit interval and eight blocks.

Use the [serial Unix Makefiles build](../../gc_824/README.md) with
`$work` the absolute path containing `src` and `gcc`. From the Rust
root run the commands below in Bash. The probe replaces only the
stabilized driver object. The two executables must agree on the report.

```bash
set -eu
probe="$PWD/c_toolbox/stabilized_809"
dst="$PWD/tests/fixtures/stabilized_809/mobile24"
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
