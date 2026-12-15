# 64-site pure-spin reference (#1063)

This first-order stabilized case has 32 up spins, 32 down spins and
one identity translation. The up occupancies fill a 64-bit word. The
second word holds the complementary down occupancies. Exchange and Hund
couplings on (0,63), (31,32) and (61,62) are −1/2, −3/8 and −1/4.

The run uses seed 1, two warmup sweeps, unit interval, 16 samples per
chain and eight blocks. In the first saved coefficient configuration
the bond (0,63) has an up spin at site 0 and a down spin at site 63.
In the last, the spins on this bond are reversed. The two endpoint
power evaluations thus exercise exchange in both directions, touching
bits 0, 63, 64 and 127. Bit 127 is occupied in nine coefficient samples
and five final samples.

The restart starts with six zeros and one Gutzwiller triple (−0.25, 0, 0).
The remaining 4,096 real orbital triples follow the ordered site pairs
in `orbitalidx.def`. Starting at a = 1063, advance a = (16807 a) mod
2147483647 for each triple, then write ((a mod 2048) − 1024) / 1024,
zero and zero. Neither sampling stream enters this initialization.

## C reference

The unmodified serial [mVMC v1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
executable wrote `order1.dat`. The diagnostic build reproduced that report
and recorded the following data without additional proposals or RNG draws.

* `order1.state` contains four unsigned integers per row, the up mask,
  down mask, SplitMix64 state and cumulative draw count. The first 16
  rows describe the coefficient chain and the next 16 the final chain.
  Their last draw counts are 8,823 and 8,222 respectively.
* `order1.powers` starts each row with the same up and down masks for the
  first or last coefficient sample, followed by the real phase, imaginary
  phase and log magnitude of Ψ, HΨ and H²Ψ.
* `order1.moments` contains pilot log scales, the two complex coefficients
  and [packed matrix sums](../MOMENTS.md) for S, K, K† and H².

## Reproduction

Use a clean C v1.5.0 checkout with its pinned StdFace and pfapack submodules.
Build the serial `vmc.out` as in [build150.sh](../../../../c_toolbox/physcal_native/build150.sh)
through `build gcc`, stopping before the SFMT patch. Generation used Linux
x86_64, GCC 13.3.0, OpenBLAS 0.3.26, one thread, MPI and GEMMT disabled,
and `-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.

From the Rust repository root set `srcroot` to the absolute path containing
the C sources and `build` to the absolute Unix Makefiles build directory.
The probe recompiles only `power_lanczos_stabilized.c` and omits the
four-site enumeration.

```bash
set -eu
probe="$PWD/c_toolbox/stabilized_809"
dst="$PWD/tests/fixtures/stabilized_809/spin64"
tmp=$(mktemp -d)
src="$srcroot/src/mVMC/power_lanczos_stabilized.c"
echo "38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998  $src" | sha256sum -c -
sed -n '/E_coeff with the GEVP/,$p' "$probe/moments.sed" > "$tmp/totals.sed"
sed -f "$tmp/totals.sed" -f "$probe/trace.sed" -f "$probe/endpoints.sed" "$src" > "$tmp/probe.c"
cd "$build/src/mVMC"
d=CMakeFiles/vmc.out.dir
gcc -I"$srcroot/src/mVMC" $(sed -nE 's/^C_(DEFINES|INCLUDES|FLAGS) = (.*)/\2/p' "$d/flags.make") \
    -c "$tmp/probe.c" -o "$tmp/probe.o"
sed -e "s@$d/power_lanczos_stabilized.c.o@$tmp/probe.o@" \
    -e "s@-o vmc.out@-o $tmp/probe.out@" "$d/link.txt" > "$tmp/link"
bash "$tmp/link"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$tmp"
cp "$dst"/*.def .
"$build/src/mVMC/vmc.out" -e namelist.def initial.def >c.log 2>&1
mv output reference
./probe.out -e namelist.def initial.def >probe.log 2>trace
cmp reference/zvo_pl_out_001.dat output/zvo_pl_out_001.dat
cp reference/zvo_pl_out_001.dat "$dst/order1.dat"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/order1.state"
grep '^endpoint ' trace | cut -d' ' -f2- > "$dst/order1.powers"
grep -E '^(scales|coeff |moment)' trace > "$dst/order1.moments"
```
