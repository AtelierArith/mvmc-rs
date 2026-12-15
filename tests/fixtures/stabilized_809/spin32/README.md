# 32-site pure-spin reference (#1059)

The first-order stabilized sampler has 16 up spins, 16 down spins and
one identity translation. The upper 32 bits of each occupation word are
the complement of its lower 32 bits. The 601,080,390 balanced spin
configurations make a dense enumeration expensive. Exchange and Hund
couplings on (0,31), (15,16) and (29,30) are −1/2, −3/8 and −1/4.

The run uses seed 15, four warmup sweeps, unit interval, 16 samples per
chain and eight blocks. This seed exercises both directions of exchange
on (0,31) in the two saved coefficient endpoints. The first has a down
spin at site 31 (bit 63) and an up spin at site 0. The last has a down
spin at site 0 (bit 32) and an up spin at site 31. Bit 63 is set in five
coefficient samples and nine final samples.

The restart starts with six zeros and one Gutzwiller triple (−0.25, 0, 0).
The remaining 1,024 real orbital triples follow the ordered site pairs
in `orbitalidx.def`. Starting at a = 1059, advance a = (16807 a) mod
2147483647 for each triple, then write ((a mod 2048) − 1024) / 1024,
zero and zero. The two sampling streams are independent of this sequence.

## C reference

The unmodified serial [mVMC v1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
executable wrote `order1.dat`. The diagnostic build reproduced that report
and recorded the following data without additional proposals or RNG draws.

* `order1.state` contains the unsigned occupation mask, SplitMix64 state
  and cumulative draw count for each sample, coefficient guide first and
  final fit second. The last counts are 3724 and 2797 respectively.
* `order1.powers` records the first and last coefficient masks and the
  real phase, imaginary phase and log magnitude of Ψ, HΨ and H²Ψ.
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
dst="$PWD/tests/fixtures/stabilized_809/spin32"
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
