# Twenty-site pure-spin reference (#1055)

This first-order stabilized calculation has twenty localized spins, no
mobile electrons, ten up spins and an identity translation. At single
occupancy each down mask is the complement of its up mask. There are
184,756 balanced configurations. The exchange and Hund couplings on
(0,19), (11,12) and (14,17) are −1/2, −3/8 and −1/4 respectively.
Down-spin orbitals on the second bond straddle bits 31 and 32. Bit 39
occurs in 21 of the 64 coefficient samples and 26 of the 64 final samples.

The restart starts with six zeros and one Gutzwiller triple (−0.25, 0, 0).
The remaining 400 real orbital triples follow the ordered site pairs in
`orbitalidx.def`. Starting at a = 1055, advance a = (16807 a) mod 2147483647
for each triple, then write ((a mod 2048) − 1024) / 1024, zero and zero.
This deterministic initialization is independent of both sampling streams.

## C reference

The unmodified serial [mVMC v1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
executable wrote `order1.dat`. The diagnostic build reproduced that report
and recorded the following data without additional proposals or RNG draws.

* `order1.state` contains the unsigned occupation mask, SplitMix64 state
  and cumulative draw count for each sample, coefficient guide first and
  final fit second. The last counts are 7000 and 5650 respectively.
* `order1.powers` records the first and last coefficient masks and the
  real phase, imaginary phase and log magnitude of Ψ, HΨ and H²Ψ.
* `order1.moments` contains pilot log scales, the two complex coefficients
  and [packed matrix sums](../MOMENTS.md) for S, K, K† and H².

The CUDA regression `stabilized_spin20_matches_c` exercises the default
compact allocation and the forced streaming path. It compares both chains
exactly and uses the existing stabilized numerical bounds for the remaining
quantities.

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
dst="$PWD/tests/fixtures/stabilized_809/spin20"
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
