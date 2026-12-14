# Half-filled mobile Hubbard comparison (#985)

The 16-site sector has eight up and eight down electrons, giving
12,870² = 165,636,900 joint configurations. The Hamiltonian has on-site
U = 1 throughout and unit hopping between sites 0 and 15 for both spins
in both directions. Site 15 exercises bit 31 of the occupation mask.
The one-plane input uses an identity translation, one global Gutzwiller
parameter of −0.25 and a real orbital parameter per ordered site pair.

The input adapts the [benchmark chain](../../../../benchmark/hubbard_chain/inputs/hubbard_chain_L16).
The 256 orbital values in `initial.def` follow the indices in
`orbitalidx.def`. Starting at a = 983, advance a = (16807 a) mod 2147483647
once per entry and use ((a mod 2048) − 1024) / 1024. The restart has
six leading zeros and a triple of value, zero and zero for each parameter.
These input values are independent of the two SplitMix64 sampling chains.

## Reference data

Serial C mVMC 1.5.0 at `fbe4d1daeb152874e498d52a53259f3c6c0b290c`
generated both orders on Linux x86_64 (witch), GCC 13.3.0, OpenBLAS
0.3.26, one thread, without MPI or GEMMT. Compiler flags were
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.

* The unmodified C executable wrote each `.dat` report.
* Each `.state` gives occupation mask, SplitMix64 state and draw count
  for 64 coefficient samples followed by 64 final samples.
* Each `.moments` contains the pilot scales, complex coefficients and
  [packed upper triangles](../MOMENTS.md) of S, K, K† and H².
* Each `.powers` records the first and last coefficient samples. After
  the unsigned mask come triples of real phase, imaginary phase and log
  magnitude for Ψ through H²Ψ or H³Ψ. The [probe](../../../../c_toolbox/stabilized_809/endpoints.sed)
  reads the current snapshot immediately before matrix accumulation.
  It consumes no draws and performs no additional amplitude evaluations.

## Reproduction

Use a fresh serial Unix Makefiles build as in the [GC probe](../../gc_824/README.md)
with `$work` the absolute path containing `src` and `gcc`. From the Rust
root run the following in Bash. The probe replaces only the object for
`power_lanczos_stabilized.c` and omits the four-site enumeration.

```bash
set -eu
probe="$PWD/c_toolbox/stabilized_809"
dst="$PWD/tests/fixtures/stabilized_809/mobile16"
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
for order in 1 2; do
    mkdir "$tmp/$order"
    cd "$tmp/$order"
    cp "$dst"/*.def .
    sed -i "s/^NLanczosStep.*/NLanczosStep $order/" modpara.def
    "$work/gcc/src/mVMC/vmc.out" -e namelist.def initial.def >c.log 2>&1
    mv output reference
    "$tmp/probe.out" -e namelist.def initial.def >probe.log 2>trace
    cmp reference/zvo_pl_out_001.dat output/zvo_pl_out_001.dat
    cp reference/zvo_pl_out_001.dat "$dst/order$order.dat"
    grep '^trace ' trace | cut -d' ' -f2- > "$dst/order$order.state"
    grep '^endpoint ' trace | cut -d' ' -f2- > "$dst/order$order.powers"
    grep -E '^(scales|coeff |moment)' trace > "$dst/order$order.moments"
done
```
