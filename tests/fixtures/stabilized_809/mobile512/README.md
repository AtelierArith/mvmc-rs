# Mobile 512-site first Lanczos step (#1077)

Eight up electrons occupy orbitals 0–511 and eight down electrons occupy
orbitals 512–1023. The on-site repulsion is 3. Both spins hop in either
direction across the wraparound bond (0,511) and seven adjacent bonds
(64k−1,64k) for k = 1,…,7. The transfer parameters on these bonds are
+0.75 for up and −1.25 for down. A weaker bond (41,48) with parameters
+0.01 and −0.01 gives nonzero HΨ and H²Ψ at the first coefficient sample.

With seed 14, one warmup sweep and unit interval, the fifth of eight
samples in each stage has bit 1023 set and bit 512 clear. The down
electron at site 511 can hop to site 0 across seven other down electrons.
The fourth and sixth samples in both stages have bit 1023 clear.

| C trace check | Coefficient | Final |
| --- | ---: | ---: |
| Bit 1023 set | 1 | 1 |
| Bit 1023 set and bit 512 clear | 1 | 1 |
| Last draw count | 290104 | 289020 |

## Generating the orbital table

The test generates `orbitalidx.def` in a temporary directory. The index
for ordered pair (i,j) is (j + 512 − i) mod 512, yielding 262,144 pairs
and 512 independent real parameters. The script below fixes the row order.

The restart `initial.def` begins with six zeros and a single Gutzwiller
triple (−0.25, 0, 0). Starting at a = 983, update a = (16807 a) mod
2147483647 for each orbital index in ascending order and append the
triple (((a mod 2048) − 1024) / 1024, 0, 0).

## Independent C reference

The serial [C mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
executable produced the four-block `order1.dat` report on Linux x86_64
with GCC 13.3.0 and OpenBLAS 0.3.26. The compiler flags were
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off` without MPI
or GEMMT. The probe reproduced the unmodified report.

* `order1.state` records the coefficient chain followed by the final
  chain. Each row contains sixteen unsigned 64-bit words in increasing
  orbital order, then SplitMix64 state and cumulative draw count.
  Word w starts at orbital 64w in its least significant bit.
* `order1.powers` records those sixteen words followed by triples
  (real phase, imaginary phase, log magnitude) for Ψ, HΨ and H²Ψ
  at the first and last coefficient samples.
* `order1.moments` gives pilot scales, complex coefficients and
  [packed sums](../MOMENTS.md) for S, K, K† and H².

## Reproduction

Use the [serial Unix Makefiles build](../../gc_824/README.md#regeneration)
with `srcroot` set to the absolute C source root and `build` to the
absolute build directory. From the Rust repository root run the following
in Bash. The diagnostic build replaces only the stabilized driver object.

```bash
set -eu
probe="$PWD/c_toolbox/stabilized_809"
dst="$PWD/tests/fixtures/stabilized_809/mobile512"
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
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$tmp"
cp "$dst"/*.def .
awk 'BEGIN {
  b = "===================="
  print b; print "NOrbitalIdx 512"; print "ComplexType 0"; print b; print b
  for (i=0; i<512; i++)
    for (j=0; j<512; j++) print i, j, (j+512-i)%512, 1
  for (k=0; k<512; k++) print k, 1
}' > orbitalidx.def
echo "eff0b12d9e4c908bf163be6e829cbe8447e4b0a7c6427e7b245f421fbb3b0687  orbitalidx.def" | sha256sum -c -
"$build/src/mVMC/vmc.out" -e namelist.def initial.def >c.log 2>&1
mv output reference
./probe.out -e namelist.def initial.def >probe.log 2>trace
cmp reference/zvo_pl_out_001.dat output/zvo_pl_out_001.dat
cp reference/zvo_pl_out_001.dat "$dst/order1.dat"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/order1.state"
grep '^endpoint ' trace | cut -d' ' -f2- > "$dst/order1.powers"
grep -E '^(scales|coeff |moment)' trace > "$dst/order1.moments"
```
