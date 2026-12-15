# Mobile 513-site first Lanczos step (#1101)

Eight up electrons occupy orbitals 0–512 and eight down electrons occupy
orbitals 513–1025. Only bits 0 and 1 of the seventeenth word are in use.
The on-site repulsion is 3. Both spins hop in either direction across
the wraparound bond (0,512) and eight adjacent bonds (64k−1,64k) for
k = 1,…,8. The real transfer parameters are +0.75 for up and −1.25 for
down. The last bond connects bits 1024 and 1025 for down electrons.

A weaker bond between sites 108 and 109 allows up electrons to hop in
either direction with transfer parameter +0.01. It gives nonzero HΨ
and H²Ψ at the first coefficient sample.

With seed 388, one warmup sweep and unit interval, the seventeenth
occupation word is 0 for the first seven samples in each stage and 2
for the eighth. This enables the down electron at orbital 1025 to hop
to either orbital 513 (site 0) or orbital 1024 (site 511). The former
hop crosses seven other down electrons. The fit retains rank two.

| C trace check | Coefficient | Final |
| --- | ---: | ---: |
| Bit 1025 set | 1 | 1 |
| Bit 1025 set and bits 513 and 1024 clear | 1 | 1 |
| Last draw count | 303051 | 270273 |

## Generating the orbital table

The test generates `orbitalidx.def` in a temporary directory. The index
for ordered pair (i,j) is (j + 513 − i) mod 513, yielding 263,169 pairs
and 513 independent real parameters. The script below fixes the row order.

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
  chain. Each row contains seventeen unsigned 64-bit words in increasing
  orbital order, then SplitMix64 state and cumulative draw count.
  Word w starts at orbital 64w in its least significant bit.
* `order1.powers` records those seventeen words followed by triples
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
dst="$PWD/tests/fixtures/stabilized_809/mobile513"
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
  print b; print "NOrbitalIdx 513"; print "ComplexType 0"; print b; print b
  for (i=0; i<513; i++)
    for (j=0; j<513; j++) print i, j, (j+513-i)%513, 1
  for (k=0; k<513; k++) print k, 1
}' > orbitalidx.def
echo "b9f6736cbe8e72d76a270f0bbd73fa502726958511433d2ccb2b60f44b131ddc  orbitalidx.def" | sha256sum -c -
"$build/src/mVMC/vmc.out" -e namelist.def initial.def >c.log 2>&1
mv output reference
./probe.out -e namelist.def initial.def >probe.log 2>trace
cmp reference/zvo_pl_out_001.dat output/zvo_pl_out_001.dat
cp reference/zvo_pl_out_001.dat "$dst/order1.dat"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/order1.state"
grep '^endpoint ' trace | cut -d' ' -f2- > "$dst/order1.powers"
grep -E '^(scales|coeff |moment)' trace > "$dst/order1.moments"
```
