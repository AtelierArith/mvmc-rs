# Mobile 256-site first Lanczos step (#1063)

Eight up spins occupy bits 0–255 and eight down spins occupy bits
256–511. The on-site repulsion is 3. Both spins hop in either direction
across the site pairs (0,255), (63,64), (127,128) and (191,192).
The real transfer parameters are +0.75 for up and −1.25 for down.
For the wraparound bond the parity counts seven occupied orbitals
between endpoints. The three adjacent bonds straddle word boundaries
with zero intervening orbitals.

The fixed seed 15 exercises bit 511 on both chains. After one warmup
sweep, each chain records eight samples at unit interval. The first
coefficient snapshot allows the down hop from site 255 to site 0.
The last coefficient snapshot has neither down endpoint occupied.
The final chain also includes allowed hops across bits 191/192,
319/320 and 447/448.

| C trace check | Coefficient | Final |
| --- | ---: | ---: |
| Bit 511 set | 2 | 1 |
| Bit 511 set and bit 256 clear | 2 | 1 |
| Last draw count | 79888 | 74576 |

## Generating the orbital table

The test generates `orbitalidx.def` in a temporary directory. After the
five header lines shown below, emit one line `i j k 1` for each ordered
pair with i outermost and j innermost, both from 0 through 255. Use
k = (j + 256 − i) mod 256. End with 256 lines `k 1` in increasing order.
This gives 65,536 ordered pairs and just 256 independent real parameters.

The checked-in `initial.def` is identical to the [mobile16](../mobile16/README.md)
restart. It begins with six zeros and a global Gutzwiller triple (−0.25, 0, 0).
Starting at a = 983, update a = (16807 a) mod 2147483647 for each k in
order and append the triple (((a mod 2048) − 1024) / 1024, 0, 0).

## Independent C reference

The serial [C mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
executable produced the four-block `order1.dat` report on Linux x86_64
with GCC 13.3.0 and OpenBLAS 0.3.26. The compiler flags were
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off` without MPI
or GEMMT. The probe reproduced the unmodified report.

* `order1.state` records the coefficient chain followed by the final
  chain. Each row contains eight unsigned 64-bit words in increasing
  orbital order, then SplitMix64 state and cumulative draw count.
  Word w starts at orbital 64w in its least significant bit.
* `order1.powers` records those eight words followed by triples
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
dst="$PWD/tests/fixtures/stabilized_809/mobile256"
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
  print b; print "NOrbitalIdx 256"; print "ComplexType 0"; print b; print b
  for (i=0; i<256; i++)
    for (j=0; j<256; j++) print i, j, (j+256-i)%256, 1
  for (k=0; k<256; k++) print k, 1
}' > orbitalidx.def
echo "8396e5059517de8ff05e98f735b5a1fea531260d80afc0406a094317ee476fa6  orbitalidx.def" | sha256sum -c -
"$build/src/mVMC/vmc.out" -e namelist.def initial.def >c.log 2>&1
mv output reference
./probe.out -e namelist.def initial.def >probe.log 2>trace
cmp reference/zvo_pl_out_001.dat output/zvo_pl_out_001.dat
cp reference/zvo_pl_out_001.dat "$dst/order1.dat"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/order1.state"
grep '^endpoint ' trace | cut -d' ' -f2- > "$dst/order1.powers"
grep -E '^(scales|coeff |moment)' trace > "$dst/order1.moments"
```
