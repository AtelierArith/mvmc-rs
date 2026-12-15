# Half-filled 256-site first Lanczos step (#1067)

The single identity projection uses 128 up spins (bits 0–255) and
128 down spins (bits 256–511). The on-site repulsion is 1/64 at every
site. The down-spin transfer parameters are −1.25 in both directions
between sites 0 and 255 and −0.5 on the diagonal at site 255.
An allowed hop crosses 127 occupied orbitals, giving odd parity.

Seed 15 with zero warmup gives eight samples per chain at unit interval.
The overlap matrix retains rank two with condition number 20.31 and
a generalized eigenproblem residual of 1.7 × 10⁻¹⁷. Every coefficient
sample allows the down hop from site 255 to site 0. The first five
final samples allow the reverse hop and the last three allow the
same direction as the coefficient samples.

| C trace check | Coefficient | Final |
| --- | ---: | ---: |
| Bit 511 set and bit 256 clear | 8 | 3 |
| Bit 256 set and bit 511 clear | 0 | 5 |
| Last draw count | 65481 | 74575 |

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
dst="$PWD/tests/fixtures/stabilized_809/half256"
tmp=$(mktemp -d)
src="$srcroot/src/mVMC/power_lanczos_stabilized.c"
echo "38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998  $src" | sha256sum -c -
sed -n '/E_coeff with the GEVP/,$p' "$probe/moments.sed" > "$tmp/totals.sed"
sed -f "$tmp/totals.sed" -f "$probe/trace.sed" -f "$probe/endpoints.sed" -f "$probe/blocks.sed" "$src" > "$tmp/probe.c"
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
grep -E '^(block |leave )' trace > "$dst/order1.blocks"
```

## Leave-one-out sensitivity

The optional [block probe](../../../../c_toolbox/stabilized_809/blocks.sed)
records each two-sample sum in `order1.blocks`. A block row gives real
S, K, K† and H² at indices (0,0), (0,1) and (1,1). The next row gives
the second moment, overlap condition estimate and GEVP residual after
excluding that block. All four solves retain rank two.

Both the one-warp and eight-warp evaluation use ordered logarithmic
products. On RTX 3060 the first saved log |Ψ| was 353.8430275357336,
versus 353.84302753573343 in C (three binary64 ulps). Holding all eight
coefficient configurations fixed at the C occupations reproduced the
same variance error estimate as the full GPU chain. The largest raw
block difference was 3.02e-14. Omitting block zero leaves a poorly
conditioned overlap (216.71 compared with 15.52–16.49 for the other
three omissions). The C normalized coefficients give c†Sc ≈ 0.00343
there. All C relative residuals are below 2e-16.

For this fixture the test solves det(H−ES) = 0 independently for each
omission using the symmetrized H and the lower root. It checks the four
C second moments before computing the effect of the observed block
differences on the jackknife. The first omitted-block second moment
shifts by about −3.9e-12 and the other three by at most 1.3e-13.
The measured change in the reported variance standard error was
−2.826e-12, exceeding the ordinary component bound. Only this field
uses a propagation check. Its deviation from the independently predicted
shift must meet the original absolute and relative bounds. The raw
block check allows one ulp at the observed log scale (256ε) for each
order-one entry. The direct C comparison additionally caps the field
difference at that scale times the largest leave-one-out condition
estimate. All other report fields and the aggregate moments retain
their original comparisons. All occupation words, states and draw
counts must match exactly.
