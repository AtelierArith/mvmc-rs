# Dense 32-site mobile first Lanczos step (#1059)

The 26 up and 26 down electrons occupy bits 0–31 and 32–63. The
52 occupied spin orbitals exercise a larger Pfaffian workspace than
24 particles per spin. Both spins hop between sites 0 and 31 with
transfer parameters +0.75 for up and −1.25 for down, equal in both
directions. Each allowed hop crosses 25 occupied orbitals of its own
spin. The on-site repulsion is 1/16.

The input adapts [mobile24](../mobile24/README.md). It keeps the identity
translation, global Gutzwiller factor of −0.25 and deterministic real
orbital initialization. For each ordered pair in index order (32i + j),
update a = (16807 a) mod 2147483647 from a = 983 and use
((a mod 2048) − 1024) / 1024. The restart begins with six zeros,
then a triple (value, 0, 0) for the Gutzwiller parameter and for each
of the 1,024 orbital values.

Seed 7 was selected to exercise opposite down-spin hops in the two
coefficient snapshots. The first mask has bit 32 set and bit 63 clear.
The last mask has bit 63 set and bit 32 clear. Each chain records 16
samples at interval one following six warmup sweeps.

| C trace check | Coefficient | Final |
| --- | ---: | ---: |
| Bit 63 occupied | 10 | 13 |
| Down hop 0 → 31 allowed | 6 | 3 |
| Down hop 31 → 0 allowed | 6 | 6 |
| Last draw count | 5382 | 4908 |

## C reference and reproduction

The unmodified serial [C mVMC v1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
executable produced `order1.dat`. Generation used Linux x86_64, GCC
13.3.0, OpenBLAS 0.3.26, one thread and
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off` without MPI
or GEMMT. The probe reproduced the eight-block report and recorded
three additional files.

* `order1.state` lists unsigned 64-bit occupation mask, SplitMix64
  state and cumulative draw count, coefficient chain first and final
  chain second.
* `order1.powers` contains the first and last coefficient masks, each
  followed by triples (real phase, imaginary phase, log magnitude)
  for Ψ, HΨ and H²Ψ.
* `order1.moments` contains pilot log scales, complex coefficients and
  [packed sums](../MOMENTS.md) for S, K, K† and H².

Use the [serial Unix Makefiles build](../../gc_824/README.md#regeneration).
From the Rust repository root, run the following Bash commands with
`srcroot` set to the absolute C source root and `build` to the absolute
build directory. Only the stabilized driver object changes in the probe.

```bash
set -eu
probe="$PWD/c_toolbox/stabilized_809"
dst="$PWD/tests/fixtures/stabilized_809/dense32"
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
"$build/src/mVMC/vmc.out" -e namelist.def initial.def >c.log 2>&1
mv output reference
./probe.out -e namelist.def initial.def >probe.log 2>trace
cmp reference/zvo_pl_out_001.dat output/zvo_pl_out_001.dat
cp reference/zvo_pl_out_001.dat "$dst/order1.dat"
grep '^trace ' trace | cut -d' ' -f2- > "$dst/order1.state"
grep '^endpoint ' trace | cut -d' ' -f2- > "$dst/order1.powers"
grep -E '^(scales|coeff |moment)' trace > "$dst/order1.moments"
```
