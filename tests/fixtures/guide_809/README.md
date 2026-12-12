# First-step near-zero guide in mVMC 1.5.0

The four-site real [Lanczos case](../lanczos2_809/real) uses two electrons
here, with the four translations from the projected case and weights
1, 0.5, -0.25 and 0.375. The guide floor is active on 68 of 256 saved
configurations at `DLanczosGuideEps 0.125`. The Gutzwiller factor exercises
the projection term in the saved log weight. The strict support audit passes.
A second run with epsilon set to 1e20 checks normalization when the sum
of the importance weights is about 6.4e-19.

The serial C v1.5.0 executable at fbe4d1daeb152874e498d52a53259f3c6c0b290c
produced the reference data on Linux x86_64 with GCC/G++/GFortran 13.3.0
and OpenBLAS 0.3.26. The separate [#805 probe](../backflow_805/README.md)
captured saved configurations, counters, SFMT draw count and the next 624
words. Both binaries produced identical numerical output files before
whitespace cleanup. See the linked README for build flags and hashes.

From the repository root, set `vmc` and `probe` to the absolute paths of
the #805 `gcc/src/mVMC/vmc.out` and `probe/src/mVMC/vmc.out` binaries.
Regenerate in Bash with the following commands.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
fixture="$PWD/tests/fixtures/guide_809"
mkdir -p "$fixture/expected"
work=$(mktemp -d)
cp "$fixture"/*.{def,dat} "$work/"
cd "$work"
"$vmc" -e namelist.def zqp_opt.dat > c.log 2>&1
mv output expected
"$probe" -e namelist.def zqp_opt.dat > probe.log 2>&1
for file in zvo_{out,ls_out,ls_qqqq,ls_support,nzguide}_001.dat; do
  cmp "expected/$file" "output/$file"
  sed -e 's/[[:space:]]*$//' -e '/^$/d' "expected/$file" > "$fixture/expected/$file"
done
sed -e 's/[[:space:]]*$//' -e '/^$/d' state_dump_000.txt > "$fixture/expected/state.txt"
mv output probe-output
sed -i 's/^DLanczosGuideEps .*/DLanczosGuideEps 1e20/' modpara.def
"$vmc" -e namelist.def zqp_opt.dat > tiny.log 2>&1
for name in out nzguide; do
  sed 's/[[:space:]]*$//' "output/zvo_${name}_001.dat" > "$fixture/expected/tiny_weights_$name.dat"
done
```
