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

## Fixed configurations for resident CUDA (#979)

[The diagnostic script](../../../c_toolbox/guide_979/rows.sh) evaluates
each of the 16 up/down pairs once, before the first sample in C
`VMCMainCal`. It calls the production projection counters, real Pfaffian
factorization and `NearZeroGuideEvaluate` at epsilon 0.125. For each pair it
forms the saved log density from the fresh guide and uses
`NearZeroGuideWeight` for nonzero overlaps. These rows isolate measurement
from differences between the C SFMT and GPU XORWOW trajectories.

* `expected/guide_rows.dat` uses the original inputs above.
* `expected/cancel_rows.dat` replaces `qptransidx.def` with
  `cancel_qptransidx.def` and `zqp_opt.dat` with `cancel.dat`. Weights
  1, −1, 0, 0 and equal orbital entries (0,0) and (1,1) give exact
  cancellation at up = down = 0, with nonzero individual Pfaffians.
  The unmodified C sampler reported two exact zeros and zero numerical
  skips in this bin. C warns against using its Lanczos moments.

Columns are up site, down site, absolute overlap, sum of absolute terms,
log absolute overlap, log guide amplitude before projection, floor flag,
log projection, stored log guide density, weight and sum of absolute
terms divided by absolute overlap. A zero overlap has log value `-inf`.
The weight and ratio columns then contain zero placeholders because C
records the zero, forces the minimum weight to zero and skips the sample
before division.

Use a serial Linux x86_64 C v1.5.0 build as above, with CMake Unix
Makefiles, GCC 13.3.0 and OpenBLAS 0.3.26. Pass the unpacked source root
and its build directory in paths without spaces. Run from the Rust root.

```bash
c_toolbox/guide_979/rows.sh "$source_root" "$build"
```

The script verifies the SHA-256 hashes of the affected sources and header,
inserts the diagnostic after line 400 of a scratch copy of `vmccal.c` and
rebuilds only `vmcmain.c.o` with the original flags. The original and
instrumented executables must produce identical output, Lanczos, support
and guide files for both inputs.

For replay of a complete C bin, `expected/tiny_weights_state.txt` and
`expected/cancel_state.txt` contain the `ele_idx` line from the #805 probe.
Each line holds 256 consecutive up/down pairs. The cancellation case has
256 samples in `cancel_nzguide.dat` and 254 contributing samples in
`cancel_ls_support.dat`. To regenerate, set `vmc` and `probe` as in the
first section and run in Bash from the Rust root after generating the
two cancellation inputs.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
fixture="$PWD/tests/fixtures/guide_809"
work=$(mktemp -d)
for kind in tiny_weights cancel; do
  mkdir "$work/$kind"
  cd "$work/$kind"
  cp "$fixture"/*.{def,dat} .
  if test "$kind" = tiny_weights; then
    sed -i 's/^DLanczosGuideEps .*/DLanczosGuideEps 1e20/' modpara.def
  else
    cp cancel_qptransidx.def qptransidx.def
    cp cancel.dat zqp_opt.dat
  fi
  "$vmc" -e namelist.def zqp_opt.dat >c.log 2>&1
  mv output original
  "$probe" -e namelist.def zqp_opt.dat >probe.log 2>&1
  for f in zvo_{out,ls_out,ls_qqqq,ls_support,nzguide}_001.dat; do
    cmp "original/$f" "output/$f"
  done
  grep '^ele_idx ' state_dump_000.txt >"$fixture/expected/${kind}_state.txt"
done
for name in out nzguide ls_support; do
  sed 's/[[:space:]]*$//' "$work/cancel/original/zvo_${name}_001.dat" >"$fixture/expected/cancel_$name.dat"
done
```
