# Corrected first-step Hubbard Green functions (#981)

These three serial C runs use the [four-site inputs](../README.md) with
`NLanczosMode 2`, `NLanczosStep 1`, no `DLanczosGuideEps` and all three
Green-function requests in one namelist. All pass the strict support
check. The final field of `zvo_ls_out_001.dat` gives the fitted alpha,
about 227.653 in `expected`, −0.505186 in `nodal` and −0.906547 in `four`.

* `expected` uses the original restart and translation weights.
* `nodal` uses the cancellation restart and weights. Each Pfaffian
  at (up, down) = (0, 0) is nonzero but the weighted sum vanishes.
  The sampled chain avoids that configuration. In 21 samples at (1, 0),
  the third one-body request moves the up electron to site 0. This
  tests an intermediate node in the Hamiltonian contraction.
* `four` uses `Ncond 4` and `NExUpdatePath 1` with 324 accepted
  exchange moves. The restart replaces orbital (0, 0) by 0.625
  (field 10 of `zqp_opt.dat`) to remove the zero minor on rows and
  columns 0 and 1. The last four direct requests move two distinct
  same-spin electrons. Swapping the annihilation sites reverses the
  fermionic sign for each spin species.

The direct and factored two-body inputs share seven operator
strings, including repeated indices, a reversed hop, hops on four distinct
sites and a same-spin contraction. C constructs the one-body table from
the five explicit pairs, then adds four missing pairs in order of first
use by `TwoBodyGEx`, reversing the second pair of each request. The
corrected `zvo_ls_cisajs` and `zvo_ls_cisajscktalt` files include indices.
The corrected `zvo_ls_cisajscktaltex` file contains seven consecutive
complex pairs. Direct and factored results can differ on a fixed sample.

## Reproduction

Use serial C mVMC v1.5.0 at `fbe4d1daeb152874e498d52a53259f3c6c0b290c`
on Linux x86_64. The run used GCC 13.3.0, OpenBLAS 0.3.26 and
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`. Set `vmc`
and `probe` to absolute paths as in the [#805 build](../../backflow_805/README.md).
The unmodified C executable supplies every numerical file. The probe
supplies the `ele_idx` line only, with 256 configurations in SFMT sample
order. Each lists all up sites followed by all down sites. This permits
measurement replay independently of the resident XORWOW sampler.
Compare all ten files before removing trailing
spaces and empty lines. From the Rust repository root run in Bash

```bash
set -eu
fixture="$PWD/tests/fixtures/guide_809/corrected"
work=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for kind in expected nodal four; do
  mkdir "$work/$kind"
  cd "$work/$kind"
  cp "$fixture"/../*.def "$fixture"/../zqp_opt.dat .
  cp "$fixture"/*.def .
  if test "$kind" = nodal; then
    cp "$fixture"/../cancel_qptransidx.def qptransidx.def
    cp "$fixture"/../cancel.dat zqp_opt.dat
  elif test "$kind" = four; then
    cp "$fixture"/four/{greentwo.def,modpara.def,zqp_opt.dat} .
  fi
  "$vmc" -e namelist.def zqp_opt.dat >c.log 2>&1
  mv output original
  "$probe" -e namelist.def zqp_opt.dat >probe.log 2>&1
  mkdir -p "$fixture/$kind"
  for f in zvo_{,ls_}cisajs{,cktalt,cktaltex}_001.dat zvo_{out,ls_out,ls_qqqq,ls_support}_001.dat; do
    cmp "original/$f" "output/$f"
    sed -e 's/[[:space:]]*$//' -e '/^$/d' "original/$f" > "$fixture/$kind/$f"
  done
  grep '^ele_idx ' state_dump_000.txt >"$fixture/$kind/state.txt"
done
```
