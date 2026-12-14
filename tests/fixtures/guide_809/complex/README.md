# Complex normal-orbital first-step Lanczos (#1013)

These serial C mVMC 1.5.0 measurements use four sites, four electrons,
one translation, `NExUpdatePath 1` and 256 samples. The orbital indices,
restart, diagonal transfer and phased hopping come from the
[complex second-step case](../../lanczos2_809/complex). The restart here
is an unchanged local copy. The interactions and requests follow the
[four-electron double-hop case](../double_hops/README.md). Each
Hermitian pair in `interall.def` gains opposite imaginary parts of
magnitude 1/32, 2/32, 3/32 and 4/32 respectively.

Both first-step modes pass strict support with Im M02 about −0.331244
and alpha about −2.81761. The seven common files and saved electron
labels agree between the two modes. Mode 2 also gives corrected values
for nine one-body, eleven direct two-body and seven factored two-body
operators. Each group of four integers following `ele_idx` in
`expected/state.txt` lists two up sites followed by two down sites in
the C sampler's electron label order. Replaying these configurations
isolates the measurements from CUDA's XORWOW sampler.

## Reproduction

Use the [serial C build and state probe](../../backflow_805/README.md)
at `fbe4d1daeb152874e498d52a53259f3c6c0b290c`. The Linux x86_64 runs
used GCC 13.3.0, OpenBLAS 0.3.26 for BLAS and LAPACK, Release
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`, MPI and GEMMT
disabled. Set `vmc` and `probe` to absolute paths. From the repository
root run in Bash

```bash
set -eu
fixture="$PWD/tests/fixtures/guide_809/complex"
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$work"
awk -v root="$fixture" '{print $1,root"/"$2}' "$fixture/namelist.def" >namelist.def
cp "$fixture/zqp_opt.dat" .
"$vmc" -e namelist.def zqp_opt.dat >c.log 2>&1
mv output original
"$probe" -e namelist.def zqp_opt.dat >probe.log 2>&1
mkdir -p "$fixture/expected"
for f in zvo_{,ls_}cisajs{,cktalt,cktaltex}_001.dat zvo_{out,ls_out,ls_qqqq,ls_support}_001.dat; do
  cmp "original/$f" "output/$f"
  sed -e 's/[[:space:]]*$//' -e '/^$/d' "original/$f" >"$fixture/expected/$f"
done
grep '^ele_idx ' state_dump_000.txt >"$fixture/expected/state.txt"

mkdir mode1
cd mode1
sed 's/^NLanczosMode 2$/NLanczosMode 1/' "$fixture/modpara.def" >modpara.def
sed '1cModPara modpara.def' ../namelist.def >namelist.def
for kind in original probe; do
  exe="$vmc"
  if test "$kind" = probe; then exe="$probe"; fi
  "$exe" -e namelist.def ../zqp_opt.dat >"$kind.log" 2>&1
  for f in zvo_{cisajs,cisajscktalt,cisajscktaltex,out,ls_out,ls_qqqq,ls_support}_001.dat; do
    cmp "output/$f" "../original/$f"
  done
  mv output "$kind"
done
grep '^ele_idx ' state_dump_000.txt | cmp - "$fixture/expected/state.txt"
```
