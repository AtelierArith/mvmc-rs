# First Lanczos step with explicit spin orbitals

The three four-site cases use the General orbital, translation, local spin and
measurement definitions from [the FSZ BackFlow cases](../backflow_fsz_809/README.md).
The restart files remove triples 3 through 12 (the ten BackFlow parameters)
from those inputs. The two metadata triples and 28 orbital triples remain.
The PhysCal inputs request `NLanczosMode 1`, use an on-site repulsion of
1.3, and contain no BackFlow terms.

* `real_fixed` uses `2Sz 0` and the original real hopping ring.
* `complex_free` uses `2Sz -1` and adds two Hermitian pairs of complex
  spin-flip transfers, one local and one between sites 1 and 3.
* `real_free` (#1005) uses the same free-spin control file with real
  orbitals and the real parts of both transfer pairs. It adds the
  [intersite Coulomb and Hund terms](../guide_809/intersite/README.md).
  Of 64 saved states, 2, 8, 39 and 15 have 0, 1, 2 and 3 down spins
  respectively. C accepted 54 of 128 spin flips.

For the real free-spin case the first column of `zvo_out_001.dat` is
1.953875 to six decimal places. Removing just the local or intersite
spin-flip pair (and reducing `NTransfer` to 18) gives 2.063741 or
2.045882 respectively. Removing just CoulombIntra, CoulombInter or
Hund from the namelist gives 1.060125, 1.440203 or 2.078875. The C
state dump was unchanged in all five checks.

The unmodified serial [mVMC v1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
executable generated all physical outputs. All support checks passed in
strict mode. The separate #181 probe reproduced those outputs and supplied
the 64 saved configurations, move counters, SFMT word counts (1090 for
real fixed, 1624 for complex free and 1540 for real free spin) and 624
subsequent words. Integer state is
compared exactly. See [the BackFlow references](../backflow_805/README.md)
for the probe, dependencies, compiler options and hashes. Generation used
Linux x86_64, GCC/G++/GFortran 13.3.0 and OpenBLAS 0.3.26.

Original C SHA-256 digests for the FSZ kernels are

```text
6b28623d7c3fce44057722598c1293bb113a490e9d4600fdd062341dd03a8b62  src/mVMC/lslocgrn_fsz.c
95487b19efd779fbd1b19b8457e0f1b883307e58518710e043c7e219cb198629  src/mVMC/vmcmake_fsz.c
9d2468128093973430a5ed94091f2a894afcb5486684c56832a44382df9b7ca2  src/mVMC/calham_fsz.c
```

Reproduce from the Rust repository root in Bash with a separate v1.5.0
checkout at `/tmp/c150` and its StdFace and pfapack submodules initialized.

```bash
build=$(mktemp -d)
c_toolbox/physcal_native/build150.sh /tmp/c150 "$build"
vmc="$build/gcc/src/mVMC/vmc.out"
probe="$build/probe/src/mVMC/vmc.out"
set -eu
root="$PWD/tests/fixtures/fsz_lanczos_809"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for pair in real_fixed complex_free real_free; do
  (
    work=$(mktemp -d)
    cd "$work"
    ln -s "$root/../backflow_fsz_809" .
    ln -s "$root/../guide_809" .
    mkdir case
    cd case
    cp "$root"/*.{def,dat} .
    args=(-e "namelist_$pair.def" "initial_${pair%_*}.dat")
    "$vmc" "${args[@]}" >run.log 2>&1
    mv output plain
    "$probe" "${args[@]}" >probe.log 2>&1
    dst="$root/expected_$pair"
    mkdir -p "$dst"
    for file in zvo_{out,cisajs,cisajscktalt,ls_out,ls_qqqq,ls_support}_001.dat; do
      cmp "plain/$file" "output/$file"
      sed 's/[[:space:]]*$//;/^$/d' "plain/$file" >"$dst/$file"
    done
    cp state_dump_000.txt "$dst/state.txt"
  )
done
cargo nextest run --locked -p mvmc-cli --test issue809_fsz_lanczos --cargo-profile test-fast
```

## Numerical rejection boundary (#1006)

`expected_real_free_reject` uses `namelist_real_free.def` and
`initial_real.dat` with 100 samples. The unmodified C binary's
`MVMC_LANCZOS_TEST_NONFINITE_SAMPLE=37` sets the fourth real local
Lanczos entry to NaN after constructing the vector for zero-based sample
37. This is a measurement fault. The saved state still includes that
sample (sites 0, 2, 3, 1 and spins 0, 1, 1, 0). The no-fault probe
produced the same 100-sample dump. Its 99-sample run also reproduced the
prefix of every saved electron array.

In C v1.5.0 `src/mVMC/vmccal_fsz.c` (SHA-256
`71d5b8d2cb598f9222903af160a517f4a98a3d3babcc0034fb4a64f3f9d72c40`),
lines 1366–1431 skip a failed matrix calculation, nonfinite weight or
nonfinite sum of real and imaginary energy components before counting
a checked sample. Lines 1431–1499 count a numerical candidate failure
or nonfinite local vector as a rejection. Such a sample contributes
neither support data nor ordinary observables, Green functions or moments.
Lines 784–812 sum counts across the parent communicator. Zero checked
samples abort. With positive rejections, C warns if
`100 * rejected <= checked` and aborts otherwise.

* `warning.txt` captures 1/100. The six reports use 99 retained samples
  and the strict support check passed with 12 blocks.
* `error.txt` captures 1/99. C exited with status 1 and wrote no
  measurements. Use the first 99 saved samples to replay this case.

After setting `root`, `vmc` and `probe` as above, run in Bash. The C
oracle dump checks each retained index and occupation against the probe.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
dst="$root/expected_real_free_reject"
mkdir -p "$dst"
ln -s "$root/../backflow_fsz_809" "$work/"
ln -s "$root/../guide_809" "$work/"
for n in 100 99; do
  mkdir "$work/$n"
  cd "$work/$n"
  cp "$root"/*.{def,dat} .
  sed -i "s/^NVMCSample .*/NVMCSample $n/" modpara_free.def
  args=(-e namelist_real_free.def initial_real.dat)
  unset MVMC_LANCZOS_TEST_NONFINITE_SAMPLE MVMC_LANCZOS_ORACLE_DUMP
  "$probe" "${args[@]}" >control.log 2>&1
  mv output control
  mv state_dump_000.txt control.txt
  export MVMC_LANCZOS_TEST_NONFINITE_SAMPLE=37
  rc=0
  MVMC_LANCZOS_ORACLE_DUMP=1 "$vmc" "${args[@]}" >run.log 2>&1 || rc=$?
  awk -v n="$n" '
    NR==FNR {if ($1=="ele_num") for(i=2;i<=NF;i++) occ[i-2]=$i; next}
    {
      s=FNR-1+(FNR>37)
      if($1!="sample" || $2!=s) exit 1
      for(j=0;j<8;j++) if($(4+j)!=occ[8*s+j]) exit 1
    }
    END {if(FNR!=n-1) exit 1}
  ' control.txt lanczos_oracle_fsz.dat
  files=(zvo_{out,cisajs,cisajscktalt,ls_out,ls_qqqq,ls_support}_001.dat)
  if test "$n" = 100; then
    test "$rc" = 0
    grep 'FSZ Lanczos rejected' run.log >"$dst/warning.txt"
    mv output plain
    "$probe" "${args[@]}" >probe.log 2>&1
    cmp control.txt state_dump_000.txt
    cp state_dump_000.txt "$dst/state.txt"
    for f in "${files[@]}"; do
      cmp "plain/$f" "output/$f"
      sed 's/[[:space:]]*$//;/^$/d' "plain/$f" >"$dst/$f"
    done
  else
    test "$rc" = 1
    grep 'FSZ Lanczos rejected' run.log >"$dst/error.txt"
    for f in "${files[@]}"; do test ! -s "output/$f"; done
    awk 'NR==FNR {a[$1]=$0; next} /^ele_/ && index(a[$1],$0)!=1 {exit 1}' \
      "$dst/state.txt" control.txt
  fi
done
unset MVMC_LANCZOS_TEST_NONFINITE_SAMPLE
```
