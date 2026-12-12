# Explicit-spin N-body observables in mVMC v1.5.0

These four-site Expert inputs use the hopping, translation and local-spin
definitions from [the BackFlow fixtures](../backflow_805/README.md) with
`OrbitalGeneral`, variable spin, four electrons and 64 samples. The ordered
products include spin flips, a repeated density, a Pauli zero and two
three-electron moves with opposite signs. The complex Hamiltonian adds a
three-body term and its adjoint. The real input gives eight invertible
sample matrices with a zero separator in the full skew factorization. All
64 samples contribute to the first density, giving 25/64.
The third run uses the [complex free-spin BackFlow](../backflow_fsz_809/README.md)
input parameters and active coefficients with the same N-body terms. Its
state dump matches that run without N-body terms and is shared with it.

The same C binaries as #805 generated these outputs on Linux x86_64 with
GCC/G++/GFortran 13.3.0 and OpenBLAS 0.3.26. The unmodified serial mVMC
v1.5.0 executable at `fbe4d1daeb152874e498d52a53259f3c6c0b290c` produced
the energy and correlations. The state probe from #805 supplied saved
configurations, move counters, SFMT draw counts and 624 subsequent words.
See the linked README for compiler flags, submodule pins and probe hashes.
The Rust CLI test uses both one- and sixteen-sample measurement batches.

To reproduce, use a v1.5.0 checkout with initialized StdFace and pfapack
submodules in /tmp/c150. Reuse the build steps through `build probe` of
the #805 generator from the repository root.

```bash
(
  set -- /tmp/c150 /tmp/fsz-reference
  source <(sed '/^build probe$/q' c_toolbox/backflow_805/generate.sh)
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  ln -s "$repo/tests/fixtures/backflow_fsz_809" "$work/backflow_fsz_809"
  for kind in real complex backflow; do
    mkdir "$work/$kind" "$dst/expected_$kind"
    cp "$repo"/tests/fixtures/nbody_fsz_809/*.{def,dat} "$work/$kind/"
    cd "$work/$kind"
    params="initial_$kind.dat"
    if [ "$kind" = backflow ]; then params=../backflow_fsz_809/initial_complex.dat; fi
    ../gcc/src/mVMC/vmc.out -e "namelist_$kind.def" "$params"
    mv output expected
    ../probe/src/mVMC/vmc.out -e "namelist_$kind.def" "$params"
    for file in zvo_out_001.dat zvo_NBodyG_001.dat; do
      cmp "expected/$file" "output/$file"
      sed -e 's/[[:space:]]*$//' -e '/^$/d' "expected/$file" > "$dst/expected_$kind/$file"
    done
    sed -e 's/[[:space:]]*$//' -e '/^$/d' state_dump_000.txt > state.txt
    if [ "$kind" = backflow ]; then
      cmp state.txt ../backflow_fsz_809/expected_complex_free/state.txt
    else
      cp state.txt "$dst/expected_$kind/"
    fi
  done
)
```
