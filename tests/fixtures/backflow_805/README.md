# BackFlow and N-body Expert runs from mVMC v1.5.0

Numerical source for #805, #806 and #807 is the unmodified serial `vmc.out` from
[issp-center-dev/mVMC v1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c),
with StdFace `b6ce424a` and pfapack `ebaa11b7`. The Linux x86_64 dev container
used GCC/G++/GFortran 13.3.0 and OpenBLAS 0.3.26 for BLAS and LAPACK.
The C build used Release `-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`
with one OpenMP and OpenBLAS thread, MPI and GEMMT disabled. Rust 1.100.1
ran the CLI tests. Fixture generation uses only the C executable.

The inputs adapt upstream `test/python/data/BackFlow_Identity_{Real,Complex}`.
They use the four-site nearest-neighbor `BFCompact` geometry and ten active
coefficients from `backflow_def_helper.py` and `runtest_bf.py`. The dense,
asymmetric orbital matrix increases the number of accepted moves. The complex
case also retains the upstream helper's imaginary parts. The seed is 2468.

* `expected` and `expected_complex` cover PhysCal with hopping and exchange.
  Both move types have accepted and rejected proposals. Four one-body and
  eight two-body observables include densities and off-diagonal moves.
* `expected_ap_complex` uses all four translations with asymmetric complex
  weights and explicit antiperiodic bond phases, following upstream's
  `rewrite_transsym_variant` and `build_chain_nn_backflow`.
* `expected_nbody_complex` adds a three-body Hamiltonian term and its adjoint,
  plus ordered products of one to four bilinears. The two three-hop rows with
  exchanged creation indices give opposite signs. The sampler state, time
  columns and ordinary Green functions are shared with `expected_complex`
  after checking their C outputs independently.
* `expected_plain_complex` removes both BackFlow definitions and their ten
  coefficients from the N-body case to test ordinary complex orbitals.
* `expected_opt` and `expected_opt_complex` use hopping and one SR step.
  The C `zqp_opt.dat` contains triples including imaginary components and
  zero deviations, even for one step. The projection parameters precede
  the 16 orbital parameters.
* `expected_opt_multi_complex` runs three SR steps. The final two steps
  contribute to the parameter means, deviations and separate BackFlow and
  orbital files. All three acceptance records and energies are checked.
* `expected_ls` and `expected_ls_complex` add on-site repulsion of 1.3,
  use 64 samples and request first-step Lanczos energy and variance.
  The complex case exercises `reweight=1` and passes C's strict support audit.
  For the real case C reports an inconclusive audit (score 0.734). The input
  explicitly requests `NLanczosSupportMode 1` to test the diagnostic output,
  including the `biased-diagnostic-only` label. The real Lanczos estimate
  is unsuitable as a physical benchmark.

The generator drops timestamps, trailing spaces and empty lines.
The additional `state.txt` comes from the #181 diagnostic patch, with context
updated for v1.5.0. The patch snapshots the saved electron arrays and move
counters after `ReduceCounter` in `VMCPhysCal`, counts `gen_rand32` calls,
and saves and restores the generator around a 624-word lookahead. The
generator checks that the probe reproduces the unmodified run's observables.
The pre-patch SHA-256 digests are

```text
b61f0f0239193fd4c06f2879e6e8452225bec45b3bca426902c244fd31ad4e3a  src/sfmt/SFMT.c
d4b2f4b3d1ad197a614e24d9bcf6edb589a8ddee1491af71cc95c00640a00bfe  src/mVMC/vmcmain.c
```

To regenerate from the Rust repository root, use a separate C checkout and a
new output directory. The script builds temporary archives and leaves the C
checkout untouched.

```sh
git clone --branch v1.5.0 https://github.com/issp-center-dev/mVMC.git /tmp/c150
git -C /tmp/c150 submodule update --init src/StdFace src/pfapack
c_toolbox/backflow_805/generate.sh /tmp/c150 /tmp/backflow-reference
cargo nextest run -p mvmc-cli --test issue805_backflow --cargo-profile test-fast --locked
```

## BackFlow measurement drift (#1018)

The four `sampler_drift_r0000.dat` files are unedited C outputs. These runs
used the same C revision, submodule pins, compiler flags, OpenBLAS, architecture
and thread settings listed above, with GC refinement off. Rust 1.99.1 was
used to run the comparison tests. No Julia code is involved. The SHA-256
digests of the C sources controlling these diagnostics are

```text
ef3e115d0cca79d9636c8a34a035ee34c93b8f0e31dd789ecbde3d2b7935e19e  src/mVMC/sampler_repair.c
e4605730a489519e074083949b593e1dc396e8e355d0738b93440cb286279b9c  src/mVMC/backflow_vmc.c
```

The first-step runs use default logging. The ordinary PhysCal runs explicitly
enable logging. In all four runs sampler repair remains off. The CLI tests
also run each case without logging, comparing both settings to the same C
sampler state and observables. Only the maximum absolute log-weight drift
in the Q row needs a floating-point tolerance.

To reproduce from the same checkout as above, run the following Bash commands
at the Rust repository root. The uninstrumented executable writes its log in
the working directory.

```bash
work=$(mktemp -d)
c_toolbox/physcal_native/build150.sh /tmp/c150 "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset MVMC_SAMPLER_REPAIR MVMC_SAMPLER_DRIFT_LOG MVMC_BF_FORCE_CANONICAL_NONFSZ
for suffix in "" _complex _ls _ls_complex; do
  cp -r tests/fixtures/backflow_805/inputs "$work/run$suffix"
  (
    cd "$work/run$suffix"
    case "$suffix" in *complex) init=complex.dat ;; *) init=init.dat ;; esac
    case "$suffix" in _ls*) ;; *) export MVMC_SAMPLER_DRIFT_LOG=1 ;; esac
    "$work/gcc/src/mVMC/vmc.out" -e "namelist$suffix.def" "$init"
  )
  cp "$work/run$suffix/sampler_drift_r0000.dat" "tests/fixtures/backflow_805/expected$suffix/"
done
```
