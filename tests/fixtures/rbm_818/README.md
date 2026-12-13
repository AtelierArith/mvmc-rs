# CPU RBM in C mVMC 1.5.0 (#818)

These four Expert inputs use the upstream `GeneralRBM_cmp` ten-site fixture
and the family layouts from `test/python/runtest_real_rbm.py`. Each case
executes one dense SR step with 40 samples and seed 39157. Charge and Spin
cases use hopping. The real General case uses hopping and exchange. The
mixed General case uses only a complex physical layer declaration. The
orbital, hidden-layer and coupling declarations remain real. This case
requires the global complex initialization and sampling path.

C reference revision `fbe4d1daeb152874e498d52a53259f3c6c0b290c`. Results
were collected on Linux x86_64, GCC 13.3.0, OpenBLAS 0.3.26, one thread and
one rank. Source SHA-256 hashes before probes or compilation follow.

```text
13d6c20d98613d6d6ee9177e06cfa759fa3013b437d5090b668ce5b2ad6f81e6  src/mVMC/readdef.c
19045b6b9d1dd31e9a648d77e524eeba17043af70ff68a7bfcbda9ca662e29f2  src/mVMC/parameter.c
d4b2f4b3d1ad197a614e24d9bcf6edb589a8ddee1491af71cc95c00640a00bfe  src/mVMC/vmcmain.c
b61f0f0239193fd4c06f2879e6e8452225bec45b3bca426902c244fd31ad4e3a  src/sfmt/SFMT.c
```

The sampler state uses the existing [#181 state probe](../../../c_toolbox/physcal_native/state_dump.patch)
with an additional call after counter reduction in `VMCParaOpt`. This records
the same saved configuration and RNG state as the normal run and restores
the generator after printing the next 624 RNG words. The bare reference
binary is used for energy and restart files. These commands use a fresh
build tree with `src/StdFace` and `src/pfapack` initialized at the release
pins. The [build script](../../../c_toolbox/physcal_native/build150.sh)
configures the Release flags `-O3 -DNDEBUG -fopenmp -fno-fast-math
-ffp-contract=off` without MPI or GC refinement.

```sh
work=$(mktemp -d)
c_toolbox/physcal_native/build150.sh /path/to/mVMC-v1.5.0 "$work"
sed -i -f c_toolbox/rbm_818/trace.sed "$work/src/mVMC/vmcmain.c"
cmake --build "$work/probe" -j8 --target vmc.out
scratch=$(mktemp -d)
cp -R tests/fixtures/rbm_818/. "$scratch"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for case in charge-normal spin-normal general-exchange general-mixed; do
  (
    cd "$scratch/$case"
    mkdir output
    "$work/gcc/src/mVMC/vmc.out" -e namelist.def
    cp output/zvo_out_001.dat energy.dat
    sed 's/[[:blank:]]\+$//' output/zqp_opt.dat > restart.dat
    "$work/probe/src/mVMC/vmc.out" -e namelist.def
    grep -E '^(ele_idx|counter|draws|next624) ' state_dump_000.txt > state.txt
  )
done
```

The Rust regression compares saved electron slots, counters, draw count and
the next 624 RNG outputs exactly. It checks the energy row and all printed
restart values with separate tolerances for measurement averages and the
dense SR solve.

For the Spin case the 21-by-21 regularized SR matrix has condition number
2.55e10 in its original units and 5.50e3 after diagonal equilibration. The
largest restart difference is 7.23e-10 in a SpinRBM coefficient whose
SR diagonal square root is 3.80e-4. The normalized infinity-norm solve
residual is 4.17e-18. The fixtures reproduce the same configurations
and SFMT state. The parameter tolerance allows the amplification in that
solve separately from the energy tolerance.
