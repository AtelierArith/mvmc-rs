# SpinJastrow on CPU (#820)

C mVMC 1.5.0 commit `fbe4d1daeb152874e498d52a53259f3c6c0b290c`, Linux
x86_64, GCC/GFortran 13.3.0 and OpenBLAS 0.3.26, one process and one
thread. Use the normal Release output and the existing #181 sampler probe.
The [C build script](../../../c_toolbox/physcal_native/build150.sh)
records the release flags and applies the SFMT instrumentation to a
separate executable. The GC sample slots come from the release's
`MVMC_GC_STATE_DUMP` path. Input source hashes follow.

```text
13d6c20d98613d6d6ee9177e06cfa759fa3013b437d5090b668ce5b2ad6f81e6  src/mVMC/readdef.c
19045b6b9d1dd31e9a648d77e524eeba17043af70ff68a7bfcbda9ca662e29f2  src/mVMC/parameter.c
d4b2f4b3d1ad197a614e24d9bcf6edb589a8ddee1491af71cc95c00640a00bfe  src/mVMC/vmcmain.c
b61f0f0239193fd4c06f2879e6e8452225bec45b3bca426902c244fd31ad4e3a  src/sfmt/SFMT.c
c221e904cabffc9d60e9c4f30762caac6d8f367c6478b175960373b74ecbf706  src/mVMC/projection.c
```

The four-site normal cases reuse [lanczos2_809/real](../lanczos2_809/real)
with Lanczos disabled. One SpinJastrow coefficient follows the single
Gutzwiller coefficient in the restart, and `InSpinJastrow` changes it from
0.2 to 0.25. The normal optimizer averages two SR steps and checks the
split `zqp_spinjastrow_opt.dat` as well as the combined restart.

The FSZ and GC cases reuse [gc_811/general](../gc_811/general) with four
Gutzwiller and six Jastrow coefficients preceding the added SpinJastrow
coefficient (inserted after field 36). FSZ disables grand-canonical
sampling. The GC optimizer checks a dense SR step with the full projection
layout and retained pair scale.

```sh
build=$(mktemp -d)
c_toolbox/physcal_native/build150.sh /path/to/mVMC-v1.5.0 "$build"
c_toolbox/spinjastrow_820/generate.sh "$build/gcc/src/mVMC/vmc.out" \
    "$build/probe/src/mVMC/vmc.out" /tmp/spinjastrow-results
```

The exact checks cover electron slots, canonical projection counters,
draw counts and the next 624 SFMT words. Computed energy, Green function
and restart outputs use absolute and relative comparisons. Reference
output files omit blank lines and trailing spaces.
