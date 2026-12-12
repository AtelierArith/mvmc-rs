# Grand-canonical Expert references for #811

The unmodified serial [mVMC v1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c/samples/GrandCanonical)
executable ran each four-site case twice with its original `initial.def`.
PhysCal uses `namelist.def` and dense SR uses `namelist_opt.def`. Each
run takes 64 samples at interval 1 after eight warmup steps. Optimization
uses one step and one record in the final averaging window.

* `general` comes from `APBC_chain/expert`. The complex General table
  and antiperiodic phases use seed 123456789.
* `ap` comes from `AntiParallel` with seed 91807. Orbital 0 is active
  because the original input froze all parameters and left the C dense
  solve with dimension zero. The case includes spin flips that conserve
  total Sz within each interaction and anomalous measurements.
* `s1` comes from `FiniteSpin/S1` with seed 4321. The spin-one projector
  has 16 Gauss points. The optimization step size is 0.002.

C writes `zvo_gc.dat` in its working directory. Rust writes it with the
other output files. For optimization the CLI test maps C's `zvo_out_001.dat`
to Rust's `zvo_out.dat`. Timestamps, trailing whitespace and blank lines
are excluded. `expected/state.txt` contains C's `MVMC_GC_STATE_DUMP`.
Each row starts with sample index, active count and occupied spin-orbital
labels. Entries beyond the active count are scratch storage. All three
optimization state dumps agree with the corresponding PhysCal dumps.

The #181 probe built by `c_toolbox/physcal_native/build150.sh` supplied only
the draw count and next 624 SFMT words in `expected/rng.txt`. The generator
compares physical outputs from the probe with the unmodified executable.
The core sampler tests check active labels and RNG exactly for all 64
samples per case. The respective total draw counts are 1212, 1269 and 1552.

Generation used Linux x86_64, GCC/G++/GFortran 13.3.0, OpenBLAS 0.3.26,
one thread, Release `-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`,
MPI and GEMMT disabled. With Rust 1.100.1, maximum absolute differences
were 3.56e-15 in energy and parameter records and 4.03e-16 in correlations.
The absolute and relative tolerances in the CLI tests cover complex Pfaffian
ratios of order up to eight followed by accumulation and one regularized SR
step. Relevant original C SHA-256 digests are

```text
9e5e61d4fd70909033b937edeba7c07deba777b162b92353435ec83ec8839c84  src/mVMC/vmccal_gc.c
8e0ff8b5581d055bd3de77400dfde4e0da8a411922c8056580899fd777d0ba62  src/mVMC/vmcmake_gc.c
13d6c20d98613d6d6ee9177e06cfa759fa3013b437d5090b668ce5b2ad6f81e6  src/mVMC/readdef.c
d4b2f4b3d1ad197a614e24d9bcf6edb589a8ddee1491af71cc95c00640a00bfe  src/mVMC/vmcmain.c
b61f0f0239193fd4c06f2879e6e8452225bec45b3bca426902c244fd31ad4e3a  src/sfmt/SFMT.c
```

Regenerate from the repository root.

```sh
git clone --branch v1.5.0 https://github.com/issp-center-dev/mVMC.git /tmp/c150
git -C /tmp/c150 submodule update --init src/StdFace src/pfapack
work=$(mktemp -d)
c_toolbox/physcal_native/build150.sh /tmp/c150 "$work"
c_toolbox/gc_811/inputs.sh /tmp/c150 "$work/cases"
c_toolbox/gc_811/generate.sh "$work/gcc/src/mVMC/vmc.out" "$work/probe/src/mVMC/vmc.out" "$work/cases"
cargo nextest run -p mvmc-cli --test issue811_grand_canonical --cargo-profile test-fast --locked
```
