# Second-step power Lanczos fixtures for #809

These four-site Expert PhysCal runs use [mVMC v1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
with its StdFace and pfapack pins. The upstream `runtest_lanczos2_*_ed.py`
helpers construct inputs only. They use the same seed 2468 and 32 warmup
steps in every case.

* `real` and `complex` use 256 samples with Gutzwiller projection, on-site
  repulsion, nearest-neighbor hopping and a diagonal transfer. The complex
  case adds a Peierls phase.
* `projected` uses the complex inputs with four translations and alternating
  weights, including intermediate configurations where one component vanishes.
* `spin` uses 512 samples of a spin-1/2 Hund and exchange model. Its trial
  state has a node and fails the support check. `strict_support.dat` records
  the failed strict run. The run with `NLanczosSupportMode 1` emits biased
  estimates suitable only for diagnostic testing.

Unmodified C generated the numerical outputs. The #181 probe applied by
`c_toolbox/physcal_native/build150.sh` produced `state.txt` and reproduced
all four output files in each successful run. State checks compare exact
integer labels, occupations, projection counts, acceptance counters, draw
counts and 624 subsequent SFMT words. Linux x86_64 used GCC, G++ and
GFortran 13.3.0, OpenBLAS 0.3.26, one thread, MPI and GEMMT disabled,
Release `-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.
The original source SHA-256 digests include

```text
35aad3ad96d15742c54ee30c42dc2c36cde5e9511f01000b4008d15c30326b14  src/mVMC/physcal_lanczos2.c
d9c0568ee09391a41861bbc0ff96864806c84e2a0bb59f84b1e3f2f7eccc7b5f  src/mVMC/lanczos2_contract.c
d4b2f4b3d1ad197a614e24d9bcf6edb589a8ddee1491af71cc95c00640a00bfe  src/mVMC/vmcmain.c
b61f0f0239193fd4c06f2879e6e8452225bec45b3bca426902c244fd31ad4e3a  src/sfmt/SFMT.c
```

With Rust 1.100.1, maximum absolute differences on Linux were 4.55e-13
for the sixth-order centered moment (scale 1385), 1.43e-14 for support
statistics and 8.89e-15 for the solved parameters. The tests use the
upstream centered-moment and energy bounds of 2e-12 and 2e-11 respectively.
The centered overlap matrices have spectral condition numbers between 13 and 74.

Regenerate from the Rust repository root with a fresh build directory.

```sh
git clone --branch v1.5.0 https://github.com/issp-center-dev/mVMC.git /tmp/c150
git -C /tmp/c150 submodule update --init src/StdFace src/pfapack
work=$(mktemp -d)
c_toolbox/physcal_native/build150.sh /tmp/c150 "$work"
uv run --no-project --with numpy==2.5.5 python c_toolbox/lanczos2_809/inputs.py /tmp/c150 "$work/cases"
c_toolbox/lanczos2_809/generate.sh "$work/gcc/src/mVMC/vmc.out" "$work/probe/src/mVMC/vmc.out" "$work/cases"
cargo nextest run --locked -p mvmc-cli --test issue809_lanczos2 --cargo-profile test-fast
```
