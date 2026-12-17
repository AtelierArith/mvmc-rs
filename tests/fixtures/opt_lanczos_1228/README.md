# Classical Lanczos settings in optimization (#1228)

C mVMC 1.5.0 selects optimization by `NVMCCalMode=0` in `vmcmain.c`
lines 1233–1243. In `vmccal.c` lines 538–607, only the PhysCal branch
measures the higher powers. On the four-site normal-orbital input below,
`NLanczosMode` values 0, 1 and 2 all gave the same one-step energy and
updated parameters. Each run wrote `zvo_SRinfo.dat` and no Lanczos files.

These two records come from the mode 1 run of unmodified upstream
[mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c).
The only text edit removes trailing space from the restart. Linux x86_64,
GCC, G++ and GFortran 13.3.0, OpenBLAS 0.3.26, CMake Release, no MPI or
GEMMT, C flags `-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.
The source SHA-256 digests are

```text
13d6c20d98613d6d6ee9177e06cfa759fa3013b437d5090b668ce5b2ad6f81e6  src/mVMC/readdef.c
361a4da71af2f64fa7c786fb41da350f066cb33b755a0b15e014d6174a1d1e00  src/mVMC/vmccal.c
d4b2f4b3d1ad197a614e24d9bcf6edb589a8ddee1491af71cc95c00640a00bfe  src/mVMC/vmcmain.c
```

Run from the repository root with `VMC` set to the absolute path of
that build's `vmc.out`.

```bash
work=$(mktemp -d)
cp tests/fixtures/lanczos2_809/real/{*.def,zqp_opt.dat} "$work/"
(
  cd "$work"
  sed -i -E 's/^NVMCCalMode .*/NVMCCalMode 0/;s/^NLanczosStep .*/NLanczosStep 1/;s/^NVMCSample .*/NVMCSample 64/;s/^NExUpdatePath .*/NExUpdatePath 1/' modpara.def
  echo 'NLanczosSupportMode 1' >> modpara.def
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$VMC" namelist.def zqp_opt.dat
)
```

For the controls, repeat with `NLanczosMode 0` and `NLanczosMode 2`.
A separate C MPI check set `NSPGaussLeg 2` and `NSplitSize 2` with
two MPICH ranks. All three modes optimized with energy
−1.3833298472575897. Grouped direct SR still requires a communicator
in Rust. Grouped SR-CG remains invalid. The resident GPU runner uses
one split.

The CPU CLI test compares energy, moments and the complete restart.
The RTX 3060 test compares resident SR energies and updated parameters
with the same XORWOW seed, initial parameters and walker count across
the three modes. The GPU PhysCal test checks that explicit Lanczos
measurement on an Opt input fails before sampling, so a mismatched
calculation mode cannot silently turn off sampler repair.

The two-rank Rust check used the same three input sets on Linux x86_64
in the project development container with MPICH and single-threaded BLAS.
Run each set in its own working directory after building the MPI CLI with
`cargo build --locked --profile test-fast -p mvmc-cli --features mpi --bin mvmc`.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 MVMC_RS_INNER_THREADS=1 \
    mpiexec -n 2 "$MVMC_RS" namelist.def zqp_opt.dat
```

All three Rust energies agreed with the C value above to the digits shown.
All six fields in Rust `zvo_out.dat` agreed with C `zvo_out_001.dat` within
10⁻¹¹ absolute error, and no Lanczos output files were present.
