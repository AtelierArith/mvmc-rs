# CPU linear algebra without external BLAS or LAPACK (#1372)

Measured on 2026-12-19 with Ubuntu 24.04 x86_64, AMD Ryzen 9 9955HX,
rustc 1.100.1 (20ddd0171), release profile, logical CPU 6. The baseline
was f2152d72 with Ubuntu OpenBLAS 0.3.26 LP64 pthread. The candidate was the
#1372 working tree with Rust triangular kernels and colmat 0.36.0.
No Julia process was used. Both executables were built by Cargo Nextest
in the workspace release build.

## Hubbard-chain optimization

Median wall time in seconds from GNU time, including process startup and file
output. One warmup and three measured runs per binary and size, alternating
which binary ran first. The time resolution is 0.01 s. These short runs
measure ten SR steps with the committed 300 samples per step.

| Sites | Baseline | Rust | Final energy per site shown by both CLIs |
|---:|---:|---:|---:|
| 16 | 0.13 | 0.14 | 0.8734087461 |
| 24 | 0.25 | 0.33 | 0.7740248132 |
| 32 | 0.44 | 0.66 | 0.7301577274 |

The 32-site run took about 50% longer. These sizes exercise the small-matrix
path. The final energies are observations at printed precision. Independent
correctness checks use the C fixtures and existing numerical bounds.

Run each revision in a separate checkout with an unused output directory
for every repetition.

```bash
export MVMC_RS_INNER_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo nextest run --release
for n in 16 24 32; do
  /usr/bin/time -f '%e' taskset -c 6 target/release/mvmc --nsteps 10 --nsmp 10 \
    --out-dir "$(mktemp -d)" "benchmark/hubbard_chain/inputs/hubbard_chain_L$n/namelist.def"
done
taskset -c 6 target/release/examples/faer_rebuild_bench
```

## Pfaffian and inverse rebuild

Median of three invocations in microseconds per rebuild. The example warms
each operation once and averages repetitions over at least 250 ms. Its
reference column times the standalone fallback path including input reset.
The shared factorization uses colmat in both builds. The default runner
selects the shared path starting at order 128 for real matrices and 64 for
complex matrices. Large fallback timings represent explicit fallback use.

| Type | Order | OpenBLAS fallback | Rust fallback | Shared before | Shared after |
|---|---:|---:|---:|---:|---:|
| f64 | 16 | 1.512 | 1.885 | 1.864 | 1.865 |
| f64 | 32 | 5.828 | 11.721 | 5.807 | 5.885 |
| f64 | 64 | 27.625 | 85.487 | 20.771 | 20.556 |
| f64 | 128 | 165.678 | 405.165 | 94.725 | 91.602 |
| f64 | 256 | 1198.227 | 4485.698 | 631.593 | 613.709 |
| f64 | 512 | 8281.762 | 51630.173 | 4062.762 | 3875.770 |
| c64 | 16 | 2.933 | 4.008 | 3.395 | 3.360 |
| c64 | 32 | 16.977 | 30.279 | 12.525 | 12.418 |
| c64 | 64 | 112.608 | 236.349 | 46.709 | 46.584 |
| c64 | 128 | 843.498 | 1343.616 | 218.504 | 219.418 |
| c64 | 256 | 5959.416 | 11122.791 | 1244.770 | 1247.897 |
| c64 | 512 | 40756.543 | 82473.422 | 8046.685 | 8037.206 |
