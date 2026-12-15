# Re-measured full rebuilds, 2026-12-10 (#773)

To reproduce the historical `fork_shared_us` column, run this probe from
[revision 89ffdc04](https://github.com/AtelierArith/mvmc-rs/tree/89ffdc040a17f04f4b0f68719d2fd832cddc0f24).
It uses `pfapack` by path. As of #1048 that adapter calls the published
colmat 0.36.0 provider, so the current checkout would measure a different implementation.

Full Pfaffian plus inverse rebuild of one skew-symmetric matrix, three ways:

| column | implementation |
|---|---|
| `pfapack_us` | PfaPack C order: `dsktf2`/`zsktf2` + `utu2pfa` + `utu2inv`, `blas-backend` on, input copy included |
| `colmat_pf_plus_lu_us` | colmat 0.34.0 (the faer provider of tenferro 0.13) `pfaffian`, then a colmat partial-pivot LU inverse (`lu_in_place` + `inverse`) |
| `fork_shared_us` | the pinned fork's shared-factor `pfaffian_inverse` (AtelierArith/faer `a3dd7b45`, through `pfapack::faer_pfaffian`) |

All three run sequentially and reuse their scratch. The workload is the one in
`crates/pfapack/examples/faer_rebuild_bench.rs`: a deterministic bounded skew matrix with
strengthened 2x2 blocks, not physical sample matrices.

Each cell is the median of three medians:
- per call: 41 calls for n <= 128, 11 for larger n, after 3 warm-ups;
- the three candidates are interleaved.

Before timing, `src/main.rs` checks n=64 (real):
- the three Pfaffians agree to the last digits;
- `max |A X - I|` is 1.3e-15 for PfaPack, 1.3e-15 for colmat LU and 8.9e-16 for the fork.

## Run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 cargo run --release   # in this directory
```

Host:
- AMD Ryzen 9 9955HX, Linux 6.8, rustc 1.100.0, release with `codegen-units = 1`.
- BLAS is the LP64 OpenBLAS bundled as a Julia 1.13 artifact (this host has no system BLAS).
- Pinned with `taskset`: core 6 for [`run-core6.csv`](run-core6.csv) (load about 4), core 4 for
  [`run-core4.csv`](run-core4.csv) (load about 3.7).
- SHA-256 of `src/main.rs` as run: `907ba6a10136f5b7...` (rustfmt applied afterwards, no code change; checked-in file `e94dfd0c499169fa...`).

## Results (`run-core4.csv`; `run-core6.csv` agrees within 2%)

| dtype | n | PfaPack / (colmat Pf + LU) | (colmat Pf + LU) / fork shared | PfaPack / fork shared |
|---|---:|---:|---:|---:|
| f64 | 16 | 0.53 | 1.41 | 0.75 |
| f64 | 32 | 0.70 | 1.34 | 0.94 |
| f64 | 64 | 0.94 | 1.33 | 1.26 |
| f64 | 128 | 1.10 | 1.26 | 1.38 |
| f64 | 256 | 1.38 | 1.20 | 1.64 |
| f64 | 512 | 1.56 | 1.37 | 2.14 |
| c64 | 16 | 0.61 | 1.40 | 0.86 |
| c64 | 32 | 0.85 | 1.56 | 1.32 |
| c64 | 64 | 1.39 | 1.62 | 2.26 |
| c64 | 128 | 2.17 | 1.62 | 3.51 |
| c64 | 256 | 2.79 | 1.61 | 4.49 |
| c64 | 512 | 2.79 | 1.66 | 4.64 |

## Reading

- **The historical probe does not hold here for real n >= 128.** Pfaffian plus an independent
  LU is not slower than PfaPack there: 1.10-1.56x faster. It is still slower at n <= 64
  (0.53-0.94x).
  - The historical probe (Xeon E5-2699 v3, t4a-faer 0.32.0, one 250 ms interval per row)
    reported 0.57-0.95x over n=16-512.
- **Sharing the factorization still pays.** The fork's `pfaffian_inverse` is 1.20-1.41x
  faster than Pfaffian plus LU for real and 1.40-1.66x for complex, at every size. This is
  why the fork is still pinned.
  - The upstream request to add it to colmat is tensor4all/colmat-rs#389. It includes a
    self-contained reproduction that depends only on colmat and the public fork.
- The production dispatch is unchanged: faer for real n >= 128 and complex n >= 64, PfaPack
  below. The PfaPack / fork column agrees with that choice. Real n=64 (1.26x) would favour
  the fork on this host, but the dispatch thresholds are not revisited here.
