# CUDA interval preparation on RTX 3060 (#1162)

The sampler uses tenferro 0.14.0 to initialize resident counters and tables awaiting
device factorization. The explicit host traffic per preparation dropped by 20 bytes
per walker when supplying real tables and 28 bytes per walker when rebuilding on
the device. The latter path also avoids two redundant device clears of the inverse
and Pfaffians.

## Measurements

Linux x86_64, rustc 1.99.1, GeForce RTX 3060 12 GiB (device 1), driver 580.196.07,
CUDA 12.9 libraries, tenferro-gpu 0.14.0 and t4a-cuda-runtime 0.1.2.
The optimized test profile measured 64 walkers with 16 electrons, 16 sites,
32 projection components and space for 64 hops per walker. The timed section
covers `prepare_buffers` through its stream synchronization. It excludes dropping
the sampler, factoring tables and sampling. There is no BLAS solve in this section.

| Initial tables | H2D calls before → after | H2D bytes before → after | Median µs before → after |
| --- | ---: | ---: | ---: |
| Supplied real | 15 → 10 | 4,488,272 → 4,486,992 | 811.0 → 778.4 |
| Pending real rebuild | 13 → 7 | 277,584 → 275,792 | 195.8 → 180.6 |
| Pending complex rebuild | 13 → 7 | 539,984 → 538,192 | 264.9 → 233.9 |

Each preparation had zero downloads and one explicit synchronization in one
RawExec scope. Counters exclude provider internals. Five alternating pairs of
runs used 20 warm-ups and 101 timed preparations per case in each process.
The table reports the median of the five process medians. Their ranges overlap
for each case, so the evidence for reduced traffic is stronger than for latency.

| Initial tables | Before, process medians in µs | After, process medians in µs |
| --- | --- | --- |
| Supplied real | 725.1, 818.1, 663.8, 977.1, 811.0 | 1256.8, 646.5, 663.7, 778.4, 836.8 |
| Pending real rebuild | 195.8, 197.8, 195.3, 297.0, 195.2 | 288.5, 171.7, 176.1, 182.1, 180.6 |
| Pending complex rebuild | 263.0, 264.9, 264.9, 350.6, 269.6 | 344.8, 227.9, 229.8, 233.9, 343.9 |

## Reproduction

Run with the CUDA libraries on the loader path. For the baseline, use
`a742edc6` with the same benchmark function in the interval test module.
The separate initialization regression checks the reduced transfer counts
and is meant for the updated version.

```sh
cd gpu/mvmc-gpu-cuda
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  cargo nextest run --locked --lib --run-ignored only --test-threads=1 \
  --success-output immediate -E 'test(interval_preparation_traffic_and_latency)'
```

## Allocation audit

Both `RawExec::alloc_f64` and `RawExec::alloc_bytes` use `alloc_output` in
`tenferro-gpu-0.14.0/src/cuda/raw.rs`. It guarantees zero-filled output.
In `t4a-cuda-runtime-0.1.2/src/raw.rs`, `alloc_zeroed` issues a stream-ordered
CUDA memset after acquiring storage from the allocation domain. This also
covers previously used memory. The initialization test observed 64 address
reuses in nine rounds of allocating and writing sentinel values.

The same guarantee applies to fresh repair history counters, grand-canonical
measurement sums and error words, the grand-canonical SR error word and both
stabilized Lanczos output buffers. Explicit resets remain for the chain's
fresh counter, the optimizer's remaining count, hop offsets and accumulated
accepts. Resetting offsets now uses a device clear.
