# Fixed-sector C 1.5.0 rows (#1142)

[Reproduction and provenance](../../../c_toolbox/krylov_1142/README.md).

Each block in order.tsv starts with `case`, domain, site count and
source words, and ends with `end`. The two spin sectors each hold half
as many electrons as there are sites. All word lists are unsigned
decimal u64 values, starting with word zero. Orbital labels are site
plus spin times the number of sites, with both indices zero based.

| Tag | Remaining fields |
| --- | --- |
| trans | output site, output spin, input site, input spin, real and imaginary transfer |
| inter | first site, second site, Coulomb interaction |
| exchange | first site, second site, exchange coefficient |
| row | real and imaginary Hamiltonian row weight, destination words |

The mobile case has occupied orbitals 1, 2, 5 and 6. Its complex
hops distinguish the negative transfer sign, fermionic parity and row
conjugation. For example, moving orbital 2 to 0 crosses orbital 1.
The input 1+2i therefore contributes 1−2i at mask 99. The diagonal
at mask 102 has weight −0.75.

Both spin cases have up spins at even sites and down spins at odd
sites. Pairs (0,1) and (1,2) use opposite exchange directions. Only
one density product on (0,1) survives and contributes 1.25 to the
diagonal. At 66 sites the exchange of sites 63 and 64 touches three
words. C sorts it last by the unsigned first word.

The earlier fixed-sector visitor returned mask 198 first for mobile
source 102. The C order begins with 54. CPU and streamed CUDA check
the 20 destinations and complex weights directly. The compact driver
uses the CPU visitor for each indexed configuration.

## RTX 3060 replay

From gpu/mvmc-gpu-cuda, run with a single visible RTX 3060 and cuTENSOR.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 \
  --success-output immediate \
  -E 'test(stabilized_streamed_destinations_match_c) | test(coincident_diagonal_replays_c) | test(compacted_transfers_replay_c)'
```

Each replay after diagnostics used two uploads, two downloads and four
synchronizations. Elapsed time includes the shared tenferro fit and
excludes host packing. Another test ran on the other GPU during this
measurement. These are single observations.

| Case | Compact time | Upload bytes | Forced streamed time | Upload bytes | Download bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| real2 with Hund cancellation | 10.93 ms | 7248 | 16.66 s | 2480 | 7208 |
| real2 split transfers | 11.07 ms | 7248 | 15.27 s | 2096 | 7208 |
| complex1 split transfers | 9.85 ms | 7232 | 2.06 s | 2080 | 3368 |

Compact rows now include a three-double entry per nonzero diagonal
and drop one double per key from the projection table. The streamed
format adds a six-double marker for the diagonal position.

## Reusing completed powers on RTX 3060 (#1145)

Run the following from gpu/mvmc-gpu-cuda with cuTENSOR and one visible
device. Warm the tenferro module cache on both checkouts first. Alternate
the parent (13ea41dd) and the cache implementation three times on that
same device. The baseline checkout used a4f2fac5 with the same Git tree
as 13ea41dd. A separate test was running on device 1.

```sh
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo nextest run --locked --run-ignored all --test-threads 1 \
  --no-fail-fast --retries 0 --success-output immediate \
  -E 'test(coincident_diagonal_replays_c) | test(stabilized_dense32_matches_c) | test(stabilized_mobile65_matches_c)'
```

Times in seconds on witch include the tenferro fit. They exclude model
preparation and cold compilation. The tiny real2 case forces streaming
to expose repeated endpoints. Its normal compact path uses a different
kernel. All timed runs passed the C checks.

| Input | Parent runs | Cached runs | Median before → after | Upload / download bytes |
| --- | --- | --- | --- | --- |
| real2 Hund, forced streamed | 16.9642, 16.9101, 17.0609 | 0.09298, 0.09334, 0.09426 | 16.9642 → 0.09334 | 2480 / 7208 |
| dense32 | 3.3174, 3.3228, 3.3628 | 2.5263, 2.6117, 2.5981 | 3.3228 → 2.5981 | 66664 / 1832 |
| mobile65 | 3.8254, 3.8686, 3.9167 | 2.9343, 2.9727, 2.9851 | 3.8686 → 2.9727 | 272336 / 1064 |

All measurements used two uploads, two downloads and four host
synchronizations. The compact real2 medians were 12.38 and 12.31 ms.
The improvement depends on reuse. The 256-thread variant needs two
block barriers per lookup to share the hit decision. Cold module
compilation can dominate a first call.

The table uses static shared memory per block. The values below come
from the size field of `.nv.shared.streamed_stabilized` in the tenferro
NVRTC cubin on RTX 3060, inspected with `readelf -SW`. The total
includes the existing Pfaffian and reduction buffers.

| Sites in test | Slots | Cache bytes | Total static shared bytes |
| ---: | ---: | ---: | ---: |
| 4 | 128 | 14336 | 34208 |
| 32 | 32 | 3584 | 44960 |
| 65 | 8 | 1088 | 48608 |
| 256 | 16 | 2688 | 47136 |
| 513 | 17 | 4080 | 48528 |

The table adds no global scratch or host transfers. Each entry holds all
occupation words, four phase/log triples and a degree with alignment
padding. The independent operator path bypasses lookup and insertion
while sharing the static kernel allocation.
