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
