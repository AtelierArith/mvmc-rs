# C 1.5.0 bounded neighbor order (#1140)

[Generation and scope](../../../c_toolbox/krylov_1140/README.md).

Rows in order.tsv contain the site count, source orbital, destination
orbital, fermionic sign for a unit creation-annihilation coefficient,
then all unsigned decimal destination words starting at index zero.
An equal source and destination orbital denotes the diagonal. Orbitals
are zero based, with down spins offset by the site count.

| Sites | Occupied source orbitals | Source words |
| --- | --- | --- |
| 4 | 1, 2, 5, 6 | 102 |
| 67 | 1, 64, 69, 132 | 2, 33, 16 |

Within each case C compares unsigned words lexicographically in increasing
word index. At four sites the 6 to 4 hop yields 54 and precedes the 2 to
0 hop yielding 99, although the latter occupies orbital zero. At 67 sites
the 1 to 65 hop clears word zero and sorts first. Moving 64 to 63 sets
the high bit of word zero and sorts last. The 69 to 128 and 69 to 133
hops agree on the first two words and differ in the third.

Before the correction, the four-site CPU visitor produced 99 at index
zero. Sorting the affected signed word differences on the host restores
the C ordering. CPU and compact CUDA share the row visitor. The streamed
CUDA probe checks all three output words and the signs on 67 sites,
storing each word as two 32-bit halves to preserve every bit.

From gpu/mvmc-gpu-cuda run on a single visible RTX 3060 with cuTENSOR.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 \
  --success-output immediate \
  -E 'test(stabilized_gc_streamed_rows_follow_cpu_visitor) | test(stabilized_gc_coincident_diagonal_matches_c)'
```

A timed replay after diagnostics with the [#1138 inputs](../krylov_1138)
took 5.65 ms compact and 491.38 ms streamed for AP, 5.41 ms and 395.11 ms
for general. Uploads were 16528 and 2816 bytes for AP, 21664 and 2496
bytes for general. Each run used two uploads, two downloads (3824 bytes)
and four synchronizations. Timing covers execution including the tenferro
fit and excludes host packing.
