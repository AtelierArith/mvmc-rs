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
