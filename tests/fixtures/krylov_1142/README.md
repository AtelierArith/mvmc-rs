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
