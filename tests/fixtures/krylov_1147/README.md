# C first-step support outcomes (#1147)

[Source, checksums and reproduction](../../../c_toolbox/krylov_1147/README.md).

Each row of `order.tsv` gives the case, number of input samples, C status,
valid sample count, block count, real M02, real M11 and standard error
of their difference. All samples have unit weight. The three local powers
are (1, h1, h2), with zero-based index i. Unless specified otherwise,
h1 repeats (+1, +1, +1, −1) and h2 is 1. This keeps H1 nonzero
while preserving every M11 and M02 anchor.

| Case | Input | C result |
| --- | --- | --- |
| short | 31 samples | Inconclusive before computing moments |
| pass | 32 samples | Four blocks with zero residual |
| mismatch | 32 samples, h2 = 2 throughout | M02 − M11 = 1 with zero standard error |
| noisy | 32 samples, h2 = 5 for i < 8 | The same difference with standard error 1, inconclusive |
| invalid | 32 samples, h1 = 2³⁰⁰ for i < 8 and zero elsewhere | Nonfinite standard error |

In the noisy case the relative difference is exactly 0.5, meeting the
unresolved threshold, and the score is 1, below 4.5. In the invalid case
all samples, QQQQ sums and block anchors are finite. M11 is 2⁵⁹⁸.
Squaring the residuals in `ComplexBlockStandardError` overflows binary64.
An infinite standard error here differs from the uncomputed fields
(`nan`) in the 31-sample case.
