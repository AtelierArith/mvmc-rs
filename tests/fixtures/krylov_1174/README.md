# Compensated Power-Lanczos products (#1174)

[Regenerate with C mVMC v1.5.0](../../../c_toolbox/krylov_1174/README.md).
Each row of `products.tsv` gives the mode, three complex products in
sample order, then the C sum for one coefficient block. Complex numbers
are real and imaginary fields. The modes cover the canonical second step
(dimension 3), GC first step and independent first step (both dimension 2).

The first three controls isolate loss of a term of size 2⁻⁶⁰ under naive
addition, including a tiny first term. The next two distinguish a single
complex-magnitude comparison from independent comparisons on each
component. The fourth control is a magnitude tie. The last distinguishes
Euclidean magnitude from the sum of absolute components.

The canonical and GC drivers compensate real and imaginary components
separately. The independent driver compares complex magnitudes once per
product. Both fold compensation into each local block before reducing
across chains. Combining completed blocks and accumulating final-chain
energies are separate operations outside this probe.

Tenferro 0.14's `reduce_sum` and `dot_general` do not guarantee either
compensation rule in sample order. Keep this short recurrence in the
sampler and retain tenferro for the dense fit.

## Scaled CUDA centers and timing (#1178)

With compensated blocks alone, mobile16 order two retained the C
occupations and draws but had a condition estimate of 482.72045003266004
versus 482.72045003275946 in C. Even the endpoint log amplitudes already
differed by up to 1.78e-15. C absolute_pfaffian.c:1593–1661 compensates
both components after finding a common log scale. Retaining both parts
of the sum through scale changes in the resident evaluator reduced the
maximum absolute report difference to 5.13e-11 with unchanged tolerances.
The analytic probe also cancels two pairs at log scales ±900 and ±900+5
while retaining the small imaginary term in the center. The separate
error disk still decides whether the final amplitude is resolved.

The CUDA row traversal rescales the partial sum and its correction when
it encounters a new maximum. This avoids storing all terms or repeating
the Pfaffian traversal. Rounding can differ from a two-pass common scale.
The independent physical stream uses its own complex-magnitude comparison.

Using the [same alternating benchmark](../krylov_1165/README.md#reusing-independent-images-on-rtx-3060-1172)
on witch device 0, compare 78a1f34c with the corrected block and amplitude
sums. The two builds differ also in input validation for TwoBodyGEx,
which these inputs do not use. Medians in milliseconds after one warmup
and three runs follow. Each measurement still used two uploads, two
downloads and four synchronizations.

| Input | Before | Compensated |
| --- | ---: | ---: |
| mobile16 order one | 925.63 | 944.09 |
| mobile16 order two | 1315.95 | 1375.32 |
| mobile16 independent | 533.40 | 549.37 |
| LsTrans forced streamed | 206.21 | 208.38 |
| LsInterAll forced streamed | 72.21 | 77.40 |
