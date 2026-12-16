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
