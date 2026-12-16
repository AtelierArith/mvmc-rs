# C mVMC 1.5.0 log-ratio checks (#1121)

[Source and regeneration](../../../c_toolbox/rbm_1121/README.md).
Each row in `log_ratio.tsv` uses one physical counter changing from
0 to 1 with coefficient `physical_re + i physical_im`. Hidden index
`h` starts at 0. For `h % 16 < 8` the new field is `low` and the old
field is `high + i imag`. Reverse them for the other eight. Append
`extra` unchanged zeros after the `mapped` fields in the C input.

The first six rows isolate reduction order. The linear differences
cancel in exact binary arithmetic. Adding a single unchanged zero
changes the final block length from 512 to 513 and turns off grouped
products. Eight zeros enable grouping again. For block size 256,
the extra field is in a separate block and leaves both full blocks
grouped. C's grouped and scalar results differ by about 2.12e-14.

The real low-field factor `x = 1 + exp(-2 × 6.09375)` is about 0.21 ulp
from a rounding midpoint at 1. Both `1 / x` and `x / (x × x)` round to
the same reciprocal. The high field contributes at most exp(−64) to
its exponential correction. This makes the product test insensitive
to typical libm and complex division differences. The last row uses
a nontrivial phase through the complex exponential, division and log.
An absolute allowance of 8e-15 plus 2e-15 relative covers the short
phase evaluation and the compiler difference recorded in the probe
while separating the two fold orders in the first six rows.
