# Stabilized Lanczos pilot scales

[Reproduce with C mVMC v1.5.0](../../../c_toolbox/krylov_1183/README.md).
pilot.tsv lists the case, sample count per chain, chain count, expected
log basis scale and the log squared magnitudes in chain-major order.
An absent contribution is encoded as -inf and still counts as a sample.

The tiny and multi_tiny cases start with 128 and continue with 94.
Repeating log-add rounds away the small terms. In the single-chain
case this changes the scale by 2.27e-13. weak_chains instead puts all
eight large values in the first chain and uses 63 smaller chains.
The other controls cover all-zero and partially empty inputs, rising
local maxima, unequal chains, and magnitudes outside the range of a
direct binary64 exponential. An all-zero power keeps scale zero.
