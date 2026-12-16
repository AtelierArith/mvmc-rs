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

## CUDA checks

Run in gpu/mvmc-gpu-cuda with the CUDA environment configured.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 --success-output immediate -E 'test(stabilized_multichain) | test(stabilized_gc_multichain)'
```

On an RTX 3060, a warm real2qp run took 8.12 ms with tables and
76.66 ms with streaming. The two uploads totalled 8288 and 3136 bytes
respectively. Both paths downloaded 7208 bytes in two calls and used
four synchronizations. The maximum absolute error was 1.279e-13.
These are individual observations, not a throughput comparison.

The existing tenferro raw execution path combines both partials in
the pilot kernel. The sum must follow chain order after rescaling.
A generic parallel sum would change the reduction order. The partials
reuse slots cleared before the coefficient pass.
