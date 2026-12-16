# Shared RBM derivatives (#1129)

[Probe and regeneration](../../../c_toolbox/rbm_1129/README.md).
Each row of `diff.tsv` gives the real and imaginary components of a C
`srOptO` entry, alternating the ordinary and imaginary-parameter derivatives.
The physical slots copy the counters. Each family shares one hidden
coefficient over fields 30, −30 and 2⁻⁵⁸. In double precision the ordered
sum of the three hyperbolic tangents retains 2⁻⁵⁸. Visiting indices
0, 2 and 1 instead loses the small term. The corresponding tied coupling
selects features −1, −1 and +1 so that site-major traversal loses the
small term too. General uses down-spin rows at flattened indices 5, 7
and 4 for this coefficient.

The fourth field in each family has a distinct complex phase. Allow
16 epsilon relative for the short complex `ctanh` calculation. The
absolute floor of 1e−30 covers roundoff at 2⁻⁵⁸ while distinguishing it
from zero. The last General coupling coefficient is unmapped. Rerunning
with a nonzero initial output and reversed coupling rows checks that C's
zeroing and mapping order are both respected.

## Wide CPU check

Repeat [the dense SR dump](../rbm_818/dense-sr.md#reproduce-the-comparison)
on the [4097-neuron Charge input](../rbm_818/neuron-counts.md#reproduction)
with the same one-step settings. Use Linux x86_64, GCC 13.3.0, OpenBLAS
0.3.26 pthread, Rust 1.99.1, tenferro 0.14.0 and colmat 0.36.0. Set
`OPENBLAS_CORETYPE=HASWELL OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.
In the observed runner compare indices `sample*22 + p` for zero-based
samples 0 through 39 and p from 7 through 11 of
`state.sr_opt.sr_opt_o_store_real` against C's `SROptO_Store_real`.

The baseline `f335a06d` differs at sample 0, index 11. C gives
−4.84334414966845501e−3 and Rust gives −4.84334414966845414e−3.
The maximum absolute difference across the 200 operands drops from
8.67e−19 to zero at trace precision, both serially and with
`MVMC_RS_INNER_THREADS=4 MVMC_RS_INNER_THRESHOLD=1`. The restart still
differs from C by up to 4.35e−10 after the solve, consistent with the
earlier dense SR control. The energy row differs by at most 1.39e−17.
For all five inputs the saved labels, six counters, consumed SFMT words
and next 624 words pass the [saved-field checks](../rbm_818/measurement-fields.md).

For a local timing check, build the observed runner with `--profile
test-fast` and run the five inputs in the same order. Time just the last
case from before parsing the wide input through output comparisons,
including the stored derivative check. With one warm-up pair and eight
measured pairs alternating which build ran first, median elapsed times
were 703.5 ms (687–711) before and 595 ms (574–628) after. These are
host-specific end-to-end measurements. The new plan orders terms once
per measurement pass and computes each hidden hyperbolic tangent once
per sample.

## Resident CUDA

The resident model builds indexed maps in `opt/model.rs`. The
`opt_rbm_diff` kernel in `opt/kernels.cu` already traverses hidden
indices before sites, with the General spin in the outer site stride.
It accumulates into each walker's own derivative row. Retain that
order for tied parameters and the tenferro SR contractions downstream.

A missing section has no coefficient to update. The stock C executable
can access an unset index for either an absent [bias](https://github.com/tmisawa/Julia-mVMC/issues/134)
or an absent [coupling](https://github.com/tmisawa/Julia-mVMC/issues/139).
Use the analytic bias derivative tanh(b) for the hidden-only Charge,
Spin and General tests. The tiny models assign one coefficient per
neuron. The coupling-only Charge test uses the site feature times
tanh of the field. Both compare CPU and GPU observations of the same
walkers.
