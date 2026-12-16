# Independent final-chain cancellation (#1165)

[Regenerate with C mVMC v1.5.0](../../../c_toolbox/krylov_1165/README.md).
All cases reuse the real lanczos2_809 inputs and zqp_opt.dat restart.
With two up electrons and n denoting the up occupation of site 0, the
independent LsTrans operator is H′ = 1 − 2n.

- scaled uses physical transfers for H = 2 − 2n. Numerical cancellation
  in HΦ exhausts all 1024 initialization attempts.
- clean encodes the same H with pair densities on sites 1 through 3.
  A structurally absent HΦ is valid and gives zero energy.
- mixed adds opposite pair densities on sites 0 and 2. It fails at
  evaluation 8 after a successful initialization.
- resolved changes those coefficients to 2 and −1, leaving a finite image.
- hollow uses H = n. It exercises an absent image with the opposite node.
- same uses H = H′. Its constant selected energy can acquire small rounding
  errors that affect autocorrelation estimates. Compare the chain draws.

status.txt is the C exit status. Only successful runs have nonempty reports.
trace.tsv records the first ten and last evaluations, or every evaluation
for shorter runs. Columns are the one-based evaluation number, occupation
mask, states of q0, q1, r0, r1, Φ and HΦ, evaluator status, boot or step,
committed RNG state and draw count, driver status, node flag, and proposal
uniform (a dash at initialization). State 0 is finite, 1 absent and 2 a
numerical zero. The driver converts evaluator status 5 on a node into
success (0). Status 6 means a nonfinite result and causes a retry during
initialization or a fatal error on a later proposal.

## CUDA checks

The near_scaled and near_mixed controls in ../krylov_1167 compare the
mask, committed RNG state and draw count at failure against C. The exact
scaled and mixed cancellations follow the #1167 exception documented in
docs/NUMERICAL_COMPARISONS.md and use the clean control. For same, check
every local energy against the eigenvalue −1. C reports tau ≈ 0.608 and
ESS ≈ 210.67. Roundoff in a nearly constant series can change both values,
so the test independently evaluates the initial positive sequence for the
measured CUDA series. The other report columns use the C reference.

The streamed path evaluates both physical images at every final proposal
to catch a failed candidate even when it would not be saved. Only coefficient
measurements contribute to streamed_row_terms. On an RTX 3060, single test
observations of stabilized_streamed_independent_operators_match_c changed
from 1.245 s to 2.473 s for LsTrans and 0.211 s to 0.538 s for LsInterAll.
These shared-host observations are indicative only. Both versions used two
uploads, two downloads and four synchronizations per run. Reproduce in
gpu/mvmc-gpu-cuda with cargo nextest run --locked --run-ignored all
--test-threads 1 --success-output immediate -E
'test(stabilized_streamed_independent_operators_match_c)'.
The accumulator needs the C-specific log error bound and compensation
inside the chain kernel. It uses the existing tenferro GPU execution and
storage without introducing a host reduction or a second matrix backend.
