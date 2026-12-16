# C 1.5.0 canonical cancellation and proposal status (#1160)

[Source and reproduction](../../../c_toolbox/krylov_1160/README.md).

Start from [real](../lanczos2_809/real). Remove CoulombIntra from
namelist.def, set NLanczosEstimatorMode to 1 and set NLanczosStep to
the order. Replace trans.def with the corresponding trans1.def or
trans2.def. For two up electrons the diagonal Hamiltonian is
1 − 2 n₀↑ at first order and 1 − 2 (n₀↑ + n₁↑) at second order.

Each row of order1.tsv and order2.tsv represents one final-chain warmup
proposal after bootstrap, in chronological order.

| Columns | Contents |
| --- | --- |
| 1–2 | SplitMix64 state and draw count before the proposal |
| 3–4 | current and proposed occupation masks |
| 5 | uniform acceptance draw |
| 6–7 | proposal amplitude and Hamiltonian amplitude states |
| 8 | sampler status |
| 9–10 | provisional RNG state and draw count after generating the proposal |
| 11–12 | committed RNG state and draw count after the sampler returns |

The first-order case fails at proposal 10 (101 to 108), after drawing
through 57 but committing only through 54. The second-order C run fails
at proposal 4 (99 to 105), drawing through 50 and committing through 47.
The second-order fitted coefficients are sensitive to roundoff near the
cancellation threshold. An earlier proposal can cross that threshold
with a different eigensolver. Compare the random stream through the
first numerical divergence and check the failure separately.

The controls.tsv columns are name, ψ, Hψ, H²ψ, uniform, Φ state,
HΦ state, acceptance status and accepted flag (−1 on failure). Each
row supplies a proposal to a fixed current state with basis (1, −1, 1).
The fitted combination is Φ = ψ − Hψ with a symmetric proposal.
State 0 means finite nonzero, 1 means structural zero and 2 means
numerical zero. Status 0 means success, 1 means invalid argument and
5 means amplitude failure. Entirely absent terms give a normal rejection.
Cancellation of nonzero terms can prevent evaluation of either the
weight or the local energy and terminates the canonical chain.

## CPU treatment of the C error bounds

The canonical powers carry a log radius alongside each scaled amplitude.
The pivot product has one 32-epsilon relative error contribution per
occupied pair. The QP sum, Hamiltonian rows and fitted combinations add
the propagated child errors and two 32-epsilon contributions per finite
term, one for multiplication and one for ordered summation
(absolute_pfaffian.c lines 1389, 1560 and 1678). A nonidentity projection
adds one multiplication. A discarded center enlarges the inherited disk.
These rules estimate arithmetic roundoff and do not certify the error
of the skew factorization. CPU retains its existing central amplitude
arithmetic, so accumulation and log conversion can differ in the last
bits from C. The control inputs isolate the classification boundary.
The exact SplitMix comparison uses the first-order trace.

The independent Ls driver has its own streaming basis and treats a
cancelled proposal amplitude as a node (power_lanczos_independent_driver.c
lines 355–386). GC can invoke exact refinement. Neither uses the classic
commit-on-success rule.

## Resident CUDA

The compact and streamed canonical kernels carry the log radius through
each QP sum, projection and Hamiltonian row. A column with four powers
now uses 16 doubles (128 bytes) instead of 12. The 17–64 site streamed
cache holds 16 entries to leave room for the bounded columns on RTX 3060.
The diagnostic readback extracts the original triples. The production
path keeps the extra fields on the device. Tenferro loads the kernels and
solves the same small fit. A generic reduction cannot distinguish the
structural and numerical zeros or implement the per-proposal failure rule.

A failed trial leaves the current configuration and SplitMix state intact.
The existing final statistics transfer carries the failure status. With
diagnostics enabled the next trace row records the last committed state.
The order-one regression checks the same occupation, state and draw count
as the C failure in both kernels. Order two checks the failure independently
of which cancellation crosses the threshold first. The CPU and CUDA CLIs
write only completed stabilized reports. The C executable precreates an
empty report for the failing bin.

## Cost of tracking numerical zeros on RTX 3060

Using the [completed powers procedure](../krylov_1142/README.md#reusing-completed-powers-on-rtx-3060-1145),
alternate the baseline (f7dd1382) and integration build (da3ff0df, including
#1157, #1158, #1159, #1162 and #1160) on device 0. These are medians of
three measurements per build after one warmup, on a shared machine.

| Input | Baseline | Integration |
| --- | ---: | ---: |
| real2 compact | 10.83 ms | 11.18 ms |
| real2 forced streamed | 91.53 ms | 166.99 ms |
| dense32 streamed | 2.453 s | 2.483 s |
| mobile65 streamed | 2.852 s | 2.947 s |

The forced small streamed case regresses substantially. Error radii require
additional arithmetic and increase the size of diagnostic power columns from
96 to 128 bytes. Production measurements above still use two uploads, two
downloads and four synchronizations. No A100 measurements were taken.
