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
