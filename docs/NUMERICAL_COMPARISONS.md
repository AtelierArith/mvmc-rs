# Portable numerical comparisons

Issue #186 was completed in PR #191 using its original native verification
gates. Issue #190 implements the subsequent user decision: computed
floating-point results, including Rust-to-C results, use explicit numerical
bounds on Linux and macOS. C remains the algorithm, input and numerical
authority; Julia remains the design reference. Reference numerical work runs
on Linux, using the Dev Container on a non-Linux host. Native macOS tests
verify portability and retain labelled historical/platform expectations.

## C reference version (#682)

The C authority is mVMC 1.4.0 (`extern/mVMC-1.4.0`, `v1.4.0`, `e83aa6cb`).
C-derived fixtures generated from the former 1.3.0 reference (`d73d06bd`) are
historical 1.3.0 records unless they were re-hashed or regenerated against
1.4.0; `tests/fixtures/C_REFERENCE_PROVENANCE.md` labels each file. A historical
fixture is a valid 1.4.0 comparison only where the C code path it exercises did
not change; the 1.4.0 changes on ported paths are the #682 contract changes
(SR-CG failure handling, `NSRCG=2`, `RescaleSmat`, the CG `zqp_SRinfo.dat` row,
the Jastrow reader) and the roundoff-only `rsbOld` and SIMD items. 1.4.0 adds
`#pragma omp simd` reductions to `pfupdate*.c`; C references built with OpenMP
may reorder those sums, so new full-executable references are built without
OpenMP or record the OpenMP/SIMD flags.

## mVMC 1.4.0 contract changes (#682)

Rust follows these 1.4.0 contracts; each has independent C-derived tests:

- **SR-CG status and failure policy** (`stcopt_cg_impl.c:203-310, 484-591`): the
  breakdown guards (non-finite `delta`, `d.q`, `alpha`, `beta`; `|d.q|` or the
  old `|delta|` below `1e-20`) and `-(max_iter+1)` at the limit, then
  `NSRCGAbortOnFail` (default abort) and `NSRCGFallback`. The fixed-operand C
  oracle (`c_toolbox/ctest_cg_refresh.c`, now the 1.4.0 Main) was regenerated:
  the real and complex plain trajectories are bit-identical to 1.3.0 and only
  the status changed; the sampled complex solve stops at iteration 5 for every
  limit above 5 because of the `1e-20` guard
  (`tests/fixtures/sr_cg/c_refresh/`, `cg_fixed_input_matches_c_through_residual_refresh`).
- **DiagScale CG** (`NSRCG 2`, `useDiagScale`; `:352-480`): the same oracle
  records the C preconditioned Main for all three operands
  (`*_diag_scale.txt`); Rust reproduces the status of every limit and the
  iterates within the existing budgets.
- **ModPara normalization and errors** (`readdef.c:927-976`): the reader oracle
  now runs the verbatim SR-CG block, with `MPI_Abort` reported as status 2
  (`tests/fixtures/modpara_reader/`, 80 cases).
- **`zqp_SRinfo.dat`**: the CG header title ` info` and the `"%5d %d"` row
  (`tests/fixtures/time_srinfo_c/cg/`).
- **Jastrow reader** (`readdef.c:2477-2587`): duplicate, missing and asymmetric
  directed pairs are errors; the table is symmetric
  (`tests/fixtures/jastrow/`, 171 cases, 60 accepted).
- **`rsbOld = rbOld + t*Nsite`** on every two-electron update, and the PhysCal
  timer line `addPhysTwist [54]` (`tests/fixtures/timers/c_*_zero.dat`).

Historical references keep their 1.3.0 contract and are compared under the
documented translation:

- The 1.3.0/Julia SR-CG prefix references, their `zqp_SRinfo.dat` layout
  translation (`as_historical_cg_srinfo`) and the step-1 breakdown map
  (`c14_cg_breakdown`) were removed in #695. Tests that still run short CG
  optimizations set `NSRCGAbortOnFail 0` only so that a solve that reaches its
  limit does not stop the run; they check Rust repeatability, not a reference.
  The C 1.4.0 references of the #179 MPI matrix CG cells and the #358 step-1
  operands were generated with the same option in C, because their step-1
  solve meets the 1.4.0 breakdown guard. The compared values (sampler state,
  operands, energy) precede the solve.

Deliberate deviations from 1.4.0: an SR-CG step with no active parameter is a
no-op (C reports `-(0+1)`, aborts by default and reads `r[0]` out of bounds).
The resident GPU CG follows the same contract, including DiagScale, the fallback
and `RescaleSmat` (#694), for real Opt only: complex and FSZ resident Opt use
direct SR. The earlier C-defect fixes (#370, #669, #676, #680, #681) are
unchanged.

## Comparison rules

`tests/support/numerical_comparison.rs` compares each finite component using

```text
|actual - expected| <= absolute + relative * max(|actual|, |expected|)
```

Callers supply the bounds for their operation. Complex values compare real
and imaginary components separately. A small absolute bound handles
cancellation near zero; tiny range-recovery tests instead use a few minimum
subnormal quanta, so they cannot silently treat every small result as zero.
The helper handles overflow of the difference between finite endpoints.
Range fixtures with coefficients such as `1e-300` use a subnormal floor and
a relative bound; an order-epsilon absolute floor cannot validate losing
those coefficients entirely.

NaN matches only an expected NaN classification; payload/sign are not an
arithmetic contract. Infinity must match infinity with the same sign, never a
finite value. Signed zeros are numerically equivalent. Literal parsing and
copy/restoration contracts can retain exact representations independently of
arithmetic comparisons.

Seed resolution, RNG initialization/state, full 624-word generator blocks,
float conversion and generation order/count for a fixed control path remain
exact and are tested independently. Indices, flags, dimensions and discrete
input contracts remain exact.

General mathematical functions and changes in addition order may introduce
small, justified numerical differences. If such a difference changes a Monte
Carlo acceptance branch, subsequent proposals, saved configurations, solver
termination and final RNG state may differ across implementations/platforms.
These long-run differences are permitted after locating the first numerical
divergence; they do not permit a different RNG algorithm or missing draws on
an otherwise identical control path. Do not reseed or average runs to hide a
kernel defect.

Short controlled runner prefixes retain independent reference checkpoints.
Long prefixes (20 SR steps) instead verify repeatability with the
same input and seed within the implementation: discrete saved state and the
next complete RNG block agree exactly, output shapes and files agree, and
computed output fields use explicit numerical bounds. Independent fixed-input
kernel, solver residual and RNG tests remain the numerical correctness gates.

## Inventory and budgets

The inventory covers parser utility unit tests, parser integration tests,
core internal/runner tests, core integration tests, CLI output tests and
optional Python/Julia reference checks. PfaPack already used numerical golden
bounds; its pivot/layout/status assertions remain exact. xtask has no
floating-point bit comparison gates. Production bit manipulation in SFMT,
range reduction, scaling and cache fingerprints is unchanged.

| Computation | Bound or evidence |
| --- | --- |
| exp/hypot and complex range primitives | 8–32 machine epsilon relative, 2–4 minimum subnormal quanta absolute; a small number of rounded operations and explicit nonfinite recovery |
| trig, small complex products and coefficient initialization/sync | Explicit 8–128 epsilon or `1e-14` absolute/relative budgets near their assertions; parsed literals and copied values remain exact |
| Legendre recurrence/quadrature | Degree-dependent epsilon budgets; endpoint weights include `8 epsilon / (1-z*z)` for denominator cancellation, rather than one uniform loose bound |
| Slater/inverse/rank updates | Dimension/operation budgets, including `512 epsilon` for small supplied systems, plus independent inverse residual checks |
| Individual Green operators | `1e-13` absolute and relative |
| Exhaustive ordered local-energy sums | `1e-12` absolute and relative for up to roughly 4,096 terms; order, signs and duplicates remain covered |
| Three-frame FSZ weighted/factored measurements | `2e-13` absolute and relative; workspace restoration remains exact |
| Sampled SR OO/HO and derivative stores | `1e-12` absolute and relative; Gram reductions also use sample-count-dependent epsilon budgets |
| Fixed direct SR | Matrix/factor/solution regression budgets depend on dimension; independently check the solution against the original unfactored covariance/gradient |
| Fixed CG prefixes | Iteration/GEMV-length epsilon budgets, plus an independently materialized covariance backward-residual check; forced prefix limits and tested termination controls remain exact |
| tenferro SR vs C order (issue #421, `crates/mvmc-core/tests/sr_tenferro_421.rs`) | Real/complex Gram and CG product: `2 gamma_k sum|terms|` per entry, `gamma_k = k eps/(1-k eps)` (`k = samples`, `+3` complex, `n + samples` for CG; the complex Gram sample order is documented in `sr::tenferro`). Cholesky solve: `2 * 8 n eps kappa(S)` with kappa from the construction of S, plus an independent residual bound `8 n eps ||S|| ||x||`. Direct-SR short runs: `abs 1e-10 / rel 1e-8`. CG runs are not compared step by step: a one-ulp change of the samples moves the C-order CG solution by ~1e-4..7e-4 (max-iteration CG on the ill-conditioned sampled S), so the test bounds the backend difference by the measured C-order ulp-perturbation spread. |
| Short SR prefixes / long-run repeatability | `1e-11` absolute and relative for computed parameters/energy; short independent checkpoints and long same-implementation discrete/RNG repeatability |
| Optional CUDA resident SR gates (follow-up #623) | S/g on the same Gram: `abs 0 / rel 2 eps` with FMA disabled, as in the existing assembly contract; direct repeats: `abs 1e-11 / rel 1e-11` plus independent C-order solution and residual checks for both solves. CG repeats: `abs 8 eps / rel 2 * iterations * gamma_(samples+components)`, a fixed-problem regression envelope for two GEMV reductions per iteration, not an arbitrary ill-conditioned forward-error guarantee; exact iteration counts remain separate. The converged CG case checks an independently materialized covariance residual against `tolerance * components` plus an operand-scale roundoff bound. Zero-tolerance fixed prefixes are not assumed converged; C/device residuals are reported rather than compared to a direct-solver convergence bound. |
| Optional CUDA L128 interval sampler, legacy vs resident (#656, `resident_l128_sampling_transfer_benchmark`) | Configurations and accepted-move windows `aw` exact. Pfaffians per walker plane: `16 (aw+1) n eps kappa_F max(abs(a), abs(b))`, `kappa_F = normF(A) normF(A^-1)` of the final configuration from an independent CPU `calc_m_all_real` refactor, checked for resident vs legacy and each against the CPU values. The two samplers use different factorizations (C-order vs paired Julia) and update orders (immediate vs four queued FMA updates), so a fixed relative bound is not meaningful near singular planes (kappa_F up to 2e10). Measured maxima 5.5 (resident vs CPU, W=320). The first divergence audit found a legacy defect: it published the row-dot proposal Pfaffian but pivoted the inverse with the column contraction, unlike C `UpdateMAll` (`PfM *= -vec1[msa]`), so a near-singular plane left a persistent error (normalized 4222). |
| Optional CUDA resident RBM hidden fields and QP weights (#699) | Hidden fields: `2 gamma_k S_h`, `S_h = |w_b| + 2 sum |w_c|`, `k = width + 2 + 4 accepted moves` (exact products by -1/0/1/2; only additions round; absolute in `S_h`, so cancellation is covered), initially, after the tape and after SR with the updated coefficients. OptTrans QP weights one ulp relative (one product), normalization `2 eps` relative. Measured 0 (same IEEE operations); integer counters, configurations and acceptance counts stay exact. Details: `gpu/mvmc-gpu-cuda/tests/fixtures/rbm/README.md`, `opttrans/README.md` |
| ComplexUHF Hartree-Fock (`mvmc uhf`) | Iteration counts, indices and headers exact; 10-decimal outputs `abs 2e-10 + rel 1e-10` (print quantum, contraction factor <= 0.9), residual `abs 2e-12 + rel 1e-8`, energy column `abs 1e-10`; orbital files only through eigenvector-gauge-invariant `F F^+` (`abs 3e-5`) and the SFMT noise (`abs 2e-6`); see `docs/COMPLEX_UHF.md` |
| CLI numerical output | `1e-12` absolute and relative, exact indexed coordinates and parameter headers |
| Optional CUDA SR-routing / resident-measurement repeats (#623) | Computed output fields and the pre-update energy row use `abs 1e-11 / rel 1e-11`, the existing short-SR/stage-B envelope. File sets, row counts, headers and integer tokens remain exact. Independent C-order stage/trajectory/measurement bounds and routing/transfer counters remain checked separately. |
| `greenr2k` Fourier transform (vs the compiled Fortran tool) | Printed text layout exact; numeric tokens within one unit of the last printed digit (`E15.5`: five mantissa digits; `F15.10`: ten decimals) plus a `1e-13` absolute floor for values that are zero up to roundoff (sums of at most ~100 terms of magnitude <= 1, about 100 x 2.2e-16). On the Linux fixtures the correlation files agree textually; only the sign of zero in LAPACK's 3x3 inverse differs on the console. Fortran output formats are checked exactly against a gfortran probe. |

These are regression envelopes for the supplied inputs, not forward-error
guarantees for arbitrary ill-conditioned systems or untested BLAS providers.
A new failure requires a first-divergence and residual/conditioning audit
before changing its bound. In particular, multiplying a large condition
number by epsilon and applying that value universally would hide defects.

Independent Mac/Linux historical FSZ fixtures with matching input/control
rows give this evidence:

| Family | Finite components | Maximum absolute difference | Maximum difference divided by `1 + max(abs(actual), abs(expected))` |
| --- | ---: | ---: | ---: |
| Real FSZ setup | 21,312 | `1.42109e-14` | `1.42109e-14` |
| Real FSZ sampling | 544 | `4.75175e-14` | `1.28561e-14` |
| Complex FSZ sampling | 1,496 | `1.06581e-14` | `3.91849e-15` |

The discrete rows, including RNG/configuration/counter rows, agree exactly
for these paired cases. Native Mac scalar helper audits checked 5,013 exp,
10 hypot and 8,292 trig components with zero differences against their
independent fixtures. The nonzero bounds allow roundoff portability without
changing those expected values.

Native C Mac/GNU Green and measurement pairs also have byte-identical inputs
and weights. The complex FSZ one/two-body values differ by at most
`1.77636e-15`, ordered energy sums by `8.88178e-15`, weighted measurements by
`7.10543e-15` and normalized measurements by `3.55271e-15`. Real FSZ outputs
and the factored measurement outputs agree numerically. These independent
pairs support the short-kernel and accumulation budgets in the table.

For 51 archived fixed direct SR systems, the largest infinity-norm condition
number is about `4.03e7`; the largest expected normalized backward error is
`3.99e-17`. Fixed CG examples have condition numbers up to `4.83e9`. Tight
forward regression comparisons therefore accompany residual checks instead
of using a broad `condition * epsilon` allowance. The Rust direct test checks
`||S*x-g||inf / (||S||inf*||x||inf + ||g||inf) <= 128*n*epsilon`.

## Complex FSZ accepted exchange: C rank-two update (#679)

C applies an accepted complex FSZ exchange with the rank-two update
`UpdateMAllTwo_fsz` (`vmcmake_fsz.c:321`, `pfupdate_two_fsz.c`). Rust used
Julia's full recalculation (`update_m_all_two_fsz!`) instead. Rust now ports
the C update (`sampling::updates::update_m_all_two_fsz_complex_flat`) with
C's operation order. It shares the rank-two kernel `update_two_complex` with
the normal complex path. `rsbOld` follows mVMC 1.4.0 (`rbOld + t*Nsite`,
upstream #100), the C reference and the choice of the normal
complex path. The 1.3.0 `raOld` agrees to roundoff
(`complex_fsz_rank_two_update_is_independent_of_the_old_ab_element`). The
proposal, ratio and Metropolis draws are unchanged, so RNG draw order and
count are identical. The rank-two update cannot fail, which removes the
discarded `CalcMAllError` of the rebuild. The periodic `nAccept > Nsite`
refresh now keeps the updated matrices and log-IP when `CalculateMAll_fsz`
fails, as the normal complex driver does.

- `crates/mvmc-core/tests/two_electron_fsz_complex.rs` compares 80 consecutive
  rank-two updates (n_size 4-8, 20 exchanges per case without a refresh)
  against a fresh first-row Pfaffian and Gauss-Jordan inverse. The bound is
  `16 * (k+1) * n_size * eps * kappa` relative after k updates, with `kappa`
  the max-norm condition estimate of the current matrix. The largest observed
  error is 0.09 of that bound.
- The historical Julia fixture `tests/fixtures/complex_fsz` (full
  recalculation) still matches all discrete rows exactly. Its matrices differ
  by at most `4.7e-14` absolute, inside the unchanged `512 * eps` bound. The
  README labels it as a Julia-order reference.
- The native C FSZ PhysCal references (`issue181_native_c_physcal` FSZ cases)
  and the Julia FSZ CG/direct-SR prefix tests (`run::callback_tests`) pass at
  their existing bounds. `complex_fsz_twenty_step_optimization_is_repeatable`
  checks 20-step same-seed repeatability.

## Output, fixture storage and optional oracles

Computed output fields are parsed and compared numerically. Row/column
counts, declared integer/index fields, headers and text remain exact.
Dedicated writer-format tests still check formatting. SR diagnostics print
five digits after the decimal point: their numerical comparison allows one
last printed quantum (`1e-5` relative), while dimensions, cuts, indices and
tested iteration counts remain exact.

Hexadecimal float fixture encoding remains lossless storage. It does not
imply a bitwise numerical gate. Source hashes and the SHA-verified reuse of
unchanged fixture artifacts remain exact integrity checks.

Thirty native FSZ matrix/Gram files formerly retained only regenerated-output
SHA checks. Their independent #186 payloads were recovered from retained
macOS/Linux reference outputs, verified against all original digests and
stored as deterministic `.txt.gz` files: 104,144,213 original bytes become
16,375,954 compressed bytes. No numerical values were regenerated by Rust.
Optional checks validate the decompressed stored artifact's SHA and then
compare the newly computed fields numerically, including matrix/solution
residual checks. The digest no longer gates newly computed floating-point
bytes. Optional Julia checks need `gzip`; ordinary Cargo tests do not read
these compressed files or invoke reference runtimes/toolbox programs.

Adversarial comparison tests reject wrong signs, excessive errors, unexpected
nonfinite values, missing components/columns and changed discrete fields.
Both native default and all-feature nextest suites use `test-fast`; optional
ignored tests are included in the all-feature gate. Keep the separate
formatting, Clippy and documentation checks.

## C-order real kernels and CG amplification (#358)

The ordinary real Pfaffian path (`dsktf2`, `utu2inv_real`, every backend)
follows C's operation order: `DSKR2` evaluates `(A + X*t1) - Y*t2`, the
skew-tridiagonal solve divides directly, and for `n > 64` the 64-column
panel product with skew restoration runs before the permutations. Julia's
grouping is kept only as a `#[cfg(test)]` witness of the difference.

**Observation.** After the switch eight families (real CG and direct SR,
hubbard, opttrans, dh2/dh4/dh24, pairhop, rbm real) stopped matching the
Julia-order trajectories at the old 1e-11 bound, by 1e-10..1e-5 in step-1
parameters. A real C `vmc.out` (Linux x86_64, GCC 13.3, OpenBLAS 0.3.26, see
`tests/fixtures/c_order_sr_operands/PROVENANCE.md`) run on the same inputs and
seed shows the converse: C's step-1 parameters also differ from the C-order
Rust parameters (about 1e-4) and from the Julia fixtures (up to 6.4e-3, steps
1/2/3: 6.4e-3, 5.7e-3, 5.4e-3), although step-1 energy, configurations and RNG
are identical.

**First divergence (`heisenberg_chain_real`, step 1, NSRCG=1).**

- Sampled operands agree to the last bit or two. Against the instrumented C,
  `<HO>` and `<O>` differ by at most 6e-16 and the S mean/diagonal/OO array by
  at most 3e-16 in `|d| / (0.1 + |c|)`; e.g. S mean entry 2.08238631462278362e-1
  (C) versus 2.08238631462278390e-1 (Rust). This is the summation order of the
  sampled sums, not a defect.
- The CG solve is the amplifier. `nSmat = 10`, so `max_iter = 10`, and the
  threshold `tol^2 * nSmat^2 = 1e-18` is never met before the iteration cap.
  C's squared residual norm is non-monotone: 5.8e-5, 5.4e-7, 2.4e-16, 8.0e-17,
  1.6e-11, 6.8e-18, 6.2e-15, 4.0e-16, 2.3e-18, 1.0e-18. Cancellation to 1e-16
  magnifies last-bit differences: Rust and C differ by 1e-16 (initial delta),
  5e-15 (iteration 1) and 1e-10 (iteration 2, relative) before the 10-iteration
  stop, giving parameter differences of 1e-4..1e-2.
- Direct SR (Cholesky of the shifted S) is well conditioned for most families:
  hubbard, dh and pairhop direct prefixes still match Julia at 1e-11.

**Policy for these families.** The Julia-order SR prefix trajectories
(`tests/fixtures/sr_cg/*_runner`, `sr_direct/*_runner`, `runner_opt_windows`,
`c_kernel_order`, `reviewed_cg_62b`) and the `callback_tests::check_sr_prefixes`
harness that compared them were removed in #695 (Julia CPU references are no
longer kept). What remains:

- Step-1 sampled operands (`<O>`, `<HO>`, S/OO, stored O) and step-1 energy
  against the native C `vmc.out` dumps (`tests/fixtures/c_order_sr_operands/`)
  at `abs = 1e-14`, `rel = 1e-13` for the operands (about 100 times the
  observed 6e-16) and `1e-12` for the energy.
- The CG solve itself at fixed operands against the C 1.4.0 recurrence
  (`c_toolbox/ctest_cg_refresh.c`, `tests/fixtures/sr_cg/c_refresh`).
- Parameter trajectories after the amplified solve are checked only for
  same-implementation repeatability.
- `rbm_real` has no native C operand reference because native C ignores RBM in
  real mode (#379, tmisawa/Julia-mVMC#59). `vmcmake_real.c` has no RBM code
  (the complex `vmcmake.c` has 27 mentions) and C accepts `FlagRBM=1` for real
  models without a message. On `c_orbital_inputs/namelist_rbm_real.def` (seed 1,
  step 1) C has NPara = 55 (NProj 7, NRBM 36, NSlater 12) and energy
  5.984544891656925, identical for RBM overlay 0.125/-0.25 and for all zeros, and
  bit-identical to Rust with all RBM values zero. Rust applies the RBM factor in
  real sampling and in every local-energy ratio (#669; 6.224968242401510);
  initial parameters agree. The real path is checked
  against the complex normal path (`Orbital ComplexType 1`) instead:
  `crates/mvmc-core/tests/issue669_real_rbm_sampler.rs` (identical saved
  configurations, counters and RNG state; smallest decision margin 8.1e-4) and
  `issue669_real_rbm_runner.rs` (step energies within 1e-10 relative, observed
  1 ulp).
- `opt_real`: C's real-mode OptTrans derivatives are written through a complex
  pointer offset (`vmccal.c`, `calculateOptTransDiff(SROptO + 2*NProj + ...)`),
  so for `NQPOptTrans > 1` derivative 1 is dropped, derivative 2 lands in
  slot 1 and the last slot stays zero. Rust and Julia keep the mathematical
  layout; the last two entries per operand are excluded from the C comparison
  (decision in #370: keep the correct layout; C defect reported as
  tmisawa/Julia-mVMC#55). `real_mode_opttrans_derivatives_use_their_own_slots`
  pins the correct layout via `sum_i w_i O_i = 1`, which C's layout violates.
  Entries before them agree at the bound above. Complex mode was not examined.

The PfaPack.jl goldens (`golden_vs_julia`) were removed in #695.
`crates/pfapack/tests/fixed_matrix_identities.rs` checks the same fixed inputs
without a reference: Parlett-Reid and `utu2pfa` agree within `4 n eps`,
`Pf(A)^2 = det(A)` within `n * 1e-13` on the logarithm, and
`max |A X - I| / (|A|_max |X|_max n) <= 64 eps` (observed bounds in the test
header). C-order correctness is covered by the hand-dyadic and analytic tests
(`rank2_real_regression.rs`, `issue176_ordinary_panel.rs`).

## Nonsingular block matrices and full-factor INFO (#731)

PfaPack's full `DSKTRF("U","N")` reports any zero tridiagonal off-diagonal
entry, including even-index separators that do not imply singularity.
mVMC 1.4.0 `matrix.c:264-265` returns every nonzero INFO before computing the
Pfaffian/inverse (the complex caller does the same at `matrix.c:165-166`).
For `diag([[0,2],[-2,0]], [[0,2],[-2,0]])`, the analytic Pfaffian is 4,
determinant is 16 and the inverse's upper block entries are -1/2, but both
native `DSKTF2` and `DSKTRF` full mode return INFO=2. Paired mode returns 0.
The optional [probe](../c_toolbox/pfaffian_block_info/README.md) records the
unmodified C-reference-library source hashes, compiler, BLAS and results.
It is a small standalone library check, not a full sampling/MPI comparison.

The faer rebuild accepts nonsingular block inputs under the
existing clear-C-defect policy. Its analytic block-inverse/sign regression
is `faer_rebuild_uses_negative_inverse_and_restores_failed_input`; random
inverse residuals are checked separately. This case's C INFO/failure-induced
Pfaffian publication is excluded from parity expectations, with no tolerance
change or Rust-generated C fixture. Genuine singular/zero inputs still fail
the provider and use the reference fallback. The default size dispatch selects
faer for real n>=128 and complex n>=64. Reported upstream as
[Julia-mVMC#98](https://github.com/tmisawa/Julia-mVMC/issues/98).

## Real accepted hop: stored Pfaffian (#743)

After an accepted one-electron move, C `UpdateMAll_real` keeps
`PfM *= -tmp`, with `tmp = vec1[msa]` from the update's own contraction
(`pfupdate_real.c:196` in 1.4.0, `:192` in develop `98478590`). Rust
`CpuStage::accept_hop` (`sampling/stage.rs`) applies the same update and then
stores the proposal value `pf_new = -ratio * PfM`, as Julia does. `ratio` and
`tmp` are the same quantity summed in a different order, so the stored
Pfaffians differ by rounding. An accepted exchange stores the updated value in
both implementations.

Measured on `pp_L4_U4_SP` of `tests/fixtures/native_c_lanczos_repair`
(16 sites, 32 QP components) with a temporary test: over 20,000 proposals,
2,225 accepted hops and 32 components, the relative difference between the
two values has median `8e-16`, 99th percentile `5e-13` and maximum `1.4e-9`.
The maximum occurs on components with kappa below `1e-4`. In the same run the
fast-update Pfaffians differ from a full rebuild by up to `1.0e-8` on the
smallest component, so neither stored value is the more accurate one.

The difference is kept as a known rounding difference (owner decision,
2026-12-01). It matters only where a stored Pfaffian meets a threshold: the
sampler repair's 1000x kappa rules and the next Metropolis decision. A
repair-enabled comparison with C requires exact `Q` counts only after checking
that the kappa ratios stay away from the 1000x boundaries, and checks this
difference before attributing a divergence to the repair.

## OptTrans optimization flags (#676)

C `GetInfoOptTrans` (1.3.0 and 1.4.0) (`readdef.c:1327-1328, 2799-2816`) writes
`OptFlag[NProj + NOrbitalIdx + i] = 1`: the index is not doubled and the offset
has no RBM term. The OptTrans weights are therefore never optimized, and
unrelated projection/Slater component flags are set instead (in the real
`physcal_181/hubbard_chain_dh_opttrans` input, components 35-37, two of them
imaginary components of real-mode parameters). This is a C defect, reported upstream as
[tmisawa/Julia-mVMC#94](https://github.com/tmisawa/Julia-mVMC/issues/94).
Rust keeps the correct mathematics, as Julia and the resident GPU path do: with
`-o` the real component of every OptTrans weight is optimized, its imaginary
component stays fixed, and no other flag changes (`set_opt_trans_opt_flags`).
The OptTrans derivatives use their (value, i*value) component pairs, so their
slots match these flags (`opt_real`, #370, above). Rust no longer has a C-flag emulation
path (the #100 `set_opt_trans_c_opt_flags` and `c_opt_trans_flags` were
removed). C comparisons exclude the affected quantities instead of
regenerating expectations from Rust:

- `physcal_issue181::independent_c_definition_component_flags`: the C stray
  cells `NProj + NSlater + i` and the OptTrans tail are excluded from the C
  flag comparison; the test checks that `-o` leaves every other flag equal to
  the run without OptTrans and that the tail is `1 0` per weight.
- `native_comparison_492::native_rbm_sr_operands_active_components_and_rng_match_c_capture`:
  C's 57 active components (its stray writes fall on already active
  components here) are the leading Rust active set, followed by the three
  OptTrans real components; only the leading 57x57 block of the stabilized SR
  matrix and the first 57 RHS rows are compared with C, at the unchanged
  `1e-13` bounds. RNG and saved state remain exact.
- `native_comparison_492::native_opttrans_derivative_values_match_c_in_component_pair_layout`:
  C's per-sector derivative values are compared at Rust's real/imaginary slot
  pair; C's consecutive slot layout is excluded.
- The `ot` cells of `multiwalker_sr_435` and `mpi_issue179_matrix` compare
  step-1 operands before the SR solve, which do not depend on the flags; the
  real-mode OptTrans trailing entries stay excluded per #370.

Beyond step 1 the C trajectory of an `-o` optimization freezes the weights
and Rust's moves them, so no multi-step `-o` C trajectory is compared.

## C `-b` varbin parameter blocks (#347)

C 1.5.0 uses `sizeof(*Para)` (`vmcmain.c:1668`) and writes all complex parameters,
matching the CPU and resident indexed PhysCal writers. The
[1.5.0 fixtures](../tests/fixtures/varbin_1235/README.md) check both native header
integers and the complete interleaved payload of fixed file inputs.

C 1.4.0's `-b` output (`vmcmain.c:660`) is `fwrite(Para, sizeof(double), NPara, FileVar)` on a
`double complex` array, which writes only `NPara` doubles: the first `ceil(NPara/2)`
parameters (the last cut to its real part for odd `NPara`). Rust deliberately differs and
writes all `2*NPara` doubles per block under the same header. The comparison against the
unmodified 1.4.0 `vmc.out` therefore uses:

- header (`NPara`, step count): bytes exact;
- block data: C's `NPara` doubles against the leading `NPara` doubles of Rust's block. PhysCal
  blocks (file-read or `InitParameter` values, no accumulated arithmetic) and the optimizer's
  step-0 block are compared exactly; later optimizer steps depend on the SR solve (BLAS
  operation order, #358) and use an absolute bound of `1e-8` (observed maximum `1.4e-9` against C 1.4.0,
  parameters O(1)) with RNG-driven control paths identical;
- completeness: the Rust block must contain every parameter of the text `zvo_var` output.

Evidence and the C run: `tests/fixtures/issue347_varbin/PROVENANCE.md`.

## Accelerated-backend validation (#424)

The tenferro stages change summation order, so they are compared with the C-order kernels
stage by stage, never against long Monte Carlo averages and never bitwise:

- SR: `crates/mvmc-core/tests/sr_tenferro_421.rs` (bounds in the table above);
- measurement: `crates/mvmc-core/tests/measurement_tenferro_518.rs`
  (`abs 1e-13 / rel 1e-13` per sample);
- the batched measurement Pfaffian is the per-sample PfaPack sequence
  (`crates/mvmc-core/tests/c_order_pfaffian_threading.rs`, `measurement_batch_422.rs`).

The C 1.4.0 fixture tests run through the same production stages. The RNG contract is exact and
independent of the stage implementation. The resident GPU runners follow the Julia GPU contract
and are validated against Julia fixtures (`docs/design/gpu-resident-opt.md`). The teacher-forced
replay harness that compared replaceable backends was removed with them in #787.

## Multi-walker optimization reductions (#435)

The test support of `crates/mvmc-core/tests/multiwalker_sr_435.rs` (`ThreadReducer`) reproduces the ungrouped (`NSplitSize = 1`) multi-rank C runs of
`tests/fixtures/mpi_matrix_179` with in-process walkers and a `Reducer` that replaces the MPI
communicator. Per walker the counters, saved configurations and the complete SFMT state are
compared exactly (the RNG contract is independent of the reduction); the reduced `<HO>`,
`<OO>`, `<O>` and the step energy use `|a - b| <= 1e-13 + 1e-12 |b|`. The first numerical
divergence from C is the order of the cross-walker sum: the Rust reducer is a rank-order left
fold, `MPI_Allreduce` leaves the order to the MPI library; for two walkers it is a single
two-term sum and agrees with C to the last bit or within roundoff, for four walkers to the
bound above (observed worst case well inside it in every cell). `W = 1` is byte-identical to the
serial optimization. Beyond the first, well-conditioned step the SR solve amplifies reduction
roundoff (#358): trajectories are checked for bitwise repeatability (thread scheduling does not
change the rank-ordered sums), not forced onto C.

## C operation order of FMA and lane-split reductions (#449)

C is authoritative for operation order (AGENTS.md). A default C build (x86-64 baseline, no
`-march`, no FMA contraction) evaluates `tmp += a * b` as two separately rounded operations in
sequential order; Julia's `@turbo`/LoopVectorization uses lane-split partial sums with fused
multiply-adds. Rust never contracts `a * b + c`, so a plain loop is bit-identical to default C.

**`two_hop_bilinear_real`** (the `b^T M a` form of the two-electron Pfaffian ratio, used by the
two-body Green functions and the sampler's two-hop proposals). C counterpart:
`calculateNewPfMTwo_child_real`, `extern/mVMC-1.4.0/src/mVMC/pfupdate_two_real.c:169-180`
(`tmp += invM_i[msj] * vec_a[msj]` sequential in `msj`, then `bMa += vec_b[msi] * tmp` in `msi`
order). The Rust default is now exactly this order (it was Julia's four-lane, six-accumulator
FMA tree, plus a #444 hardware-FMA dispatch). Speed is kept without changing a single
association: four rows are evaluated side by side as four independent sequential chains and
`bMa` is then accumulated in row order, so the result is bit-identical to the plain nested loop.
Independent check: `c_toolbox/two_hop_bilinear_449` builds the C loop without FMA and stores the
bits of 132 cases (`tests/fixtures/pfaffian_cg/two_hop_bilinear_c.txt`); the Rust kernel
reproduces all 132 bitwise (`two_hop_bilinear_is_bit_identical_to_the_c_reduction`). A C build
with FMA contraction (`-O3 -march=native`) differs from the no-FMA build in 50 of the 132
cases, so the contract is "default C build". The archived Julia values
(`two_hop_bilinear.txt`) are now only a historical comparison with a reordering bound.

**Audit of the other Julia-style reductions** on the parity path:

| site | C counterpart | Julia style | action |
|---|---|---|---|
| `sampling/updates.rs` `two_hop_bilinear_real` | `pfupdate_two_real.c:169-180` | lane-split, FMA | fixed (above) |
| complex `CalculateMAll` of the sampler's periodic recalculation and the PhysCal refresh (`pfapack` `zsktf2_turbo`: FMA rank-2 update, reciprocal pivot) | `ZSKTRF` order (`zsktf2_c_compat`) | FMA, Julia pivot inverse | C order (`calc_m_all_complex_production`); the Julia-kernel opt-in was removed with the Julia prefix tests (#695) |
| `sr_backend.rs` real Gram `O O^T` | `calculateOO_Store_real`: `DGEMM('N','T')` for every size (`vmccal.c:714-718`) | `DSYRK` for `max(n, samples) >= 4`, `muladd` loop below (Julia `mul!` dispatch) | now `DGEMM('N','T')`, full matrix; the Julia small-case `mul_add` is gone |
| `c_complex.rs` `divide` (`mul_add` on macOS aarch64) | native ARM compiler-rt contraction | C behaviour on that target | kept (it is the C-faithful emulation) |
| `mvmc-stdface/ccomplex.rs` `x2y2m1` | glibc `__x2y2m1` exact error-free sum | none (C emulation) | kept |
| `mvmc-expert-parsers/utils/julia_{trig,log,exp,hypot}.rs` polynomial `mul_add` | glibc libm | emulation of Julia's libm | replaced by the platform libm in #457 (below); the Julia implementations were removed in #695 |
| tenferro SR (production, #775) | BLAS/LAPACK | different GEMM/Cholesky order | kept; C-order SR is a test reference (`crates/mvmc-core/tests/support/c_order_sr.rs`) |

**Effect on the native-C fixtures.** The 69 PhysCal tests of `native_c_physcal_181` (566 output
files) pass with the unchanged bounds before and after all three changes. 137 of the 566 files
(35 scenarios) change at the last bits, in both directions (for example complex-mode
`zvo_out` entries near zero move by about 4e-16 absolute); the Lanczos-sensitive entries,
amplified by the condition number of `alpha`, dominate the changes: the largest absolute
deviation from C over the changed files is 5.1e-9 after against 1.0e-8 before (sum 3.4e-8
against 5.4e-8), so the C order is not worse and slightly closer to C. The tolerances cannot be
tightened on this evidence: the dominant bounds are set by the `alpha`-amplification
(`1e-7`/`1e-6`, measured up to 8e8) and the FSZ one-configuration sensitivity, both unchanged by
this issue. Against Julia the observables now differ at roundoff level instead of being
bit-equal (Hubbard L16/L24/L32 `zvo_cisajscktalt` max|diff| 2.1e-15 / 3.1e-14 / 2.5e-13, energy
|dE| = 0), which is the expected signature of leaving Julia's reduction order.
The `heisenberg_chain_fsz` PhysCal record and the SR-CG/direct-SR prefix tests pass on this
Linux host before and after (OpenBLAS 0.3.26, reference LAPACK 3.12; 1538 of 1538 on `main`);
the 16 failures reported in #444 were not reproducible here (see the PR description).
Measurement aid:
`MVMC_RS_REPORT_MAXDIFF=1 cargo nextest run -p mvmc-cli --test issue181_native_c_physcal
--no-capture` prints the largest absolute and relative difference per output file.

## Metropolis exponent order (#744)

mVMC 1.4.0 forms the Metropolis exponent in two orders. The complex normal
sampler adds left to right, `exp(2.0*(creal(x+logIpNew-logIpOld)))` with a
complex `x` (`vmcmake.c:203,287,361`). The real sampler subtracts the log
amplitudes first, `exp(2.0 * (x + (logIpNew - logIpOld)))`
(`vmcmake_real.c:185,260,330`), and so does the complex FSZ sampler,
`exp(2.0*(x+creal(logIpNew-logIpOld)))` (`vmcmake_fsz.c:238,312,374`). Rust
used Julia's left-to-right sum everywhere. `metropolis_weight` and
`metropolis_decision` now take an `ExponentOrder`: `REAL_SAMPLER_ORDER` and
`COMPLEX_FSZ_SAMPLER_ORDER` subtract first, `COMPLEX_SAMPLER_ORDER` and the
`one_move` scaffolds add left to right. `x` is unchanged in every sampler (the
projection ratio plus the real part of the RBM ratio where Rust adds it), and
the real FSZ sampler already used C's order (`fsz_real.rs`). One draw per
proposal and the rejection of a non-finite weight are unchanged.

The two orders differ by rounding, so they change a decision only when the
weight is within rounding of the draw. With `x = -0.5` and
`logIpNew = logIpOld = 1e16`, C's real and FSZ samplers get `exp(-1)` and
reject a draw of 0.5, while the left-to-right sum gets 1 and accepts it.
`each_sampler_decides_the_cancelling_input_as_its_c_sampler`
(`sampling::metropolis`) checks every sampler's order against a transcription
of its C expression on that input. The native-C PhysCal comparisons
(`native_c_physcal_181`, including saved configurations, draw counts and SFMT
state) pass with their bounds unchanged. How often the orders decide
differently in a production run is not measured.

## Platform libm instead of Julia's math functions (#457)

C mVMC calls the platform libm (`exp`, `log`, `sin`, `cos`, `cabs`/`hypot`, `atan2`, ...).
Julia ships its own software implementations, which agree with glibc to within one ulp but not
bit for bit. The parity path now uses the functions C uses: `mvmc_expert_parsers::utils::c_math`
maps each to the Rust `f64` method of the same name, which is the platform libm (glibc on Linux,
the system libm on macOS). Julia's implementations (`julia_exp`, `julia_log`, `julia_trig`,
`julia_hypot`) and their opt-in `c_math::use_julia_libm()` were removed with the archived Julia
SR prefix tests in #695.

| helper | callers on the parity path | C call site |
|---|---|---|
| `exp` | Metropolis weight `sampling/metropolis.rs:85`, FSZ real accept `sampling/fsz_real.rs:456`, projection ratio and Green ratios `observables.rs` (`c_exp`), `observables/fsz_green.rs:353,358`, RBM `cexp` real part `sampling/rbm_math.rs` | `w = exp(2.0 * (x + (logIpNew - logIpOld)))` `vmcmake_real.c:185,260,330,587,651`, `vmcmake.c:918,980` (backflow); `w = exp(2.0*(creal(x+logIpNew-logIpOld)))` with complex `x` `vmcmake.c:203,287,361`; `w = exp(2.0*(x+creal(logIpNew-logIpOld)))` `vmcmake_fsz.c:238,312,374`; `w = exp(2.0*(x+(logIpNew-logIpOld)))` `vmcmake_fsz_real.c:229,303,365` (orders: #744); `ProjRatio` `projection.c:56`; `cexp` in `rbm.c` |
| `log` | `LogIP` `sampling/driver.rs:72`, `observables.rs:175`, RBM `clog` real part | `log(fabs(ip))`; `clog` in `rbm.c` |
| `log1p`, `tan`, `atan2`, `sinh` | not on the RBM path (it uses `glibc_complex`, #470) | `clog`, `ctanh` in `rbm.c:345-369` |
| `sin`, `cos` | `qp_weight.rs` (Gauss-Legendre nodes and `SPGLCos/SPGLSin`), `parameter_init.rs:105-106` | `gauleg.c:42`, `qp.c:67-73`; RBM initialization `cexp(2 I pi u)` `parameter.c:53` |
| `hypot` | `sync.rs:91` and `parameter_init.rs:252` amplitude normalization | `cabs` `parameter.c:155-167` |

The complex RBM functions were handled in #470 (below): they now follow glibc's algorithms.

**Effect on the fixtures.** The 69 PhysCal tests of `native_c_physcal_181` pass with unchanged
bounds. Only 8 of the 566 output files change at all (scenarios `spin_chain_lanczos1/2`,
`hubbard_chain_dh_rbm_opttrans`, `fsz_dh24_rbm_opttrans_zero_physcal`), at the last bits: the
largest absolute deviation from C over the changed files is 3.525e-12 before and 3.526e-12 after
(the Lanczos-amplified entry), the others move by 1e-17 to 2e-14. Against Julia (Hubbard
L16/L24/L32 PhysCal, `zvo_cisajs`) the observables were bit-equal after #449 and now differ at
1e-17 to 1e-16 (max relative 3e-15 to 2e-14), `zvo_cisajscktalt` unchanged (2.1e-15, 3.1e-14,
2.5e-13), energies |dE| = 0, i.e. the one place where the libm emulation still gave exact Julia
equality. The four `physcal_ref` fixtures stay `ok` against Julia.

**Platform caveat.** glibc and the macOS libm are different implementations; a quantity that
depends on the last bit of a transcendental function (an acceptance decision at a razor-thin
margin, an SR step amplified by ill-conditioning) can differ between Linux and macOS, and the
macOS-versus-Linux difference is of the same size as the Julia-versus-glibc difference this
section removes. Linux (glibc, the platform of the C reference outputs) is the numerical
reference; tests compare computed values within the explicit bounds above on both platforms and
keep RNG state, draw counts and the decisions on identical control paths exact.

## glibc complex functions on the RBM path (#470)

Complex elementary functions differ between libraries in more than the last bit (branch cuts,
overflow scaling, cancellation handling), so the Julia complex algorithms that `rbm_math` used
were a C-parity gap, not just roundoff. The C RBM code calls `cexp`, `clog(ccosh(z))` and
`ctanh` (`rbm.c:41,44,58,94,118,122,155,179,345,357,369`). `mvmc_expert_parsers::utils::
glibc_complex` ports glibc 2.39's `cexp`, `clog`, `ccosh`, `ctanh` and `__x2y2m1` line by line
(templates `math/s_c*_template.c` and `sysdeps/ieee754/dbl-64/x2y2m1.c`; version, tag object,
SHA-256 and extraction boundary in `c_toolbox/glibc_complex_470/README.md`); the RBM weights now
evaluate `clog(ccosh(z))` instead of Julia's sign-flipped `log1p` form. The Julia complex
algorithms were removed in #695.

* **Check:** `c_toolbox/glibc_complex_470/probe.c` (a standalone kernel check, not a full
  `vmc.out` run) evaluates the four C functions on 1600 inputs (all combinations of signed zeros,
  +-1, +-inf and NaN; large `|Re z|` around the overflow thresholds 354/709/708/2127; the
  negative real axis with tiny, subnormal and signed-zero imaginary parts; every `clog` branch
  including the `x2y2m1` path and the `DBL_MAX`/`DBL_MIN` scalings; RBM-like hidden values).
  On Linux x86_64 with glibc 2.39 all 6400 results of the Rust port are **bit-identical** to the
  C library (`ports_match_the_glibc_probe_fixture`).
* **Native-C RBM fixtures:** the 69 `native_c_physcal_181` tests pass with unchanged bounds; only
  4 of 566 output files change (`hubbard_chain_dh_rbm_opttrans`), at the last bits; the largest
  absolute deviation from C over the changed files drops from 2.1e-14 to 1.1e-14.
* **macOS:** the port shares glibc's algorithm but its building blocks (`exp`, `log`, `log1p`,
  `sincos`, `sinh`, `cosh`, `atan2`, `hypot`) are the macOS libm, which differs from glibc in the
  last bits; Apple's own `cexp`/`clog`/`ctanh` are different algorithms again. On macOS the probe
  fixture is compared to 16 eps per component (plus four subnormal quanta); exact equality is a
  Linux/glibc contract. glibc also selects different `exp`/`log`/`sin`/`cos` code paths (ifunc)
  on CPUs without FMA; the fixture records the generating CPU.

## Complex RBM in first-step Lanczos (#1039)

In C 1.5.0 `lslocgrn.c:712–736`, `calHCACA1` calculates the ratio with
updated fields but passes the original `rbmCnt` to the moved Hamiltonian.
The one-electron path at line 389 passes `rbmCntNew`. Exclude contributions
that use the stale fields from C numerical comparisons. The four-site
tests in `opt/physcal/lanczos_tests` use C sample labels only and rebuild
the complete complex amplitude at each endpoint. They use the existing
four-electron bounds for local powers and corrected Green functions.
See [Julia-mVMC#132](https://github.com/tmisawa/Julia-mVMC/issues/132).

## Undefined update paths and omitted charge bias (#1045)

C 1.5.0 `vmcmake.c:908–944` returns `NONE` for paths outside 0–6.
[Julia-mVMC#133](https://github.com/tmisawa/Julia-mVMC/issues/133) shows
zero attempts for 256 samples. Exclude the resulting frozen trajectories.
Rust rejects these paths before sampling.

With charge couplings and no hidden bias, C 1.5.0 `rbm.c:343–377` can use
an unset bias index in `RBMDiff`. Exclude affected derivatives and subsequent
SR updates even if the run finishes. See the crash and control in
[Julia-mVMC#134](https://github.com/tmisawa/Julia-mVMC/issues/134).
The CUDA regression `resident_charge_rbm_without_bias_has_only_coupling_derivatives`
checks CPU and GPU against `x_i tanh(sum_j w_j x_j)` for `x_i = n_i - 1`.
Binary fractions make this six-site sum exact. The absolute bound of
four machine epsilons covers one tanh evaluation per coupling using the
existing single-term RBM derivative bound.

## Finite restart parameters at the limits of binary64 (#1392)

In C 1.5.0, `SyncModifiedParameter` first takes the largest magnitude
and forms the common multiplier (4 divided by the maximum for canonical
Slater, 1 divided by the maximum for OptTrans). A finite orbital
$(1.5+1.5i)2^{1023}$ has a magnitude outside binary64. The multiplier
becomes zero. With a single real orbital $2^{-1022}$ or a real OptTrans
weight $2^{-1024}$, the multiplier overflows instead.

The [standalone reproducer and unmodified four-site C run](https://github.com/tmisawa/Julia-mVMC/issues/146)
show the first divergence before sampling. Both Slater restarts exhaust
the initialization loop. The tiny OptTrans run exits successfully with
six NaNs. Exclude those failed values from C comparisons. For these
finite inputs, test the normalized phase and relative coefficients
analytically. The respective maxima must be $2\sqrt{2}(1+i)$, 4 and 1
for the three single-value cases. The four-site controls have energy
$-2.5$. See `crates/mvmc-core/tests/parameter_gauge_range.rs`.

CPU and CUDA rescale the finite block by a power of two only on overflow.
Keep the ordinary quotient and multiplication, the all-zero behavior and
the grand-canonical Slater bypass. OptTrans is independent of that bypass.
This exception does not change any RNG contract or ordinary fixture bound.

## BLAS provider and kernel matrix (#455)

> Historical measurements before #1372. The Rust workspace now uses native Rust kernels.
> The independent CG test reproduces the C fixture reduction order using four
> fused multiply-add lanes for the transposed product and even/odd partial sums
> per four columns for the forward product. It checks the reference at every
> iteration limit on all hosts without detecting a linked BLAS provider.

PR #444 reported 16 local failures (SR-CG and direct-SR prefix tests and the
`heisenberg_chain_fsz` PhysCal record) that CI did not show. They reproduce exactly, and only,
when the linked BLAS does not use the arithmetic of the kernels the archived references were
generated with: the 16 tests below fail on every OpenBLAS kernel except Haswell (and Zen, which
selects the same kernels), on reference BLAS/LAPACK, and on the GitHub Linux runner when
`OPENBLAS_CORETYPE` is not pinned (AMD EPYC 9V74, OpenBLAS 0.3.26 selects `Cooperlake`). The main
CI pins `OPENBLAS_CORETYPE=HASWELL` (Linux) and `NEOVERSEN1` (macOS ARM64), which is why it is
green. Thread count is not a factor.

**Matrix** (Linux x86_64, Xeon E5-2699 v3, Ubuntu OpenBLAS 0.3.26 pthread, LAPACK 3.12;
`mvmc-core` + `mvmc-cli` with `--cargo-profile test-fast`, 1070 tests, re-run on `main` after
#453, #463, #467-#469 and #472 were merged; the first investigation on `640213dd` gave the same
results with 1052 tests). "before" is the strict bounds everywhere (`MVMC_BLAS_KERNEL_CLASS=reference`,
identical to `main`), "after" is this change.

| provider / kernel | threads | before | after |
|---|---|---|---|
| OpenBLAS Haswell (native) | 1 / 2 / 36 | 1070 pass | 1070 pass (strict bounds) |
| OpenBLAS Zen kernel set (`OPENBLAS_CORETYPE=Zen`) | 1 | 1070 pass | 1070 pass with the strict bounds forced (`MVMC_BLAS_KERNEL_CLASS=reference`) |
| OpenBLAS Sandybridge | 1 / 36 | 16 fail | 1070 pass |
| OpenBLAS Nehalem | 1 | 16 fail | 1070 pass |
| OpenBLAS Prescott | 1 | 16 fail | 1070 pass |
| Reference BLAS + LAPACK (`LD_PRELOAD`, `MVMC_BLAS_KERNEL_CLASS=unverified`) | 1 | 16 fail | 1070 pass |
| Sandybridge / reference BLAS with the strict bounds forced | 1 | 16 fail | 16 fail (the same 16: the gating, not a change of arithmetic, removes them) |
| GitHub Linux x86_64, `OPENBLAS_CORETYPE` unset (EPYC 9V74, core `Cooperlake`) | 1 and default | same 16 (+4 stderr-comparison artefacts of `OPENBLAS_VERBOSE`) | pass (`BLAS matrix` workflow, PR #459) |
| GitHub macOS 15 ARM64 VM (Apple M1 Virtual), Homebrew OpenBLAS 0.3.34, `OPENBLAS_CORETYPE` unset (core `armv8`) | 1 and default | same 16 (+4 artefacts) | pass (`BLAS matrix` workflow, PR #459) |
| macOS 15 ARM64 VM, **Accelerate** (`MVMC_BLAS_PROVIDER=accelerate`, #474) | default | link error before #474 (`ld: library 'openblas' not found`) | 1578 pass with the kernel-aware bounds (`kernel_class` = `Unverified`; `BLAS matrix` run 37500455643) |
| same, strict reference bounds forced (`MVMC_BLAS_KERNEL_CLASS=reference`, informational probe) | default | n/a | the same 16 tests fail as on every other non-reference provider (1562 pass, 16 fail); no test outside the documented set, so no new finding |
| Reference BLAS/LAPACK built as a provider (`MVMC_BLAS_PROVIDER=netlib`, `LD_LIBRARY_PATH` to `/usr/lib/x86_64-linux-gnu/{blas,lapack}`, local) | 1 | n/a | 1070 pass (`kernel_class` = `Unverified`: the reference library does not export `openblas_get_corename`) |
| macOS ARM64 `NEOVERSEN1` (main CI, Homebrew OpenBLAS, overlay references) | 1 | pass | pass (strict bounds) |

The four extra `mvmc-cli::issue348_multidef` failures in the first run of the optional workflow
came from `OPENBLAS_VERBOSE=2` writing the kernel name to the stderr those tests compare; the
workflow no longer sets it.

**Kernel class.** `tests/support/blas_kernel.rs::kernel_class` returns `Reference` for Linux
x86_64 OpenBLAS `Haswell`/`Zen` (the C 1.4.0 reference lineage), `Unverified` otherwise (the
macOS ARM overlays were removed with the Julia CPU references in #695; a provider that does
not export `openblas_get_corename` is also `Unverified`; the core name is resolved with `dlsym`
so the test support code does not add an undefined symbol). `MVMC_BLAS_KERNEL_CLASS=reference|unverified`
overrides the detection (reference BLAS under `LD_PRELOAD` still reports the OpenBLAS core).
The strict bounds are unchanged on `Reference` kernels; the first divergence of every
`Unverified` case is below.

**First divergence and classification** (all "tolerance too tight for a legitimate provider
difference"; no defect was found, the backward-error and invariant checks pass on every kernel):

- `sr::cg::cg_fixed_input_matches_c_through_residual_refresh`. Operands are dyadic, so the first
  divergence is the GEMV of iteration 2 (limit 2, max |dx|/|x| 3.1e-16, one ulp of the FMA versus
  non-FMA reduction); Haswell reproduces the C fixture with 0 difference at all 41 limits. The
  recurrence then grows the error about 1e4 per two iterations from iteration 5 (limit 5 2e-16,
  6 1.2e-15, 7 1.8e-14, limit 13 2e-2 to 5e-2, up to 0.5 at limit 41; the same on Sandybridge,
  Nehalem, Prescott). This is the #358 amplification of a non-converging CG (`tol = 0`, 41
  iterations on a 32 x 48 operand). On `Unverified` kernels the forward comparison covers limits
  <= 5 (ratio to the budget <= 0.02); the explicit-residual (backward error) check, with its
  own budget, runs at all 41 limits on every kernel.
- 12 `callback_tests` CG/direct prefix tests (complex, FSZ, general, interall, dh2, dh4/dh24,
  pairhop, opttrans, rbm real/complex/fsz/dh24, canonical general RBM). Sampling operands, step-1
  energy and RNG agree; the step-1 parameters differ by 4e-11 (complex, step 1) to 1.9e-5
  (rbm real/complex) after the CG/Cholesky solve. These are the cases #358 already handles with
  the amplified-family policy. On `Unverified` kernels every family now follows that policy
  (sampling checkpoints, step-1 energy, S-diagonal SR diagnostics; parameter trajectory by
  repeatability, finiteness and a nonzero update). The SR iteration count (column 8) is not
  compared there (e.g. pairhop_fsz 142 versus 140 iterations).
- `sr::tests::sampled_direct_sr_matrix_gradient_factor_and_solution_match_julia`. Matrix, gradient
  and Cholesky factor agree at the strict bound; the first divergence is the solve (real/store0
  solution[1] 1.8e-11 versus the 7.1e-13 bound; kappa_1(S) up to 4e7). On `Unverified` kernels the
  solution uses the componentwise Skeel bound `4 n eps (|S^-1| (|S||x| + |b|))_i` built from the
  original matrix; observed worst error / bound over the 49 cases is 4e-3 (Sandybridge), 8e-3
  (Nehalem), 4e-3 (Prescott). The existing backward-error check is unchanged.
- `physcal_issue181::two_sample_runners_match_independent_saved_states_rng_and_ordered_outputs`.
  Only `heisenberg_chain_fsz`: weights, one-body and factored arrays agree at 1e-12/1e-10; the raw
  two-body `direct` array of the sample differs by up to 6e-11 absolute / 1.9e-9 relative
  (Sandybridge 3e-10, Nehalem and Prescott 1.9e-9, reference BLAS 1.3e-9) and, on reference BLAS
  only, the accumulated FSZ energy by 7e-11 / 1.8e-10: ulp-level differences of the complex
  inverse amplified by the cancelling Green sum (the "one-configuration sensitivity" of #449).
  On `Unverified` kernels those two records use `abs 1e-9, rel 1e-7` (at least 16 times the
  observed deviation); Haswell reproduces all of them at the strict bound and the
  independently generated native-C Green fixtures keep the strict bound on every kernel.

**Provider selection (#474).** The provider is chosen at build time with `MVMC_BLAS_PROVIDER`
(`openblas` default, `accelerate`, `mkl`, `netlib`; `build_support/blas_provider.rs`, shared by
the build scripts of `mvmc-core`, `mvmc-uhf` and `pfapack`). The default emits the same link
directives as before, so Linux OpenBLAS (the numerical reference) is unchanged; the OpenBLAS
and MKL providers also set the process BLAS thread count to 1 for the serial SR path,
Accelerate and netlib are used as linked. Accelerate is detected as `Unverified` (no
`openblas_get_corename`), so its test run uses the kernel-aware bounds above; the probe job that
forces the strict bounds on Accelerate fails exactly the 16 tests of the matrix (Accelerate
is, like Sandybridge or reference BLAS, a provider whose GEMV/solve rounding differs from the
FMA reference kernels), with no failure outside that set. MKL was not exercised (no runner).

Reproduction: `OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Sandybridge cargo nextest run -p mvmc-core
-p mvmc-cli --cargo-profile test-fast --no-fail-fast`; add `MVMC_BLAS_KERNEL_CLASS=reference` to
see the 16 failures again. The optional `BLAS matrix` workflow (`workflow_dispatch`) runs the
suite on macOS ARM64 with Homebrew OpenBLAS (native kernel, pinned and default threads) and on
Linux with the native kernel.

### Finite pivots with overflowing reciprocals (#1438)

The [mVMC 1.5.0 three-move example](https://github.com/tmisawa/Julia-mVMC/issues/147)
has a child Pfaffian of `2^-30` in both the zero-column control and the
nonzero-column case. Only the latter gives NaN in C. Exclude that NaN and
its consequences from parity checks. The [analytic expansion](../c_toolbox/lanczos_child/README.md)
also fixes the sign of the Green function ratio at `-2^-30`.

For a finite nonzero pivot `p` whose reciprocal overflows, store the
bounded ratios `X/p` and update by `(X/p) Yᵀ − Y (X/p)ᵀ`. The complex
update uses transpose without conjugation. Representable reciprocals keep
the C ordering. The dyadic regressions allow four machine epsilons relative
for the two-term Pfaffian and eight for the Green function ratio. A finite
Pfaffian does not guarantee a representable inverse. With the connected
4×4 example, `Pf = 2^-31` and `|inv[2,3]| = 2^1031`. Inverse consumers must
report failure even when factorization returns INFO=0.

The tensor and CUDA regression (#1441) also tests the two tiny inverse
entries against their cofactors. A small residual alone can miss their
loss. With `u = 2^-1074`, set `A01 = 1`, `A02 = (3+2i)u`, `A12 = (1+i)u`,
`A23 = 2^-1022` and the other upper entries to zero. The exact ratio
`A12/A02 = (5+i)/13` rounds to `1/2` in unscaled Smith division. The
CPU uses tenferro's scaled complex division. For overflowing reciprocals
CUDA first scales both bounded operands by the same power of two. Check
`inv[0,3] = -(1+i) 2^-52` in inverse units, since multiplying by the
Pfaffian would round the result to subnormal quanta. Allow eight machine
epsilons relative for the short division and products, plus eight
subnormal quanta absolute.

### Normal complex upper pivots (#1475)

For the C-compatible full and paired CPU factorizations, follow the
[GNU Fortran ZSKTF2 quotient](../c_toolbox/pfaffian_zskr2/README.md#normal-complex-pivot-1475)
when the squared pivot norm is normal. Keep the scaled fallback outside
that range. This choice applies to the full sampler recovery and the
partial factorizations used by nodal, backflow, grand-canonical and
stabilized amplitudes. The ordinary colmat `pfaffian_inverse` dispatch,
the separate full FSZ quotient, tensor division and GPU kernels are unchanged.

Set A01 = δ−1, A03 = 1 and A12 = A23 = p = 5+19i in the strict upper
triangle of an otherwise zero four-row skew matrix. The first numerical
difference is the real part of 1/p, before the rank-two update. The
squared-modulus expression makes the new A01 equal to δ−i·2⁻⁵⁵.
For δ = 0 this changes a zero pivot into a false success. Require the
[full solver's INFO](../c_toolbox/pfaffian_condition/README.md#normal-complex-reciprocal-1475)
and a zero [three-hop amplitude](../c_toolbox/lanczos_child/README.md#normal-complex-pivot-1475).
At δ = 2⁻²⁴ the old relative error in the Pfaffian is 2⁻³¹. With
the reference cancellation exact, allow eight binary64 epsilons relative
for the final Pfaffian δp, scaled inverse cofactor δB01 = 1 and
conjugated Green function ratio. Compare RNG and decisions separately
up to any change of control path.

The quotient alone cannot establish singularity. With A12 = A23 =
p = 1+12i or 1+15i, the [C 1.5.0 FSZ
reproducer](https://github.com/tmisawa/Julia-mVMC/issues/157)
gives A01 = δ−i·2⁻⁵⁶ after elimination. C accepts the singular
matrix at δ = 0 and rejects the invertible matrix at δ = i·2⁻⁵⁶.
Exchanging the real and imaginary parts of p reverses the sign.
The null vector at δ = 0 follows from A(e₁+e₃) = δe₀. Both
signs of the tiny perturbation matter, so a fixed cutoff would be incorrect.

For an individual update Aij ← (Aij + Xi·Yj/p) − Yi·Xj/p, use a
provably exact real or imaginary ratio Yj/p when Yi or Xj is zero.
Apply the same rule to Yi/p when Xi or Yj is zero. For example,
A01 = 1+δ, A02 = p, A13 = 1, A23 = p interchanges the roles of the
terms. Its Pfaffian is δp. A rounded reciprocal can now erase
δ = −i·2⁻⁵⁶. A nonzero Xj can also occur in an entry with Yi = 0.
Keep both original products when both contribute, including in the
same column as an isolated update.

Use the original lanes to prove that the ratio is exact. A binary
shift must be reversible. For other scales, a fused product residual
must vanish in each lane, and the low bit of the exact product must be
in range. A one-step difference in an input is significant. The
independent ZSKTF2 control A12 = −71+39i, A01 = δ−(1+4i) at
p = 5+19i also covers the non-axis ratio discussed in #1521 below.
The original A12 = 2p and A01 = δ−2 control also has Pf = δp.

For the additional negative real control δ = −2⁻²⁴, the lower
panel in colmat 0.36.0 chooses the leading pair of magnitude
s + 2⁻²⁴, with s = 1 or 2. Put h = 2⁻²⁴/s. Rounding 1/(1+h)
to binary64 gives 1−h+h² for these two dyadic h. Subtracting from
one and multiplying by 1+h then gives h(1−h²). Thus this first
reciprocal alone contributes a relative h² in the Pfaffian and,
to first order, the inverse. At orders 64 and 128 the measured
relative Pfaffian errors were 16 and about 4.2 machine epsilons
for s = 1 and 2 respectively. Include that h² term only on the
negative real control for the combined solver. The cofactor
Pf·B01 = p retains the original eight-epsilon bound for every
configuration, as do the zero and nearby imaginary pivot checks.

### Isolated exact axis ratios in complex batches (#1478)

The standalone batched solver reports A⁻¹. The sampler stores −A⁻¹.
For a signed phase u in {1, −1, i, −i}, use A03 = conjugate(u),
A12 = u p and A23 = p with A01 = −1+δ. Then Pf = δp and, when
δ is nonzero, δ(A⁻¹)01 = −1. Pairing a tridiagonal tail of ones
from the far end leaves the same leading problem. This tests the
sign and magnitude without deriving expectations from a second solver.

The first loss can occur when multiplying a rounded reciprocal by
an exact multiple of the pivot. The same issue arises with A01 = s+δ,
A02 = s u p, A13 = conjugate(u), A23 = p. This time the nonzero
product enters with a minus sign. Check both orientations and both
ways of zeroing the other term. The factor s may be a dyadic scale
such as 1/2, 3/2, 2 or 3. The quotient must lie on a coordinate axis.
A reversible power-of-two shift or two zero product residuals in a
safe exponent range prove the relation using the original lanes.
For a quotient with two nonzero components see #1521 below.

The CPU tensor path keeps tenferro's division, broadcast products and
addition and subtraction. Correct a product only at an entry whose
other product has a zero factor. Within a single column one entry can
need the correction while another needs both products to round together.
The six-row tests check this distinction. Other controls move a single
operand one representable step away from an exact ratio.

The standalone complex CUDA panel works from the opposite end of
the matrix. When the input has a cancelling axis ratio or identical
terms, the upper solve can preserve a remainder that the panel
would lose. This changes the choice of factorization. Only an actual
zero pivot determines singularity. A separate specialization keeps
the resident sampler's update order. Use zero status on success,
require the first failing row and zero-filled output on singular
planes, and check both triangles against the analytic cofactors.
For the device controls allow 16 binary64 epsilons relative for
the short products and divisions, with no absolute floor.

### Isolated complex quotients and panel cancellation (#1521)

For p = 5+19i, Y = −71+39i and X = 1, the exact ratio q = Y/p is 1+4i.
With A01 = δ−q, A03 = X, A12 = Y and A23 = p, Pf(A) = δp.
Set r = 5/19 and t = 1/(19+5r). The real part r·t of the scaled
reciprocal is one step (2⁻⁵⁹) below r/(19+5r) in the independent
GNU ZSKTF2 control in #1475. Multiplication by Y gives q+2⁻⁵² in
the first case and q in the second. This leaves a spurious pivot
at δ = 0 and a relative Pfaffian error of 2⁻²⁸ at δ = ±2⁻²⁴.

The scalar and tenferro CPU paths now share a proof for a single
nonzero term with multiplier X in {1, −1, i, −i} times a normal
power of two. First form a
candidate q using the original Y and p. Check each of the four real
products in p·q by a fused residual in the safe exponent range. For
each resulting sum or difference, subtracting the larger signed
summand from the required lane of Y must recover the smaller one
exactly (FastTwoSum). For a nonaxial q the rotation and binary shift
must also leave both lanes normal. Keep tenferro's tensor operations and
leave both terms unchanged when both contribute. Check the two
orientations, including neighbors one representable step apart,
against all six analytic cofactors in both inverse triangles.

An attached pair can trigger the scaling in #1515. With
A34=A45=2⁻⁵⁷⁵ and A56=A67=2³⁵⁰ the two forced pairs multiply Pf
by 2⁻²²⁵ and leave B01 unchanged. A shift of +320 on row 3 turns
X into 2³²⁰X and the quotient into 2⁻³²⁰q. The scaled cancellation
must give the same zero or signed perturbation as the original one.

At orders 64 and 128, the lower panel in colmat can instead start
with the large complex pair. For A01 = 1+δ, A02 = p, A13 = 1 and
A23 = p, that order must recover 1−(1+δ)p/p = −δ. A small error in the
reciprocal is magnified by cancellation. The combined solver still
uses colmat `pfaffian_inverse` first. Its existing sensitivity pass
checks for axial powers of two that could amplify a perturbation.
If an exact isolated term reduces the magnitude below both operands,
check the resulting local pair Rᵢⱼ. Keep colmat when Rᵢⱼ Bⱼᵢ is
within the original eight epsilons of one. Other couplings can make
that local check inconclusive. The C-compatible and FSZ samplers then
retry in upper order before publishing either output. The actual
pivot determines singularity.

The opt-in Turbo upper kernel has a different product order and
retains its previous dispatch. The direct panel check still covers
the h² term for the negative real control in #1475.

A short unit chain of even order may connect to either end of the
four-row block through a single edge of weight `t`. Any perfect
matching uses only edges within the blocks. The Pfaffian is therefore
independent of `t`. In the inverse, entries crossing the cut are
linear in `t`, and entries crossing two cuts acquire both factors.
Eliminating a large pivot first can round a connecting term to zero
even when the final inverse component is representable. Multiplying
back by a tiny Pfaffian can also round an erroneous and a correct
cofactor to the same zero.

For a verified weak link, [the host code](../crates/pfapack/src/range/balance.rs)
uses reciprocal powers of two on alternating rows and columns of the
chain. This keeps its internal edges and determinant factor unchanged.
Undo each scale once on the two cross blocks. The
[device code](../gpu/mvmc-gpu-cuda/device/src/pfaffian/isolated.rs)
can instead detach the two chains and reconstruct the cross entries
from A B = I, applying the larger link first. Retain the original
pivot diagnostics for singular cases. Compare inverse components
directly, including a link at either end and different weights on
the two sides. Distinguish a true inverse overflow from a zero pivot.

The [BackFlow decision fixture](../tests/fixtures/backflow_nodes_809/README.md)
shows why the proposal uses a separate C-order trial. In a two-pair
block with three entries equal to 3 and one equal to nextUp(3), the
rounded ZSKR2 update leaves twice the pivot obtained from the exact
numerator. This changes the sign of the log acceptance test at the
recorded draw. Preserve the rounded trial when both updates are finite
and nonzero. A proven zero or a correction to a spurious zero still
takes precedence. LU preparation remains a separate step.

In the [C v1.5.0 reproducer](https://github.com/tmisawa/Julia-mVMC/issues/159),
set A01 = −2, A03 = t, A12 = 16 and A23 = 4t, with t = 2⁻¹⁰²².
The product A12/A23 overflows, though the update is finite. Form
(A03/A23) A12 on that column and check Pf(A)/t = 8 in real, complex
and trial modes. The t = 2⁻¹⁰²¹ control keeps A12/A23 finite.

For the [tiny-pivot cases](../tests/support/bounded_ratio.rs) the
distinction is between a singular matrix and an inverse that is too
large to represent. Consider `c p + x y`. If each product contains a
nonzero factor smaller than the square root of the least normal value,
raise one such factor in each by 2⁵¹¹. Keep this common scale in the
cofactor check. A zero in the original precision can hide a nonzero
numerator. Accept an exact cancellation only when the product and
sum residuals also certify it. With two attached unit chains, test
the cofactor after applying both link weights. Rounding an intermediate
binary32 pivot first can hide overflow in the entry across both cuts.

#### A forced pair beside a cancelling cycle

Use the following nonzero upper entries, with all indices zero based.
Set `x = 13/128`, `p = 23/128`, `y = 23·2⁵³`, `a = −13·2⁵³ + d`
and let `r` be the binary64 value nearest to 13/23.

```text
A01 = a     A03 = −rg    A05 = x    A14 = y
A23 = h     A34 = g      A45 = p
```

Every perfect matching contains (2,3). Thus `Pf = h(ap + xy) = hpd`
regardless of the two links to vertex 3. Those links do enter the
inverse. Write `z = x·2⁶⁰ − ry` using the stored value of `r`.
For `d ≠ 0` the deletion minors give

```text
B12 = −z·2⁻⁶⁰ (g/h)/(pd)     B25 = (z−d)(g/h)/(pd)     B = A⁻¹
```

At `d = 16`, `g = 2⁶⁰`, `h = 1` we have `z = 9`, so the two
checks on the sampler's negative inverse are `−23 B12 = 72` and
`−23 B25/g = 56`. The [C v1.5.0 reproducer](https://github.com/tmisawa/Julia-mVMC/issues/160)
reports 0 and 128 even with the correct Pfaffian and a successful
status. At `d = 0` the cycle is singular. A rounded link update can
also create a spurious pivot there.

The [device solver](../gpu/mvmc-gpu-cuda/device/src/pfaffian/leaf.rs)
verifies the forced pair, the four-cycle and the incident links before
using these minors. Scale the links together and retain their common
exponent until the final division. The
[regression cases](../gpu/mvmc-gpu-cuda/src/pfaffian_leaf_tests.rs)
move `r` by one step in either direction, which changes `z` to 32
or −14. They include an exactly vanishing link cofactor, a permuted
matrix, complex phase changes and nonzero pivot indices.

### Growth in a full skew update (#1451)

In the [C 1.5.0 reproducer](https://github.com/tmisawa/Julia-mVMC/issues/150),
the partial factorization returns 8. The full factorization first forms
`h + 2(h/4)` with `h = 1.5 × 2^1023`. This exceeds binary64 range and
leaves nine nonfinite strict upper entries. The inverse exists and its
largest entry in magnitude is `3h/4`. Check the analytical values directly.
The failure code from this input cannot serve as a singularity reference.

The connected six-row version isolates that update from zero separators.
Use zero-based indices, fill the lower triangle by skew symmetry, and set
all unlisted entries to zero.

| Matrix | Strict upper entries |
|---|---|
| A | `A01=2, A23=1, A45=4, A05=2, A24=h, A02=h` |
| A⁻¹ | `B01=−1/2, B13=3h/4, B14=−1/4, B23=−1, B35=h/4, B45=−1/4` |

Rows 1 and 3 force the first two pairs, giving `Pf(A) = 2 × 1 × 4 = 8`.
The sampler stores the negative inverse. A diagonal change of phase
multiplies the Pfaffian by the product of the phases and divides each
inverse entry by its two phases. No complex conjugation enters the skew
factorization. For a residual check use `(A/4) B = I/4` so the verification
itself can represent the cancelling terms.

For a diagonal matrix D whose entries are one or one half, the identities
`Pf(DAD) = det(D) Pf(A)` and `A⁻¹ = D (DAD)⁻¹ D` give a way to bound the
intermediate. Choose the smaller index of each large strict upper entry
and halve its row and column once. Here the indices are 0 and 2, giving
Pfaffian 2 on the scaled input. Scaling both endpoints of every large
entry would also halve index 4 and reduce the available range for the
inverse. Require reversible input scaling and check the restored values
for overflow and loss of nonzero components. Keep
the ordinary computation and its tolerances for the controls `h = 1` and
`h = 2^1023`. The standalone PfaPack comparison retains its zero-column
diagnostic for disconnected blocks. The production sampler checks the
paired pivots before accepting an invertible block separation.

During recovery, use structural zeros certified by the original matrix.
If row i has only one nonzero Aij, the identity AB = I implies
`Aij Bjk = 0` for every k other than i. Skew symmetry also forces Bkj
to vanish. Reject a nonfinite inverse before applying these identities.
Two such rows with the same partner imply singularity. This rule uses
the input sparsity exactly. For example, let `x = A01` be 16 binary64
values below `2^1022` in the six-row example. A rounding error of
`2^-55` at B05 would contribute about `3.12 × 10^290` to element (1,5)
of (A/4)B. Row 1 forces B05 to be zero regardless of the magnitude of x.

The [full helper can also report success at an exact overflow](https://github.com/tmisawa/Julia-mVMC/issues/151).
For `h = 2^1023` the unique matching gives `Pf(A) = 4x`. Choosing
`x = 2^1022` gives `2^1024`, while the preceding binary64 input gives
exactly `f64::MAX`. An approximate result in the top binary exponent
can trigger a check for forced pairs. If removing rows with a single
partner exhausts the entire matrix, multiply the forced magnitudes
conceptually. For nonzero normal real or purely imaginary pairs, adding
their binary exponents gives a lower bound on the exponent of the
nonzero component. A bound of at least 1024 proves overflow. In other
cases this test is inconclusive. No cutoff on a rounded Pfaffian alone
can distinguish these two inputs.

### Inverse entries forced to zero (#1454)

The same singleton-row identity applies after a direct, successful solve
at any scale. To reproduce [Julia-mVMC#152](https://github.com/tmisawa/Julia-mVMC/issues/152),
use the six-row matrix from #1451, replace A01 by
`x = (1 − 2^-49) × 2^e` and set `h = 1.5 × 2^e`. Its only nonzero
strict upper entries are `A01=x, A23=1, A45=4, A05=2, A24=h, A02=h`.
The matching forces `Pf(A) = 4x`. In row 1, A10 is the only nonzero.
Thus `(AB)15 = −x B05` and both B05 and B50 must vanish.

The [standalone C probe](../c_toolbox/pfaffian_condition/README.md#structural-zeros-on-a-direct-solve-1454)
returned success with `|B05| = 2^-55` and B50 zero for all three scalar
and phase choices. These matrices are ill-conditioned. A small normwise
error can coexist with a large error in one equation.

| e | Absolute residual in (1,5) |
|---:|---:|
| 1 | 5.55 × 10^-17 |
| 64 | 512 |
| 512 | 3.72 × 10^137 |
| 1022 | 1.25 × 10^291 |

The ratio `|(AB)15| / (|A||B|)15` is one whenever the returned B05 is
nonzero. Use the original strict upper entries to detect exactly one
partner. Retain the solver's pivot and nonfinite checks before setting the
proven zeros in both triangles. Keep the remaining inverse entries,
including subnormals. Test a second nonzero in the input row to ensure
that small genuine cofactors survive. The identity holds for either
sign of the inverse and for complex skew symmetry without conjugation.

### Intermediate Pfaffian products (#1462)

For a skew tridiagonal matrix the even-indexed upper off-diagonal entries
form the unique matching. With three such entries
`2^(800s), 2^(400s), 2^(-400s)` for `s = ±1`, the Pfaffian is `2^(800s)`.
The product of the first two entries would be zero or infinity in binary64.
Reversing the three pairs changes the intermediate range while preserving
the final value. The [C reproducer](https://github.com/tmisawa/Julia-mVMC/issues/154)
covers both orientations.

For the ordered products, keep the solver's multiply order and permutation
signs. When a nonzero component becomes subnormal or loses range, carry
its exponent independently. A single exponent shared between the real and
imaginary components could erase a finite term. Exercise true overflow,
exact zero and rotations by `i` separately.

The colmat combined solver can also return a finite but inaccurate product.
For pairs `3 × 2^-800, 2^275, 2^-275` followed by ones, multiplying the
first and third values before the second rounds 1.5 minimum subnormal
units to two. The result becomes `4 × 2^-800`. An inverse residual cannot
detect this. Where the support uniquely determines the pairs and the
exponents permit range loss, check the product against that matching.
Preserve the backend's ordinary dense solve and zero-separator policy.

### Small inverse components in a skew solve (#1467)

Two rounding points can corrupt a normal inverse entry even when the
Pfaffian is correct and both status codes indicate success.

- In the [four-site solve](https://github.com/tmisawa/Julia-mVMC/issues/155),
  the upper superdiagonal is `[2^800, 3h, h]`, with `h = 2^-275`.
  The exact inverse has `B[0,3] = -3 × 2^-800`. Multiplying `3h` by
  `2^-800` first gives 1.5 binary64 subnormal units, which rounds to two.
  Dividing by `h` then produces a magnitude of `4 × 2^-800`. At
  `h = 2^-274` the same intermediate is exact. Check both triangles
  and both products `AB` and `BA` because only one half may be affected.
- In the [six-site factorization](https://github.com/tmisawa/Julia-mVMC/issues/156),
  the first rank-two update itself loses the half unit. After reversing
  the site order with `-P A Pᵀ`, where `P` reverses every index, the
  Pfaffian stays unchanged for even order. The inverse transforms as
  `-P B Pᵀ`. Checking skew symmetry alone can miss an error in both halves.

For the [mixed six-site control](https://github.com/tmisawa/Julia-mVMC/issues/155#issuecomment-7946680888)
let `δ = q × 2^-1074` for integers from −2 to 2. Before reversing the
sites, the cofactor gives `Re(B[3,4]) × 2^800 = 3 + 2q` to binary64
precision. The imaginary part is zero or `2^-251`. A bound relative to
the larger component would allow the smaller one to vanish. Compare
components separately at 16 machine epsilons relative error, accounting
for the complex products and divisions in this six-site block. Check both
residuals against the same bound, scaling each entry by one plus the sum
of the magnitudes of its dot-product terms. Keep the provider's explicit
separator, mask and failure contracts separate from these successful cases.

### Binary scaling through a skew inverse (#1515)

For a skew matrix of order six, set the zero-based upper entries
`(01,12,23,34,45,05) = (g,1,h,6h,f,-1/2)` and all other upper entries
to zero. With `g = 2^501`, `h = 2^-575` and `f = 2^500`, the first rank-two
update to entry `03` is `-3h/f`. Its magnitude is 1.5 binary64 subnormal
units, which rounds to two. The signed cofactors give
`Pf(A) = h(gf - 3)`, `B[1,2] = 3h/Pf(A)` and `B[3,4] = 1/(2 Pf(A))`
for the mathematical inverse `B`. The early rounding can give
`B[1,2] × 2^1001 = 4` even though the correctly rounded answer is 3.

For this input the CPU retry forms `S = D A D` with diagonal powers of
two whose exponents are `[0,-320,320,320,-320,0]`. Each input component
must survive the round trip. Since `det(D) = 1`, the Pfaffian is unchanged
and `B = D S⁻¹ D`. Keep the scale through both triangular operations.
Check both inverse triangles against the
[cofactors](../tests/support/rank_update_range.rs) and both residuals at
16 machine epsilons, allowing for the final rounding of an unrepresentable
component. Check [loss in the scaled inverse](../tests/support/raised_cofactor.rs)
separately. A reversible input shift can still make a finite inverse
entry overflow or round to zero in the scaled units.

For unequal pivots, test each combination of exponents from 300, 500,
700 and 800 for `g` and `f`. Use `h = 2^-577` when both exponents are
800 to keep the Pfaffian finite. With `f = 2^800`, raising row 2 by
320 bits can erase the cofactor `B[2,5] ≈ -6/f` in the scaled inverse.
A complete solve can give the full 640-bit shift to row 3 alone and
its opposite to row 4. When a separate pivot needs the one-sided
elimination order from #1467, retain that order and check the
[mixed cases](../tests/support/mixed_rank_update.rs) in both directions.

For a pivot with tiny neighbors on both sides, use the eight-row upper
superdiagonal `[1,1,h,6h,f,t,z]`, with `A05 = -1/2`, `A25 = 1/2`,
`A46 = x` and all other upper entries zero. Take
`(h,f,t,z) = (2^-400,2^800,2^-1000,2^-960)`. The last vertex forces
the pair `67`. The two chords cancel in `Pf(A) = hfz = 2^-560`.
The cofactors give `B12 = 3/f`, `B07 = B27 = -6t/(fz)` and
`B17 = x/(2fz)`.

With `x = t` the forward update `-3h/f` and the reversed multiplier
`x/f` both round to zero. Shrinking rows 4 and 5 by 320 bits and
raising row 6 by 640 recovers the multiplier but its next product
still rounds to zero. Use shifts of −399, −399 and +798 in this case.
The scaled pivot is 4, the multiplier is `2^-603` and the next product
has magnitude `2^-1003`. Keep every input component reversible and
restore the inverse only after the solve.

With `x = 1`, the update `A35 - 6ht` rounds to zero and can cause
a spurious even `INFO = 2` in the standalone batch. In the upper
factorization the last column of `U` is the last coordinate vector.
Deleting that vertex therefore restricts the triangular congruence to
the other rows. A true separator at even index `k` would leave an odd
trailing block of `T`. Its null vector
has `k` leading zeros, preserved by the lower triangular `U^-T`.
Deleting any of those `k` indices as well would leave a singular minor.
The initial pivot is fixed by the sole partner of the last vertex.
Among the remaining six minors, five have a single forced matching,
so at most one can vanish. Check both products of the replacement
inverse component by component, carrying exponents even below the
smallest subnormal. The [batch tests](../crates/mvmc-gpu/tests/rank_update_range.rs)
retain the first diagnostic on a true zero or exact cancellation.
They also reject a replacement that loses a cofactor in either triangle.

A permutation can expose the same narrow multiplier in both directions.
If removing one endpoint of the dominant pivot leaves a path, the CPU
retry orders that path so the two pivot columns have one active neighbor.
It inserts the removed endpoint next to its partner and restores both
inverse indices and the Pfaffian sign after the solve. For example, map
sites 0 through 7 to \`[1,7,0,2,5,4,6,3]\` with \`x = t\` above. The last
vertex now has two partners. The ordinary update loses a term of
magnitude \`2^-1399\` and reports \`INFO = 2\`. The replacement must give
\`Pf = -hfz\` and \`B[7,0] = 3/f\`.

The [separator check](../crates/pfapack/src/range/separator.rs) also
accepts a nonzero minor proved by two forced terms with disjoint
magnitude bounds. A pivot whose largest component exceeds twice every
competing component must lie outside the leading set. When several
leading sets remain, a singular trailing block for each one rules out
a separator in a provably nonsingular matrix. An inconclusive proof
retains the original separator and the zero-filled inverse. An original
success keeps its status even if exact
arithmetic would have cancelled an intermediate pivot. In that case
check the recovered cofactors against the same signed analytic inverse.

An earlier nonzero lane can veto a retry if both triangles agree on an
unscaled entry or a large shift could have lost a subnormal. Override
that veto only if the input proves the whole cofactor must round to zero.
The [cofactor check](../crates/pfapack/src/range/cofactor.rs) uses
`|B[i,j]| = |Pf(A without i,j)| / |Pf(A)|`. Removing a forced pair
preserves singularity. An empty row or two remaining rows related by
a factor of `±1` or `±i` prove an exact zero. For a single matching,
sum the exponents of the largest component of each edge. On an
`m`-vertex minor this sum `e` bounds the product magnitude between
`2^e` and `2^(e + 3m/4)`. A nonzero numerator can therefore justify
a zero only if the quotient bound falls below half a subnormal quantum.
The [sampler tests](../crates/mvmc-core/tests/rank_update_range.rs)
cover both causes, including the nearby case where `B[2,7]` still
occupies three subnormal quanta.

The [split API](../crates/pfapack/tests/rank_update_range.rs) publishes
`U,T` in the original units. UTU2 can carry a tiny quotient through a
later pivot or a large multiplier in `Mᵀ C`, where `M = U⁻¹` and
`C = T⁻¹ M`. It cannot reconstruct a nonzero factor that already rounded
to zero. For example, swapping sites 4 and 5 above requires
`U[0,2] = -3h/(gf) = -1.5 × 2^-1575` in the pivoted upper factor.
Use the combined inverse for such inputs.

To reproduce the CPU permutation check, take all 720 permutations of
the six indices for each `g = 2^e`, `e ∈ {501,700,1000}`, and
`h ∈ {2^-575, i × 2^-575}`. Apply the same permutation to both indices
of the reference inverse and its parity to the Pfaffian. In this
4,320-case grid the [CPU batch providers](../crates/mvmc-gpu/tests/rank_update_range.rs)
and the combined colmat adapter recover every checked cofactor. The split
solve recovers 3,600 cases. In the remaining 720, restoring a component
of `U` to binary64 in the original units would lose that component.

#### Rust device scaling and row order

The [device solver](../gpu/mvmc-gpu-cuda/device/src/pfaffian/equilibrate.rs)
stores the two row sets in the block's existing pivot scratch. A plane
retains its input scale if any real or imaginary component would fail
the round trip. For a sparse path of at most 192 rows the solver can
also [change the elimination order](../gpu/mvmc-gpu-cuda/device/src/pfaffian/equilibrate/path.rs).
An odd permutation negates the first row and column so the combined
transformation has determinant one. Both inverse indices and that sign
must be restored before applying the original row scales.

For example, move the six sites above to `[1,2,3,4,0,5]` with
`g = 2^700`, `f = 2^500`, `h = 2^-575`. In a paired traversal the
smaller pivot can form a Schur entry of order `2^-753`. The next
division by `2^380` would erase it. Starting with the larger pivot
retains the cofactor. Check both parities and a phase on the small edges.

An independent [bridge test](../gpu/mvmc-gpu-cuda/src/pfaffian_flanked_tests.rs)
uses `A01 = A45 = 1`, `A23 = F = 2^800`, `A12 = A34 = t = 2^-275`,
`A05 = u = 2^-500` and `A14 = z`. Then
`Pf = F(1 + zu) + ut²` and `B14 = -uF/Pf`. Raising both endpoints of
the chord by 320 bits would erase the scaled inverse entry. Even at the
original scale, pivoting on the chord can lose one triangle before
skew averaging and leave half the answer. The resident solve keeps a
nonzero normal diagonal when it attains the maximum magnitude of the
remaining row. The controls include 2, its next larger binary64 neighbor
and `2^180`. Check the mathematical inverse in the standalone batch
and its negative after resident publication.

#### Cycles with an alternate path

For a large pivot flanked by two small edges, a second path can
amplify a cofactor that was lost before the triangular solve. Even
a finite factor product can then miss one of two equal contributions.
For instance, take `F = 2^800`, `t = 2^-275`, `y = 2^400` and set

```text
A01 = A14 = 1/F      A05 = A45 = y
A12 = A24 = t        A23 = F
```

Use skew symmetry and zeros elsewhere. In the Pfaffian expansion,
the two edges with value `t` share a vertex and cannot both occur.
Each perfect matching contributes `y`, so the answer is `2y`.
Forming `(1/F)/y` first would round it to zero.

The [cycle solver](../gpu/mvmc-gpu-cuda/device/src/pfaffian/equilibrate/cycle.rs)
checks every edge before applying a cofactor formula. It requires a
single exterior path and axial powers of two for the pivot and the
path edges. The two small edges and an optional chord must also meet
phase and exponent bounds. Alternating products along the path give
the Pfaffian and the signed deletion minors. The solver stores binary
exponents and quarter turns in existing scratch. For subnormal outputs
it compares against the adjacent rounding midpoint before restoring
the physical exponent. The test includes both sides of the smallest
midpoint, where even the sign of a correction can be lost.

The ordinary factorization retains its failure status. If the path
cannot be certified, its Pfaffian is subnormal or nonfinite, or an
inverse component is out of range, the existing solve handles the
plane. A BackFlow move already used its trial Pfaffian for acceptance.
The cofactor path can verify that trial and supply an inverse, but
cannot replace the trial. No additional device transfer is needed.

The 1024-thread real entry point accepts even orders of at least 128.
Use the wide reduction directly, with 32 warp slots. In the affected
combined entry, the PTX placed the inverse permutation at byte offset
`384 + 36n` in dynamic shared memory, after four real columns, warp
scratch and `n` pivot indices. The sm_86 code from ptxas 12.9.86
initialized it at `384 + 33n` instead. This overwrote part of the pivot
list at order 128 and gave a misaligned access at order 130. The same
PTX built with ptxas 12.8.93 used the expected address.

A unit chain with first five weights 8, 4, 2, 1, 1/2 has Pfaffian 8
in either orientation. The Pfaffian and success code alone cannot
detect lost writes in the final product. Check every inverse entry for
finiteness and both multiplication orders at 128 and 130, exercising
the tiled product and its untiled counterpart.

### Resident sampler refactorization (#1455)

The CUDA sampler can rebuild an invalid plane inside a thread block. On
the matrix from #1454 with `e = 512`, the first two pivots have magnitudes
near `1.5 × 2^512` and `2^512`. Their product overflows even though the
final Pfaffian `4x` and the inverse are finite. Check the ordinary and
panel implementations against the unique matching and analytic cofactors.
An exchange of rows and the corresponding columns reverses the sign.
Multiplying a row and its column by `i` rotates the Pfaffian by the same
factor and divides the corresponding inverse entries by `i`.

Keep the normal pivot order. When the product leaves the normal range,
carry binary exponents separately for the real and imaginary components
until the final multiplication. A shared exponent could erase a small
component. The factorization and log-magnitude paths keep their own
representations. In the forced matching test from #1451, if the sum of
the lower exponents is exactly 1023 and at most one axial magnitude is
not a power of two, the remaining fraction and matching phase determine
the result exactly. Check both the largest finite value and true overflow.

There is a separate range limit when publishing `invM = −A⁻¹`. A two-site
skew pivot of `2^-1023` has a finite reciprocal. Subtracting opposite
entries of magnitude `2^1023` overflows before the skew average. Halve
the operands first only when the subtraction of finite entries overflows.
Validate the whole inverse before publishing, apply the singleton rule
from #1454 using the original Slater entries, and leave masked planes
and failed inverse storage untouched. The FSZ candidate tests check the
actual projected pivot after normalization.

The two-component case from #1458 also occurs in the CUDA direct and
repair solvers. For a subnormal pivot with two nonzero components, even
the Smith denominator can lose the term that determines whether the
quotient is finite. Use the same numerator bounds and power-of-two
scaling as the host checks in #1458 below. Recover product residuals
with explicit fused operations and keep the low parts of both the
numerator and the squared norm. At the final rounding boundary, compare
the signed products with the midpoint using a short expansion. When
the solve would first round a signed reciprocal and then multiply by
an edge, evaluate the combined quotient on the affected lanes.

For a 4×4 skew tridiagonal with upper entries `z,p,1`, the unique
matching gives `Pf = z` and the inverse satisfies `B10 = 1/z` and
`B30 = p/z`. Reverse the three entries to check both sweeps. Exercise
real, imaginary and mixed numerators and adjacent binary64 inputs on
either side of overflow. Check the individual statuses and multiply
back by the pivot. The eight-epsilon relative bound covers division
and the complex product. The sampler stores the opposite inverse sign.

### Finite complex Pfaffians at the binary64 range boundary (#1381)

After a successful factorization, [C 1.5.0 `matrix.c:97`](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/mVMC/matrix.c#L85-L111)
tests the sum of the Pfaffian components. The sum can overflow even for
a well-conditioned matrix. The [standalone reproducer and native probe](https://github.com/tmisawa/Julia-mVMC/issues/145)
use a 6×6 skew tridiagonal matrix with superdiagonal `[s, s, s, s, (1+i)s]`
and `s = 2^341`. Its Pfaffian is `(1+i) 2^1023`. Both components and the
modulus fit in binary64. The native factorization returned INFO=0 and the
maximum absolute entry of the inverse residual was zero. C rejected this
case but accepted its complex conjugate. Replacing the final entry by
`2s` overflows the Pfaffian itself and must still fail.

Exclude only the erroneous rejection and the consequent missing outputs
from the C comparison. Test the analytic Pfaffian one component at a time,
and check the inverse against the identity with the sampler's stored sign.
The normal and FSZ rebuilds use the same component-wise finite check as
the C recovery branch. Pivot status, true nonfinite rejection and existing
comparison bounds stay unchanged.

### Independent Lanczos and exact physical zeros (#1167)

In C 1.5.0 `power_lanczos_independent.c:187–203,838–845`, a zero center
with a finite error radius is a numerical zero. With finite Φ, the driver
rejects that HΦ as nonfinite. [Julia-mVMC #140](https://github.com/tmisawa/Julia-mVMC/issues/140)
reproduces the failure by adding N↑ − N↓ to a two-site projector in the
one-up, one-down sector. The extra term vanishes on every configuration.

For the final independent chain on CPU and CUDA, Rust accepts a zero
physical row if all applicable signed strings reach the same destination,
every real and imaginary addition is finite and exact (zero TwoSum
residual), and both accumulated components vanish. This test uses the
Hamiltonian coefficients before multiplication by the common amplitude.
Coefficient measurements still count each original term. For balanced,
scaled and mixed in `tests/fixtures/krylov_1167`, exclude the affected C
failure and subsequent chain from direct comparison. Check the report
against the equivalent compact or clean C control, and the raw term count
against the original C coefficient pass. The near cases retain the C
failure and RNG checks. No magnitude threshold defines an exact zero.

### Subnormal complex pivot reciprocals (#1458)

For the 2×2 skew matrix with upper entry `z = x + i y`, the Pfaffian
equals `z` and the sampler stores `1/z` in the same position of
`−A⁻¹`. Take `x = 2^-1024`. The real part of the reciprocal is
`2^1024 / (1 + (y/x)^2)`. The binary64 overflow midpoint is
`2^1024 (1 − 2^-54)`. At `y = 2^-1051` the real part lies just above
that midpoint. Adding a single subnormal step `2^-1074` to `y`
moves it below the midpoint, where it rounds to the largest finite
binary64 number. Rounding the denominator first can lose that step.

The [C 1.5.0 reproducer](https://github.com/tmisawa/Julia-mVMC/issues/153)
on Linux x86_64 with GCC 13.3 and OpenBLAS 0.3.26 returned INFO=0 and
the correct Pfaffian in both cases. At the finite neighbor, a binary128
reference rounded to `(0x1.fffffffffffffp+1023, −0x1.000002p+997)`.
The first division in `ltl2inv/invert.tcc:18` returned infinity in the
real component. The triangular product then yielded NaNs, which
`matrix.c:101–111` did not reject with INFO=0. At `y = 2^-1050`
the C result agreed with the finite reference.

Exclude the erroneous inverse and its success status from C parity.
For pivots with two nonzero subnormal components, multiply both by
`2^1022` and keep the rounding residuals of the squared norm, the
numerator dot products and the two divisions before rescaling.
Test the signed inverse products
against one within eight epsilons at unit scale. Test true overflow
separately, including the real-axis control. Keep the original
factorization, Pfaffian and error conventions.

The opposite rounding error occurs in colmat 0.36.0. In units of
`2^-1074`, take `X = 1110136026483235`, `Y = 132287760220397` and
`z = X − i Y` in those units. Write `S = X² + Y²` and `M = max(X, Y)`.
The larger reciprocal component rounds to infinity exactly when
`S ≤ (M << 50) + (S >> 54)` using integer shifts. The reported
component was finite at this input. Increasing `Y` by one gives a
truly finite answer. Test both sides including the exchange of axes.

On the CPU, retain colmat's `pfaffian_inverse` and tenferro's tensor
division. For a row whose only nonzero entry is `A[i,j]`, the identity
`(A B)[i,i] = 1` fixes `B[j,i] = 1/A[i,j]`. Check this reciprocal
before accepting the inverse when both components of the pivot are
subnormal. A second neighbor removes that constraint. A rejected
colmat result leaves the original upper triangle available to the
scalar solver.

For a 4×4 skew tridiagonal matrix with upper entries `z, p, 1`, the
inverse has `B[1,0] = 1/z` and `B[3,0] = p/z`. At the finite neighbor
above, both `p = i` and `p = −i` have finite quotients. For
`p = 1 ± i d`, `d = 2^-29` and `r = y/x`, the dominant component is
`2^1024 (1 ± dr) / (1 + r²)`. The plus sign crosses the overflow
midpoint. Multiplying by the rounded reciprocal can hide this overflow,
while a rounded Smith denominator can reject the finite minus case.
The same test applies after rotation by `i`.

An integer comparison identifies the last finite numerator independently.
Write `z = (X + iY) 2^-1074`, `p = (a + ib) / D`, with integer
`X, Y, a, b` and `D > 0`. Let `N = max(|aX+bY|, |bX−aY|)`.
The largest quotient component rounds to a finite number exactly when
`N × 2^104 < D (X² + Y²) (2^54 − 1)`. With `X = 2^50`, `Y = 2^23 + 1`
and real numerator component one, the first overflowing positive
imaginary component has binary64 bits `0x3cdfffffdfe00040`. Its
immediate predecessor still gives a finite quotient. At the two
rounded candidates adjacent to the overflow midpoint, compare the
scaled products with an exact floating-point expansion. A tie rounds
to infinity.

Correct the scalar, FSZ and tenferro row quotients only for such
two-component subnormal divisors and finite numerators with maximum
absolute component in `[2^-54, 8]`. Outside that interval the quotient
is either safely below overflow or necessarily overflows in at least
one component. Preserve the original arithmetic there.

In the opposite tridiagonal sweep, a division by a pivot can precede
multiplication by the edge `p`. When that division has a signed real
or imaginary unit numerator `u` and a finite result, carry the exact
divisor `z/u` forward by one row. Use the same correction for
`p/(z/u)` as for the direct quotient. This avoids both an overflowing
`(1/z) × p` and cancellation in the small component. The regression
uses binary64 bits `(000d1425b80eb980, 00000f9bef772450)` for `z`
and `(400a284b701d7300, 3f8f37deee484854)` for `p`. The integer test
above accepts this pair and rejects the next larger imaginary numerator.
For the accepted pair, the imaginary component is
`(bX − aY) × 2^1074 / (D (X² + Y²)) ≈ −2.1405828022694762 × 10^294`.

### Amplified complex products and normal pivots (#1514)

For an order-four skew matrix with adjacent upper entries `w,p,t`,
the Pfaffian is `wt` and the inverse has `B30 = p/(wt)`. With
`w = x + iy`, `x = 2^-1022`, `p = 4` and `t = 1`, the real part
of B30 in units of 2¹⁰²⁴ is `1/(1+(y/x)²)`. At `y/x = 2^-27`
this is just above the overflow midpoint `1 - 2^-54`. Advancing
y by one binary64 value gives the largest finite answer. The same
boundary occurs at `x = 2^-340`, `p = 2^300` and `t = 2^-384`.
Looking for a subnormal divisor alone misses both examples.

A tridiagonal solve may round `1/w` first and then multiply by p.
Keep the previous signed unit numerator and pivot available. When the
right-hand side vanishes and t is an axial power of two, division of
both lanes of p by t may be exact. Verify the round trip before using
the scaled numerator. Near overflow compare the original products
and their residuals to the midpoint. A rounded reciprocal can put
the answer on either side of that boundary.

For six adjacent sites with upper entries `1,p,1,q,t`, B50 is
`pq/t`. An individual real multiplication can overflow or the
difference of two real products can lose a finite component. In
the [C reproducer](https://github.com/tmisawa/Julia-mVMC/issues/148#issuecomment-7970241088)
the Pfaffian and factorization status are correct even when both
triangles contain NaNs. Check the two components separately. For
`p = 2^520 (1+i(1+2^-52))`, `q = -2^520 (1+i(1-2^-52))` and
`t = 2^18` the expected answer is `-2^918 - i 2^1023`.
A norm relative to the dominant component would accept zero in
the real lane.

Retain the ordinary tenferro tensor steps and colmat combined inverse.
Use the upper solve when a connected complex product or reciprocal
can hide a range error in a panel. Exercise the reverse order and
a connected even tail. Check the standalone device result against
the mathematical inverse and the resident result against its negative.
A true range failure clears the standalone inverse. A failed resident
refactor must leave its previous published result intact.
