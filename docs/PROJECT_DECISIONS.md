# Project decisions

This file records owner decisions that shape implementation work in mvmc-rs. Each
entry gives the decision, the date, the reason, and how to apply it, with links to
the issues where the decision was made. AGENTS.md remains the general contributor
guide. When a decision here refines AGENTS.md, this file is the more specific
record; when AGENTS.md is updated to absorb a decision, keep the entry here for
history.

Add new decisions here, not in private notes.

## External BLAS and LAPACK (2026-12-19)

[Issue #1372](https://github.com/AtelierArith/mvmc-rs/issues/1372) tracks removal
of external BLAS and LAPACK dependencies from the Rust workspace, including
optional features and tests. This lets contributors run Rust tests with
the Rust toolchain and committed fixtures.

Cover the small-matrix and fallback Pfaffian paths, the real and complex
3×3 generalized eigenproblems in the second Lanczos step, and the independent
SR test calculations. Preserve the C numerical and failure contracts. Verify
the default build and release tests on a clean host without these libraries
and check the linked dependencies of the CLI and test binaries.

## C 1.5.0 Expert features (2026-12-12)

Resident CUDA BackFlow follows the C 1.5.0 pairing and derivative definitions
and the existing resident GPU proposal and XORWOW draw contract. Real BackFlow
uses the same complex-valued dense device kernels with fixed imaginary slots.
See the [CPU and CUDA coverage](BACKFLOW.md#cpu-and-resident-cuda-coverage).

For #805, #806 and #807, use [mVMC v1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
as the numerical and input reference for BackFlow, N-body operators and
BackFlow first-step Lanczos. This includes the three-column BackFlow
restart format for a single sample. Issue #809 extends the same authority to
all single-sample restarts, explicit restart validation, Trans and InterAll
records, OutputDir, explicit `2Sz=-1`, weighted spin updates, general-orbital
N-body terms, general-orbital BackFlow, Kondo placement, Pfaffian recovery,
positive sampling counts and greenr2k. Existing 1.4.0 and develop comparisons
retain their original references. The [coverage summary](BACKFLOW.md)
records the release differences and remaining gaps.

Issue #818 uses C 1.5.0 for the nine RBM declarations, real normal-orbital
sampling and the real RBM restrictions on Lanczos and update path 2. The
existing FSZ + RBM extension from #403 retains its independent
full-recomputation tests.

## C reference version

**Decision (2026-11-05):** the C numerical authority moves from mVMC 1.3.0
(`extern/mVMC-1.3.0`, `d73d06bd`) to mVMC 1.4.0 (`v1.4.0`, `e83aa6cb`).
Implementation is tracked in #682. The survey of the differences is in #677
(issuecomment-6648989108). The matching proposal for the Julia reference is
tmisawa/Julia-mVMC#95. tmisawa/Julia-mVMC#96 implemented it and merged on
2026-11-06; the submodule pin was then moved (see "Julia reference pin"
below).

- **Submodule:** the C reference is updated as a submodule, nested submodules
  included. `extern/mVMC-1.3.0` is replaced by `extern/mVMC-1.4.0` at `v1.4.0`.
  The nested pins follow the release, not the upstream heads:
  - `src/StdFace` 6fa4ef1f
  - `src/blis` a32257ee (branch `mvmc`)
  - `src/pfapack` ebaa11b7

  These are identical to the 1.3.0 pins.
- **Status (#682):** the submodule is now `extern/mVMC-1.4.0`. AGENTS.md, the
  docs, scripts, `c_toolbox` and code comments cite it as the authority. C
  `file:line` citations in docs and comments were remapped to 1.4.0 line
  numbers from the diff hunks between `d73d06bd` and `v1.4.0`; citations of
  lines that 1.4.0 changed were checked by hand.
- **Fixtures and artifacts:** historical fixtures, benchmark results under
  `benchmark/**/results/` and other generated evidence stay labelled 1.3.0
  (`d73d06bd`). They are records of the 1.3.0 reference, not claims about
  1.4.0. The test fixtures among them were removed or regenerated in #695 (see
  "Removing 1.3.0 and Julia CPU references" below).
- **1.4.0 contract changes adopted** (#682):
  - SR-CG aborts by default at max iterations and on the new breakdown guards
    (`NSRCGAbortOnFail`, `NSRCGFallback`).
  - `NSRCG=2` means DiagScale-preconditioned CG, with `RescaleSmat` and
    preconditioner fallback.
  - SR-CG rejects a negative `DSROptStepDt`.
  - The `zqp_SRinfo.dat` CG row uses the format `%5d %d`.
  - The Jastrow reader is stricter.
  - `rsbOld = rbOld + t*Nsite` on every two-electron update; the PhysCal timer
    report has the `addPhysTwist` line; #1110 subsequently added `reweight 1`.
  - Deviations: an SR-CG step with no active parameter stays a no-op (1.4.0
    aborts and reads `r[0]` out of bounds). The resident GPU CG ports plain and
    DiagScale CG, the fallback and `RescaleSmat` with the abort policy for real
    Opt (#694); complex and FSZ Opt stay direct SR. Details:
    `docs/NUMERICAL_COMPARISONS.md`.
- **Out of scope for #682:** the new 1.4.0 features (reweight, twist, spin
  Jastrow, t-J, `NExUpdatePath=6`, backflow) are tracked separately under the
  C-only features policy below.

## Second C reference for the first Lanczos step (2026-11-25)

**Decision (2026-11-25, #743):** upstream mVMC `develop` at
`98478590cc5d28778d4f5698096d2910012143cf` (the merge of
issp-center-dev/mVMC#162) is added as a second C reference,
`extern/mVMC-develop`. The external square-lattice Hubbard benchmark measures
its first Lanczos step with this commit on CPU, and the planned GPU first
Lanczos step is compared against it.

- **Authority:** mVMC 1.4.0 (`extern/mVMC-1.4.0`) stays the C numerical
  authority. Rust keeps the 1.4.0 formulas and operation order of the
  first-Lanczos measurement. `extern/mVMC-develop` is the reference only for
  the three behaviours below. Other `develop` changes (power Lanczos, guide
  sampling, BackFlow, the real-sampler RBM of issp-center-dev/mVMC#147, grand canonical) are not
  adopted.
- **Nested pins:** `src/StdFace` `6fa4ef1f`, `src/blis` `a32257ee` and
  `src/pfapack` `ebaa11b7`, the same as 1.4.0.
- **Adopted behaviours:**
  - A. Selective sampler repair (issp-center-dev/mVMC#162): after an accepted hop or exchange,
    rebuild the projection components whose normalized Pfaffian grew by more
    than 1000, with C's log-space acceptance and invalid-current recovery.
    Automatic only on C's supported path (`NVMCCalMode=1`, `NLanczosMode=1`,
    real normal orbitals, `NSplitSize=1`, `NExUpdatePath=1`, no BackFlow, RBM
    or guide). `MVMC_SAMPLER_REPAIR` and `MVMC_SAMPLER_DRIFT_LOG` are read on
    rank 0 of the definition group (C `comm_parent`), not of the world.
  - B. Support audit (issp-center-dev/mVMC#136): for every `NLanczosMode > 0` run, compare
    `M02` with `M11` from per-sample anchors and block errors and write
    `zvo_ls_support_NNN.dat`. `NLanczosSupportMode=0`, the default when the
    key is absent, stops before the Lanczos solve on any result other than
    pass; `1` warns and continues.
  - C. The original develop alpha check (`50b01ea7`) stopped on a negative
    discriminant or a small norm. The C 1.5.0 decision below supersedes it.
- **Default (owner decision):** B and C apply by default, as in `develop`,
  also when `modpara.def` has no `NLanczosSupportMode` line. 1.4.0 results that
  B or C now stop (for example nodal inputs) are no longer produced silently.
  Tests that encode the 1.4.0 behaviour are updated case by case, not by
  excluding the new output.
- **Input keys:** `NLanczosStep` (1 only), `NLanczosEstimatorMode` (0 only),
  `DLanczosGuideEps` (0 only) and `NLanczosSupportMode` (0 or 1) are accepted.
  Other values are rejected before sampling. Unknown keys stay an error.
- **Scope:** A changes only the real normal sampler. B and C apply to every
  first-Lanczos measurement Rust accepts (real and complex, modes 1 and 2).
  The `NLanczosMode=2` Green-function formulas are unchanged.

## First-step Lanczos coefficients in C 1.5.0 (#1151)

Use the [release solver](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/mVMC/physcal_lanczos.c#L278-L333)
for ordinary real and complex first-step measurements on CPU and CUDA.
Strict support failure stops before the solve. In experimental mode a
support warning still permits the solve. In either mode any solver error
stops output after the diagnostic and leaves the estimate and moment
files empty. The rank threshold uses the number of valid support rows
across chains in a bin, independent of the sum of guide weights or the
effective sample size. A zero mean is allowed. Both candidate norms must
be finite, positive and at least `1e-12 * abs(H1)`. Equal energies select
the plus solution. Only the selected variance must be finite.

The GPU already returns the moments and support data for reporting.
Both paths share the scalar C-order formula, with no additional transfers
or tensor decomposition. See the [C cases](../tests/fixtures/krylov_1151/README.md).
The second step and stabilized estimators have separate solvers.

## Julia reference pin

**Decision (2026-11-06, #725):** `extern/Julia-mVMC` moves from `7314015` to
upstream `main` `6d73c18759a56d899214bdead74ed331a467516f`. That commit merged
tmisawa/Julia-mVMC#96 (`julia-patch`, closes tmisawa/Julia-mVMC#95), which
moved Julia's C reference to mVMC 1.4.0.

- **Lock:** `Manifest-v1.13.toml` is byte-identical between the two pins, so
  the recorded fixture hashes stay valid.
- **CPU:** PR #96 changes only the CPU side: the SR-CG statuses, abort and
  fallback, DiagScale and `RescaleSmat`; the strict Jastrow reader; the real
  two-electron update reading `rbOld`; the PhysCal timer's `addPhysTwist`
  line; and the regenerated C 1.4.0 integration references. Its regenerated
  `test/integration/reference` files are byte-identical to the 37 files they
  share with `tests/fixtures/c_integration_reference/`. The two sets were
  generated independently from C 1.4.0. The inputs that Rust tests read from
  the submodule are unchanged. The only changed input,
  `heisenberg_chain_real_nsrcg/inputs/modpara.def`, gained the line
  `NSRCGAbortOnFail 0`, and no Rust test reads that file.
- **GPU:** the diff from `7314015` to `6d73c187` over
  `MVMCOptimizers.jl/ext/`, `MVMCOptimizers.jl/src/gpu.jl` and
  `benchmark/cuda/` changes one comment in `ext/cuda_slater_assembly.jl`,
  which now cites the C source as 1.4.0. No GPU kernel, RNG or runner code
  changed. The resident GPU fixtures therefore keep their recorded identifiers
  (`7314015` and the per-fixture revisions) and remain the accepted GPU
  reference. They were not regenerated at `6d73c187`. The shared entry check
  `validate_supported_modpara` (called from `validate_cuda_data`) now follows
  the C 1.4.0 rules:
  - it accepts `NSRCG≥2` and `useDiagScale`, and accepts `RescaleSmat` with
    `NSRCG=1`;
  - after #1110 it accepts ordinary reweighting and still rejects `NSRCG≠0` combined with `DSROptStepDt<0`;
  - Julia GPU Opt still requires `NSRCG=0` (`ext/cuda_runners.jl:27-28`).
- **Historical identifiers:** fixtures, benchmark results and survey records
  that cite `7314015` keep that citation. Moving the pin does not regenerate or
  reverify them.

## Removing 1.3.0 and Julia CPU references

**Decision (owner, 2026-11-05):** once the move to mVMC 1.4.0 is complete
(#682), C 1.4.0 is the only CPU reference. The 1.3.0-era data may be deleted.
Tracked in #695.

- **Remove:**
  - C 1.3.0 references: native `vmc.out` runs and probes generated from
    `d73d06bd`, and 1.3.0-only goldens.
  - The helpers that map 1.4.0 output back to those references
    (`as_historical_cg_srinfo`, `c14_cg_breakdown`, and the
    `NSRCGAbortOnFail 0` settings that exist only to continue 1.3.0 CG
    trajectories).
  - Historical Julia CPU fixtures and goldens. Tests that compare Rust CPU
    with Julia CPU output are deleted or re-pointed to C 1.4.0 references.
- **Keep:**
  - The Julia GPU fixtures (generated at Julia pin `7314015`, XORWOW
    contract). They are the accepted resident GPU reference (AGENTS.md), not
    1.3.0 data. They stay valid after the submodule moved to `6d73c187`
    (see "Julia reference pin" below).
  - Input files that other tests or the GPU tests still read.
- **Replace** a reference a test still needs with a C 1.4.0-generated one with
  recorded provenance. Never use a Rust-generated expectation.
- **Status (#695, done):** the Julia CPU and 1.3.0 references were removed in
  #702, #704 and #710; the references tests still need were regenerated from
  C 1.4.0 or rerun with unchanged data in #703, #705 and #706. No test reads a
  C 1.3.0 or Julia CPU output. `tests/fixtures/C_REFERENCE_PROVENANCE.md` still
  lists historical records kept on purpose: dated benchmark results,
  investigation notes and tools that pin `d73d06bd` by design.
- **Opt-in ctest gates (#689, 2026-11-06):** the prefix gate
  (`MVMC_RS_CTEST_PREFIX_MODELS`), the 20-step ctest gate (`MVMC_RS_CTEST_MODELS`)
  and the 20-step phase5 gate (`MVMC_RS_PHASE5_20STEP`) are retired with their
  Julia/1.3.0 fixtures (#702); they are not regenerated, because their references
  were Julia CPU trajectories. The upstream-rule gate
  (`MVMC_RS_CTEST_UPSTREAM_MODELS`, C-shipped references, byte-identical in 1.4.0)
  is the only long ctest gate; it passes for all 13 models on main
  (`docs/ISSUE180_UPSTREAM_CTEST_RULE.md`).
- **Retired evidence tooling (#718, 2026-11-06):** the #182/#183 threaded gate
  planner (`scripts/thread_gate_plan_183.py`, its test and
  `docs/THREAD_GATE_PLAN_183.md`) and the #184 matrix generator
  (`scripts/build_issue184_complete_matrix.py`) are deleted. They planned or cited
  tests and fixtures removed in #695, their issues (#182-#185) are closed, and no
  current gate uses them. Dated records they produced stay as history and are not
  regenerated; `scripts/verify_threaded_issue182.sh` remains for the existing
  `threaded_issue182.rs` gate.

## Clear C defects are not reproduced

**Decision (2026-10-05, reaffirmed 2026-11-05):** when C has an evident defect,
Rust keeps the mathematically correct behaviour instead of reproducing the bug.
C stays authoritative for operation order, input contracts and numerical
results everywhere else.

To apply it:

1. Document the defect: the C `file:line` and the evidence.
2. Exclude the affected entries from C comparisons, and record the reason in
   `docs/NUMERICAL_COMPARISONS.md` and the compatibility manual
   (`docs/manual/11-compatibility.md` and `ja/`).
3. Report the defect in English on the Julia-mVMC tracker (tmisawa/Julia-mVMC),
   and cross-link it from the mvmc-rs issue.
   As of 2026-12-15, include a tested, self-contained minimal working example
   in each report. Give the C revision, build and runtime requirements, a
   command that generates all inputs and runs the example, and the expected
   and observed results. Include a control case when practical.
4. If it is not obvious that the behaviour is a bug, ask the owner first.

Recorded instances:

| C defect | mvmc-rs | Upstream report | Rust behaviour |
|---|---|---|---|
| C 1.5.0 rejects an invertible matrix when the full skew update produces an entry outside binary64 range (`dsktf2.f:249`, `matrix.c:68–70`) | #1451 | [Julia-mVMC#150](https://github.com/tmisawa/Julia-mVMC/issues/150) | Use reversible binary diagonal scaling for exceptional planes. Restore the Pfaffian and inverse before publication and retain the caller's sign and pivot status conventions. See the [analytical example](NUMERICAL_COMPARISONS.md#growth-in-a-full-skew-update-1451). |
| C 1.5.0 can publish a finite Pfaffian when the exact forced product is 2^1024 (`matrix.c:72–74,94–98`) | #1451 | [Julia-mVMC#151](https://github.com/tmisawa/Julia-mVMC/issues/151) | Reject provable overflow of a unique matching. Keep representable neighbors eligible and preserve ordinary factorization order. |
| C 1.5.0 can return unequal inverse triangles at a structural zero and amplify roundoff in a single-product residual (`matrix.c:75–77,101–102`) | #1454 | [Julia-mVMC#152](https://github.com/tmisawa/Julia-mVMC/issues/152) | Preserve [zeros implied by rows with a single partner](NUMERICAL_COMPARISONS.md#inverse-entries-forced-to-zero-1454) on a finite solve, including direct solves below the overflow boundary. |
| C 1.5.0 three-move Pfaffian updates can produce NaN when a finite pivot has an overflowing reciprocal (`dsktf2.f:249`, `zsktf2.f:250`) | #1438 | [Julia-mVMC#147](https://github.com/tmisawa/Julia-mVMC/issues/147) | Divide the pivot column directly in that case, use its bounded ratios in the skew update and verify the inverse when requested. |
| C 1.5.0 can return success with a nonfinite inverse after an intermediate product overflows in the skew-tridiagonal solve (`ltl2inv/invert.tcc:21,27`) | #1444 | [Julia-mVMC#148](https://github.com/tmisawa/Julia-mVMC/issues/148) | Preserve ordinary operation order. Recover representable quotients after intermediate overflow and reject any remaining nonfinite inverse before publication. |
| C 1.5.0 can return success and a NaN inverse after rounding a finite complex reciprocal to infinity (`ltl2inv/invert.tcc:18,24`, `matrix.c:101–111`) | #1458 | [Julia-mVMC#153](https://github.com/tmisawa/Julia-mVMC/issues/153) | For [subnormal complex pivots](NUMERICAL_COMPARISONS.md#subnormal-complex-pivot-reciprocals-1458), retain the low part of the scaled squared norm and correct the reciprocal before rescaling. A true overflow still fails. |
| C 1.5.0 can lose a finite Pfaffian when an intermediate product underflows or overflows | #1462 | [Julia-mVMC#154](https://github.com/tmisawa/Julia-mVMC/issues/154) | Carry exceptional [pivot-product exponents](NUMERICAL_COMPARISONS.md#intermediate-pfaffian-products-1462) until the final product, preserving sign, phase and ordinary multiplication order. |
| C 1.5.0 can return a finite skew inverse with a rounded or missing component | #1467 | [Julia-mVMC#155](https://github.com/tmisawa/Julia-mVMC/issues/155), [Julia-mVMC#156](https://github.com/tmisawa/Julia-mVMC/issues/156) | Preserve [small inverse components](NUMERICAL_COMPARISONS.md#small-inverse-components-in-a-skew-solve-1467) through exceptional rank-two updates and tridiagonal solves. Check both inverse triangles against independent cofactors. |
| C 1.5.0 rejects a finite complex Pfaffian when the sum of its components overflows (`matrix.c:97`, INFO=0) | #1381 | [Julia-mVMC#145](https://github.com/tmisawa/Julia-mVMC/issues/145) | Check each component, as in C's recovery path. Both components and the modulus can be finite even when their sum overflows. |
| C 1.5.0 `calHCACA1` uses pre-move RBM counters in the moved Hamiltonian (`lslocgrn.c:736`) | #1039 | [Julia-mVMC#132](https://github.com/tmisawa/Julia-mVMC/issues/132) | Use the moved fields, consistent with `calHCA1` and full endpoint sums. |
| C 1.5.0 `RBMDiff` uses an unset index when the charge hidden bias is omitted (`rbm.c:343–377`) | #1045 | [Julia-mVMC#134](https://github.com/tmisawa/Julia-mVMC/issues/134) | CPU and GPU accumulate only defined terms. |
| Full `SKTRF` INFO flags an even-index tridiagonal separator although the skew matrix is invertible; `matrix.c:264-265` treats it as a failed plane | #731 (default faer size dispatch) | [Julia-mVMC#98](https://github.com/tmisawa/Julia-mVMC/issues/98) | C 1.5.0 fixed this. #809 checks paired pivots in real and complex normal and FSZ paths, including batched real calculations. Singular inputs still fail. |
| Real-mode `calculateOptTransDiff` writes through a complex pointer, dropping derivative 1 (`vmccal.c`) | #370 | Julia-mVMC#55 | correct real-mode slots |
| C 1.4.0 `-b` varbin writes only the first `NPara` doubles | #347, #1235 | — | C 1.5.0 fixed this. CPU and indexed GPU PhysCal write all complex parameters with the native C header. |
| Real-mode samplers and Hamiltonian omit the RBM factor; `RBMDiff` reads an unfilled `RBMCnt` (`vmcmake_real.c`, `calham_real.c`, `vmccal.c:120,214`) | #669, PR #671 | Julia-mVMC#59 | RBM factor in sampling and every Green kernel, following the complex path |
| `GetInfoOptTrans` writes `OptFlag[NProj + NOrbitalIdx + i]`: undoubled index, no RBM offset (`readdef.c:1327-1328, 2814`), so OptTrans weights are never optimized | #676 (replaces the #100 emulation) | Julia-mVMC#94 | OptTrans real components optimized; no stray flags |
| ComplexUHF 1.3.0 ignores `ReadDefFileError` on short definition files (fixed upstream in 1.4.0 #81, which Rust follows; no longer a deviation under 1.4.0) | #680 | — | error before running |
| `getUpdateType` returns `NONE` for `NExUpdatePath` outside the defined paths, so the sampler never moves (C 1.5.0 `vmcmake.c:908–944`) | #681 | [Julia-mVMC#133](https://github.com/tmisawa/Julia-mVMC/issues/133) | values other than 0-6 rejected before any output. CPU paths 4-6 use C 1.5.0 sector projection for ordinary and first-step Lanczos measurements (#809) |
| C 1.5.0 `SyncModifiedParameter` loses finite Slater or OptTrans amplitudes when the magnitude or normalization factor overflows (`parameter.c:223–246`) | #1392 | [Julia-mVMC#146](https://github.com/tmisawa/Julia-mVMC/issues/146) | Rescale the affected finite block before normalization. Keep the grand-canonical Slater bypass and normalize OptTrans independently. |

Other C defects reported upstream are Julia-mVMC#56 (NSRCG≥2 with NStore=0
undefined behaviour), #57 (Ne=0 admitted), and #58–#63.

The two OptTrans/RBM defects are still present in 1.4.0 master. 1.4.0 rejects
real-parameter RBM; Rust deliberately keeps the correct factor instead.

## C-only features

**Decision (2026-10-05):** C features that Julia lacks are in scope. They are
tracked as issues (umbrella #185) and implemented following C exactly; there is
no need to wait for Julia. Examples: `useDiagScale`, `RescaleSmat`, `NSRCG≥2`,
BackFlow. For these, C is both the feature reference and the numerical
reference.

## Correctness and performance

**Decision (2026-10-06, updated 2026-11):** numerical correctness on CPU and GPU
comes first and is never traded for speed. Performance work is active again;
the owner asks for speedups where gaps against C or Julia are visible, for
example the single-thread L128 gap (#649).

To apply it:

- Validate every performance change with full-state RNG and output checks
  (`cpu_scaling_contract_586`) and the existing bounds.
- When a correctness bug and a performance task are both pending, fix the bug
  first.

## Bit identity with C mVMC (2026-12-10, #753)

**Decision:** bit identity of computed floating-point results with C mVMC is not a
production requirement. It is checked at test time, against C 1.4.0 references,
with explicit tolerances justified as in `docs/NUMERICAL_COMPARISONS.md`.

To apply it:

- The RNG contract does not change: initialization, state, draw order and draw
  count stay exact on identical control paths, and tests check them exactly.
- A backend may reorder floating-point operations (for example a tensor
  contraction instead of C's sequential sum) when its tests against the C
  references pass with justified tolerances. A tolerance still must not hide an
  algorithm or RNG defect; locate the first divergence before choosing it.
- A stage's default may move from the C-order implementation to tenferro once
  (1) its tests against C pass with such tolerances, (2) it covers every input
  the default must accept, without a hard `Unsupported` error, and (3) it is not
  slower than C order on the recorded benchmark host. The C-order implementation
  then stays as the test reference. **Superseded** by "tenferro stages are the
  production implementation" below (#775): the owner switched without waiting for
  these conditions.
- Status on 2026-12-10 before #775 (single thread, see
  `benchmark/tenferro_sr_direct/README.md`). SR was switched by #775; this list
  records the state that led to it:
  - SR (`MVMC_RS_SR_BACKEND`): Gram 0.8-1.1x, Cholesky faster, S,g assembly
    equal, CG matvec 1.04-1.27x C order. Not switched: the CG product is still
    slower (tensor4all/tenferro-rs#3039).
    - Re-checked after #771 (upper AVX state cleared). End to end, `Opt` with
      `MVMC_RS_SR_BACKEND=tenferro` takes the same time as C order: L32 Hubbard
      chain, 50 steps, 1.67-1.68 s against 1.69-1.70 s; L64 8.1-8.3 s against
      7.9-8.5 s; single thread, 2 interleaved repetitions. Condition (3) is
      therefore met on these inputs.
    - Conditions (1) and (2) are not met. The workspace suite with
      `MVMC_RS_SR_BACKEND=tenferro` (`main` `34f21ddf`) has 9 failures of 1536:
      - Five failure-path tests expect C's LAPACK `info` from a failed
        factorization: `Some(0)`, `Some(1)` or `Some(2)` (`sr.rs` tests,
        `mpi_issue178_sr_failure`, `sr_observer`). The tenferro Cholesky solve
        reports a failure without the index.
      - `sr::cg::cg_fixed_input_matches_c_through_residual_refresh` exceeds its
        bound: the complex DiagScale case, CG limit 1, component 31, has abs
        error 2.6e-12 and relative error 2.4e-13, against 1.4e-13. The bound was
        set for C-order summation, so changing it needs its own justification.
      - Three tests pin C order as the production operator by design
        (`stage_backend_437`, `sr_step_447`, `threaded_issue182`). They would
        change with a switch.
  - Measurement (`MVMC_RS_MEASURE_BACKEND`): supports real, non-FSZ inputs only,
    so it fails condition (2). Not switched.
  - Measurement Pfaffian (`MVMC_RS_MEASURE_PF_BACKEND`): runs the C-order PfaPack
    kernel; the per-sample `calc-m-all` default is faster. Not switched.

## tenferro stages are the production implementation (2026-12-10, #775)

**Decision (owner):** remove the double implementations. Where a stage has a tenferro
implementation, that implementation is the single production implementation. The C-based
(C-order) implementation moves into test code as a reference implementation. Backward
compatibility of Rust APIs and of the `MVMC_RS_*_BACKEND` switches is not kept. This
supersedes the three switch conditions of the previous section; the C 1.4.0 fixtures stay
the numerical authority, with justified tolerances and an exact RNG contract.

To apply it:

- **Order:** SR first, then the measurement Pfaffian stage, then the measurement stage.
- **Inputs:** a stage switches only when its tenferro implementation covers every input C
  accepts. "No backward compatibility" covers Rust APIs, not C's input contract. Until
  then the C-order code stays in production for the inputs tenferro rejects, and the
  report says so; a hard `Unsupported` error is never the answer for a valid input.
- **References:** the relocated C-order code is a secondary reference. Acceptance is the
  C-fixture tests passing through the tenferro stage.
- **Kernels that stay:** `calculate_local_energy*`, the `green_func*` kernels (Green
  measurement, Lanczos, FSZ), the sampler and PfaPack in the sampler. They have no tenferro
  counterpart and are not duplicates.

Status:

- **SR (#775): switched.**
  - `TenferroSr` is the only production SR and `MVMC_RS_SR_BACKEND` is removed.
  - `COrderSr` is in `crates/mvmc-core/tests/support/c_order_sr.rs`.
  - The failure path reports LAPACK's INFO, and the CG DiagScale bound is justified per
    component (see `docs/design/tenferro-migration.md`).
  - The tenferro engine is always serial. This reverses the #767 default (all CPUs divided
    among the node-local ranks) and keeps SR on one thread, as the C-order BLAS calls were
    (`serial_blas`); inner CPU threading stays on Rayon. The thread-team settings
    (`MVMC_RS_TENFERRO_THREADS`, `_WORKER_BUDGET`, `_SPIN_POLLS`, `_TEAM_LIFETIME`) and the
    shared-team probe (`MVMC_EXPERIMENT_SHARED_CPU_TEAM`) were removed.
  - Opt timings on a 32-thread host are in `docs/manual/12-accelerated-backends.md`
    section 12.4. At width 1 the runs are within 1.2% of C-order SR, except L64 CG,
    which is 2% slower. At width 32 the held team slowed sampling by up to 5%.
- **Batched Pfaffian backends (#779): reduced to the reference and the tensor-native form.**
  `mvmc-gpu` keeps `CpuPfapack` (the oracle of the CUDA kernel in `gpu/mvmc-gpu-cuda`) and
  `TenferroNative`. The rayon copy of the pfapack loop, `TenferroExtension`, the
  external-engine hook (`BatchedEngine`, `Backend::Engine`), the `BatchedStages` adapter and
  `mvmc_core::tenferro_pfaffian::PfaffianInverseOp` had no consumer and were removed. Since
  then mvmc-core has no batched complex PfaPack sequence: `TenferroPfaffian` is real-only, and
  the complex per-plane sequence lives in `crates/mvmc-gpu/src/scalar.rs` (and in
  `tenferro_pfaffian.rs` before commit `9e046f3f`).
- **Measurement (#778): switched.** `TenferroMeasurement` is the only production measurement
  and `MVMC_RS_MEASURE_BACKEND` is removed. It covers every input: tensor contractions for the
  real, non-FSZ `CalH1` transfer energy and Slater fold; the C-order kernels inside the stage
  for two-body terms and for complex, FSZ, RBM and indirect-projection inputs, which have no
  tenferro operation. Each measurement owns its stage, so concurrent walkers do not
  serialize on the shared backend.
  - Cost, measured before the switch (L32 Hubbard chain, single thread, 5 interleaved
    repetitions): PhysCal 1.10x and Opt 1.08x the inline C-order measurement. The gap is
    the tensor `CalH1` section (tensor4all/tenferro-rs#3039).
  - `calculate_local_energy*` stays in production: Lanczos and the stage's own C-order path
    use it.
- **Measurement Pfaffian (#785): one dispatch.** Real, non-FSZ samples without
  BackFlow use `batched_pfaffian::pfaffian_inverse_in_place`. Complex and FSZ
  samples without BackFlow use per-sample Pfaffians. BackFlow rebuilds its
  configuration-dependent pairing and factors it for each sample.
  `MVMC_RS_MEASURE_PF_BACKEND` was removed in #786. The batched PfaPack
  stage took 0.99x / 1.01x / 0.98x the per-sample time at 1 / 4 / 8 threads
  on L32 PhysCal.

The single-thread comparisons for the three switches are recorded in
[#776 (SR)](https://github.com/AtelierArith/mvmc-rs/pull/776),
[#786 (measurement Pfaffian)](https://github.com/AtelierArith/mvmc-rs/pull/786),
and [#784 (measurement)](https://github.com/AtelierArith/mvmc-rs/pull/784).

## One concrete implementation per stage (2026-12-10, #787)

**Decision (owner):** remove technical debt, double implementations and over-engineering; keep
the tenferro implementations; ignore backward compatibility.

Removed from `mvmc-core`:

- the stage layer (`stage_backend`: a trait per stage, `Unsupported*`, the composed object and
  `acquire`). Production calls `sr::tenferro::TenferroSr`, `TenferroMeasurement` and
  `batched_pfaffian::pfaffian_inverse_in_place` directly;
- `accel_validation`, the replay and benchmark harness for replaceable backends. The C-order
  references are in test support only, as #775 decided;
- `multichain`, the in-process walker runner without a CLI entry point. Its reducer is
  `tests/support/thread_reducer.rs`, for the C comparisons of `multiwalker_sr_435`. MPI is the
  production way to run several walkers.

Removed elsewhere:

- `pfapack` `simd-backend` (and `pulp`): an opt-in complex rank-2 update that no production build
  enabled and that its own comment described as slower at mVMC sizes;
- the headerless Julia-style parsers (`parse_*_def`, `parse_*_content` for Coulomb, Exchange,
  Hund, LocSpin, PairHop and Trans). The C-definition readers are the only parsers of those files.
  Their removal and that of `parallel_scalar` retire the #184 audit rows that cite
  `issue184_literal_hamiltonian_parsers`, `issue330_parsing_context` or
  `issue184_parallel_scalar_contracts`;
- `parallel_scalar`, `parameter_diagnostics` and other functions without a production caller;
- the uncompiled `gpu/tenferro-ext/upstream/` sources, and developer scripts that compared with
  Julia CPU outputs.

Kept, because tenferro has no counterpart or the pair has distinct roles:

- `calculate_local_energy*`, `green_func*`, the sampler and `calc_m_all_*`;
- PfaPack (scalar and BLAS) and the faer size dispatch (colmat-rs#389);
- `mvmc-gpu` `CpuPfapack` and `TenferroNative` (#779);
- dated benchmark records.

## CPU threading: Rayon only

**Decision (2026-10-07, #479 / PR #484):** inner CPU threading stays on Rayon.
A custom OpenMP-style spin pool that was 2.8x faster on L64 was rejected in
favour of optimizing within Rayon.

To apply it:

- Use fewer `install` calls, hoisted scopes, `broadcast`/`scope` and fixed
  chunking.
- Reject custom thread pools in review.
- Document any remaining gap against C OpenMP instead of leaving Rayon.

## GPU direction

**Resident paths (2026-10-13; legacy removed 2026-11-04):**

- GPU work goes through the resident Opt and PhysCal APIs, under the Julia GPU
  numerical and RNG contract (XORWOW). See the GPU policy in AGENTS.md and
  `docs/design/gpu-resident-*.md`.
- The legacy C-order/SFMT GPU StageBackend route
  (`MVMC_RS_*_BACKEND=cuda`, `CudaSamplerStages`, `ResidentCudaSr`) was
  unmaintained and was removed in #643. Backward compatibility was ignored.
  Do not propose extending that route.
- Model families are added to the resident paths one milestone at a time
  (#572). The support matrix is `docs/design/gpu-resident-model-support.md`.

**tenferro (2026-10-06, #417):**

- Prefer tenferro-rs tensors and einsum behind a backend abstraction for
  tensor-shaped code: the SR S-matrix, batched O and energies, Green
  contractions, batched Pfaffian/inverse.
- The scalar C-order CPU path stays the parity reference.
- File upstream tenferro requests only case by case, with owner approval.
  Otherwise prefer in-repo kernels.

The [0.15 audit](design/tenferro-015.md) records the 2026-12-19 request
to prefer equivalent upstream APIs across CPU and CUDA (#1376). The
[0.17 audit](design/tenferro-017.md) records the update to tenferro 0.17.0
and colmat 0.37.0. Use a single tenferro release for the workspace, CUDA
adapter and active Pfaffian benchmark. Preserve the reference generators,
operation order and device ownership when selecting an API.

## Rust on the GPU (2026-12-22, #1463)

The owner requires Rust for mvmc-rs application code, including sampler,
optimization, measurement and linear algebra kernels executed on a GPU.
CUDA C++ remains useful for independent experiments and measurements.
Keep that code out of builds, tests and runtime kernel generation.

Build the [device crate](../gpu/mvmc-gpu-cuda/README.md) with Rust's
NVPTX backend. The optional host workspace uses stable Rust and tenferro
0.17.0 for tensor storage, contractions, device selection, sessions and
stream ownership. The driver accepts Rust PTX on that stream through the
adapter in `gpu/tenferro-ext`. The public tenferro module interface
compiles source with NVRTC and has no entry for an existing PTX program.
Use the public interface when it supports that operation. Runtime
dependencies such as MPI, the device driver, cuRAND and the math libraries
used by tenferro remain external providers.

## Pfaffian backend direction (2026-11-11)

The owner requests adopting tensor4all/faer's accelerated Pfaffian calculation
on CPU and corresponding GPU implementation work, based on
[the Pfaffian benchmark](https://github.com/AtelierArith/pfaffian-benchmark/blob/main/BENCHMARKS.md).
Track the complete change in #731, including actual sampler Pfaffian/inverse
rebuilds, resident GPU fallback paths, numerical/RNG validation and matched
performance evidence. Standalone-Pfaffian gains do not establish rebuild or E2E
gains. The owner authorizes creating the PR and merging to `main` after the
performance and correctness gates pass. The implementation investigation is
recorded in `docs/design/faer-pfaffian-migration.md`.

The original implementation used the public `AtelierArith/faer` fork pinned at
`a3dd7b450e81df16065ebf51788414d87bb44171` for a shared Pfaffian/inverse API,
based on tensor4all/faer `14462105`. CPU default dispatch selects real n>=128
and complex n>=64; small matrices and numerical failures retain C-order
execution. CUDA ports the panel organization while retaining the established
faster large-real path. The matched CPU/GPU results and unchanged RNG/transfer
contracts are recorded in `benchmark/pfaffian_faer/README.md`. As of #1048 (2026-12-15),
the CPU provider is the published `colmat` 0.36.0. It supplies the shared
Pfaffian and inverse operation requested in tensor4all/colmat-rs#389. tenferro
0.15 uses this library but exposes no Pfaffian tensor operation. The CPU
adapter calls colmat directly and preserves the existing dispatch thresholds,
sign conventions and C-order error recovery. The [0.17 update](design/tenferro-017.md)
moves the workspace to tenferro 0.17.0 and colmat 0.37.0; the Pfaffian module
is unchanged and the same dispatch thresholds and error recovery remain.

## Resident GPU exchange updates (2026-11-21, #739)

- Exchanges without local spins follow C's two-electron rank-two ratio and
  inverse update (`CalculateNewPfMTwo2_real`, `UpdateMAllTwo_real`) from the
  stored inverse. The full-Pfaffian proposal and refactor remain the recovery
  path for an invalid or singular plane.
- Local-spin models keep the Julia GPU contract (full-Pfaffian exchange
  proposal and a refactor on accept) so the accepted Julia GPU supplied-tape
  fixtures stay exact. The issue explicitly permits the from-scratch path for
  local spins.
- Pending delayed hop updates are flushed before an exchange ratio, so the
  ratio starts from the stored inverse. Periodic refactors and per-plane
  recovery are unchanged.
- The matched RTX 3060 measurement is in `benchmark/gpu_issue739/report.md`:
  the exchange sweep goes from 72x to 1.4x the hop sweep at `n = 256`.

## Development hosts

- **Local GPU host:** 2x NVIDIA GeForce RTX 3060 (sm_86, 12 GB, FP64 about 1/64
  of FP32).
  - The host has only `libcuda.so`, with no CUDA toolkit; build CUDA code in
    Docker with the `nvidia` runtime.
  - Recent resident work used the CUDA 12.9 dev-container image `b129bd583bbe`.
    The default image in `scripts/run_cuda_gate.sh`
    (`tenferro-benchmark-cuda:full-verify-20260822`) is no longer present on
    this host.
  - Check `nvidia-smi` before concluding that no GPU is available.
- **A100:** the owner can run an NVIDIA A100 (strong FP64) on a separate
  server that is not reachable from the development host. Deliver portable
  benchmark scripts (#450) and ask the owner for the result archives. Claims
  about A100 performance need A100 measurements.

## Workflow

- **Merges (2026-10-05):** the owner delegates marking PRs ready and merging
  them, after a review of the diff and green CI on the exact head. Never merge
  with failing tests (AGENTS.md).
- **Backward compatibility (2026-11-04):** it may be ignored, and technical debt
  should be removed actively, including obsolete compatibility paths and dead
  vendored code.

## Timer environment variables (2026-12-12, #793)

Rust uses `MVMC_C_TIMER` as the timer switch. The four diagnostic switches
also enable timing and select their detail reports. The deprecated Julia
compatibility alias `MVMC_TIMER` has been removed from Opt and PhysCal.

## Second Lanczos step and near-zero guide (#809)

Use mVMC 1.5.0 fbe4d1da as the numerical reference for these two independent PhysCal modes. Keep the one-step estimator as the default. The second step evaluates third powers even across singular intermediate components and solves the shifted generalized eigenproblem. A failed strict support audit stops the run. Diagnostic output in warning mode can be biased. See [the four C cases](../tests/fixtures/lanczos2_809/README.md) and [the near-zero guide](../tests/fixtures/guide_809/README.md).

## Grand-canonical CPU sampling (#811)

Follow mVMC 1.5.0 fbe4d1da for the even-parity chain, ordered pair operators, and absolute orbital scale. Scaling the pair function changes relative sector weights. Preserve electron-slot order for the Markov chain and use a sorted Fock basis for operator signs in measurements. Keep the C filename `zvo_gc.dat` inside the selected output directory so independent runs in a shared working directory stay separate.

### Stabilized power Lanczos (C 1.5.0, #809)

The first-step develop restrictions above are historical. C fbe4d1da governs
the new estimator, including the domain-separated SplitMix64 streams,
positive pilot guide, overlap cutoff, block jackknife and final-chain energy.
The ordinary SFMT sampler remains separate. The independent operator uses
the basis Psi and H-prime Psi and measures the physical H. The optional
gc-refinement feature uses Rust rational arithmetic and bounds for the
exponential in place of C's MPFR dependency. See [the release comparison](BACKFLOW.md).

For #817, keep an explicit scale in stabilized CPU/MPI amplitudes and in
final coefficients outside binary64's normal range. Carry it through the
Pfaffian pivot product, projection and Hamiltonian rows. Convert to
binary64 when accumulating normalized samples or reporting local
observables. The optional GC refinement path retains the exponent in its
rational exponential sums.

The stabilized estimator uses serial tenferro Hermitian eigensolves for the
equilibrated overlap, Hamiltonian-squared spectrum and projected Hamiltonian
with the C upper triangle. The fit retains C's eigenvalue cutoff, phase selection,
variance bound and generalized residual check. The second-step power estimator
uses its separate C generalized-eigensolver contract.

### SR controls and build identification (#813)

Adopt C 1.5.0 readdef.c lines 1922–1960 for both PhysCal and optimization.
Only NSRCG 0, 1 and 2 are defined, regardless of NStore. File value 2
normalizes to 1 with diagonal scaling. Inner MPI splitting requires 0.
The CLI reports the Rust revision when Git is available during the build.

## CPU SpinJastrow projection (#820)

Issue #820 adopts C 1.5.0's real SpinJastrow projection, which was absent in
the reference used for #577. Keep the signed magnetization counts, the
separate coefficient block and the GC total-spin-projection restriction.

### Constant stabilized energy series (#1086)

For a finite constant chain of length N, follow the C 1.5.0 streaming
statistics header convention of statistical inefficiency one. Report
tau_int = 0.5 and effective_samples = N. The [C implementation can miss
this case](https://github.com/tmisawa/Julia-mVMC/issues/136) when the
accumulated mean differs from every identical sample. Both CPU and CUDA
detect constancy within each chain before computing autocovariances.
Equality here checks for any variation in the actual estimator input.
A tolerance would remove legitimate small fluctuations. Varying chains
retain the existing biased autocovariances and Geyer initial positive
sequence. This change affects diagnostics only.

### Stored derivatives after skipped samples (#1110)

Use the C 1.5.0 probability ratio for ordinary reweighting and keep
skipped derivative columns zero throughout SR-CG. The C implementation
can leave stale or uninitialized columns when measurement fails
([serial reproducer and proposed fix](https://github.com/tmisawa/Julia-mVMC/issues/137)).
The three-sample CLI regression checks the analytic covariance on the two
retained samples. Stored direct SR and CG must use the same valid rows.
