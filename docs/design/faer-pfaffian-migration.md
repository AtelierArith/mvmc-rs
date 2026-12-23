# Faer Pfaffian migration (#731)

#1048 moved the CPU adapter from the original Git fork to the published
[colmat 0.36.0 API](https://docs.rs/colmat/0.36.0/colmat/linalg/pfaffian/index.html).

The owner requested tensor4all/faer's accelerated Pfaffian calculation on CPU
and corresponding GPU work, based on
[pfaffian-benchmark/BENCHMARKS.md](https://github.com/AtelierArith/pfaffian-benchmark/blob/main/BENCHMARKS.md).
Its source `14462105` is the base of t4a-faer 0.32.0. A Pfaffian-only replacement
does not accelerate mVMC's complete rebuild: Pfaffian and inverse originally
share one C-order LTL factorization. Pairing the released faer Pfaffian with a
second LU factorization regressed real rebuilds, so that experiment was replaced.
Historical measurements remain labelled in the report. A 2026-12-10 re-measurement on another
host with colmat 0.34.0 (#773, `benchmark/pfaffian_faer/remeasure-20261210/`) found that
regression only at n <= 64. Pfaffian plus LU was 1.10-1.56x faster than PfaPack at real
n >= 128, but still 1.20-1.41x (real) and 1.40-1.66x (complex) slower than the shared
factorization.

## CPU implementation

`pfapack/faer-backend` uses `colmat::linalg::pfaffian` directly. The published
0.36.0 release adds `pfaffian_inverse_scratch` and `pfaffian_inverse`
([colmat-rs#389](https://github.com/tensor4all/colmat-rs/issues/389)).
A single pivoted reduction serves the Pfaffian and triangular inverse.
The 0.15.1 tenferro CPU and linalg crates depend on this provider but expose
no Pfaffian operation. A generic inverse or solve would factor the matrix
again and would provide neither the Pfaffian sign nor C pivot information.
The public colmat API keeps the paired factors private, so it cannot replace
C-order partial factors, pivot arrays or the scaled product used in Lanczos.

The real and complex [inverse workspaces](../../crates/pfapack/src/faer_pfaffian.rs)
reuse scratch and select `Par::Seq` inside each QP worker. Their `compute`
method reads the strict lower triangle of a compact column-major matrix
and leaves the input untouched. It returns the signed `Pf(A)` and writes
the true inverse `A^-1` in column-major order. On error the output is
unspecified. Colmat distinguishes odd dimensions, zero pivots, numerical
failure and an unrepresentable inverse with a finite Pfaffian
(`NonFiniteInverse`).

`mvmc-core` and `mvmc-cli` enable `faer-pfaffian` by default. For full
rebuilds [the CPU dispatch](../../crates/mvmc-core/src/pfaffian.rs) tries
colmat at `n >= 128` for real planes and `n >= 64` for complex planes,
including FSZ. Smaller planes and builds without the feature use the
C-order kernels.

Let `A` be the skew completion of the strict upper triangle of mVMC's
assembled plane `M`. For `i > j`, both adapters supply colmat with
`lower[i + n*j] = -M[j + n*i]` (#1321). The transpose is plain even for
complex entries. The diagonal and lower half of `M` need not agree with
the completion. This gives colmat the same `A` for either parity of `n/2`.
The Pfaffian keeps its sign. Only the sampler's stored inverse changes
sign, giving `invM = -A^-1`. For a single pair with `A[0,1] = z != 0`, the
Pfaffian is `z`, the true inverse has entry `-1/z` at `(0,1)`, and
`invM[0,1] = 1/z`.

After a finite solve, a row with just one nonzero entry fixes a row and
column of the inverse [by the identity product](../NUMERICAL_COMPARISONS.md#inverse-entries-forced-to-zero-1454).
Read that constraint from the original matrix. The colmat adapter uses its
strict lower triangle, and the CPU and tenferro batch providers use the
strict upper triangle of the caller's input. In-place sampler solves save
the constraints before factorization. The check ends on the second
nonzero in each row and needs no second factorization or residual product.

The nonsingular block/full-factor INFO defect is an explicit exception under
the existing clear-C-defect policy, supported by the independent native probe
in `c_toolbox/pfaffian_block_info` and
[Julia-mVMC#98](https://github.com/tmisawa/Julia-mVMC/issues/98).
Genuinely singular inputs retain their errors. See `docs/NUMERICAL_COMPARISONS.md`.

## Call-path audit

- **Ordinary sampling.** `gather_slater_lower` reads
  `Slater[site(i),site(j)]` directly for `i > j`. On success the sampler
  negates the inverse in place. If the gather is inconclusive or the
  provider fails, `solve_slater_plane` assembles the full plane from the
  original Slater table before the C-order solve. This replaces any partial
  provider output and preserves the C failure diagnostics. A serial solve
  writes planes as it goes. A staged parallel solve publishes its QP range
  only after all planes succeed.
- **FSZ.** `calc_m_all_fsz` assembles spin-selected planes. At each
  cutover, `rebuild_upper::<true>` prepares the lower triangle and computes
  the inverse in separate scratch. It copies the negated inverse into the
  plane only on acceptance, leaving the entire input available for C-order
  recovery on failure. The complex stage and any requested real shadow
  must both succeed before either result is published.
- **Real non-FSZ measurement (#1048).** The public batch function
  [`pfaffian_inverse_in_place`](../../crates/mvmc-core/src/batched_pfaffian.rs)
  calls `rebuild_real::<false>`, which uses `rebuild_upper::<false>` at
  the real cutover. It returns the true inverse on success. After recovery
  attempts, it zero-fills each failed inverse plane. A zero pivot reports
  the one-based C `INFO` row and a zero Pfaffian. `NonFinite` retains the
  computed Pfaffian, which can be finite if only the inverse overflowed.
  [Stage A](../../crates/mvmc-core/src/measurement_batch.rs) requires all
  QPs of a sample to succeed before it negates the inverses into padded
  `invM` slots. A failed plane invalidates only its own sample. Complex
  and FSZ measurements use the per-sample rebuilds above.
- BackFlow and grand-canonical code use C-order partial reductions for
  Pfaffians. The stabilized Lanczos code reads individual pivots for scaling.
- `observables/lanczos_nodal.rs` uses two standalone Pfaffian routines.
  Its private `expand_terms` appends at most two Hamiltonian operator pairs to
  at most two external pairs; reductions only shorten that list. Thus the
  child matrix order is at most eight. These tiny kernels retain the reference
  implementation rather than paying a large-matrix workspace cost.
- `mvmc-gpu` scalar/native providers remain references.
- The standalone CUDA workspace disables core's default features explicitly,
  preserving its CPU C-order oracle and existing lock. No CPU faer team/state
  is added to the resident GPU runner.

## Resident GPU implementation

CUDA has no faer GPU Pfaffian API. The Rust/device implementation ports its
delayed panel update organization into the existing resident kernels. Width-eight
panels reuse existing buffers; full rebuilds retain L/D/permutation and share
the reduction with inverse construction. The original input backup survives
through the inverse, so pivot, reciprocal and nonfinite failures restore it
and execute the old reference on device, without a host round trip.

Full rebuild dispatch selects panels for real n=64..126 and complex n>=64.
The existing faster Julia paired factorization remains for real n>=128,
including its independent C-order cancellation fallback. Standalone complex
Pfaffians select panels at n>=64. Standalone real proposal/observable matrices
retain the old loop: dense random kernel gains did not translate to a physical
L128 improvement. Controlled measurements and reverted experiments are retained.

The same constraint check uses the saved plane for a panel solve and
the original Slater table for the real paired path. The generic CUDA
factorization records the partners before overwriting its input. Each
block coordinates the corrections in shared memory. No additional
device allocation, launch, host transfer or stream synchronization is
needed. Complex panel storage is 44n dynamic shared bytes, within 48 KiB
at n<=1024.

## Historical evidence

The [benchmark report](../../benchmark/pfaffian_faer/README.md) separates
the original fork results from the published colmat probes (#1048) and the
direct Slater gather (#1321). The figures and test counts below refer to
the original #731 migration and its [end-to-end runs](../../benchmark/pfaffian_faer/e2e/README.md).
Use the recorded revisions and feature flags to reproduce them.

- Final provider tests cover f32/f64/c32/c64, strided layouts, triangle poison,
  plain-transpose complex signs, empty/odd/singular/nonfinite/extreme scales,
  panel boundaries and independently bounded inverse residuals. Full provider
  tests and doctests pass; held-team allocation tests pass for 4/8/70 workers,
  and its minimal no_std library build passes. Logs identify the fork revision;
  this is downstream validation, not a tensor4all/faer-main benchmark campaign.
- The final CPU adapter's eight focused tests pass, including upper-triangle
  authority, odd-pair sign, negative inverse, failure restoration and residuals.
  The all-features workspace passes 1,455 tests. Doctests, all-target Clippy and
  the explicitly enabled C-referenced threaded runner matrix pass too.
- The selected CUDA source passes all 132 numerical/runner tests, including
  Julia GPU fixtures, supplied tapes, RNG/transfer contracts, 20-step/window
  repeatability, inverse residuals and two-device context rejection.
- Selected complex L128 Opt improves 1.1575x and PhysCal 1.1230x in matched
  alternating three-repetition cohorts. Real L128 is effectively unchanged
  (0.9974x Opt, 0.9942x short PhysCal); no real L128 gain is claimed. Explicit
  transfer calls/bytes and synchronizations are unchanged.
- CPU real L128 Opt/PhysCal improves 1.0418x/1.1027x; complex improves
  1.2153x/1.2711x. All recorded RNG state/counts, configurations and acceptance
  counters match across implementations; same-implementation repetitions pass.
  Five final full-rebuild probes confirm real n>=128 and complex n>=64 gains.
- PR #732 required Linux and macOS CI on the commit proposed for merging.

Computed floating-point values use explicit numerical bounds, never bitwise
comparison. RNG initialization/state/draw order remain independently exact for
fixed control paths. Any acceptance divergence requires locating its first
numerical cause rather than attributing it to Monte Carlo noise.
