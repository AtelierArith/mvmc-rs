# CPU measurement audit (#1563)

Linux x86_64, Rust 1.101.0, test-fast, tenferro 0.17 CPU, default features.
No Julia runtime or external BLAS was used. The host was shared.

For the 32-electron, three-term, five-QP case of
`transfer_panels_keep_qp_last_and_preserve_the_electron_reduction`, a local
Instant probe timed the gather and PreparedDot execution separately inside
the electron loop. Across 1,002 calls (500 extra repetitions at each of
the two matching cases), median sums per call were 9.38 µs gathering and
169.56 µs dispatching and executing 32 dots. This probe included clock
overhead and excluded final projection. Multi-output panels now accumulate
directly in electron order. Keep the single-output contiguous dot because
its summation tree is observable in the cancellation fixture.

The full `measurement_batch_422` test binary took 998 ms before (51491131)
and 962 ms after (medians of 11 interleaved runs per revision after one warmup,
including process startup and fixture I/O). Build both with
`cargo nextest run --workspace --cargo-profile test-fast --locked -E 'binary(measurement_batch_422)'`
and time each binary with `taskset -c 12 BINARY --test-threads=1`. These
measurements cover several modes and do not isolate kernel throughput.

Keep the batched factorization buffer. The solver destructively overwrites
dense planes and zeros failures, whereas slots have padding, opposite inverse
sign and must retain their previous contents on failure. Writing directly to
slots would require rollback or changing the failure contract. FSZ stage A
borrows saved spins. Stage B needs independent configuration snapshots while
the energy and Green consumers borrow the entire state mutably. Their storage
and the derivative, spin-weight and orbital scratch now survive across samples.

## Slater updates and spin contractions (#1564)

Compose site translations per (optimized translation, momentum projection)
and reuse them for all spin projections and both site indices. Borrow FSZ
parameters and full-length normal coefficients. Keep zero padding for a short
normal vector.

Retain the existing four-output sector contraction. A selective trial
reinterpreted W as [2,2,sp,T] and the padded inverse as [sp,ne,ne,2,2,T],
with strides [plane,1,n,ne,n*ne,sp*plane], n = 2*ne. Batching both spins
and sector while contracting sp reduced output storage fourfold but made
every measured shape slower. The trial passed all 1,972 tests. The
measurement_batch_422 medians using the procedure above were 973 ms
before and 987 ms with translations and selective contraction together.

The local test-fast probe timed sector_qp_reduction through result drop on
a serial CPU engine. For each shape use padded entry i = (i % 31)/31 and
weights 0.25, alternate the order for 32 pairs and discard the first pair.
Times below are medians in µs on the same Linux host.

| n | sp | T | Existing | Selective |
|---:|---:|---:|---:|---:|
| 8 | 1 | 1 | 6.18 | 15.95 |
| 32 | 8 | 1 | 19.15 | 55.51 |
| 64 | 8 | 4 | 186.98 | 568.12 |
| 128 | 16 | 4 | 1100.18 | 2984.06 |

With only the translation and coefficient changes the paired medians were
977.5 ms before and 975.3 ms after. This is too close to claim an end-to-end
speedup. The site map now evaluates each (translation, site) once.
