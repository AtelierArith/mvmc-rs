# tenferro SR stages: eager runtime vs direct API (issue #753)

Single-thread comparison of the SR stages behind `MVMC_RS_SR_BACKEND`: C order (BLAS/LAPACK),
the tenferro stages on the `tenferro-ad` eager runtime (main at `35667321`), and the same stages
on tenferro's direct (non-AD) API (this change). Every tenferro stage output (S, g, real and
complex Gram, Cholesky solve, CG product, `sr_s_g`) is bit-identical between the two tenferro
builds, so the difference is call pattern only: per-op sessions, uploads, downloads and copies
of the inputs into tensors (C1, C3, C5 of #752).

## Method

- `cargo build --release -p mvmc-core --example sr_backend_bench` in two checkouts
  (`35667321` and this branch), each with its own target directory.
- Run as `taskset -c 4 sr_backend_bench 64 388 1000 3000` with `OPENBLAS_NUM_THREADS=1`,
  `RAYON_NUM_THREADS=1`, `MVMC_RS_TENFERRO_THREADS=1`, `OMP_NUM_THREADS=1`.
- Three interleaved repetitions (before, after, before, after, ...). Each cell of the binary is
  the median of 7 runs after one warm-up. The table gives the median over the 3 repetitions, and
  for C order the median over all 6 runs. Raw output with timestamps and load averages:
  [`results/interleaved-raw.txt`](results/interleaved-raw.txt).
- Host: AMD Ryzen 9 9955HX (16 cores), Linux 6.8, rustc 1.100.0, tenferro 0.13.0. Load average
  2.6-4.8 (1 min) during the run. BLAS is the LP64 OpenBLAS bundled as a Julia 1.13 artifact,
  because this host has no system BLAS; C-order numbers depend on that provider.
- Binary SHA-256: before `a57e2cd1e6714ce827aa17d37470d6ad466c4ceb6e67429d7c0de7e319662165`,
  after `128978154c2d0445dac5dff864d33bf0fea6fc478e4e3f17ea5b2a90252f4713`.

## Results (ms)

| NPara | samples | stage | C order | tenferro before (eager) | tenferro after (direct) | after / before |
|---:|---:|---|---:|---:|---:|---:|
| 64 | 128 | Gram | 0.01 | 0.01 | 0.01 | 1.00 |
| 64 | 128 | S,g assembly | 0.00 | 0.01 | 0.01 | 1.00 |
| 64 | 128 | Cholesky solve | 0.01 | 0.01 | 0.01 | 1.00 |
| 64 | 128 | CG matvec | 0.001 | 0.004 | 0.003 | 0.75 |
| 64 | 300 | Gram | 0.03 | 0.03 | 0.03 | 1.00 |
| 64 | 300 | S,g assembly | 0.00 | 0.01 | 0.01 | 1.00 |
| 64 | 300 | Cholesky solve | 0.01 | 0.01 | 0.01 | 1.00 |
| 64 | 300 | CG matvec | 0.003 | 0.006 | 0.005 | 0.83 |
| 388 | 300 | Gram | 1.02 | 0.87 | 0.86 | 0.99 |
| 388 | 300 | S,g assembly | 0.15 | 0.17 | 0.15 | 0.88 |
| 388 | 300 | Cholesky solve | 0.47 | 0.59 | 0.33 | 0.56 |
| 388 | 300 | CG matvec | 0.015 | 0.028 | 0.029 | 1.04 |
| 388 | 776 | Gram | 2.07 | 1.69 | 1.71 | 1.01 |
| 388 | 776 | S,g assembly | 0.15 | 0.17 | 0.15 | 0.88 |
| 388 | 776 | Cholesky solve | 0.48 | 0.34 | 0.30 | 0.88 |
| 388 | 776 | CG matvec | 0.044 | 0.072 | 0.073 | 1.01 |
| 1000 | 300 | Gram | 5.00 | 4.76 | 4.39 | 0.92 |
| 1000 | 300 | S,g assembly | 1.01 | 1.92 | 1.85 | 0.96 |
| 1000 | 300 | Cholesky solve | 4.96 | 6.09 | 3.75 | 0.62 |
| 1000 | 300 | CG matvec | 0.042 | 0.069 | 0.070 | 1.01 |
| 1000 | 2000 | Gram | 33.48 | 30.89 | 28.75 | 0.93 |
| 1000 | 2000 | S,g assembly | 1.00 | 2.05 | 1.71 | 0.83 |
| 1000 | 2000 | Cholesky solve | 4.98 | 4.07 | 3.69 | 0.91 |
| 1000 | 2000 | CG matvec | 0.296 | 0.631 | 0.668 | 1.06 |
| 3000 | 300 | Gram | 43.14 | 61.76 | 46.58 | 0.75 |
| 3000 | 300 | S,g assembly | 24.74 | 72.16 | 57.98 | 0.80 |
| 3000 | 300 | Cholesky solve | 113.62 | 117.88 | 102.20 | 0.87 |
| 3000 | 300 | CG matvec | 0.125 | 0.199 | 0.203 | 1.02 |
| 3000 | 6000 | Gram | 843.34 | 861.07 | 822.84 | 0.96 |
| 3000 | 6000 | S,g assembly | 25.73 | 70.78 | 57.44 | 0.81 |
| 3000 | 6000 | Cholesky solve | 113.59 | 116.92 | 101.99 | 0.87 |
| 3000 | 6000 | CG matvec | 5.978 | 10.776 | 10.784 | 1.00 |

## Reading

- Call-pattern cost was significant only where inputs are large. Removing it cut tenferro's
  Cholesky solve by 9-44%, the S,g assembly by 4-20% and the NPara 3000 / 300 Gram by 25%.
  Cholesky is now faster than C order at NPara 388-3000 on this host.
- The CG matvec did not change (ratios 1.00-1.06). It was already one cached operand with two
  products per call, so its remaining gap to C order (1.6-2.3x at NPara >= 388) is the cost
  of tenferro's `dot_general` matrix-vector kernel itself, not the call pattern.
- The S,g assembly remains 1.7-2.3x C order at NPara 1000-3000. After this change it is the host
  gather of the active block plus one outer product and three elementwise kernels, so the gap
  is in the elementwise/outer-product kernels and the gather, not in transfers.
- The Gram is 0.8-1.0x of C order everywhere except NPara 3000 / 300 (1.08x); C order
  uses DGEMM like tenferro, so there is no SYRK flop advantage on either side.
- Values below 0.05 ms are at timer resolution; the NPara 64 rows show no meaningful change.

## Follow-up: CG product orientation and fused assembly

The direct-API run above left two gaps: CG matvec 1.6-2.3x and S,g assembly 1.7-2.3x C order.

- **CG matvec.** A probe of single products (`[c, s]` operand, 1 thread, median of 21) showed
  that the whole gap was one orientation: `O^T x` written as `O.dot_general(x)` contracting
  the matrix's leading axis ran 2.1-3.3x slower than DGEMV('T'), while `O y` was at DGEMV('N')
  speed and the same `O^T x` written vector-first (`x.dot_general(O)`) ran at 1.0-1.27x of
  DGEMV('T'). For `c = 3000, s = 6000`: DGEMV('T') 2.93-3.08 ms, `O^T x` 7.25-7.37 ms,
  vector-first 3.63-3.71 ms. The stage now uses the vector-first form. This is a tenferro
  kernel-selection issue, not a call-pattern one.
- **S,g assembly.** The stage is a gather of the active block with one product and one
  subtraction per entry. Both backends now run the C-order single pass (bit-identical S and g);
  the separate outer-product and subtraction kernels only added full-size passes.

Same method as above (3 interleaved repetitions, `taskset -c 4`, 1 thread), before = main at
`fabe094c`, after = this change. The host was busier than in the first run (1-min load average
4.3-7.9), and the C-order assembly column moved by up to 1.7x between runs at NPara 1000, so
read ratios against C order below 1 as noise. Raw output:
[`results/cg-assembly-raw.txt`](results/cg-assembly-raw.txt). Binary SHA-256: before
`34abb2867fd032adcf858ac16528b9fcd9b989f773024425ac9d0ada96d38b1a`, after
`8ee39fee73e181f9f639656bbc4ef3276ff940e71c1001e0093cf9415d01ab56`.

| NPara | samples | stage | C order | tenferro before | tenferro after | after / before | after / C order |
|---:|---:|---|---:|---:|---:|---:|---:|
| 64 | 128 | S,g assembly | 0.00 | 0.01 | 0.00 | 0.00 | - |
| 64 | 128 | CG matvec | 0.001 | 0.003 | 0.003 | 1.00 | 3.00 |
| 64 | 300 | S,g assembly | 0.00 | 0.01 | 0.00 | 0.00 | - |
| 64 | 300 | CG matvec | 0.003 | 0.005 | 0.004 | 0.80 | 1.33 |
| 388 | 300 | S,g assembly | 0.15 | 0.16 | 0.15 | 0.94 | 1.00 |
| 388 | 300 | CG matvec | 0.014 | 0.031 | 0.017 | 0.55 | 1.17 |
| 388 | 776 | S,g assembly | 0.16 | 0.16 | 0.15 | 0.94 | 0.94 |
| 388 | 776 | CG matvec | 0.046 | 0.070 | 0.051 | 0.73 | 1.10 |
| 1000 | 300 | S,g assembly | 1.75 | 2.27 | 1.06 | 0.47 | 0.61 |
| 1000 | 300 | CG matvec | 0.036 | 0.071 | 0.045 | 0.63 | 1.27 |
| 1000 | 2000 | S,g assembly | 1.53 | 1.85 | 1.09 | 0.59 | 0.71 |
| 1000 | 2000 | CG matvec | 0.307 | 0.683 | 0.319 | 0.47 | 1.04 |
| 3000 | 300 | S,g assembly | 27.96 | 58.76 | 27.08 | 0.46 | 0.97 |
| 3000 | 300 | CG matvec | 0.117 | 0.203 | 0.135 | 0.67 | 1.15 |
| 3000 | 6000 | S,g assembly | 27.84 | 58.60 | 28.17 | 0.48 | 1.01 |
| 3000 | 6000 | CG matvec | 6.356 | 11.860 | 7.190 | 0.61 | 1.13 |

The CG matvec is now 1.04-1.27x C order at NPara >= 388 (from 1.6-2.3x); the assembly matches C
order. The NPara 64 rows are at timer resolution.

## Note: upper AVX state (#753)

Until the follow-up in `benchmark/tenferro_measure_direct` ("upper AVX state"), every tenferro
matrix-vector call left the upper halves of the AVX registers in use, which slowed the SSE code
that ran after it in the same process. Here that affects the S,g assembly columns of both
backends above (NPara 1000: about 1.0 ms, against 0.66-0.72 ms after the fix). The Gram, Cholesky
and CG columns stay within the spread. Raw rerun:
[`results/vzeroupper-raw.txt`](results/vzeroupper-raw.txt).
