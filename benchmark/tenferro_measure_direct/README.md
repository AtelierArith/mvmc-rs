# tenferro measurement stages on the direct API (issue #753)

> **Frozen (#778).** `MVMC_RS_MEASURE_BACKEND` was removed: the tenferro measurement stage is
> now the only measurement, and the variable is ignored. `run.sh` reproduces these results
> only at the recorded revisions.

Before/after timing of the two tenferro measurement stages:

- `pf-tenferro`: `MVMC_RS_MEASURE_PF_BACKEND=tenferro` (measurement Pfaffian batch). Before: one
  run of a prepared tenferro program of the PfaPack extension operation per batch. After: the same
  C-order kernel run in place on the caller's planes, no program.
- `measure-tenferro`: additionally `MVMC_RS_MEASURE_BACKEND=tenferro` (local energy and Slater
  derivative). Before: `tenferro-ad` eager ops with an upload/download per operation and one
  contraction per translation sector. After: tenferro's direct API on borrowed views under one
  engine borrow, all sectors in one batched contraction on a strided zero-copy view of the
  inverse planes.

## Method

`run.sh BIN_DIR REPO_ROOT REPS` runs two `mvmc` binaries named `before` and `after` in `BIN_DIR`,
interleaved (before, after) for every workload, configuration and repetition, pinned to one core
(`taskset -c 4`) with every thread budget at one (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`,
`RAYON_NUM_THREADS`, `MVMC_RS_INNER_THREADS`, `MVMC_RS_TENFERRO_THREADS`). Timing scope: whole
process wall time. Workloads as in `benchmark/tenferro_measure_pf_613`: fixed-parameter PhysCal
`benchmark/physcal/inputs/hubbard_chain_L32` and Opt
`benchmark/hubbard_chain/inputs/hubbard_chain_L32 --nsteps 20 --nsmp 10 --initial-def none`.

- before: `main` at `fabe094c`; after: this change. Release profile, rustc 1.100.0, tenferro
  0.13.0, AMD Ryzen 9 9955HX, Linux 6.8, OpenBLAS from a Julia 1.13 artifact (no system BLAS).
- Binary SHA-256: before `4e93d5191f9eb94ccf58a572d8b8274dd8d1877c6db9ec9f8de892ca8e6e051d`,
  after `629282a1cd9ddd1df4149d342ec720ed7cbace9167d5cf54016727fd3cda5e10`.
- The host was shared with other jobs: the 1-minute load average ranged from 9.5 to 46 during
  the run (column `load1` of [`results/timings.tsv`](results/timings.tsv)). The paired
  per-repetition ratios are consistent, so they are the figure to read.

## Results (5 repetitions, seconds)

| workload | stages | before (s) | after (s) | after / before (median) | after / before (paired, per rep) |
|---|---|---|---|---:|---|
| physcal | pf-tenferro | 3.36, 3.35, 3.37, 3.35, 3.34 | 3.37, 3.31, 3.32, 3.31, 3.31 | 0.988 | 1.00, 0.99, 0.99, 0.99, 0.99 |
| physcal | measure-tenferro | 5.53, 5.51, 5.51, 5.53, 5.53 | 5.61, 5.65, 5.57, 5.58, 5.56 | 1.010 | 1.01, 1.02, 1.01, 1.01, 1.01 |
| opt | pf-tenferro | 0.70, 0.72, 0.70, 0.70, 0.69 | 0.69, 0.70, 0.69, 0.68, 0.69 | 0.983 | 0.98, 0.98, 0.99, 0.98, 0.99 |
| opt | measure-tenferro | 0.95, 0.98, 0.96, 0.96, 0.97 | 0.90, 0.92, 0.90, 0.90, 0.89 | 0.935 | 0.94, 0.94, 0.93, 0.94, 0.92 |

Every non-timing output file (4,070 files over all runs) is byte-identical between before and
after (informational; the tests compare with explicit bounds).

## Reading

- The Pfaffian batch is 1-2% faster: no per-shape program, no input leaf, and the in-place batch
  writes the inverses without a copy.
- With the tenferro measurement stage, Opt is 6-7% faster. PhysCal is 1-2% **slower** in every
  repetition. That run measures many more samples of the same fixed parameters, so the
  per-sample cost of the measurement contractions dominates. The follow-up below found the
  cause.

## Follow-up: CalH1 gather buffers (#753)

Timers around `transfer_new_ip` (30,000 calls, mean 46.6 active terms) showed the contraction
itself was not slower; the element gather in front of it was, by 0.18 s, with unchanged code:
0.57 s before, 0.75 s after. Its two `[terms, n_qp, n_size]` operands (about 95 KiB each) were
allocated fresh per sample. Once the eager runtime no longer held tensors between calls, the
allocator returned them and mapped new zeroed pages on every call. The operands are now kept in
`TenferroMeasurement` and overwritten in place.

Same method, 3 repetitions, load average 1.0-1.1 (pinned with `taskset -c 4`). before: `main` at
`a3358fd4` (SHA-256 `629282a1...`, the "after" binary above); after: this change (SHA-256
`94b2955e...`). Raw: [`results/timings-buffer-reuse.tsv`](results/timings-buffer-reuse.tsv).

| workload | stages | before (s) | after (s) | after / before (paired, per rep) |
|---|---|---|---|---|
| physcal | pf-tenferro | 3.31, 3.33, 3.31 | 3.28, 3.30, 3.30 | 0.99, 0.99, 1.00 |
| physcal | measure-tenferro | 5.59, 5.61, 5.57 | 5.36, 5.38, 5.36 | 0.96, 0.96, 0.96 |
| opt | pf-tenferro | 0.69, 0.69, 0.68 | 0.69, 0.68, 0.69 | 0.99, 0.99, 1.01 |
| opt | measure-tenferro | 0.90, 0.90, 0.90 | 0.91, 0.91, 0.91 | 1.01, 1.01, 1.01 |

PhysCal with the tenferro measurement stage is now about 3% faster than before the direct-API
change, instead of 1-2% slower: in a separate interleaved run of the three binaries (5
repetitions, `taskset -c 6`, load 1.3-1.7), the pre-direct-API binary (SHA-256 `4e93d519...`)
took 5.55-5.57 s, `a3358fd4` 5.64-5.68 s and this change 5.40-5.41 s. Opt is unchanged within
1%. All 4,908 non-timing output files are byte-identical between the two binaries.

## Follow-up: contiguous gather writes (#753)

`transfer_new_ip` wrote its `[terms, n_qp, n_size]` operands with the term axis outermost (every
write `terms * n_qp` elements apart) and read each Slater entry through `SlaterElmFlat::get`, which
re-borrows the host storage per element. The loop now runs the term axis innermost over borrowed
QP planes; layout, values and contraction are unchanged. Contracting a `[n_size, n_qp, terms]`
layout over its leading axis instead was tried and was 1.6x slower in tenferro (PhysCal 8.7 s,
measured before the upper-AVX fix below; tensor4all/tenferro-rs#3039 shows the leading-axis
slowdown on its own).

before: the buffer-reuse binary above (SHA-256 `94b2955e...`); after: SHA-256 `2941ad49...`.
3 repetitions, `taskset -c 4`, load about 1. Raw: [`results/timings-gather.tsv`](results/timings-gather.tsv).

| workload | stages | before (s) | after (s) |
|---|---|---|---|
| physcal | measure-tenferro | 5.40, 5.34, 5.33 | 5.07, 5.04, 5.04 |
| opt | measure-tenferro | 0.91, 0.91, 0.91 | 0.84, 0.84, 0.84 |

The `pf-tenferro` rows do not move (within 1%). Non-timing outputs are byte-identical.

## Follow-up: upper AVX state (#753)

With the C-compatible timer (`MVMC_C_TIMER=1 MVMC_MAINCAL_DIAG=1`), PhysCal with the tenferro
measurement stage spent 2.0 s instead of 1.0 s in the Green-function measurement
(`energy accumulate/check [946]`), which runs after the local energy and does not use tenferro.
The process has one thread, and the same section returned to 1.0 s when the stage computed the
local energy with the C-order code, so the stage left something behind. The MXCSR register was
unchanged, but one `vzeroupper` after the local energy restored 1.0 s: a tenferro kernel returns
with the upper halves of the AVX registers in use, and the following non-VEX SSE code (the
whole crate is baseline x86_64) pays for merging into that state.

The standalone [`mwe/`](mwe) now pins tenferro 0.17.0. On Linux x86_64 with AVX, run
`taskset -c 0 cargo run --release --locked` in `mwe/` (choose an available CPU). It times an
SSE loop after each operation, with and without a `vzeroupper` in between.

The original measurements below used tenferro 0.13.0 (commit `9077e3af` of mvmc-rs).
Of `dot_general` with batch axes, broadcast `mul`, `neg` and a matrix-vector
`dot_general`, only the matrix-vector `dot_general` left the state behind. The SSE loop after
it took 3.27 ms, against 1.10 ms with the `vzeroupper` (AMD Ryzen 9 9955HX, AVX-512).

Built with `RUSTFLAGS="-C target-feature=+avx,+avx2,+fma"`, the same program shows no slowdown
(1.12 ms in every row), which fits the explanation that the cost comes from non-VEX SSE
instructions meeting the dirty state. That explanation is inferred; the slowdown and its removal by
`vzeroupper` are what was measured. The leading-axis slowdown reported in
tensor4all/tenferro-rs#3039 is unrelated: its reproduction gives the same 2.1-3.0x ratios with a
`vzeroupper` after every timed call and in the AVX build.

mvmc-rs now ends every engine borrow of the production stages in `mvmc-core` with
`engine_resource::clear_upper_vector_state` (one `vzeroupper` when the CPU has AVX). before: the gather binary above (SHA-256
`2941ad49...`); after: SHA-256 `cda603a7...`. Raw:
[`results/timings-vzeroupper.tsv`](results/timings-vzeroupper.tsv).

| workload | stages | before (s) | after (s) |
|---|---|---|---|
| physcal | pf-tenferro | 3.30, 3.28, 3.30 | 3.28, 3.27, 3.29 |
| physcal | measure-tenferro | 5.09, 5.05, 5.05 | 3.61, 3.59, 3.58 |
| opt | pf-tenferro | 0.69, 0.68, 0.69 | 0.68, 0.68, 0.69 |
| opt | measure-tenferro | 0.84, 0.84, 0.85 | 0.75, 0.74, 0.74 |

With the C-compatible timer, `CalculateMAll [40]` (1.50 s) and the Green-function section
`[946]` (1.00-1.01 s) now match the C-order measurement; the remaining gap is CalH1 `[71]`, 0.55 s
against 0.23 s.

Non-timing outputs are byte-identical. With the three follow-ups, the tenferro measurement
stage is 1.09-1.10x the C-order measurement (`pf-tenferro` rows) instead of 1.6x.

The SR benchmark moves too (`benchmark/tenferro_sr_direct/results/vzeroupper-raw.txt`, 2
interleaved repetitions): C-order and tenferro S,g assembly, which run in the same process after
tenferro calls, drop from about 1.0 to 0.66-0.72 ms at NPara 1000 and from 0.15 to 0.09-0.12 ms
at NPara 388; the Gram, Cholesky and CG columns stay within the run-to-run spread.
