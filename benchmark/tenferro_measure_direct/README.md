# tenferro measurement stages on the direct API (issue #753)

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
