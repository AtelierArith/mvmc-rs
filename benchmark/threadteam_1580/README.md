# Direct threadteam dispatch after the tenferro migration

[Issue #1580](https://github.com/AtelierArith/mvmc-rs/issues/1580), Linux x86_64, 2026-12-29

**Keep the current Rayon and bounded Spindle implementation.** A persistent team
can make small launches cheaper at 2–8 participants. On this shared Xeon the
benefit did not consistently survive sampling, measurement, team setup and the
serial parts of Opt or PhysCal. I would keep the existing work gates and avoid
adding a direct dependency or a production switch.

[Full medians, ranges, phase and CPU times](results.md) include slower cases.
The JSONL files retain individual observations in nanoseconds including warmups.

## What changed since the earlier experiments

- [#582](https://github.com/AtelierArith/mvmc-rs/issues/582) and
  [#608](https://github.com/AtelierArith/mvmc-rs/pull/608) shared an Engine
  team. L32 MPI4 with four workers/rank went from 2.717 to 1.808 s for Opt
  and 3.010 to 1.876 s for PhysCal. Those were different inputs and ownership.
- [#583](https://github.com/AtelierArith/mvmc-rs/issues/583) found that waiting
  matters. Its older synthetic 60 µs gap test traded 0.578 for 0.682 s wall
  and 1.752 for 0.305 s user CPU with spin disabled.
  [#584](https://github.com/AtelierArith/mvmc-rs/issues/584) retained Rayon given
  mixed L64 and fully allocated walker results. The
  [ownership study](../tenferro_thread_budget/ownership-evaluation-20261102/ownership-policy.md)
  still illustrates the allocation problem. Its Engine controls are historical.
- Here `CpuEngine::serial()` stays in place. The
  [prototype](probe.patch) changes the executor of actual static blocks, including
  the accepted hop update. The old idle-team slowdown of up to 5% cited in #1580
  cannot predict this result. An independent idle control measures that effect again.

## Where time went

The hoisted driver runs inside a single process-wide Rayon pool. Automatic
admission needs at least two items and 40 µs estimated work for both hot and
cold regions here (100 µs outside the pool). The default size gate falls to 1
inside it. An explicit item threshold bypasses costing. It is unset for timings.
Contiguous blocks use ceil(items / min(items, workers)) items each. The nested
block guard, single producer per element, kernels and ordered reductions stay
intact. Only the executor in `threading::fork` changes.

- **current** uses Rayon broadcast with synchronous join and, for eligible
  normal-real saved samples, a bounded Spindle lock across regions.
- **held** builds a separate pool, reserves a Team once and borrows it for each
  section. **scoped** uses the same pool lifetime and acquires a team per section.
  Both bypass Spindle, run block i on participant i when present and join before
  continuing. They use the full configured width even with fewer blocks. The
  caller participates. Existing Rayon iterators still use Rayon.
- **idle** reserves the same extra team but leaves all computation with current.
  Setup includes the additional pool and reservation. These single-driver probes
  fail on refused acquisition. One preliminary four-way reservation failed with
  the default 2 ms acquisition limit. The measured builds use a 5 s upper bound.

In the separate [profiles](profiles.jsonl), four-way L64 Opt dispatched 660
accepted-hop update regions (`sampling/updates.rs:646`) taking 11.02 ms current,
10.75 held and 10.70 scoped. The 12 batched Pfaffian/inverse regions
(`batched_pfaffian.rs:54`) took 29.40, 24.29 and 23.65 ms. PhysCal had 348
update calls and six batches (current 6.07 and 14.34 ms). L16 Opt kept all
155 such updates serial. Site times can nest. These single profiles identify
work, and the repeated E2E runs below determine the recommendation.

At four threads the median empty broadcast took 4.51 µs, a held dispatch 1.73
and a scoped dispatch 2.85. Scope acquisition and release alone cost 1.97 µs,
an explicit in-team barrier 0.30. These independent probes are not additive.
At 18 and 36 threads even the held dispatch took milliseconds. Waiting for all
participants is sensitive to descheduling on this busy host. No individual
stall was attributed to a particular scheduler event.

## End-to-end evidence

At 12 samples, L64 Opt took 149.56 ms current vs 164.16 held and 183.50 scoped
at four threads. PhysCal took 77.75 vs 89.79 and 119.13 ms. At eight, held
reduced Opt measurement from 37.07 to 35.72 ms but increased wall from 142.88
to 148.92 ms and aggregate CPU from 514 to 822 ms. L16 had little parallel
work to amortize even the roughly 12–20 ms of setup.

With 120 samples and four threads, scoped Opt had a 6.1% better median
(899.68 to 844.62 ms), held PhysCal 6.6% better (476.17 to 444.51 ms).
Their CPU times rose from 2826 to 3294 and 1600 to 1683 ms respectively.
Held Opt and scoped PhysCal regressed. Ranges overlap and the idle control
itself reached 809.32 ms for Opt. In the short four-thread L64 runs an idle
team changed sampling from 51.23 to 64.70 ms for Opt and 31.40 to 31.73 ms
for PhysCal. At 120 samples those changes were 354.56 to 331.68 and 195.76
to 204.50 ms. No stable idle penalty or gain can be inferred.

## Placement and adoption cost

Restoring threadteam's default Linux placement within the taskset mask gave
four-way L64 short Opt medians of 142.89 ms current, 154.65 held and 148.11
scoped. PhysCal took 71.99, 94.72 and 86.12 ms. At two threads the large
outliers diminished in this separate series, but neither alternative beat
current. Changing host load prevents attributing that difference to pinning
alone.

[Two concurrent four-way L64 Opt processes](pairs.jsonl) used separate
masks (12–15 and 0,2,16,17) or both used 12–15. The peak sampled OS thread
count per process rose from five to nine with the extra pool. These counts
include parked workers. With separate masks the median time for both to
finish was 170 ms current and 164 ms held, with a 1470 ms maximum held.
Sharing four CPUs drove medians to 491 ms current, 2071 held and 3672 scoped.
The runner samples /proc every 2 ms. This tests contention only. MPI was
unavailable here. [#787](../../docs/PROJECT_DECISIONS.md#one-concrete-implementation-per-stage-2026-12-10-787)
removed the in-process multichain runner. Production walkers use MPI, so
an adoption proposal would need to validate rank binding, progress and
failure recovery with actual collectives.

The existing transitive 0.7.4 lock limits immediate dependency cost. Direct
use couples mvmc-core to a pre-1.0 reservation API, a second private Rayon
pool, affinity restoration and refusal handling. Sharing one persistent
Team serializes leaders. Per-walker reservations multiply idle workers.
Given the spread and CPU cost, there is no production candidate here.
The most promising narrow retest would amortize acquisition over many L64
saved samples on four exclusive physical cores, comparing against Spindle
with equal per-rank resource limits and testing reduced spin.

## Correctness

[Two runs per configuration](checks.jsonl) compare serial to four-way
current, held, scoped and idle on each size. The 20-step optimizer and one
PhysCal bin use seed 79. Exact checks cover SFMT words, cursor and consumed
count, ordered sampling draws, proposals, decisions, raw checkpoints, saved
configurations and final discrete state. L16/L64 Opt consumed 20,902/83,755
words and made 4,176/16,704 decisions. PhysCal consumed 1,186/4,806 words
and made 224/896 decisions. No first divergence occurred. Maximum absolute
difference was zero across the compared numerical snapshots including energies,
parameters, inverses, Pfaffians, SR arrays and available observables. Same
scalar loops and reduction order justify a tight 1e-14 absolute or relative
roundoff check. See [numerical policy](../../docs/NUMERICAL_COMPARISONS.md).

Independent C 1.4.0 fixture checks cover step-one energy and SR operands
(`c_sr_operands_358`) and PhysCal outputs (`physcal_issue181`) with their
existing tolerances. Together with the saved sample team regression, 32 tests
passed per executor. The ignored child is invoked by its parent. The exact
event comparison above checks scheduling invariance against serial Rust.
No fresh 20-step C trajectory was generated.
The [placement repeat](placement-checks.jsonl) also passed the same L64 checks.

## Method and reproduction

- Ubuntu 24.04.5, Linux 6.8.0-155-generic x86_64, one Intel Xeon E5-2699 v3
  (Haswell, 18 cores, 36 logical CPUs, one NUMA node), schedutil. Shared host
  with other CPU-intensive jobs. CPU masks were nonexclusive. Each width takes
  the first N logical IDs from `measure.py`, one thread/core through 18, then SMT.
  At 18 and 36 the short E2E probes have a two-second cutoff. 22 of 24 measured
  L64 held/scoped runs at those widths reached it. Censored cells show lower
  bounds and suppress phase statistics. The two completed runs were below
  the cutoff. Timeouts are performance observations only.
- rustc 1.99.1 (58cf8f9c3, LLVM 23.1.1), default mvmc-core features including
  faer-pfaffian, test-fast (opt-level 2, checks on, LTO off). No external BLAS
  or LAPACK linked (`ldd` showed libc, libm, libgcc_s and the loader). Rayon
  1.12.0, Spindle 0.2.6, tenferro-cpu 0.17.0 and threadteam 0.7.4. No Julia.
  `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` are 1.
  `MVMC_RS_INNER_THREADS` and `RAYON_NUM_THREADS` are the requested width.
  Default spin policy. Main comparison disables threadteam binding within
  the shared taskset mask. A separate build restores default placement.
- Checked-in real Hubbard chains L16 and L64, direct SR, no initial file,
  two warmup sweeps, 12 or 120 saved samples, two Opt steps with averaging
  window one, one PhysCal bin using the same serially prepared parameters per
  input. E2E covers process launch, setup, loading, calculation, output and exit.
  The prepare process is excluded. Phase 3 is sampling, 4 measurement and
  5 the SR update. Each column is an independent median over three fresh
  processes following one discarded warmup per cell. Order rotates per round.
  CPU sums user and system time over threads. The microbenchmark discards
  the first of six batches of 200, reporting the median per-call batch mean.
  The large-width microbenchmarks overlapped some correctness runs. They
  should be read as contention tests. E2E measurements ran separately.
- The benchmark patch and example cross-checked for Apple Silicon with
  `cargo check`. This checks compilation only. Linux affinity and process
  sampling are specific to this experiment. Native macOS execution, MPI
  collectives, other wait policies, exclusive hosts, complex modes, and
  production-length optimizations remain unmeasured.

Run in a fresh worktree. The scripts use uv 0.13.13 and the standard library.
Adjust the CPU list and pair masks to the allocation on other machines.
Keep the measurements separate from builds and other probe runs.

```bash
set -eu
report="$PWD/benchmark/threadteam_1580"
dest=$(mktemp -d)
git worktree add --detach "$dest/src" b5ec357aecbebf54f2eadabf9522735d19e85371
cd "$dest/src"
git apply "$report/probe.patch"
build_probe() {
    cargo build --locked --profile test-fast -p mvmc-core --example cpu_scaling_contract_586
}
measure() {
    uv run --no-project python "$report/measure.py" "$@"
}
build_probe
rustup target add aarch64-apple-darwin
cargo check --locked --target aarch64-apple-darwin --profile test-fast \
    -p mvmc-core --example cpu_scaling_contract_586
for mode in current held scoped; do
    PROBE=$mode MVMC_RS_INNER_THREADS=4 MVMC_RS_INNER_THRESHOLD=1 OMP_NUM_THREADS=1 \
        cargo nextest run --locked --cargo-profile test-fast -p mvmc-core \
        --test c_sr_operands_358 --test physcal_issue181 --test saved_sample_team_regression \
        --no-fail-fast --retries 0 -j 2
done
for size in 16 64; do
    measure profile "$size" 4 >> "$dest/profiles.jsonl"
    measure check "$size" 1 4 >> "$dest/checks.jsonl"
done
measure micro 16 2 4 8 18 36 > "$dest/micro.jsonl"
for size in 16 64; do
    measure time "$size" 1 2 4 8 >> "$dest/short.jsonl"
done
SAMPLES=120 measure time 64 1 4 > "$dest/long.jsonl"
for size in 16 64; do
    measure time "$size" 18 36 >> "$dest/short.jsonl"
done
uv run --no-project python "$report/pairs.py" > "$dest/pairs.jsonl"
sed -i '/\.proc_bind(&\[threadteam::ProcBind::Unpinned\])/d' crates/mvmc-core/src/threading.rs
build_probe
measure time 64 2 4 > "$dest/placement.jsonl"
measure check 64 1 4 > "$dest/placement-checks.jsonl"
cd "$dest"
uv run --no-project python "$report/summarize.py" > results.md
```
