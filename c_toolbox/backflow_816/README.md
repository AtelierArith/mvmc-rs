# BackFlow sampling and MPI profile

The comparison starts at Rust `4e325d0a` (#814). The four-site workload
uses the complex antiperiodic BackFlow case from [#805](../../tests/fixtures/backflow_805/README.md)
with 25,000 warm-up sweeps and 16 saved samples. The larger workloads are
synthetic 16- and 24-site antiperiodic rings at half filling, with all
translations, nonzero complex BackFlow coefficients, nearest-neighbor
hopping, and on-site repulsion. They use 48 warm-up sweeps and 32 saved
samples. The deterministic input generator takes the ModPara and compact
BackFlow format from the same checked-in C fixture.

The sampler assembles proposals once per local projection sector. The
skew trial and independent LU preparation still compute their own
factorizations from the same unfactored block. A failed local
factorization contributes only its status to the overlap reduction.
Every rank, including ranks with no sectors, consumes the collective
status before using the overlap. BackFlow groups preserve the input
order within each channel.

## Stage profile

Measured on Linux x86_64 on `witch` with a Xeon E5-2699 v3, Rust 1.99.1,
test-fast, MPICH 4.2.3 and OpenBLAS 0.3.26 with `OPENBLAS_CORETYPE=HASWELL`.
The table reports wall milliseconds, before → after. Each value is the
median of three runs after averaging each run over its ranks. Runs used
the CPU affinity set 4,7,10,13.

| Ranks | Sites | Sampling assembly | Sampling factorization | Sampling inverse | Sampling collective | Virtual assembly | Virtual factorization |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 472.34 → 326.48 | 89.68 → 83.62 | 55.52 → 55.78 | 4.23 → 4.70 | 0.50 → 0.59 | 0.07 → 0.07 |
| 1 | 16 | 329.76 → 233.01 | 76.50 → 74.38 | 16.20 → 15.46 | 0.08 → 0.08 | 87.21 → 87.78 | 23.42 → 23.63 |
| 1 | 24 | 1697.80 → 1154.37 | 462.15 → 447.93 | 74.14 → 69.87 | 0.15 → 0.15 | 478.05 → 476.60 | 161.20 → 157.13 |
| 4 | 4 | 214.08 → 147.18 | 29.81 → 28.33 | 19.07 → 18.99 | 217.36 → 124.05 | 0.16 → 0.16 | 0.02 → 0.02 |
| 4 | 16 | 98.00 → 68.05 | 21.69 → 21.45 | 4.43 → 4.35 | 5.32 → 3.02 | 25.12 → 25.60 | 6.79 → 6.82 |
| 4 | 24 | 491.78 → 332.25 | 132.28 → 130.08 | 20.37 → 20.22 | 23.10 → 10.52 | 134.21 → 133.97 | 45.34 → 43.97 |

Virtual moves recorded zero inverse and collective events. At four
sites, the factorization and inverse event counts stayed at 122,395
and 44,801 per rank. Proposal evaluation MPI calls fell from 244,790
to 122,395 per rank. Assembly timings include the cost of copying
cached blocks to factorization buffers. The sampler stores one
unfactored occupied block per local projection sector.

## End-to-end measurements

Uninstrumented wall time includes MPI launcher startup and file output.
Values are medians of five alternating pairs in seconds with CPU affinity
set 2,5,8,11. Each run uses one sampling group. All measured cases improved,
including the four-site case.

| Ranks | Sites | Before | After | Reduction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 0.612 | 0.501 | 18% |
| 1 | 16 | 0.557 | 0.462 | 17% |
| 1 | 24 | 2.671 | 2.176 | 19% |
| 2 | 4 | 0.613 | 0.458 | 25% |
| 2 | 16 | 0.378 | 0.329 | 13% |
| 2 | 24 | 1.758 | 1.438 | 18% |
| 4 | 4 | 0.618 | 0.459 | 26% |
| 4 | 16 | 0.303 | 0.262 | 14% |
| 4 | 24 | 1.044 | 0.893 | 14% |

A separate three-pair repetition measured 0.707 → 0.536 s,
0.688 → 0.533 s and 0.626 → 0.431 s for four sites at 1, 2 and 4 ranks.
For 24 sites it measured 3.029 → 2.494 s, 1.874 → 1.572 s and
1.009 → 0.859 s. An earlier series during concurrent builds produced
the same direction of change, with large timing outliers at four
ranks. All 54 matched PhysCal results from that series agreed at
absolute 2e-12 and relative 2e-13 with zero maximum difference at the
reported precision.

## Reproduction

Use Linux x86_64 and one BLAS, OpenMP, Rayon and mVMC inner thread per
rank. Build baseline and candidate in distinct worktrees using
`cargo build -p mvmc-cli --locked --profile test-fast --features mpi`.
The executable arguments below can point to any two builds of that
configuration. The script generates all three workloads for each rank count
and reports end-to-end wall time including launcher and CLI startup.
Each pair uses the same inputs and a fresh output directory. One warm-up
pair per cell is excluded, and the five timed pairs alternate order.

```sh
taskset -c 2,5,8,11 uv run --no-project python c_toolbox/backflow_816/benchmark.py \
  "$before/target/test-fast/mvmc" "$after/target/test-fast/mvmc" "$results" \
  --warm 48 --samples 32 --repetitions 5
```

For a stage profile, make two additional disposable worktrees and
instrument both with the script below. Build them with the same command
and run the timing script with the instrumented binaries. In each
rank's stderr, `backflow-stages` reports wall milliseconds and event
counts for assembly, skew/determinant factorization, inverse preparation
and collectives. The sampling event for collectives covers the full
evaluation's communication, which uses two calls on a successful
baseline evaluation and one after the change. Virtual moves in these
workloads execute without inverses or collectives. Use the uninstrumented
binaries for timing medians.

```sh
uv run --no-project python c_toolbox/backflow_816/instrument.py "$profile_before"
uv run --no-project python c_toolbox/backflow_816/instrument.py "$profile_after"
cargo build --manifest-path "$profile_before/Cargo.toml" -p mvmc-cli \
  --locked --profile test-fast --features mpi
cargo build --manifest-path "$profile_after/Cargo.toml" -p mvmc-cli \
  --locked --profile test-fast --features mpi
taskset -c 4,7,10,13 uv run --no-project python c_toolbox/backflow_816/benchmark.py \
  "$profile_before/target/test-fast/mvmc" "$profile_after/target/test-fast/mvmc" "$stages" \
  --warm 48 --samples 32 --repetitions 3 --ranks 1 4
```

## C parity

The [near-node probe](../../tests/fixtures/backflow_nodes_809/README.md)
tests the different skew and LU values against C 1.5.0 and preserves
the original acceptance draw through recovery and rechecks. The
grouped BackFlow test uses the checked-in C fixtures on 2 and 4 ranks.
It compares saved configurations, move counters, draw counts and all
624 next SFMT words on every rank for the identity, antiperiodic and
general-orbital cases. The normal, general and OptTrans CLI tests also
compare energies, Green functions and SR outputs against C 1.5.0.
