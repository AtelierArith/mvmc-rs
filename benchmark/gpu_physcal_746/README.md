# L8 CUDA PhysCal comparison for #746

The [one-walker regression](../../gpu/mvmc-gpu-cuda/tests/fixtures/sp746/README.md)
isolates the error in a spin-projected measurement. This benchmark checks
the effect of refreshing the factors over complete sampling runs. It uses
the six 8×8 Hubbard inputs from [round 3 of #727](https://github.com/AtelierArith/mvmc-rs/issues/727)
with the full Green requests. The three unprojected (NP) inputs exercise
the unchanged path. The three spin-projected (SP) inputs combine four
translations and eight spin quadrature points.

## Reproduction

Use Bash, Git, uv with Python 3.10 or newer and a configured CUDA toolchain.
The separate benchmark branch contains the original inputs, their SHA-256
manifest and the reference values. Extract it in a fresh scratch directory.
The commands below start independent jobs on two GPUs. For one GPU run the
two shards sequentially on the same device. The report reads each seed's
raw output, so a failed or missing run cannot disappear from the comparison.

```sh
git fetch origin gpu_test_misawa
work=$(mktemp -d)
git archive 7b93c39227faf8e48b34474677e9bafac6823b32 benchmark/square_hubbard_a100 |
  tar -x -C "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo build --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --locked --profile test --bin mvmc-cuda
bin=gpu/mvmc-gpu-cuda/target/debug/mvmc-cuda
script=benchmark/gpu_physcal_746/compare.py
CUDA_VISIBLE_DEVICES=0 uv run --no-project python "$script" "$work" --binary "$bin" --shard 0 &
first=$!
CUDA_VISIBLE_DEVICES=1 uv run --no-project python "$script" "$work" --binary "$bin" --shard 1 &
second=$!
wait "$first"
wait "$second"
uv run --no-project python "$script" "$work" --csv "$work/seeds.csv"
```

The benchmark branch's `prepare_run.py` checks every input against the
reference manifest before writing the sampling overrides. The comparison
checks the manifest digest, model and Green files, the prepared ModPara
digest and the sampling metadata. Keep the directory until the comparison
has completed. No network connection or C runtime is used by the program.

## Protocol

The executable uses Rust revision `ea8688fa2c3c1c8c6a837a8a5b96f52518291aa3`,
Linux x86_64, Rust 1.99.1, CUDA driver 580.196.07, two GeForce RTX 3060
devices and one CPU thread each for OpenMP and OpenBLAS. Each process
uses a single device, with odd seeds on device 0 and even seeds on device 1.
The shared machine was used for validation. See the
[focused measurements](../../gpu/mvmc-gpu-cuda/tests/fixtures/sp746/README.md#end-to-end-checks)
for throughput observations.

Each case uses ten independent seeds from 79 through 88 inclusive, 320
walkers, one sweep between measurements and 100 warm-up sweeps (300 for
P/P U8 NP). P/P U4 takes 75 windows per seed, the other inputs take 150.
That matches the 24,000 or 48,000 samples per independent C bin. The
C-mVMC reference is the development build `d4430b9d` recorded in the
benchmark manifest, on Intel x86_64 with 24 MPI ranks for P/P U4 and
Fugaku A64FX with 48 MPI ranks otherwise. Each C comparison uses its
original ten-bin mean and standard error. These values provide the
statistical baseline for #746. They do not establish C 1.5.0 parity.

For each seed the script computes three intensive observables.

- Energy is the mean total energy divided by 64.
- Double occupancy is the average of ⟨nᵢ↑ nᵢ↓⟩ over all sites.
- S(π,π)/N is the mean of the staggered spin correlations over requested
  origins and all 64 destinations. The staggered sign is (−1) raised to
  the sum of both sites' x and y coordinates. P/P U4 uses every site
  as origin. The other cases use sites 0, 1, 8 and 9. On-site S² is
  3/4 × (density − 2 × double occupancy).
  At distinct sites the longitudinal part comes from the density
  differences divided by four. Reordering each spin-conserving exchange
  Green pair into a transverse spin product gives a minus sign, so
  subtract half the sum of the two exchange rows.

Treat each seed as one independent observation. The GPU standard error is
the sample standard deviation divided by √10. For each observable the
signed score is (GPU − C) divided by the quadrature sum of the two standard
errors. The acceptance range is |z| ≤ 3. Each window contributes a separate
variance diagnostic, the walker mean of the squared local energies minus
the squared walker mean energy. Pool these variances within each case.
The maximum must be at most 100 times the case median. All ten runs enter
every comparison, including all extreme values.

## Results on witch

All 60 runs completed using seeds 79–88. Each of the 7,500 windows
contains 320 walkers. The [per-seed CSV](seeds.csv) includes all 2.4
million samples. The following table uses signed scores relative to
the pinned C results. The largest absolute score was 2.7839 for double
occupancy in P/P U4 SP. The largest SP variance ratio was 16.55.
All six cases met both thresholds.

| Boundaries | U | Projection | Windows | Max / median | z energy | z double occupancy | z S(π,π)/N |
|---|---:|---|---:|---:|---:|---:|---:|
| P/P | 4 | NP | 750 | 77.9941 | −0.6100 | +1.9358 | −1.6634 |
| P/P | 4 | SP | 750 | 16.5524 | +0.0251 | −2.7839 | +1.7999 |
| P/P | 8 | NP | 1500 | 8.6999 | +1.6912 | +0.8194 | −2.3661 |
| P/P | 8 | SP | 1500 | 3.2274 | +0.8020 | +1.6573 | −0.3922 |
| AP/P | 4 | NP | 1500 | 7.7677 | +0.5531 | +2.1614 | −1.9429 |
| AP/P | 4 | SP | 1500 | 6.4858 | +0.3243 | −0.3049 | −0.1704 |

The statistical check complements the supplied-tape diagnosis for walker
149. It does not establish trajectory parity across the GPU XORWOW and
C SFMT streams. These results apply to RTX 3060 hardware on witch.

## Throughput

On GPU 0 of witch (RTX 3060), run the AP/P U4 SP input with seed 79,
320 walkers, 100 warmup sweeps, interval 64 and 150 windows. Time the
complete resident-physcal process with a monotonic clock, including startup
and output to a fresh directory each time. The order was original, fixed,
fixed, original. Both test-profile binaries processed 48,000 samples per run.
GPU 1 was running other tests on the same host.

| Revision | Seconds per run | Combined samples/s | Peak / median variance per run |
|---|---|---:|---:|
| 40d29f8e | 75.512, 74.961 | 638.0 | 526.37 |
| ea8688fa | 82.751, 82.374 | 581.4 | 5.02 |

Rebuilding the factors reduced throughput by 8.9% on this input. The
two runs per revision do not establish a general performance estimate
or measure A100 performance.
