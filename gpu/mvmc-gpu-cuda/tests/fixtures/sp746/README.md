# Spin projection after rank updates (#746)

## Reproduction

The fixed-parameter input comes from `AtelierArith/mvmc-rs`, branch
`gpu_test_misawa`, commit `7b93c39227faf8e48b34474677e9bafac6823b32`,
`benchmark/square_hubbard_a100/inputs/pp_L8_U8_SP`. The model is half-filled
8×8 Hubbard with periodic boundaries, U=8, 8 spin quadrature points and
4 translations. The source used a C development build on Fugaku. We use
only its input parameters and supply an independent CPU C-order comparison
on the actual GPU sample.

The original `zqp_opt.dat` restart has SHA-256
`80da2d017cb80d23ae291ebed64185211d120748020182303819d1b04f83c540`.
The fixture strips trailing spaces on its single line. The resulting SHA-256 is
`e895ea3bf7014cee4f710d71efe1f273825b7c10b1dbab468aac5df05163ece2`.
The test reuses the [AP/P U4 files](../antiperiodic/README.md) from the
same source, setting U=8, NMPTrans=4, positive transfer and translation
signs, and dropping the AP orbital sign column. We checked the resulting
interaction, hopping, orbital and translation files byte for byte against
P/P. The test omits the Green requests and sets sampling controls directly.

To reproduce a full energy run from the repository root using Bash, set
`case_name=pp_L8_U8_SP` and `seed=81`. The second case uses
`case_name=ap_p_L8_U4_SP` and `seed=79`. The unprojected control uses
`case_name=pp_L8_U8_NP` and `seed=81`.

```sh
work=$(mktemp -d)
src=benchmark/square_hubbard_a100
git archive 7b93c39227faf8e48b34474677e9bafac6823b32 "$src" | tar -x -C "$work"
d="$work/$src/inputs/$case_name"
uv run --no-project python "$work/$src/generate_green_defs.py" --L 8 --origins sublattice "$d"
sed -i '/TwoBodyG/d' "$d/namelist.def"
sed -i "s/^NDataQtySmp .*/NDataQtySmp 150/;s/^NVMCSample .*/NVMCSample 320/;s/^RndSeed .*/RndSeed $seed/" "$d/modpara.def"
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo build --locked --profile test --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --bin mvmc-cuda
time gpu/mvmc-gpu-cuda/target/debug/mvmc-cuda resident-physcal "$d/namelist.def" "$d/zqp_opt.dat" "$work/out"
```

## Captured regression

On `40d29f8eea66acd4aada16ce84710a01ed69fcee` the P/P U8 outlier was
walker 149 at window 42 (both zero based). To identify it we evaluated
the per-walker Hamiltonian terms after 6,400 warm-up proposals and 43
intervals of 64 proposals, then invoked the resident rebuild on the
unchanged positions and evaluated the same terms again. Selecting the
largest absolute change identified the following values.

| Quantity | Carried | Rebuilt |
| --- | ---: | ---: |
| Pfaffian in plane 0 | 6.310437e43 | −6.109172e−5 |
| Weighted overlap | 3.127461e41 | 404.310018 |
| Local energy | −1150.728749 | −22.853839 |
| Window mean | −36.328050 | −32.803441 |

The issue occurs in a single projection component. Plane 0 alone
contributed the entire carried overlap to displayed precision. With
fresh factors it contributed about −7.49e−10 of the overlap. The
absolute sum of the fresh weighted components was 461.71, close to
the magnitude of the sum. A cancellation cutoff on that sum would
miss this error.

`walker149.txt` starts with the 64 electron positions at the last
scheduled rebuild in window 39, then contains 55 rows of five unsigned
XORWOW words. We recorded the packets in step, walker, word order,
took walker 149 at each step, and replayed one proposal at a time.
The rebuild reset its accepted counter at proposal 33 of window 39
(zero based). Removing rejected proposals from the remaining packets
through window 42 reproduced the same positions and stale energy on the
original build. The tape and initial configuration are test inputs.
The test recomputes expectations from the CPU C-order path using the
positions just before observation. It also checks that observation
preserves the positions. The error bounds use the existing square test's
fresh-factor budget with the maximum plane Frobenius condition, about
4.18e5 here, and the absolute sums of the energy and overlap contributions.

```sh
CUDA_VISIBLE_DEVICES=0 cargo nextest run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml \
  --locked --lib --run-ignored all -E 'test(physcal_refreshes_spin_projection)' \
  --success-output immediate
```

The device refactor gave energy −22.853838755995618 and the CPU gave
−22.853838755995554. The refresh uses the existing tenferro RawExec
stream and resident factorization buffers. It adds no host downloads,
uploads or stream synchronizations. It resets the accepted counter and
the next proposal uses the fresh tables. Sampling can consequently
follow a different path even with identical RNG packets. The test
does not establish correctness of every earlier acceptance decision.

## End-to-end checks

Linux x86_64, Rust 1.99.1, NVIDIA driver 580.196.07, GeForce RTX 3060
device 0, NVRTC with FMA contraction disabled, test profile. Variance
is the window mean of squared energies minus the squared window mean.
The reported ratio divides the maximum variance by the median across
150 windows. Each run measures 48,000 samples. These are focused
regression checks. The separate A100 comparison against C in #746
still needs separate verification.

| Input and seed | Max / median before | Max / median after | Target window | Mean energy before | Mean energy after |
|---|---:|---:|---:|---:|---:|
| P/P U8 SP, 81 | 687.65 | 3.10 | 42 | −36.328050 | −32.832761 |
| AP/P U4 SP, 79 | 526.37 | 5.02 | 62 | −53.114413 | −54.978927 |

The last two columns show the target window after complete runs.
The rebuilt value in the diagnostic table instead holds all original
configurations fixed and refactors only for that measurement.

On the shared test machine, wall time for AP/P U4 SP with OneBodyG was
88.79 s before (541 samples/s) and 61.76 s after (777 samples/s), measured
with separate CLI invocations including startup. For P/P U8 SP, a baseline
executable from the verification checkout with the same sampler and
PhysCal code took 117.46 s (409 samples/s) and the updated executable
took 132.07 s (363 samples/s). The accelerator was shared with other
checks, and the compilation cache state varied. These single runs cannot
isolate the cost of refactoring or establish a throughput improvement.

The [full L8 validation on two RTX 3060 devices](../../../../../benchmark/gpu_physcal_746/README.md)
covers all 30 SP runs and 30 NP controls with the original round-three inputs.
