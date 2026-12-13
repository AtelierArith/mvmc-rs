# Resident general-orbital grand-canonical endpoints

[Issue #822](https://github.com/AtelierArith/mvmc-rs/issues/822) remains open.
The public CUDA Opt and PhysCal commands still reject grand-canonical inputs.

| Stage | Library support |
| --- | --- |
| Initialization | Caller supplies even-particle rows with ordered, distinct spin-orbitals. |
| Proposal | General-orbital hop, pair addition and pair removal. Four supplied u32 words or four resident cuRAND XORWOW words per walker. |
| Endpoints | Fixed complex Slater table with a single projection plane, Gutzwiller, Jastrow and SpinJastrow. Vacuum through full filling. |
| Decision | Resident Metropolis-Hastings decision and commit. A zero candidate is rejected even for a zero draw. A decision of -1 denotes invalid data. |
| Outstanding | Automated sector initialization, multiple translation planes, anti-parallel and spin-projected chains, DH terms, saved-sample measurement, anomalous correlations and dense SR. |

## Execution

Create [GeneralGcWalkers](../../gpu/mvmc-gpu-cuda/src/grand_canonical.rs)
from the initial rows. Construct [GeneralGcEndpoints](../../gpu/mvmc-gpu-cuda/src/grand_canonical/endpoints.rs)
once for the matching Expert input, prepared Slater table and ensemble size.
Rebuild the endpoint object when changing parameters. Chain each
`propose_random` or `propose_with_tape` call with `evaluate_and_commit`.
The endpoint values and decisions remain available on device. The caller
must handle a negative decision before relying on the resulting chain.

The [endpoint kernel](../../gpu/mvmc-gpu-cuda/src/grand_canonical/endpoints.cu)
reuses the resident complex CUDA gather and pivoted Pfaffian helpers.
The gather reads minus the transpose of the skew table, so the Pfaffian
already has the sign of the orbital pairing. The empty Pfaffian is one.
Each block factors both occupied matrices in the walker's scratch plane.
The projection difference is accumulated in integer counters and weighted
in parameter order. The Pfaffian and occupation-dependent gathers have
no direct tenferro 0.13 operation. The buffers are owned by tenferro,
and the three stages use the same raw CUDA stream.

## Verification on witch

Linux x86_64, Rust 1.99.1, GPU 1 GeForce RTX 3060, NVIDIA driver 580.196.07,
tenferro 0.13.0. Set the CUDA toolkit library path before running.

```sh
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  cargo nextest run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml \
  --locked --lib --run-ignored all --test-threads 1 --no-fail-fast \
  --retries 0 -E 'test(grand_canonical)' --success-output immediate
```

The [independent C 1.5.0 fixtures](../../tests/fixtures/gc_811/README.md)
cover 288 fixed-tape moves in the four-site general APBC case, including
eight warm-up sweeps. All 64 ordered saved configurations and occupation
masks agree. The sums of N and N² are 222 and 948. The supplied SFMT tape
uses 1,212 words including parameter initialization and the first sector,
with the next 624 words checked separately. The test downloads observations
for comparison. An analytic skew table separately checks phases, reversed
label order, full and empty endpoints, nonzero projection differences and
the zero-amplitude rules.

The resident XORWOW timing starts after a warm-up move and includes 80
moves on 64 walkers with a single final synchronization. Two runs from
seed 79 on an RTX 3060 took 4.190 and 4.166 ms and returned the same final ensemble. RawExec reports zero explicit
upload or download calls in the timed region. These counters exclude
implicit provider activity. The logical model storage is 88,264 bytes,
including 81,920 bytes of factorization scratch. The two configuration
tables, moves, probabilities, decisions and tape use another 11,776 bytes.
This excludes driver, allocator and cuRAND internals.
