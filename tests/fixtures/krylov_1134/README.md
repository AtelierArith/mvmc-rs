# Grand-canonical stabilized Hamiltonians (#1134)

[Source and regeneration](../../../c_toolbox/krylov_1134/README.md).
Each row of `duplicates.tsv` contains a name, three real up-spin
transfer coefficients from site 1 to 0, three from 0 to 1, the
reader's Hermiticity result (1 for pass), then the signed first
Hamiltonian coefficient or `reject` for GC balanced and GC even.
The probe tests both stages independently. A production run must
pass both.

For B = 2⁵⁴, the raw C reader sums (B, 1, −B) in input order to zero.
The classic builder sorts and compensates to recover 1. Reversing
the bond with (B, 0, −B) therefore fails only after compaction.
Using (B, −B, 1) on that reverse bond instead fails at the reader
even though the compensated sums match. The `both` row restores the
original unit hopping after compaction, providing a direct replay of
the [general-orbital C results](../gc_811/general/expected_pl/zvo_pl_out_001.dat).

The same model builder canonicalizes unordered site pairs for
CoulombInter and Hund. The [GC operator expansion](../krylov_1133/README.md)
covers these pair orientations and complex conjugate transfers.
CPU sampling, both CUDA row formats and optional exact refinement
use the compacted coefficients. The runner returns the original input
rows to its caller. Ordinary GC and independent Lanczos keep their
own input rules.

## CPU replay

On Linux x86_64 with Rust 1.99.1, tenferro 0.14.0 and OpenBLAS 0.3.26,
run the test-fast CLI in each scratch directory from the reproduction
script with `mvmc -e --out-dir dst namelist_pl.def initial.def`.
The accepted `both` case gave −7.547154512080203 for the energy and
5.264429812645957 for the variance. All three rejections occurred at
the same validation stage as in the C executable.

## CUDA replay

From `gpu/mvmc-gpu-cuda`, select one RTX 3060 and run the following
with and without `--features gc-refinement`.

```sh
cargo nextest run --locked --features gc-refinement --run-ignored all \
  --test-threads 1 --success-output immediate -E 'test(lanczos::tests::compaction)'
```

With refinement enabled, the AP and general tests needed no refinement
requests. One timed run after a diagnostic replay used two uploads, two
downloads (3824 bytes total) and four synchronizations per case. These
figures include the tenferro fit and exclude host model setup.

| Input | Compact time | Compact upload | Forced streaming time | Streamed upload |
| --- | ---: | ---: | ---: | ---: |
| AP | 5.49 ms | 16624 bytes | 487.35 ms | 2304 bytes |
| General | 5.28 ms | 22264 bytes | 440.23 ms | 2296 bytes |

The separate single-site test checks cancellation requests against the C
refinement count. Its transfers include those host requests.
