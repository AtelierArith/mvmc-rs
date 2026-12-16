# Coincident diagonal weights in grand-canonical Lanczos (#1138)

The inputs derive from [gc_811](../gc_811/README.md). In both the
antiparallel and general case, replace every diagonal transfer by
B = 2⁵⁴ and add one same-site Hund coupling −B per site. Leave
off-diagonal transfers, intersite Hund and density terms unchanged.
The added Hamiltonian contribution per spin orbital is −B n + B n²,
which vanishes for n in {0,1}. Compare with removing the original
diagonal transfers. Keeping their original coefficients in the same
model key would round away the small terms during compaction.

Before the fix both CPU runs stopped at the 0.25 anti-Hermitian check.
The C energies were 0.23740288433264528 and −0.45479115587870234.
C merges signed weights before scaling amplitudes. The ordinary
bounded engine uses compensated addition in canonical operator order.
Exact refinement evaluates individual terms as rationals.

## Regeneration

Use the unmodified serial GCC build from [gc_811](../gc_811/README.md)
at v1.5.0 commit fbe4d1daeb152874e498d52a53259f3c6c0b290c with
the source and gcc build directories under the same work directory.
From the repository root run

```sh
c_toolbox/krylov_1138/generate.sh "$work"
```

Generation used Linux x86_64, GCC/G++/GFortran 13.3.0, OpenBLAS
0.3.26 and one thread. The script verifies the original source hash,
reuses the [gc_824 probes](../gc_824/README.md) with the release
compiler flags and compares both reports with the uninstrumented
executable. The namelists in this directory reference the unchanged
files in gc_811. Pass that case's initial.def as the restart.

Each trace.state contains 64 coefficient and 64 final samples with
occupation mask, SplitMix64 state and draw count. Each trace.moments
contains the scales, scaled coefficients and packed Krylov moments.
The two zvo files contain the energy and particle-number reports.

## RTX 3060 replay

From gpu/mvmc-gpu-cuda, run with one visible device and cuTENSOR.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 \
    --success-output immediate -E 'test(stabilized_gc_coincident_diagonal_matches_c)'
```

One run after a diagnostic replay used two uploads, two downloads
(3824 bytes total) and four synchronizations in each case. Timing includes
the tenferro fit and excludes host model preparation.

| Case | Compact time | Uploaded | Forced streaming time | Uploaded |
| --- | ---: | ---: | ---: | ---: |
| AP | 5.64 ms | 16528 bytes | 491.54 ms | 2816 bytes |
| General | 5.35 ms | 21664 bytes | 394.88 ms | 2496 bytes |
