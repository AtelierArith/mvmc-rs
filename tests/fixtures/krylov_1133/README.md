# C mVMC 1.5.0 classic Krylov terms (#1133)

[Source, build and reproduction](../../../c_toolbox/krylov_1133/README.md).
Each block in `models.tsv` starts with `case name domain status` and
ends with `end`. All models have four sites. Fixed sectors `mobile`
and `spin` have two up and two down electrons. The `gc` input uses the
balanced grand-canonical domain with both input counts zero.

| Row | Following fields |
| --- | --- |
| `trans` | output site, output spin, input site, input spin, real part, imaginary part |
| `intra` | site, value |
| `inter`, `hund`, `exchange` | first site, second site, value |
| `term` | real part, imaginary part, then one or two creation/annihilation orbital pairs in C storage order |

Only successful cases emit `term` rows. Orbitals are zero-based
`site + 4 * spin`. Coefficients include the Hamiltonian signs. The
probe verifies alternating creation and annihilation kinds before
printing the orbitals. The statuses `invalid`, `unsupported`,
`nonfinite` and `nonhermitian` represent the corresponding C errors
for malformed input, unsupported families, nonfinite arithmetic and
failed Hermitian validation.

The ordered cases use 2⁵⁴, its negative and a small residual. C sorts
by coordinates and then coefficient and uses compensated sums, with
separate real and imaginary accumulators. The complex transfer at
(1,0) ← (3,0) reduces to 1 + 2i and has an exact conjugate reverse.
The diagonal imaginary parts cancel. The unpaired directed edge in
`zero` cancels before reverse lookup. In `unequal` the reverse differs
by one representable step. In `sorted_overflow` the original alternating
sequence would sum to zero, but the two negative maxima add first in
sorted order and C rejects the intermediate overflow.

Pairs are oriented with the lower site first even for Exchange.
Same-site intersite-density and Hund rows survive. The term stream
expands each density pair over the allowed spin combinations, followed
by the two exchange directions in the pure-spin case. The `spin_transfer`
input fails raw model validation even though its rows would cancel.

## End-to-end checks

The CPU CLI test `stabilized_split_transfer_preserves_the_c_report`
surrounds a unit hopping coefficient with 2⁵⁴ and −2⁵⁴. The resulting
order-two report must match the [original C report](../stabilized_809/real2.dat).
The CUDA tests in `stabilized_tests/compaction.rs` replace rows by
cancelling triples in the mobile and pure-spin inputs. They exercise the
compact table and forced streaming paths. Without compaction, the first
`real2` occupation was 169 instead of 58 despite matching RNG state and
draw count. With compaction the mobile occupation, state and draw count
traces agree at every recorded sample. The largest absolute difference
in the spin report was 2.56e−12.

Run from `gpu/mvmc-gpu-cuda` with cuTENSOR on the selected device.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 \
  --success-output immediate -E 'test(stabilized_tests::compaction)'
```

One RTX 3060 run per case after a diagnostic replay on Linux x86_64
gave the following times for `CanonicalLanczos::run`, including the
host fit and device transfers. The input was prepared before timing.
Each run used two uploads, two downloads and four synchronizations.
Streaming is forced on these small models to test the wide-sector code.

| Case | Path | Elapsed | Uploaded bytes | Downloaded bytes |
| --- | --- | ---: | ---: | ---: |
| real2 | Compact | 11.24 ms | 7176 | 7208 |
| real2 | Streamed | 14.76 s | 2056 | 7208 |
| complex1 | Compact | 10.18 ms | 7160 | 3368 |
| complex1 | Streamed | 2.07 s | 2040 | 3368 |
