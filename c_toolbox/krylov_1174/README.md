# Power-Lanczos coefficient block probe (#1174)

Use the C mVMC v1.5.0 source tree at
`fbe4d1daeb152874e498d52a53259f3c6c0b290c`. From this repository's root,
set `src` to its root directory and run

```sh
c_toolbox/krylov_1174/generate.sh "$src" > /tmp/products.tsv
diff -u tests/fixtures/krylov_1174/products.tsv /tmp/products.tsv
```

The script checks SHA-256 hashes in `sources.sha256`. The reference used
Linux x86_64 and GCC 13.3.0. The script specifies the complete C11 flags,
including `-O2 -fno-fast-math -ffp-contract=off`. It uses whole unmodified
C source files. The linker drops unused sections. Only libm is needed.

The probe starts at the precomputed complex product for entry (0,1) of
the forward Hamiltonian. It isolates summation from guide rescaling and
multiplication. It runs neither a sampler nor a GEVP.

* Independent mode includes `power_lanczos_independent_driver.c` to call
  the static `matrix_block_add_sample` and `complex_sum_value` (lines
  113–139 and 177–187).
* Classic fixed and grand-canonical modes share the loop at
  `power_lanczos_stabilized.c` lines 1871–1919. The probe uses the same
  diagnostic accumulator initialization and the forward-product addition
  at `krylov_matrix_measurement.c` lines 606–608 with unit weight. The
  implementation is in `krylov_streaming_statistics.c` lines 27–63 and
  214–246. The probe calls `mvmc_krylov_matrix_measurement_extract_block`
  directly to read the numerator (lines 702–745 of the measurement file).
