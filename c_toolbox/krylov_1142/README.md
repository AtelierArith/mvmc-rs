# C mVMC 1.5.0 fixed-sector neighbor probe (#1142)

Use upstream v1.5.0, commit `fbe4d1daeb152874e498d52a53259f3c6c0b290c`.
From the repository root set `src` to that source root and run

```sh
c_toolbox/krylov_1140/generate.sh "$src" fixed | diff -u tests/fixtures/krylov_1142/order.tsv -
```

The [#1140 generator](../krylov_1140/README.md) verifies and extracts the
same bounded engine functions with the same line ranges, SHA-256 hashes
and compiler options. Fixed mode checks two additional hashes in this
directory and links all of src/mVMC/classic_krylov_model.c and libm.
The reference run used Linux x86_64, GCC 13.3.0, C11, -O2, -Wall -Wextra
-Werror, -fno-fast-math -ffp-contract=off and
-DMVMC_ENABLE_POWER_LANCZOS_BOUNDED_ENGINE. No MPI, BLAS, Julia or Rust
runtime is needed.

The driver calls the serial classic model constructor with the fixed
domain. The upstream model supplies the signed transfer coefficients
and both four-operator exchange terms per pair. The extracted apply_term
checks the final particle counts and pure-spin constraints. The driver
forms the conjugate of the outgoing coefficient times the fermionic
sign as in bounded_krylov_engine.c line 1105, then calls the original
sort_neighbors. All surviving destinations must be distinct, so neither
canonical term tie breaking nor compensated merging affects these rows.
This tests transition weights and order only. It does not sample or
solve for Krylov coefficients.
