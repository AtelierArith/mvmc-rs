# C model construction probe (#1133)

The driver calls
[`mvmc_classic_krylov_model_workspace_create_domain_from_root`](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/mVMC/classic_krylov_model.c#L741-L860)
from C mVMC v1.5.0, commit `fbe4d1daeb152874e498d52a53259f3c6c0b290c`.
It compiles the whole unmodified `src/mVMC/classic_krylov_model.c` with
the upstream headers. [SHA-256 checks](sources.sha256) cover that source
and the two model headers. Use a clean checkout and run from the Rust
workspace root.

```sh
c_toolbox/krylov_1133/generate.sh /absolute/path/to/mVMC \
  > tests/fixtures/krylov_1133/models.tsv
```

Generated on Linux x86_64 with GCC 13.3.0, glibc 2.39 and
`-std=c11 -O3 -fno-fast-math -ffp-contract=off -DMVMC_ENABLE_POWER_LANCZOS_BOUNDED_ENGINE -lm`.
Clang 18.1.3 produced the same rows with these options. The probe
exercises the single-rank constructor, including raw validation,
compaction, Hermiticity checks and Fock operator expansion. It does
not run file parsing, sampling, fitting, MPI, BLAS, Julia or Rust.

## Model scope

* Canonical stabilized execution uses the classic constructor via
  `power_lanczos_classic_bridge.c:364`. The grand-canonical bridge
  `power_lanczos_gc_bridge.c:238` calls
  `mvmc_power_lanczos_model_create_from_view` with a GC domain, which
  reaches the same constructor. The fixture exercises GC balanced counts.
* Independent Lanczos uses the builders selected in
  `power_lanczos_independent_driver.c:500–509`. Their materialized and
  streamed paths in `power_lanczos_independent.c:278–305,548ff` visit
  transfer and InterAll rows in input order. They do not pass through
  this constructor.
