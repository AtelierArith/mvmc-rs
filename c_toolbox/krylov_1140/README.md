# C mVMC 1.5.0 bounded Krylov destination order

From the repository root, set `src` to the unmodified upstream mVMC
v1.5.0 tree at `fbe4d1daeb152874e498d52a53259f3c6c0b290c` and run

```sh
c_toolbox/krylov_1140/generate.sh "$src" | diff -u tests/fixtures/krylov_1140/order.tsv -
```

The shell script verifies SHA-256 hashes in sources.sha256 and builds a
temporary C11 translation unit on Linux x86_64 with GCC 13.3.0, -O2,
-Wall -Wextra -Werror -fno-fast-math -ffp-contract=off and
MVMC_ENABLE_POWER_LANCZOS_BOUNDED_ENGINE defined. This integer kernel
probe needs no BLAS, MPI, Julia or Rust runtime.

The script extracts the following inclusive source ranges from src/mVMC.

* bounded_krylov_engine.c lines 1–88 and 158–189 supply headers, types,
  bit operations and configuration_compare.
* krylov_fock_reference.c lines 197–202 supply the Fock word count.
* bounded_krylov_engine.c lines 603–739 apply a term with domain and
  parity checks and sort the neighbors by destination and term index.

The local driver assembles single directed terms for the balanced GC
domain. All destinations are distinct, so the term index never breaks a
tie. The probe checks a single row of transitions for each source.
Full Hamiltonian validation, coefficient merging, amplitude recursion
and sampling are outside its scope.

In power_lanczos_stabilized.c lines 1715–1784 the fixed and GC bridges
both supply the bounded plan. The coefficient and final chains begin
sessions at lines 1825 and 1988. In bounded_krylov_engine.c lines
1119–1159 the engine sorts, merges coincident weights and recursively
forms contributions in that order for mvmc_scaled_complex_sum_ordered.
Exact refinement follows a separate path. krylov_refinement.cpp lines
314–339 iterate the model terms directly and accumulate contributions
with rational coefficients.
