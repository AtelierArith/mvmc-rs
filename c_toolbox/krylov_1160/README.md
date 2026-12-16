# Fixed-sector final-chain cancellation probe (#1160)

Use C mVMC v1.5.0 at `fbe4d1daeb152874e498d52a53259f3c6c0b290c`
and the serial [GCC build](../../tests/fixtures/lanczos2_809/README.md).
Set `src` to the pristine source root and `build` to the CMake build root
containing src/mVMC/vmc.out. Run from the Rust repository root.

```bash
set -eu
out=$(mktemp -d)
c_toolbox/krylov_1160/generate.sh "$src" "$build" "$out"
diff -ru --exclude=README.md tests/fixtures/krylov_1160 "$out"
```

The script verifies sources.sha256 relative to src/mVMC. It first links
the complete unmodified absolute_pfaffian.c and krylov_final_state.c with
controls.c, discarding unused sections. The flags are GCC 13.3, C11, -O3,
-ffunction-sections, -fdata-sections, -ffp-contract=off, -fno-fast-math,
-DMVMC_ENABLE_POWER_LANCZOS_P5_CORE,
-DMVMC_ENABLE_POWER_LANCZOS_BOUNDED_ENGINE, -Wl,--gc-sections and -lm.
The synthetic tests call the C policy, evaluation and acceptance functions
directly with exact input scalars and a supplied uniform.

The executable checks use Linux x86_64, GCC 13.3, OpenBLAS 0.3.26, one
OpenMP and BLAS thread, no MPI and no GEMMT. Both MVMC_GC_REFINEMENT=OFF
and ON gave the same traces. Each input runs once with the unmodified
executable and once with a diagnostic executable. Both must exit 1 with
an amplitude failure and leave an empty zvo_pl_out_001.dat. In temporary
copies of the full sources the script inserts stderr writes before
krylov_final_state_chain.c lines 166, 170, 179 and 188 and
krylov_final_state.c line 938. It rebuilds just those two objects using
CMake's original flags (including -O3 -DNDEBUG -fopenmp -fno-fast-math
-ffp-contract=off) and link command. Neither C checkout nor build
products are modified. The optional fourth argument replaces the path
to the base real fixture.
