# Independent H′ merge probe (#1166)

Use the [#1165 serial build and instrumentation](../krylov_1165/README.md).
The same source pin, compiler, flags and thread limits apply. Set src to
the unmodified mVMC v1.5.0 source root and build to the CMake build root.
The additional hashes in sources.sha256 cover the physical transfer bridge.
Run from the Rust workspace root.

```bash
set -eu
out=$(mktemp -d)
c_toolbox/krylov_1165/generate.sh "$src" "$build" "$out" 1166
diff -ru --exclude=README.md tests/fixtures/krylov_1166 "$out"
```

The fourth argument enables cases.sh. The generator compares all 1153
diagnostic evaluations and the complete report to the clean control for
split, spectator and zero. For the directed model it keeps the new
evaluations and report. The asymmetric transfer must fail before the
first final evaluation. Both C refinement configurations agreed.

C builds the H′ operator in power_lanczos_independent.c lines 239–326.
bounded_krylov_engine.c lines 228–266 and 1079–1159 use canonical order,
apply the strings, conjugate the signed coefficients, sort by destination
and merge duplicates with the component sums at lines 741–818. The physical
H uses power_lanczos_independent.c lines 475–589 and preserves each applied
term. The classic bridge at power_lanczos_independent_driver.c line 485
receives physical Trans from vmcmain.c lines 823–825 for the Hermiticity
check in classic_krylov_model.c.
