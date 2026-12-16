# Independent physical row cancellation (#1167)

Follow the [#1165 build instructions](../krylov_1165/README.md) with the
same C mVMC v1.5.0 source, SHA-256 manifest, compiler and diagnostic
insertions. From the Rust repository root run

```bash
set -eu
out=$(mktemp -d)
c_toolbox/krylov_1165/generate.sh "$src" "$build" "$out" 1167
diff -ru --exclude=README.md tests/fixtures/krylov_1167 "$out"
```

two_site.sh constructs the inputs of
[Julia-mVMC #140](https://github.com/tmisawa/Julia-mVMC/issues/140)
for x = 0 (compact) and x = 1 (balanced). The driver runs unmodified and
instrumented executables and verifies the same status and report, including
the original failure. The diagnostic before line 644 records the physical
term count after the matrix solve and before any final-chain attempts.
It leaves the arithmetic and control flow intact. Both C refinement
settings produced identical fixtures.
