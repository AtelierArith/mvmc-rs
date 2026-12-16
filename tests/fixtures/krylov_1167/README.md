# Exact and unresolved zeros in independent H (#1167)

[Regenerate with C mVMC v1.5.0](../../../c_toolbox/krylov_1167/README.md).
status.txt and trace.tsv record the original C behavior using the
[#1165 format](../krylov_1165/README.md). terms.txt comes from the
coefficient chain even for runs that fail later.

Three cases expose [Julia-mVMC #140](https://github.com/tmisawa/Julia-mVMC/issues/140).
C rejects the exact zero in a row of H. Rust recognizes this zero only
if all applied terms share a destination and every addition of the signed
coefficients is exact with a zero final sum. Compare the final evaluations,
draws and report to the equivalent C controls below. Compare physical counts
to the actual input's terms.txt.

| Input | C control | Physical term count |
| --- | --- | ---: |
| balanced | compact | 256 |
| scaled | ../krylov_1165/clean | 1024 |
| mixed | ../krylov_1165/clean | 432 |

balanced and compact use initial.def. Their Hamiltonians differ by the
up minus down particle count, zero in this two-site sector with one
electron of each spin. The four-site cases use the #1165 restart and
operators. near_scaled changes all three negative unit transfers by
one ULP so that every formerly cancelling row has a nonzero residual.
near_mixed changes the last negative pair coefficient by one ULP.
Both still fail as in C, after 1024 initialization attempts and at
evaluation 8 respectively.
