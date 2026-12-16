# Independent H′ row order and coincident destinations (#1166)

[Reproduce with C mVMC v1.5.0](../../../c_toolbox/krylov_1166/README.md).
Use the [#1165 restart and trace format](../krylov_1165/README.md).

- clean is the #1165 control with 184 physical row terms.
- split replaces the first LsTrans coefficient 1.5 with 2^54, 1.5 and
  −2^54. Compensated addition recovers the full weight.
- spectator adds equal and opposite LsInterAll pair densities with
  reversed site order. They share the diagonal only when both sites
  have an up electron.
- zero adds cancelling hops in both directions between sites 0 and 2.
  Neither endpoint contributes to the merged H′ image.
- directed uses a one-way LsTrans and one-way physical InterAll.
  The direction of the applied move affects both chains and gives
  306 physical row terms.
- asymmetric adds a one-way physical Trans. C rejects that model before
  sampling, so it has only the failure status and input files.
