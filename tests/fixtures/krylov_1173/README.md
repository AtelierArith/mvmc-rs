# Four-block independent Lanczos fits

[Reproduce the C mVMC v1.5.0 probe](../../../c_toolbox/krylov_1173/README.md).
Each block contains two samples with overlap diag(1, t), Hamiltonian
diag(e, t) and second moment diag(e², t). The dominant block has t = 1.
The others have the specified small value. Energy e is zero for the first
case and −1, −2, −3, −4 across the blocks for the other cases. Each
synthetic final block sums to 2e.

fit.tsv lists the name, zero-based dominant index, small value, varying
energy flag, full rank, fitted energy, second moment, jackknife error of
the second moment, standard error of the final energy, variance and its
error. A failed leave-one-out solve ends the row with failure.

For t = 2⁻⁶⁰, the full second overlap diagonal rounds to one. Omitting
the dominant block leaves 3 × 2⁻⁶⁰ in the independent estimator. The
classic and GC drivers subtract from the total and obtain zero. The
singular control with t = 0 fails in both modes.
