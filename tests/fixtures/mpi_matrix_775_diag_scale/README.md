# Multi-rank DiagScale optimization for issue #775

The four cells extend the [native C MPI matrix](../mpi_matrix_179/README.md).
They run one optimization step of real and complex six-site Heisenberg chains
with 31 samples per chain on two and four MPI ranks. Every rank has its own
chain (`NSplitSize 1`) and participates in the global SR-CG matvec. C mVMC
1.4.0 maps `NSRCG 2` to diagonal-preconditioned CG. C mVMC 1.5.0 retains the
alias and rejects SR-CG with inner MPI splitting. [mVMC 1.4.0 input parser](https://github.com/issp-center-dev/mVMC/blob/e83aa6cb1e37bfc4876848787ed2f61721a7e972/src/mVMC/readdef.c#L927-L943), [mVMC 1.5.0 input parser](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/mVMC/readdef.c#L1916-L1959)

The real solves converge after two iterations. The complex solves use the
approximation after three iterations (`NSROptCGMaxIter 3`,
`NSRCGAbortOnFail 0`). `cg_info.txt` records the exact C solver status.
`operands.txt` adds the full parameter vector after `SyncModifiedParameter`
on C's root rank, including imaginary components. The Rust matrix compares
this vector on every rank with its existing numerical tolerances
(`1e-13 + 1e-12 |C|`) and compares all sampler records exactly.

Regenerate in the Linux x86_64 Dev Container:

```sh
c_toolbox/mpi_matrix_179/build.sh /tmp/mvmc-775-c --diag-scale
SOURCE_COMMIT=$(git -C extern/mVMC-1.4.0 rev-parse HEAD) \
  uv run --no-project python c_toolbox/mpi_matrix_179/generate.py --diag-scale \
  --vmc /tmp/mvmc-775-c/build/src/mVMC/vmc.out --work /tmp/mvmc-775-runs \
  --out tests/fixtures/mpi_matrix_775_diag_scale
```

The explicit MPI gate runs these cases through the existing
`mpi_matrix::rank_wise_matrix_matches_native_c` test at both world sizes.
