# tenferro 0.16 and 0.17 API audit

## Published 0.17.0 packages

The root, [CUDA](../../gpu/mvmc-gpu-cuda/Cargo.toml) and
[PfaPack benchmark](../../benchmark/pfapack_compare/Cargo.toml) locks pin
the direct tenferro dependencies to `=0.17.0` from crates.io. The update
moves from [v0.15.1](https://github.com/tensor4all/tenferro-rs/tree/v0.15.1)
(`4a9a7fdc`) through [v0.16.0](https://github.com/tensor4all/tenferro-rs/tree/v0.16.0)
to [v0.17.0](https://github.com/tensor4all/tenferro-rs/tree/v0.17.0)
(`d92ff483`). The workspace uses tenferro-tensor, tenferro-runtime,
tenferro-cpu, tenferro-linalg and, in the CUDA workspace, tenferro-gpu
0.17.0; all tenferro support crates resolve to 0.17.0 as well.

The direct CPU provider `colmat` moves from 0.36.0 to 0.37.0, matching
the tenferro 0.17 CPU stack (`strided-*` 0.19.2, `threadteam` 0.7.4,
`tcontract-exec` 0.18.0, `tlinalg` 0.17.0 and `cpueinsum` 0.21.0).
The single colmat copy also removes the duplicate `t4a-gemm` 0.20/0.21
families. The colmat Pfaffian module is unchanged between 0.36 and 0.37,
so the CPU Pfaffian adapter keeps its dispatch thresholds, sign
conventions and C-order error recovery, and its comments now refer to
colmat 0.37.

## Breaking changes and mVMC use

| Upstream change | mVMC use |
|---|---|
| [Host tensors use `hostbuf::Buffer`](https://github.com/tensor4all/tenferro-rs/compare/v0.15.1...v0.17.0) (#3204, #3253) | Owned tensors are still built through `from_vec_col_major` and host views through `from_slice`/`from_col_major`. `into_host_vec` still returns a `Vec<T>`. The removed recycler APIs were not used. |
| Writes into read-only storage fail with `ReadOnlyStorage` (#3199, #3272) | Host slice views and owned host tensors remain writable. CUDA writes target runtime-owned allocations from `alloc_output`; the raw session and `TensorWrite` admission checks accept them. Borrowed/foreign DLPack imports are not used. |
| `ExtensionCacheStore::put` returns `bool` (#3233, #3311) | The workspace does not call the extension cache store directly. |
| Prepared specialization accessors removed (#3315) | The direct `Engine` API does not build prepared operations itself. |
| FFT, einsum and tropical moved to `tenferro-sci-rs` (#3316) | None of those crates is a dependency of mVMC. |
| `Engine::softmax_read` removed (#3327) | Not used. |
| CPU GEMM replay and normalization changes (#3287, #3327, #3331) | mVMC uses contractions, reductions, LU, Cholesky and triangular solves. All CPU numerical and C-reference tests pass, including the explicit reduction-order and Pfaffian range checks. |
| CUDA runtime on `t4a-cuda-runtime` 0.1.3 and `t4a-cuda-kernels` 0.7.0 | The raw session API is unchanged except for the read-only checks. Transfers, resource handles, cuBLAS/cuSOLVER adapters and the Rust PTX loader keep their 0.15 contracts. |

No Rust source changes were needed after the version bump. The CUDA
extension's `Session::download_tensor`, `Session::tensor_mut`,
`TensorWrite` and raw-scope resource paths retain their existing
behavior; the new read-only admission checks do not reject the owned
runtime allocations used by the extension.

## Verification

The update was verified on Linux x86_64 with rustc 1.99.1 and two
NVIDIA GeForce RTX 3060 devices:

- `cargo nextest run --workspace --cargo-profile test-fast --no-fail-fast --retries 0`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --workspace --doc`
- `cargo check --manifest-path benchmark/pfapack_compare/Cargo.toml --all-targets`
- CUDA workspace formatting, clippy, documentation tests and the 184
  default workspace tests with `CUDA_VISIBLE_DEVICES=0,1 MVMC_GPU_SPLIT_METRICS=1`.
  The ignored CUDA hardware suite needs the CUDA toolkit libraries
  (cuBLAS, cuSOLVER, cuRAND and NVRTC) on `LD_LIBRARY_PATH`; this host
  has only `libcuda.so`, so cuBLAS-dependent ignored tests stop at
  `libcublas.so` loading before exercising mVMC code.
