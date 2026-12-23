# Rust GPU runners

This optional workspace runs the resident sampler, optimization and PhysCal
on NVIDIA GPUs. The host and device code are Rust. The CPU workspace uses
its own lock file and does not build the GPU compiler or load the driver.

## Build

From the repository root, install the pinned compiler next to the stable
host toolchain. The recursive checkout supplies data for the reference
tests. Cargo does not build or run a C or Julia reference program.

```sh
git submodule update --init --recursive
toolchain=$(cat gpu/rust-device-toolchain)
rustup toolchain install "$toolchain" --profile minimal \
    --component rust-src,clippy --target nvptx64-nvidia-cuda
cd gpu/mvmc-gpu-cuda
cargo build --locked --workspace
```

The [device crate](device/src/lib.rs) is a standalone `no_std` workspace.
[build.rs](build.rs) invokes Rust's [NVPTX backend](https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html)
with the compiler in [rust-device-toolchain](../rust-device-toolchain).
The PTX kernel ABI, warp intrinsics and rebuilding `core` require nightly.
Set `MVMC_GPU_TOOLCHAIN` to a locally installed toolchain name to test a
different compiler. The host build embeds the emitted assembly from
Cargo's output directory. It adds per-entry launch bounds for kernels
with a register budget. No checked-in binary, CUDA C++ compiler or
device source generator is needed.

## Check the build without a GPU

From the repository root, `bash scripts/check_rust_sources.sh` checks
tracked application files for native sources, prebuilt device images
and embedded CUDA C++ kernels. CI runs this check independently of Cargo.

Run these commands in `gpu/mvmc-gpu-cuda`. The host tests inspect all
compiled signatures against [the launch contract](tests/fixtures/kernel_abi.txt).
They also reject unresolved functions and device traps. Update the
contract from the reviewed host arguments when changing a launch.

```sh
cargo fmt --manifest-path device/Cargo.toml --check
cargo +"$(cat ../rust-device-toolchain)" clippy --manifest-path device/Cargo.toml \
    --locked --release -Zbuild-std=core --target nvptx64-nvidia-cuda -- -D warnings
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo nextest run --locked --workspace --all-features --no-fail-fast --retries 0
cargo test --locked --workspace --all-features --doc
```

## Check on hardware

Expose the driver and the shared libraries used by tenferro and cudarc,
including cuBLAS, cuSOLVER, cuRAND and NVRTC. For contractions, set
`TENFERRO_CUTENSOR_PATH` to the cuTENSOR library when it is outside the
normal search path. Check the visible devices with `nvidia-smi -L`.
The single-card gate runs from the repository root.

```sh
scripts/run_cuda_gate.sh native
```

For two visible GPUs run both configurations and the extension tests in
`gpu/mvmc-gpu-cuda`. The `two-gpu-tests` feature exercises split walkers.
The default tests also have a device-context rejection case requiring
two cards. Keep the extension test for asynchronous submission and
resource clearing in this run.

```sh
export CUDA_VISIBLE_DEVICES=0,1 MVMC_GPU_SPLIT_METRICS=1
cargo nextest run --locked --workspace --run-ignored all \
    --test-threads 1 --no-fail-fast --retries 0
cargo nextest run --locked --workspace --all-features --run-ignored all \
    --test-threads 1 --no-fail-fast --retries 0
```

## Execution and numerical checks

- tenferro 0.15.1 owns the device, tensors, raw sessions and stream.
  Its source-module API cannot load precompiled Rust PTX. The
  [PTX adapter](../tenferro-ext/src/raw_exec/ptx.rs) uses the CUDA driver
  to load that image and resolve the requested functions on the session.
  The engine retains the module across scopes. Kernel handles borrow
  the session. See [tenferro-ext](../tenferro-ext/README.md) for memory
  and stream lifetimes.
- The first load can spend minutes in the driver's JIT. Report cold load
  separately from warm execution. For comparisons keep the GPU, library
  versions, build profile, tape, sample count and seed fixed. Collect
  upload and download counts and bytes, synchronizations, event waits
  and elapsed time. No per-hop host fallback is used.
- The device compiles Rust `libm` for elementary functions. The arithmetic
  probes exercise separate rounding and explicit fused multiply-add on
  the production image. Supplied-tape and resume tests check proposals,
  acceptance decisions, saved configurations and RNG state. Treat the
  first numerical divergence separately from later trajectory changes
  under the [comparison policy](../../docs/NUMERICAL_COMPARISONS.md).
- The driver compiles a small independent Rust test image for cache
  isolation and lifetime checks. The numerical tests load the production
  image. CI without a GPU checks compilation and host contracts only.
