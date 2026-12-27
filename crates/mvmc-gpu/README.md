# CPU Pfaffian references

This crate provides CPU comparisons for the standalone
[resident CUDA workspace](../../gpu/mvmc-gpu-cuda). The CUDA host uses
this crate only as a development dependency for test oracles, plane
generators and invariant checks. The production CPU sampler uses mvmc-core.

* `CpuPfapack` applies the Rust pfapack sequence to individual host planes.
  CUDA tests select this reference with `default-features = false`.
* The default `tensor-reference` feature adds `TenferroNative`, a portable
  formulation running tensor operations on a serial CPU engine. Its benchmark
  measures the complete host call, including recovery and status reporting.
  The shared scalar interface still uses tenferro-tensor in either build.

Both return the true inverse. The sampler stores its negative. Preserve the
pivot signs and the first zero-pivot status when comparing backends.

From the repository root, run the CPU tests and the tensor benchmark with

```sh
cargo nextest run -p mvmc-gpu --cargo-profile test-fast --locked
cargo nextest run -p mvmc-gpu --cargo-profile test-fast --locked --no-default-features
cargo run --release --locked -p mvmc-gpu --example tenferro_native_bench -- f64 32 2 5
```

The benchmark arguments are scalar type (`f64` or `c64`), even matrix
side, plane count and repetitions. For resident GPU execution and hardware
tests see [the CUDA gate](../../scripts/run_cuda_gate.sh).
