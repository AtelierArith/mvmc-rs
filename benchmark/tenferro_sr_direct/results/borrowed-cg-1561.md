# CPU SR-CG operand storage

Linux x86_64, Rust 1.101.0, test-fast, tenferro 0.17 CPU engine, one inner
thread pinned to CPU 12. No Julia or external BLAS process ran in the probe.

The active operator owns one column-major array. For 256 active components
and 512 complex samples the array occupies 2 MiB. With the operator, search
vector and output already allocated, a local System allocator probe summed
requests of at least 1 MiB during each call to cg_local_product, counting
reallocations at their requested new size. These are requested bytes, not RSS.

| Input | Previous packing | Borrowed view |
| --- | ---: | ---: |
| First product | 3145728 | 0 |
| Repeated product | 0 | 0 |
| Changed first entry, same dimensions | 3145728 | 0 |

The previous path (7211afbf, Rust 1.99.1) copied the real block and grew it
to append the imaginary block. The probe used ones for all entries and
changed the first real component to 2 for the third call, advancing the old
version key. The borrowed path still allocates a projection of 1024 doubles
on first use. The C-order tests exercise changed inputs and repeated products.

Run the timing examples from the repository root with
`cargo build --workspace --examples --locked --profile test-fast`, then
`MVMC_RS_INNER_THREADS=1 taskset -c 12 target/test-fast/examples/cg_product_benchmark`
and the same command with `cg_solve_benchmark`. At 256 × 1024 complex the
observed product median was 1.76 ms. The plain and diagonal solves took
25.0 and 28.0 ms respectively (14 iterations each). These are single-host
observations. The allocation comparison makes no timing claim across compilers.
