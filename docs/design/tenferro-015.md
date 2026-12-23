# tenferro 0.15 API audit

## Published 0.15.1 packages (#1423)

The root and [CUDA](../../gpu/mvmc-gpu-cuda/Cargo.toml) workspaces pin
their direct tenferro dependencies to `=0.15.1` from crates.io. The
[GPU](https://crates.io/crates/tenferro-gpu/0.15.1) and
[linear algebra](https://crates.io/crates/tenferro-linalg/0.15.1)
packages are now available alongside the CPU, tensor and runtime crates.
The CPU, CUDA and `benchmark/pfapack_compare` locks use the same package
sources and checksums. Upstream publishes the crates independently.
`tenferro-core-ops`, `tenferro-internal-extension-macros` and
`cbrng` remain at 0.15.0 in this release. The source of all 14 packages
matches the [0.15.1 tag](https://github.com/tensor4all/tenferro-rs/tree/v0.15.1).

The [patch comparison](https://github.com/tensor4all/tenferro-rs/compare/v0.15.0...v0.15.1)
runs from `9ddd2c10` to `4a9a7fdc`. Its API changes affect these decisions.

| Upstream change | mVMC use |
|---|---|
| [Pending CUDA transfers](https://github.com/tensor4all/tenferro-rs/pull/3248) | The provider diagnoses discarded transfers and retains storage on errors after enqueue. The two-rank `ExchangeLink` now also diagnoses discarded links. Call `finish` or `finish_into_endpoint` to propagate peer errors. The exchange reuses two pinned slots inside active raw sessions and transfers only the packet range. A pending tensor upload takes ownership of a whole tensor in a separate submission. |
| [CPU row operations](https://github.com/tensor4all/tenferro-rs/pull/3215) | Softmax, layer normalization and RMS normalization have different denominators from mVMC. `parameter_init.rs` uses a maximum magnitude for the gauge, `average.rs` uses the total sample weight, and the stabilized Lanczos pilot combines maxima and sums across MPI ranks. These calculations retain their original reductions. |
| [Eager AD recording](https://github.com/tensor4all/tenferro-rs/pull/3236) and [configuration diagnostics](https://github.com/tensor4all/tenferro-rs/pull/3247) | The direct engines do not record an AD tape. The existing tensor view, contraction and solver calls work with the released API. No fallback to the old Git revision is needed. |

The linear algebra implementation is unchanged. CPU rebuilds that need
both a Pfaffian and an inverse still use colmat 0.36.0
[`pfaffian_inverse`](faer-pfaffian-migration.md) when the pivot and
status contracts allow it.

### Direct SR and the upper triangle (#1429)

C mVMC 1.5.0 uses `DPOSV('U')`. The two triangles of the assembled
matrix can differ by roundoff after weighted sample accumulation. Near a
zero pivot, choosing the other triangle can change whether the solve succeeds.
The tenferro 0.15.1 CPU Cholesky kernel reads the lower triangle for either
factor orientation.

[`TenferroSr::cholesky_solve`](../../crates/mvmc-core/src/sr/tenferro.rs)
takes a mutable column-major matrix. After the observer records the original
matrix, the solver copies the upper triangle into the strict lower triangle
to keep the input contiguous. The upper triangle and diagonal remain intact.
On failure, `first_failing_minor` checks leading blocks of the same matrix
with `slice_view`, preserving the original column stride. A failed solve
leaves the right-hand side unchanged.

### Checking the dependency graphs (#1428)

The [CUDA extension](../../gpu/tenferro-ext/README.md#build-and-test)
inherits the GPU, tensor and driver dependencies from the CUDA runner's
workspace. Both use the runner's checked-in lock, even when building
directly from `gpu/tenferro-ext`. The extension adds the vendor library
features to the shared CUDA 12.8 driver configuration. The CPU workspace
and PfaPack benchmark keep their own locks. The 0.13 reproducer retains
the original dependencies for that experiment.

Run these commands from the repository root to check the resolved tensor
package in each consumer. The two CUDA commands should report the same
workspace root and target directory.

```sh
for manifest in Cargo.toml gpu/mvmc-gpu-cuda/Cargo.toml gpu/tenferro-ext/Cargo.toml \
    benchmark/pfapack_compare/Cargo.toml
do
    cargo metadata --locked --format-version 1 --manifest-path "$manifest" \
        | jq '{workspace_root, target_directory, tensor: [.packages[] | select(.name == "tenferro-tensor") | .id]}'
done
```

### Complete FP64 results on CUDA (#1469, #1497)

[Opt](../../gpu/mvmc-gpu-cuda/src/opt.rs) reads the error word first.
On success, the history holds exactly one FP64 value per step and the
parameters hold one or two lanes per parameter. The [restart summary](../../gpu/mvmc-gpu-cuda/src/opt/restart.rs)
contains triples and two diagnostics. [Full interval snapshots](../../gpu/mvmc-gpu-cuda/src/interval.rs)
read all Pfaffian lanes and one log amplitude per walker. The [GC measurement](../../gpu/mvmc-gpu-cuda/src/grand_canonical/physcal.rs)
returns one packed vector including the trailing status. Each of these
results uses [`Session::download_tensor`](https://github.com/tensor4all/tenferro-rs/blob/v0.15.1/crates/tenferro-gpu/src/cuda/raw.rs#L367-L428)
in its existing raw scope. The caller takes ownership of the column-major
host vector. A checked tenferro complex view splits interleaved Opt
parameters and rejects an unmatched lane.

Opt can also record the *pre-update* parameter history. In real mode the
whole `[NPara, steps]` tensor is downloaded once and each value gets a
zero imaginary part. Complex mode writes the interleaved lanes into the
final complex vector through tenferro's mutable real view. Both preserve
the step order, independently of the length of the restart window.

[PhysCal](../../gpu/mvmc-gpu-cuda/src/opt/physcal/drift.rs) checks the
device status before downloading the complete aggregate. Even with no
Green operators it includes the energy. For sampler logging the last
eight words hold integer counters. Decode their bits before validating
the means. BackFlow uses its own diagnostic format. The returned values
exclude either diagnostic tail. A failure reads just the status word.

The session copies through pinned staging and waits once per download.
Opt reads the larger of the energy and parameter vectors first, allowing
the second read to reuse the same staging allocation within the runtime's
cache limit. A longer restart summary can grow that allocation. The raw adapter
counts that wait and retires submitted inputs and kernels. The final scope
wait remains unchanged. Partial reads, empty sentinels, byte buffers and
caller-provided destinations keep their pointer-based copies. For example,
interval repair reads only the active status prefix and GC SR reuses
the caller's complex parameter allocation.

Run the paired comparison on each device from `gpu/mvmc-gpu-cuda`.
It times the result reads and kernel-only scope exit. The first typed
sample includes pinning. Each warm pair alternates the order of 16 raw
and 16 typed reads of identical resident data. The test checks traffic,
waits, live device allocations and staging reuse. The second command
times the full Opt result scope and GC measurement on reference inputs.

```sh
CUDA_VISIBLE_DEVICES=0 cargo nextest run --locked --lib --run-ignored only \
  --test-threads 1 --success-output immediate -E 'test(full_f64_result_traffic_and_latency)'
CUDA_VISIBLE_DEVICES=0 cargo nextest run --locked --lib --run-ignored only \
  --test-threads 1 --success-output immediate \
  -E 'test(resident_tenferro_products_preserve_opt_results_and_device_status) | test(general_gc_physcal_matches_c_outputs)'
CUDA_VISIBLE_DEVICES=0 cargo nextest run --locked --lib --run-ignored only \
  --test-threads 1 --success-output immediate \
  -E 'test(resident_opt_restart_history_downloads_one_complete_tensor) |
      test(physcal_empty_operators_download_energy_or_only_failed_status) |
      test(indexed_drift_preserves_sampler_and_transfer_counts) |
      test(lanczos_repair_logging_keeps_tape_and_batches_counters)'
```

### Interval integer transfers on CUDA (#1482)

The [interval sampler](../../gpu/mvmc-gpu-cuda/src/interval.rs) uses
the same tenferro session APIs for complete i32 and FP64 tensors.
Electron sites, occupancy, supplied projection maps and resident validity,
local spin, doublon-holon and RBM index tables each fill their allocation.
`Session::upload_bytes` returns temporary scratch and `upload_pending`
submits work outside the raw scope. The [adapter](../../gpu/tenferro-ext/src/raw_exec.rs)
uses `alloc_output_uninit`, retains the host data for the stream copy and
calls `assume_init` after successful submission. Omitted maps, counters and
partially written scratch start zeroed at their full sizes. The i32 helpers
reject stream capture before allocating or copying.

The initial Slater table has three sources (#1507). A caller-supplied
table must fill the entire checked layout and uses `upload_f64`. Resident
Opt builds a dense table on the device before sampling. It requests
`alloc_f64` at the same checked size and starts with zeros, saving one
upload of `8 × nqp × (2 × nsite)² × lanes` bytes per setup. The lane count
is one for real values and two for complex values. BackFlow constructs
occupied blocks directly and keeps one zeroed FP64 element. Both device
paths reject a nonempty host table before starting a transfer.

For owned results, `Session::download_tensor` checks the allocation domain
and `into_host_vec` returns the compact host vector. A host-driven round
reads progress, rebuild flags and acceptance counts in order, with three
copy waits and one scope wait. A snapshot reads sites, Pfaffians, window
counts and log amplitudes with four copy waits and one scope wait. The
resident snapshot and acceptance queries first read a status word into
stack storage in a separate scope.

Repair copies the selected walker list into an existing buffer. It uses
the typed read for a full batch and reads only the status prefix for a
smaller batch. With one walker, the electron, Pfaffian (#1496) and snapshot
requests cover whole tensors. A single column of a larger ensemble, in-place
updates and the stack status word retain their pointer copies. The u32 tape, padded
bytes and empty sentinels remain outside i32 export even when word-aligned.

Run the following checks from `gpu/mvmc-gpu-cuda` on each device. The
paired transfer test compares 1, 64 and 8192 signed elements, alternating
the order of 16 raw and 16 typed round trips for 12 warm pairs. Each trip
requires one upload, one download and two waits. The Pfaffian test compares
the second column of a two-walker group with the same eight projections
in a single-walker tensor. Each call downloads 64 bytes for real values or
128 bytes for interleaved complex values and waits twice. The tests also check
pinned staging reuse, preparation time, input validation, a fixed Julia GPU
tape and identical host-driven and resident acceptance counts.

```sh
for gpu in 0 1
do
    CUDA_VISIBLE_DEVICES=$gpu cargo nextest run --locked --all-features \
      --run-ignored all --test-threads 1 --retries 0 --success-output immediate \
      -E 'test(full_i32_interval_transfer_traffic_and_latency) |
          test(interval_pf_download_traffic_and_latency) |
          test(interval_preparation_keeps_full_fp64_inputs_and_empty_sentinels) |
          test(interval_rebuild_checks_complex_lanes_and_accepts_backflow_and_empty_inputs) |
          test(interval_preparation_traffic_and_latency) |
          test(interval_shared_tape_matches_julia_gpu) |
          test(resident_schedule_matches_host_control_for_mixed_walkers_and_full_filling) |
          test(full_i32_transfers_check_storage_lengths_and_scope_ownership)'
done
```

### Model tables and SR-CG results on CUDA (#1485)

Twenty more initialization sites use the interval sampler's `upload_i32`.
Each source supplies every element of a new tensor. Empty inputs retain a
non-null, zero-initialized sentinel with zero logical bytes and no upload.
For example, BackFlow packs the orbital mapping and signs into one table
and leaves the four ordinary maps empty.

| Path | Complete signed inputs |
|---|---|
| [Opt](../../gpu/mvmc-gpu-cuda/src/opt.rs) | Optimization flags, four orbital maps, sparse columns and coordinates, combined operator and N-body records, the reweighting rebuild mask and BackFlow |
| [PhysCal](../../gpu/mvmc-gpu-cuda/src/opt/physcal.rs) | Operator records, twist indices, corrected Green function pairs and the detached drift mask |
| [Grand canonical](../../gpu/mvmc-gpu-cuda/src/grand_canonical.rs) | Initial walker rows, projection triples with the doublon-holon descriptor and neighbors, starting sectors, operators, derivative indices and SR flags |

The Opt initialization and GC replay tapes contain u32 RNG words. They
keep byte storage, as do device-only workspaces with partial writes.
Copies into existing allocations and reads into caller-owned buffers
retain their original ranges. In particular, GC SR reuses its complex
parameter vector and Opt checks the stack status word before any results.

[SR-CG](../../gpu/mvmc-gpu-cuda/src/opt/cg.rs) allocates two zero-filled
i32 tensors of the requested positive step count. The device writes one
iteration code and one fallback code per step. After a successful status
check, Opt reads the energy and parameter tensors, then uses
`Session::download_tensor` for both code vectors before decoding
`NO_ACTIVE` and `i32::MIN`. Without restart output, this takes five
downloads and six waits including scope exit. A failed status takes one
four-byte download and two waits.

To compare preparation time, run `gc_endpoint_preparation_traffic_and_latency`
on the parent and candidate on each device, alternating their order. It
reports a median over 101 preparations after 20 warmups for one and 64
walkers. `resident_twist_repeats_without_sampling_transfers` measures both
sampling and the complete PhysCal call. For the result boundary, use
`resident_cg_reports_empty_active_sets_once` and
`resident_cg_failed_solve_aborts_by_default` to check calls, bytes, waits
and the solver codes on both success and failure.

### Grand-canonical proposals and replay cursors (#1527)

[GeneralGcWalkers](../../gpu/mvmc-gpu-cuda/src/grand_canonical.rs) keeps
the committed and proposed configurations in the same typed i32 layout.
Each walker has one particle count, an ordered list and an occupancy
table, each of the latter two as wide as the spin-orbital space.
A proposal also holds three i32 move words and two FP64 probabilities.
Commit writes one signed decision per walker. The sampled chain keeps
one i32 tape cursor per walker.

These full vectors use the tenferro session for allocation and inspection.
Allocation preserves the zero fill and the stream that orders it before
the first proposal. Random words stay in opaque u32 storage. The sampler
only reads the leading aggregate restart flag, so that read retains its
four-byte destination. The C fixed-move test reads all six result vectors
including both snapshots of the committed configuration. The production
move and commit issue no host transfers or waits.

### Stabilized Lanczos transfers (#1512)

The [canonical](../../gpu/mvmc-gpu-cuda/src/stabilized.rs) and
[grand-canonical](../../gpu/mvmc-gpu-cuda/src/grand_canonical/lanczos.rs)
drivers share [moment and coefficient transfers](../../gpu/mvmc-gpu-cuda/src/stabilized/transfer.rs).
The pilot runs without a coefficient buffer. After the host fit or peer
handoff, each final pass checks the dimension and uploads the borrowed
real view of the complex coefficients with `upload_f64`. The two- and
three-component fits transfer 32 and 48 bytes respectively.

On the root, one chain fills the entire FP64 moment tensor, even when
two devices split the blocks. The host fit borrows a complex view of
the lanes returned by `Session::download_tensor`. Only optional diagnostics
need a separate complex vector. Multiple chains reduce into the first row.
The host reads that prefix directly into the complex vector, keeping
the same allocation for diagnostics. The peer skips the read.
For dimension `d`, either path downloads `3 × d²` complex values per block.

Canonical diagnostics read 16 FP64 words per key through the same session
API when the powers fill the allocation. Extra chains and endpoint scratch
stay on device. Trace words, fixed-size reports and the GC refinement
mailbox keep their original destinations and ranges.

On one GPU, `stabilized_moments_match_c` and
`stabilized_multichain_matches_c_mpi` check the C fixtures and transfer
counts. Without diagnostics the canonical driver makes two uploads,
two downloads and four waits. Adding trace and power diagnostics adds
two downloads and two waits. For split devices, run
`two_gpu_stabilized_single_chain_and_indexed_bins` and
`two_gpu_stabilized_gc_indexed_bins_and_traffic` with `two-gpu-tests`.

### Nodal Lanczos and N-body Green functions (#1427)

The CPU child matrix uses two nonconjugating tenferro `dot_general`
products. Its final Pfaffian follows mVMC 1.5.0's upper-triangle
`DSKPFA`/`ZSKPFA` in paired mode. tenferro 0.15.1 has no Pfaffian
operation. On the [three-hop case](../../c_toolbox/lanczos_child/README.md),
colmat 0.36.0 `pfaffian` reports a zero pivot for real z. For complex
z it returns success and loses the real part, so retrying only on error
cannot recover the correct result. The unblocked upper factorization
retains both components and reuses the pivot buffer across projections.

The forward `pfaffian_ltl_real` and `pfaffian_ltl_complex` routines
remain comparison methods in PfaPack tests and `benchmark/pfapack_compare`.
The regression `three_hop_ratio_preserves_a_cancelling_pivot` exercises
the measured ratio through the real and complex N-body paths.

### Cancellation in the Pfaffian update (#1515, #1521)

The [batched CPU path](../../crates/mvmc-gpu/src/tenferro_native.rs)
keeps division, broadcast products, finite-column selection, addition
and subtraction in tenferro. It borrows the contiguous complex lanes
of the current tensors for the same
[isolated-term check](../../crates/pfapack/src/ltl/ratios.rs) as
scalar PfaPack. The inputs to that check include the original pivot
and both unscaled columns. Once a ratio has rounded to zero, its
product alone cannot distinguish a singular plane from a finite
update or an out-of-range inverse. A zero in a column is necessary
for this correction. Ordinary dense columns need no entrywise checks.

The [combined CPU solver](../../crates/pfapack/src/faer_pfaffian.rs)
continues to call colmat's `pfaffian_inverse`. The sampler retains the
input for an upper-triangle retry when the panel result fails a
sensitive local check. The
[regression tests](../../crates/mvmc-gpu/tests/unit_pivot_ratio.rs)
exercise both CPU providers against analytic deletion minors. See the
[numerical policy](../NUMERICAL_COMPARISONS.md) for the pivot,
scaling and trial acceptance controls on the CPU and GPU.

### CPU Green and Lanczos rows (#1528)

The [row updates](../../crates/mvmc-core/src/observables/rows.rs) borrow
the complex source and sum as pairs of real lanes. The shared serial engine
runs `axpby_read_into_accum` with FP64 coefficients `weight` and `1`.
This keeps the two components independent when either is infinite. Even
a zero weight must multiply the input, since `0 × Inf` gives NaN.
The lock covers a single row update. Green functions, factored products,
sample order, worker scheduling and the FSZ timer boundaries are unchanged.

One-body and direct Green rows save the latest unweighted sample and
accumulate the weighted row. Starting at **2,048 complex entries** the
code uses a slice copy followed by tenferro. Shorter rows use one indexed
loop. N-body and the three Lanczos sums update the common prefix without
a local copy. These use tenferro from **32,768 complex entries**. The
release build still paid 6.7–8.3% for those two isolated additions at that
width. The threshold keeps tenferro on large rows while avoiding the
33–41% overhead measured at 8,192 entries.

The table gives median paired time ratios (tenferro / scalar) on
Linux x86_64, Xeon E5-2699 v3, rustc 1.99.1, tenferro-cpu 0.15.1.
Each cell lists `test-fast` then `release` (thin LTO). The scalar
controls are the loops at `ca852f41` over slices. Save and weighted use
`w = 0.75`. Unit adds the input directly. The tenferro measurements
include view setup and the engine lock, plus a slice copy for Save.
Pin one thread to CPU 12, alternate the order for 31 pairs, and warm
each variant eight times before timing
`(1_048_576 / n).clamp(8, 8192)` calls on reused arrays. Use input
`((i % 11) / 8 − 7/8, (i % 19) / 16 − 1/2)` in binary64 and start
the total at zero.

| Complex entries | Save | Weighted | Unit |
|---:|---:|---:|---:|
| 36 | 19.20 / 30.74 | 23.00 / 36.54 | 29.37 / 54.09 |
| 1,536 | 0.96 / 1.02 | 1.20 / 2.10 | 1.52 / 2.23 |
| 2,048 | 0.87 / 0.93 | 1.08 / 1.86 | 1.33 / 1.94 |
| 4,096 | 0.73 / 0.81 | 0.86 / 1.48 | 1.05 / 1.57 |
| 8,192 | 0.70 / 0.71 | 0.79 / 1.33 | 0.95 / 1.41 |
| 16,384 | 0.70 / 0.84 | 0.73 / 1.11 | 0.82 / 1.13 |
| 32,768 | 0.66 / 0.83 | 0.66 / 1.07 | 0.76 / 1.08 |
| 65,536 | 0.65 / 0.83 | 0.72 / 1.05 | 0.74 / 1.06 |
| 2,097,152 | 0.77 / 0.90 | 0.82 / 1.01 | 0.87 / 1.02 |

A separate `test-fast` comparison timed `vmc_phys_cal` with seed 1
and one inner thread on CPU 10. Use the three `two-samples/heisenberg_chain_*`
fixtures under `tests/fixtures/physcal_181` and `hubbard_all_terms_lanczos2`.
For two wider cases add 32,768 N-body rows `[[i % 6, 0, i % 6, 0]]`
to the real and FSZ fixtures, with one bin and eight samples. Alternate
the baseline and candidate processes for 24 pairs, discarding the first
of three calls per case in each process. Median paired ratios for real,
complex, FSZ, Lanczos, wide real and wide FSZ were 1.007, 1.009, 1.000,
1.005, 1.007 and 1.004. Shared-host variability exceeds these differences.
The next SFMT word matched for all 288 pairs. The independent FSZ C test
checks local values, ordered sums and worker counts at widths 64 and 4,098.

## Original 0.14 to 0.15.0 migration (#1376)

The [release](https://github.com/tensor4all/tenferro-rs/releases/tag/v0.15.0)
and [source comparison](https://github.com/tensor4all/tenferro-rs/compare/v0.14.0...v0.15.0)
cover 411 changed files between commits `07639ed5` and `9ddd2c10`.
The annotated 0.14 tag object is `06db5f6a`.
The [previous audit](tenferro-014.md) records the 0.14 experiments.

The root workspace, `gpu/mvmc-gpu-cuda` including `gpu/tenferro-ext`, and
`benchmark/pfapack_compare` initially used the same upstream tag. During the migration
the registry offered 0.15.0 for the CPU and tensor crates but only 0.14.0
for GPU and linalg. All three locks pinned the same Git commit so the stages
shared tensor types. They also followed the upstream CPU lock updates to
`tcontract-kernel` 0.18.1 and `t4a-private-gemm-x86` 0.1.33. The isolated
0.13 reproducer under `benchmark/tenferro_measure_direct/mwe` stays pinned.

## Changes in mVMC

| Path | API and behavior |
|---|---|
| `crates/mvmc-core/src/sr/tenferro.rs` | Cache a `TypedTensor::zeros` projection alongside the sampled SR-CG operand. Both `xᵀ O` and `O y` use `dot_general_read_into` in one engine borrow. Each iteration overwrites the projection and the caller's output. |
| `crates/mvmc-gpu/src/tenferro_native.rs` | For complex pivots the CPU tensor reference borrows a real view and calls [`reduce_abs_sum_read`](https://github.com/tensor4all/tenferro-rs/blob/v0.15.0/crates/tenferro-cpu/src/reduction.rs) on the two lanes of each entry. This preserves the BLAS IZAMAX ranking and first tie. A complex modulus would select a different pivot. |
| `crates/mvmc-gpu/src/{scalar,tenferro_native}.rs` | Use `Tensor::from_vec_col_major` and `into_vec_col_major` to transfer ownership of Pfaffian and inverse buffers. Borrow status values in place. Remove the unused mutable and reverse lane adapters. |
| `crates/mvmc-core/src/tenferro_measurement.rs`, `crates/mvmc-gpu/src/scalar.rs` | [`TypedTensorView::as_real_view`](https://github.com/tensor4all/tenferro-rs/blob/v0.15.0/crates/tenferro-tensor/src/types/typed/reinterpret.rs) replaces the local pointer casts. The QP contraction reads the real component with its original stride. The CUDA test and benchmark inputs borrow adjacent real and imaginary lanes. |
| `gpu/mvmc-gpu-cuda/src/{opt/memory,grand_canonical/physcal/memory}.rs` | Use the current device's [`CudaRuntime::memory_info`](https://github.com/tensor4all/tenferro-rs/blob/v0.15.0/crates/tenferro-gpu/src/cuda/runtime/memory_info.rs) before entering the allocation scope. Re-entering an active raw scope would fail. Opt charges the cached cuBLAS handle first. Each shard uses its own free memory. The budget excludes idle reservations and retains the existing bin divisibility constraint. |
| `gpu/tenferro-ext/src/raw_exec.rs` | Raw scopes return the original tenferro error. Failed device and pinned exchange allocations retain the out-of-memory category, byte count and underlying CUDA error. Direct driver calls in the runner crate now occur only in the profiling example and PCI identity test. |
| `gpu/tenferro-ext/src/raw_exec/{status,rng,f64_linalg}.rs` | cuBLAS, cuSOLVER, cuRAND and context acquisition report `Error::out_of_memory` for allocation failures and `Error::runtime_state_source` for other CUDA statuses. These calls preserve the cudarc cause and leave the unknown allocation size unset. |
| Split Opt, stabilized and grand-canonical runners | Collect both worker results before returning. A peer disconnect during an allocation failure now includes the allocating worker's diagnostic. |

The old complex pivot implementation extracted the imaginary part using
`Re(i z)`. Its `0 * Re(z)` becomes NaN when the real part is infinite.
A plain absolute sum would turn that case into infinity and can change
the first zero-pivot index. A tenferro `axpby_read_into_accum` retains this
term. The tests cover non-finite inputs independently of finite ties.

## Where the contract matters

| Capability reviewed | Decision |
|---|---|
| Pfaffian and inverse | The 0.15 tensor API still lacks the paired operation with per-plane status. The [CPU rebuild](faer-pfaffian-migration.md) uses colmat 0.36.0 `pfaffian_inverse` and reusable scratch. The CUDA path keeps the shared skew factorization, signs and failure flags on device. |
| Complex division | The tensor reference already uses tenferro division, backed by [scaled complex division](https://github.com/tensor4all/tenferro-rs/blob/v0.15.0/crates/tenferro-cpu/src/light_kernel.rs) in `strided-basic`. The tenferro API does not expose that scalar helper. Keep the scalar pfapack reference for single quotients in the sampler and its separately rounded reciprocal. |
| LU and eigenproblems | BackFlow needs a row permutation, determinant sign and first zero pivot from partial pivoting. Complex full-pivot LU also permutes columns. The second Lanczos step uses colmat's generalized self-adjoint eigensolver. UHF and stabilized ordinary Hermitian solves already use tenferro. |
| Gather and axpby | CUDA's faster single-axis gather cannot combine the two occupied indices, skew sign and masked updates in the resident kernels. The SR-CG kernels read coefficients and control flags on device. A host coefficient would require a round trip inside the iteration. |
| Extension fusion, activations and FFT | The new fusion stages concern traced extensions. These runners use direct eager calls and raw CUDA sessions. Complex RBM derivatives and ordered eight-factor log products need complex hyperbolic functions. The new activations target real tensors. The greenr2k transform accepts arbitrary momentum paths and already uses tenferro products. In-place CUDA FFT requires a regular transform grid. |
| Random primitives | The new CPU algorithms are Philox and Threefry. CPU parity requires SFMT and the resident GPU reference uses cuRAND XORWOW. Keep both generators and their draw order. |
| Device and file APIs | The new ROCm runtime lacks the contractions and solver dispatch required by the resident path. The mVMC file contract uses Expert and C output records, with no HDF5 hyperslab store. |

## Repeated sampled products

On witch (Xeon E5-2699 v3, Linux x86_64, rustc 1.99.1), we measured
three builds with the same column-major layout. A uses tenferro 0.14
on the parent tree. B uses the 0.15 integration with only
`crates/mvmc-core/src/sr/tenferro.rs` restored from that parent.
C uses the complete 0.15 integration. A and B allocate the projection
with `dot_general`. C reuses it through `dot_general_read_into`.
All three overwrite the final product. Times are ns per
`cg_local_product` call. The last column isolates projection reuse.

| Components × samples | Data | A, 0.14 | B, 0.15 allocated | C, 0.15 cached | C/B − 1 |
|---|---|---:|---:|---:|---:|
| 37 × 90 | real | 14,280 | 14,044.5 | 12,573 | −10.48% |
| 37 × 90 | complex | 22,207.5 | 21,905.5 | 19,897 | −9.17% |
| 256 × 1,024 | real | 496,345.5 | 494,473.5 | 500,029 | +1.12% |
| 256 × 1,024 | complex | 973,750 | 975,924 | 991,134.5 | +1.56% |

For each checkout, build and run the benchmark with the same affinity.

```sh
cargo build --locked --profile test-fast -p mvmc-core --example cg_product_benchmark
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MVMC_RS_INNER_THREADS=1 \
  taskset -c 8 target/test-fast/examples/cg_product_benchmark
```

Run the six orders ABC, CBA, BCA, ACB, CAB and BAC eight times.
Each process warms up for 20 products and reports a median of 11 batches
(4,000 calls each for the small inputs, 200 for the large ones). The
table gives the median of all 48 process medians per version. The first
12 observations suggested a 3.17% real and 3.36% complex increase for
the large case. They are included in the 48 observations.

For a second summary, compute C/B − 1 within each permutation and then
take the median. These paired changes are −10.94% and −9.66% for the
small real and complex inputs, and −0.52% and −0.22% for the large ones.
Only the small inputs show a consistent speedup on this shared host.

## Verification

Use `cargo metadata --locked --format-version 1 --all-features` from
each active workspace to inspect the resolved sources. The deterministic
checks include the following commands from the repository root.

```sh
cargo nextest run --locked --cargo-profile test-fast -p mvmc-gpu
cargo nextest run --locked --cargo-profile test-fast -p mvmc-core --lib \
  --test measurement_tenferro_518 --test sr_tenferro_421 \
  -E 'test(tenferro_measurement::layout_tests) | binary(measurement_tenferro_518) | binary(sr_tenferro_421)'
cargo nextest run --locked --manifest-path gpu/tenferro-ext/Cargo.toml --run-ignored all
cd gpu/mvmc-gpu-cuda
cargo nextest run --locked --run-ignored all --test-threads 1 \
  --no-fail-fast --retries 0
cargo nextest run --locked --all-features --run-ignored all --test-threads 1 \
  --no-fail-fast --retries 0
```

The extension and runner share `gpu/mvmc-gpu-cuda/Cargo.lock`. The
extension command exercises vendor status, pinned allocation, disconnection
and Rust module lifetime tests. The full runner suite requires two visible
physical devices.
The allocation test
requests more than the device's total memory, checks the reported size
and cause, and verifies a subsequent small allocation on the same engine.
The [layout checks](memory-layout-inventory.md#how-to-check-the-layout)
separate raw copies and RNG state from numerical error bounds.
