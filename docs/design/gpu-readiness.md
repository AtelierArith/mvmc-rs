# GPU readiness: routing tensor-shaped operations through tenferro-rs

For the current [Rust GPU implementation and build](../../gpu/mvmc-gpu-cuda/README.md),
see #1463. References here to application CUDA C++ kernels, source bundles
and NVRTC options describe measurements made before the Rust device port.

2026-10-13 update: [GPU-resident Opt](gpu-resident-opt.md) implements the
Julia-compatible GPU ensemble lifecycle authorized in `AGENTS.md` (#560).
Its [L128 E2E report](../../benchmark/host_gpu_comparison/results/L128-opt-resident-20261013/README.md)
records 7.688 s Rust versus 5.144 s Julia, with zero explicit intermediate
host/device copies in the optimization loop. The inventory below records the
earlier C-order migration plan and its measurements.

2026-11-04 update (#643): the legacy C-order GPU `StageBackend` route (`gpu-cuda` feature,
CUDA provider, `MVMC_RS_*_BACKEND=cuda`, the CUDA sampler/measurement/SR stages) was removed.
GPU work uses only the resident Opt/PhysCal runners. The tenferro CPU stages
(tenferro SR, the only production SR since #775; the tenferro measurement stage, the only measurement since #778) and the sections that
describe them stay current; the remaining CUDA text is historical.

2026-12-10 update (#787): the stage traits, `StageBackend`, `accel_validation`, `multichain` and
`mvmc_core::tenferro_pfaffian` described below were removed. Production calls `sr::tenferro`,
`tenferro_measurement` and `batched_pfaffian` directly
([PROJECT_DECISIONS.md](../PROJECT_DECISIONS.md)). Sections 10.5, 10.6, 10.8, 11.6, 12.1, 13 and
14 that name the removed modules are historical.

Status: design and inventory (issue #417, related to #185, #360, #361). No production
code changes in #417. The validation harness of #424 is described in
`docs/NUMERICAL_COMPARISONS.md` ("Accelerated-backend validation"). Measurements were taken
on `origin/main` at `dfa9515f`.

The goal is to let the tensor-shaped part of mvmc-rs move to a GPU backend later without
rewriting the physics code. This document inventories the operations, records what
tenferro-rs can and cannot do today, and fixes the architecture, validation policy and
roadmap. It does not change the numerical contract in `AGENTS.md` and
`docs/NUMERICAL_COMPARISONS.md`.

## 1. Summary

1. **The CPU C-order path is and stays the reference.** Accelerated paths are additional
   implementations behind a coarse, stage-level backend trait. They never replace the scalar
   path, and no CPU test depends on a GPU or on tenferro GPU crates.
2. **On the benchmark inputs the GPU opportunity is the Pfaffian/inverse, not SR.**
   For the Hubbard-chain inputs (L=16/32/64, one thread, direct SR) the batched
   Pfaffian+inverse (`CalculateMAll` plus the sampler's `recal PfM and InvM`) is 58-61 % of
   wall time, the sampler's rank-one updates are 16-30 %, local energy plus Slater
   derivative 6-10 %, and the SR S-matrix/force/solve are only 0.2-0.3 % (0.6-1.5 % with the
   O-vector store and Gram product). SR becomes dominant only when `NPara` is in the
   thousands (section 3.4).
3. **tenferro-rs 0.7.1 already provides what the SR/GEMM-shaped work needs**
   (`dot_general`/einsum with batch dims, F64/C64, `cholesky`, `triangular_solve`, `solve`,
   CUDA through cuBLAS/cuSOLVER/cuTENSOR, explicit upload/download). It does **not** provide
   a skew-symmetric factorization or Pfaffian, has no documented reduction-order or
   determinism contract, and has no asynchronous or pinned transfer. Those are the upstream
   requests in section 4.7.
4. **A single Markov chain cannot profit from a GPU.** One attempted hop costs 2-13 us on one
   CPU core; one device round trip costs tens of microseconds. The device is only useful with
   hundreds of independent walkers per device (section 5.5), each with its own host SFMT
   stream seeded `RndSeed + group`, exactly the C contract.
5. **Migration order.** First a low-risk SR/CG pathfinder that exercises the tenferro tensor
   boundary, then the batched Pfaffian/inverse (the real benefit), then walker batching, then
   the local-energy tables. Section 6 gives the phases and the Amdahl upper bounds (2x after
   the Pfaffian stage, 4-9x with the sampler, 8-19x with measurements, all before transfer and
   launch costs).

## 2. Notation and problem sizes

| symbol | meaning | source |
| --- | --- | --- |
| `Nsite` | lattice sites | `modpara.def` |
| `Ne` | electrons per spin (`Ncond/2` at `2Sz=0`) | |
| `Nsize` (`n`) | `2*Ne`, Pfaffian matrix side | `pfaffian.rs:134` doc |
| `NQP` | `NSPGaussLeg * NMPTrans * NQPOptTrans` (`n_qp_full`) | `slater_update.rs:17` |
| `NPara` | `NProj + NSlater (+ NOptTrans + RBM)`; SR size is `1 + NPara` | `state.rs:420` |
| `NVMCSample` (`NS`) | saved configurations per SR step | `modpara.def` |
| `B` | independent chains (walkers) per device (proposed) | section 5 |

Hubbard-chain benchmark inputs (`benchmark/hubbard_chain/inputs`, half filling, real mode):

| input | Nsite | Nsize | NQP | NProj | NSlater | NPara | NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L16 | 16 | 16 | 8 | 4+32 | 64 | 100 | 300 |
| L32 | 32 | 32 | 8 | 4+64 | 128 | 196 | 300 |
| L64 | 64 | 64 | 8 | 4+128 | 256 | 388 | 300 |

`NQP = 8` is measured, not assumed: the inner profile reports 8 plane items per
`calc_m_all` call (`NSPGaussLeg=8`, `NMPTrans=-1` resolves to one momentum projection,
`NQPOptTrans=1`). Matrices are small (`n` = 16-64) and the per-chain QP batch is only 8.
That is why batching must also span samples and walkers.

## 3. Inventory

### 3.1 Method

`MVMC_C_TIMER=1 MVMC_RS_INNER_PROFILE=1`, release CLI built from `dfa9515f`
(`cargo build --release -p mvmc-cli`), OpenBLAS (`libopenblas.so.0`, system), 1 thread
(`OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 MVMC_RS_INNER_THREADS=1`), Intel Xeon E5-2699 v3
@ 2.30 GHz, Linux 6.8, rustc 1.99.0, `NVMCSample=300`, `--nsmp 10`, 20 SR steps (L16, L32) and
10 steps (L64, to bound runtime). Single run per size on a shared host; section timers are
inclusive and nested sections overlap, so percentages of `All` are the robust signal, not the
absolute seconds. Reproduce with:

```sh
cd benchmark/hubbard_chain/inputs/hubbard_chain_L32   # or L16, L64 on a copy
OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 MVMC_RS_INNER_THREADS=1 \
  MVMC_C_TIMER=1 MVMC_RS_INNER_PROFILE=1 \
  mvmc --nsteps 20 --nsmp 10 --out-dir /tmp/out namelist.def 2> profile.txt
# section table: /tmp/out/zvo_CalcTimer.dat; per-call-site table: profile.txt (stderr)
```

PhysCal (`--physcal`) shares were not re-measured here. They are taken from the committed memo
`benchmark/physcal/results/physcal_hubbard_2026-10-04_sections.md` (older commit, L32,
`NDataQtySmp=100`): `CalculateMAll` 26 %, `LocEnergyCal` 12 %, `CalculateGreenFunc` 7.6 % of `All`.

### 3.2 Section shares (seconds, percent of `All`)

| section | L=16 | L=32 | L=64 |
| --- | ---: | ---: | ---: |
| `All [0]` | 0.824 (100) | 3.197 (100) | 7.574 (100) |
| `VMCMakeSample [3]` | 0.340 (41.3) | 1.375 (43.0) | 3.748 (49.5) |
| `  hopping update [32]` | 0.191 (23.1) | 0.820 (25.7) | 2.507 (33.1) |
| `    UpdateMAll [63]` | 0.105 (12.8) | 0.569 (17.8) | 2.080 (27.5) |
| `    CalculateNewPfM2 [61]` | 0.033 (4.1) | 0.101 (3.2) | 0.177 (2.3) |
| `    UpdateProjCnt [60]` | 0.016 (1.9) | 0.050 (1.6) | 0.109 (1.4) |
| `  recal PfM and InvM [34]` | 0.128 (15.5) | 0.508 (15.9) | 1.179 (15.6) |
| `VMCMainCal [4]` | 0.463 (56.2) | 1.772 (55.4) | 3.756 (49.6) |
| `  CalculateMAll [40]` | 0.354 (43.0) | 1.444 (45.2) | 3.230 (42.6) |
| `  LocEnergyCal [41]` (`CalHamiltonian1 [71]`) | 0.042 (5.1) | 0.128 (4.0) | 0.195 (2.6) |
| `  ReturnSlaterElmDiff [42]` | 0.044 (5.3) | 0.148 (4.6) | 0.250 (3.3) |
| `  calculate OO and HO [43]` + `multiply store OO [45]` | 0.010 (1.2) | 0.023 (0.7) | 0.028 (0.4) |
| `StochasticOpt [5]` (`calculate S and g [56]`, `DPOSV [57]`) | 0.002 (0.3) | 0.008 (0.3) | 0.017 (0.2) |
| `UpdateSlaterElm [20]` | 0.002 (0.2) | 0.007 (0.2) | 0.014 (0.2) |
| `outputData [22]` | 0.011 (1.3) | 0.018 (0.6) | 0.015 (0.2) |

Per-call-site facts from `MVMC_RS_INNER_PROFILE=1` (serial, one thread):

| call site | L16 | L32 | L64 |
| --- | ---: | ---: | ---: |
| `pfaffian.rs:219` `calc_m_all_real`, us per call (8 planes) | 59 | 241 | 1080 |
| same, us per plane | 7.4 | 30 | 135 |
| `updates.rs:604` `update_m_all_real_flat`, us per accepted move (8 planes) | 2.8 | 8.1 | 29 |
| `updates.rs:116` `calculate_new_pf_m2_real_flat`, us per proposal (8 planes) | 0.23 | 0.39 | 0.76 |
| sampler cost per attempted hop (`hopping update [32]` / proposals) | 2.0 us | 4.3 us | 13 us |

About 36 % of hop proposals are accepted at L32 (69 622 `update_m_all` calls for 192 928
proposals).

### 3.3 Operation table

Classes: **E** einsum/GEMM-expressible; **BF** batched factorization (needs a batched
factorization kernel); **S** inherently sequential; **G** gather/elementwise/indexing;
**R** reduction. Suitability: **High** (large batched dense work, no per-step host dependency),
**Medium** (batchable but gather/launch-bound or small), **Low** (tiny or sequential),
**Host** (stays on the host by design).

Shape and cost columns use the notation of section 2. Costs are flop-order estimates per call,
not measured device times.

| # | operation | file:line | shape and cost | share (L16/L32/L64) | class | GPU suitability |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | `calc_m_all_real` (assemble `M`, skew LTL^T `dsktf2`, `utu2pfa`, `utu2inv`, sign flip) per QP | `crates/mvmc-core/src/pfaffian.rs:134`, per-plane `:789`, assemble `:973`; kernels `crates/pfapack/src/ltl.rs:34`, `utu2.rs:52`, `utu2.rs:328` | gather `S[qp][rs_i,rs_j]`: `[2Nsite,2Nsite,NQP]` to `M[n,n,NQP]`; factor `~n^3/3`, inverse `~n^3`; one call per saved sample, batchable over `NQP*NS` independent planes (2 400 planes of `n`=16-64) | 43.0 / 45.2 / 42.6 (`[40]`) + 15.5 / 15.9 / 15.6 (`[34]`, same kernel, sampler recalculation) | BF + G | **High**, but blocked by the missing batched skew factorization/Pfaffian (4.4) |
| 2 | complex and FSZ variants of 1 | `pfaffian.rs:280` (`calc_m_all_complex`), `:417`, `:508` (FSZ complex), `:630` (FSZ real); `crates/pfapack/src/ltl.rs:39` (`zsktf2`), `utu2.rs:57`, `:339` | same, C64, `n` up to `2*Nsite` for FSZ | not in benchmark inputs | BF + G | High (same kernel, C64) |
| 3 | `calculate_new_pf_m2` (rank-one ratio for one proposed hop) | `crates/mvmc-core/src/sampling/updates.rs:26` (complex), `:73` (real), `:168` (fused with IP) | per QP `r_qp = -pf_qp * sum_j invM[qp][msa,j] * S[qp][rsa, rs_j]`: row-dot of length `n`, `NQP` independent; `O(NQP*n)` per proposal | 4.1 / 3.2 / 2.3 | E (batched dot) + G | Medium: trivial flops, launch/sync-bound per proposal; useful only batched over walkers |
| 4 | `update_m_all` (rank-two inverse update after an accepted hop) | `updates.rs:548` (complex), `:588` (real), kernel `update_one_real` `:1064`; two-electron `:703`, `:760` | per QP: `vec1 = -invM * slt` (GEMV), rank-two update of `n x n`; `O(NQP*n^2)` per accepted move | 12.8 / 17.8 / 27.5 (grows as `n^2`) | E (batched GEMV + rank-2 `dot_general` with accumulate) | High **only** with walker batching; sequential across steps within one chain (S) |
| 5 | Metropolis acceptance, candidate generation, `UpdateProjCnt`/`log_proj` | `crates/mvmc-core/src/sampling/metropolis.rs:41`, `:59`; `sampling/driver.rs:122`; `sampling/projection.rs:179`, `:278`, `:393` | scalar per step; RNG draw per valid candidate | 1.9 / 1.6 / 1.4 (`[60]`) + `[31]` 1.4 / 0.7 / 0.3 | S | **Host** (SFMT per chain, C draw order) |
| 6 | `calculate_ip` (QP-weighted sum of Pfaffians) | `crates/mvmc-core/src/observables.rs:128` (real), `:148` (complex) | `sum_qp w_qp pf_qp`, `NQP` terms per sample | in `[40]`/`[3]` | R | High as the tail of 1 (stays on device), single complex scalar down |
| 7 | local energy, transfer (hopping) terms: `green_func1` ratios per term | `observables.rs:2096`, `:3069` (`calculate_local_energy[_timed]`), `green_func1` `:1476`, `refresh_transfer_cache` `:1574`, fast path `:1837` | per term `sum_qp w_qp * new_pf_qp` (item 3 per term); all single-electron-move ratios form a table `A[qp, m, site] = (invM[qp] * S_gathered[qp]^T)`, a batched GEMM `[n,n] x [n,2Nsite]` per QP and sample | 5.1 / 4.0 / 2.6 (`[41]`) | E (table by batched GEMM) + G | Medium-High: more flops than the sparse term loop, but GEMM-friendly; projection factors (`proj_ratio`) per term stay a small gather |
| 8 | two-body Green functions, Lanczos Green | `observables.rs:638` (`green_func2`), `:2541` (`calculate_lanczos_green`), `:2769` (`calculate_lanczos_h2_transfer`); `observables/fsz_green.rs:20`; `lanczos.rs:44`, `:73` (16 moments, host) | PhysCal only: per sample and listed `(i,j,k,l)` element; products of single-move ratios | PhysCal L32: `CalculateGreenFunc` 7.6 % (memo, section 3.1) | E + G | Medium (PhysCal); `lanczos_energy` is host scalar |
| 9 | `slater_elm_diff` (derivative of `ln Psi` w.r.t. Slater parameters, reduce over QP) | `crates/mvmc-core/src/slater_derivative.rs:176`, real fast path `:403`, complex `:456`, FSZ `:473`; reduction helpers `:75`, `:123` | per sample: `NSlater` outputs, each a weighted sum over `NQP` and `n^2`-sparse `invM` entries; structurally `O[orb] = sum_qp w_qp ...` (tenferro einsum `"oq,q->o"` already prototyped, `observables.rs:549`, `dead_code`) | 5.3 / 4.6 / 3.3 | E + G (sparse scatter into `NSlater`) | Medium: scatter/atomic-free reduction needs a deterministic formulation |
| 10 | O vector assembly and store (`set_projection_diff`, `calculate_oo_store[_real]`) | `observables.rs:202`, `:322`, `:426` | writes one column of the `[1+NPara, NS]` store, `ho += w*e*O` | 1.2 / 0.7 / 0.4 (with 11) | G | Low alone; becomes free if 9 writes the store on device |
| 11 | **SR O^T O (S matrix pre-image)**, real | `observables.rs:347` (`finalize_oo_store_real`, `dsyrk`, `[1+NPara, NS]` to `[1+NPara, 1+NPara]`) | `NPara^2 * NS` flops (symmetric rank-k) | included in 10 | **E (SYRK/GEMM)** | High asymptotically (`NPara >~ 3e3`); <0.5 % in benchmarks |
| 12 | SR O^T O, complex (deliberately sequential sum, not einsum) | `observables.rs:447` (`finalize_oo_store`), `:508` (`sr_store_gram_julia`, comment on rounding and signed zeros), `:487` (tensor wrapper) | `4 NPara^2 NS` complex flops | not in benchmark | E | High; blocked on the documented-tolerance decision (6.2) because the CPU path pins the sample-sum order |
| 13 | S matrix and force assembly, diagonal shift | `crates/mvmc-core/src/sr.rs:359` (`collect_active_real`), `:394` (`build_s_g_real`), `:427` (`build_s_g_complex`) | `S_ij = OO_ij - O_i O_j`, `g = -2 dt (HO - E O)`; `n_smat^2` elementwise | 0.1 / 0.1 / 0.1 (`[56]`) | E + G (elementwise on GEMM output) | High asymptotically, trivial now |
| 14 | SR direct solve `dpotrf`+`dpotrs` | `sr.rs:856` (`cholesky_solve`) | `n_smat^3/3` | 0.2 / 0.2 / 0.2 (`[57]`) | BF | High at large `NPara`; tenferro `cholesky`/`triangular_solve` exist, cuSOLVER-backed |
| 15 | SR-CG matvec `z = (O O^H/W) x - mean (mean^T x) + shift*diag*x` | `crates/mvmc-core/src/sr/cg.rs:92` (`stochastic_opt_cg`), `:428` (`apply`, four `dgemv`s), `:264` (`sequential_dot`) | two GEMV per iteration, `2 * NPara * NS` flops each | `NSRCG=1` only (not benchmarked) | E (GEMV) | High at large `NPara*NS`; dots are sequential by contract (C/Julia order) |
| 16 | accumulation across samples/ranks | `crates/mvmc-core/src/average.rs:18`, `:31`, `:50`; `sr_accumulator.rs:143`, `:161`; `run.rs:1750` (`reduce_accumulators`) | elementwise sums over `[1+NPara]`, `NPara^2` | 0.1 | R | Host/MPI; unchanged |
| 17 | Slater table refresh per SR step | `crates/mvmc-core/src/slater_update.rs:17` (`update_slater_elm`), `:128` (FSZ) | `[(2Nsite)^2, NQP]` filled from `NOrbital` parameters by index/sign tables | 0.2 | G | Medium; shares the index tables of item 1, so the device copy of `S` must be refreshed once per step |
| 18 | local-energy diagonal terms | `observables.rs:563` (`calculate_hamiltonian_diagonal`) | `O(Nsite)` per sample | <0.1 (`[70]`) | R | Low |
| 19 | file output, `zvo_*` | `crates/mvmc-core/src/output_files.rs` | host I/O | 1.3 / 0.6 / 0.2 | - | Host |

Existing tenferro use (for reference): storage only for `SlaterElmFlat` and `InvMColMajor`
(`crates/mvmc-core/src/state.rs:43`, `:171`, shapes `[(2Nsite)^2, NQP]` and `[n^2+1, NQP]`
with a trailing pad slot, both asserting host-backed storage), `TypedTensor` buffers in
`slater_derivative.rs:5`, and the einsum Gram/weighted-sum prototypes in `observables.rs`
(`:487`, `:549`) kept off the hot path to preserve C summation order.

### 3.4 Where the speedup is, and where it is not

Upper bounds if a stage costs nothing (Amdahl, shares from 3.2; before transfers/launches):

| offloaded stages (cumulative) | L16 | L32 | L64 |
| --- | ---: | ---: | ---: |
| SR S/g/solve, O store, Slater refresh (items 10-14, 17) | 1.02x | 1.01x | 1.01x |
| + measurement Pfaffian/inverse (item 1, `[40]`) | 1.8x | 1.9x | 1.8x |
| + sampler recalculation (`[34]`) | 2.5x | 2.7x | 2.4x |
| + sampler ratios and rank-two updates (items 3, 4; needs walker batching) | 4.4x | 6.0x | 8.9x |
| + local energy and Slater derivative (items 7, 9) | 8.0x | 12x | 19x |

SR cost model for larger problems (`NPara` = 3 000-10 000, `NS` = 1 000-10 000, not measured
here): the Gram product is `NPara^2*NS` = 1e10-1e12 flops and the Cholesky `NPara^3/3` =
1e10-3e11 flops per SR step, versus about 1e8 at `NPara`=388, `NS`=300. SR is therefore the
natural first target for large-parameter models (for example general-orbital/RBM runs) but not
for the Hubbard-chain benchmark, where it is below 1 %.

Break-even for sampling: the CPU needs 2-13 us per attempted hop on one core. A device round
trip per MC step (kernel launches for ratio, update and weight, plus a device-to-host
download of the acceptance weight so that the host SFMT can decide) is of the order of
tens of microseconds, and a 36-core host already runs 36 independent chains in parallel.
Matching one 36-core socket at L64 (13 us/attempt, about 2.8 M attempts/s) with a 60 us step
needs roughly 170 walkers per device; at L16 (2 us/attempt) over a thousand. These are
estimates from the measured CPU costs and an assumed launch/sync floor, not measured device
numbers; the Phase 3 prototype must measure the floor. The practical conclusion is that the
sampler benefits only with many walkers or with large `n` (where `O(n^2)` rank-two updates
dominate: at L64 `UpdateMAll` is already 27.5 % and growing).

## 4. tenferro-rs survey

Evidence: the registry sources of tenferro 0.7.1 (the version pinned in `Cargo.lock`:
`tenferro-ad`, `-core-ops`, `-cpu`, `-cpu-basic`, `-cpu-fused`, `-einsum`, `-internal-*`,
`-runtime`, `-tensor`, `-tensor-core`), the upstream repository at tag `v0.7.1` and `main`
(2026-10-05) for `tenferro-linalg` and `tenferro-gpu`, and the upstream guides
`docs/guides/devices-and-gpu.md`, `linear-algebra.md`, `choosing-a-backend.md`, `einsum.md`,
`custom-cuda-kernels.md`. No GPU hardware was available, so nothing GPU-side was executed.
Upstream is a pre-1.0 research platform whose README states APIs may change across 0.x.

### 4.1 Crates and local state

* This workspace depends on `tenferro-tensor`, `tenferro-cpu` (`cpu-faer`) and
  `tenferro-einsum` (root `Cargo.toml:53-55`). At the time of writing it carried local
  lru-bump patches of `tenferro-ad`, `-cpu`, `-einsum`, `-runtime` (issue #192); those
  snapshots were removed in #644.
* Not in this workspace and not in `Cargo.lock`: `tenferro-gpu` (CUDA/WebGPU/ROCm substrate),
  `tenferro-linalg` (`cholesky`, `solve`, `lu`, `inv`, `det`, ...), `tenferro-fft`,
  `tenferro-xla`. `tenferro-einsum` and `tenferro-ad` expose `cuda`, `webgpu`, `rocm`
  features that pull `tenferro-gpu` (checked in their `Cargo.toml`).
* Enabling a GPU feature would add `tenferro-gpu`, which depends on `tenferro-runtime`,
  `-cpu`, `-tensor`, `-core-ops` and on `lru` (optional, enabled by its GPU features;
  checked in its `Cargo.toml` at `v0.7.1`). It would therefore need the same lru bump as the
  four patched crates (a fifth local patch) unless a fixed release exists (upstream issue
  #1958 tracks the bump itself). Verify `cargo deny` and `cargo tree -d` (one
  `tenferro-runtime` only) when the feature is first added.
* MSRV/edition: tenferro 0.7.1 needs Rust 1.96, edition 2024; the toolchain here is 1.99.

### 4.2 Backend abstraction

* `BackendSession` (trait object, `&mut dyn BackendSession`) and `BackendSessionHost`
  (`with_backend_session(|session| ...)`) are the execution scope. Concrete backends:
  `tenferro_cpu::CpuBackend` (faer default, optional `cpu-blas` with OpenBLAS/MKL/Accelerate,
  `CpuBackend::with_threads_and_kind`), `tenferro_gpu::cuda::CudaBackend::new(CudaDeviceId)`.
* Layering: `TypedTensor<T, R>` (fixed dtype), `Tensor` (runtime dtype; main value for GPU
  dispatch), `EagerTensor`/`EagerRuntime` (`with_cuda_backend`, `synchronize()`), `TracedTensor`
  with `GraphCompiler` and `Runtime::run_compiled` (graph compile and replay).
* Backend traits in `tenferro-tensor` (`src/backend.rs`): `TensorDot` with `dot_general`,
  `dot_general_read`, `dot_general_read_into`, `dot_general_with_conj`,
  `dot_general_read_into_accum`, `dot_general_cached`; `DotGeneralConfig` has
  `lhs/rhs_contracting_dims` and `lhs/rhs_batch_dims`. `TensorStructural::copy_read_into`;
  session ops such as `add_read`, `axpby_read_into_accum`, `fill_zero_write` on CUDA.
* No implicit transfers (PyTorch convention): a CUDA tensor on the CPU backend, or the other
  way round, returns an error. Unsupported op/dtype on CUDA is an error, never a silent CPU
  fallback.

### 4.3 GPU backends

| provider | status (upstream guide) | feature | coverage relevant to mvmc |
| --- | --- | --- | --- |
| CPU | supported | `cpu-faer` (default), `cpu-blas` | all ops |
| CUDA | supported | `cuda` | CubeCL-CUDA kernels plus cuBLAS/cuSOLVER/cuTENSOR; `dot_general` native for F32/F64/C32/C64 with batch, accumulate, conjugation; elementwise add/sub/mul/div/neg/conj for F64/C64; `reduce_sum` F64/C64; structural ops, `gather`/`scatter`/`slice`/`concatenate` for F64/C64; `cholesky`, `triangular_solve`, `lu`, `svd`, `qr`, `eigh`, `solve` for F32/F64/C32/C64 |
| WebGPU | experimental | `webgpu` | F32/C32 `dot_general` only; no F64, no linalg, no elementwise |
| ROCm | not supported for execution | `rocm` reserved | none |

CUDA requirements: CUDA 12.6.2 minimum (12.8 for the full CubeCL feature set), cuTENSOR 2
(2.1.x on compute capability 7.0), cuBLAS/cuSOLVER 12, loaded dynamically; missing libraries
are typed errors. The CUDA table in the guide lists complex `exp/log/sin/cos` as unsupported
and `inv`, `det`, `slogdet` do not appear in the CUDA coverage tables (they are part of the
concrete linalg surface; their CUDA status must be verified before relying on them).
The `full_piv_lu`, general `eig` and `dynamic_update_slice` ops have no CUDA implementation.

Host-side tests for the GPU paths in the upstream repo are `#[ignore = "requires CUDA"]`
integration tests (for example `tests/integration/cuda_eager_tensor.rs`,
`gpu_ad_tests.rs`), run on a gated GPU lane.

### 4.4 Linear algebra: Pfaffian, skew factorization, inverse, batching

* Concrete surface (`TensorLinalgExt`, `TypedTensorLinalgExt`, `TensorReadLinalgExt`):
  `solve`, `triangular_solve`, `cholesky`, `svd`/`svdvals`, `qr`, `householder_qr`
  (incremental), `eigh`, `eig`, `lu`, `full_piv_lu[_solve]`, `pinv`, `det`, `slogdet`, `inv`,
  `norm`. All take `&mut dyn BackendSession`.
* **There is no skew-symmetric factorization, Pfaffian, or LTL^T/Parlett-Reid op.** A search of
  the upstream tree and issues for "pfaffian" and "skew-symmetric" finds only unrelated
  results. `slogdet` returns sign and `log|det|`; since `Pf(A)^2 = det(A)`, only `|Pf|` is
  recoverable and the Pfaffian sign is lost, so it cannot replace `dsktf2`+`utu2pfa`: mVMC
  sums signed Pfaffians over QP planes.
* Batching convention: **trailing** batch dims in column-major storage
  (`[M, N, B...]`; design note `docs/superpowers/specs/2026-04-05-batched-linalg-design.md`),
  each batch slice contiguous; shapes `cholesky [N,N,B..]`, `solve A [N,N,B..], b [N,M,B..]`,
  `svd`, `qr`, `eigh` as listed there. The batch convention for `lu`, `inv`, `det`,
  `slogdet` and the CUDA batched paths (the guide mentions `cusolverDnXsyevBatched` for `eigh`)
  should be confirmed per op with a test before use (the design note lists only
  cholesky/svd/qr/eigh/solve).
* Inverse: `inv` is a general (LU/solve-based) inverse. It ignores skew structure
  (about 2x flops and no structural exactness) and its rounding differs from `utu2inv`.
  Usable as a cross-check, not as the production inverse.
* GEMM/GEMV shaped linear algebra needed by SR and CG is `dot_general` (batched, accumulate,
  conjugation) and the einsum front end: sufficient.

### 4.5 Einsum

* Typed and concrete einsum: `TypedTensorEinsumExt`/`TensorEinsumExt` (`[&a,&b].einsum("ij,jk->ik", session)`),
  `einsum_into`, `einsum_read[_into]` (borrowed `TensorRead` views), `einsum_notation`,
  and `ConcreteEinsumPlan::prepare_read` / `execute_read_into` for repeated fixed
  subscripts/dtypes/shapes. Explicit arrow required; `...` ellipsis supported in flat
  notation; N-ary contraction order chosen automatically (omeco) with an explicit-path option.
* Complex einsum is supported (`TypedTensor<Complex64>`); batch labels such as
  `"qij,qjk->qik"` lower to `dot_general` batch dims (the upstream guide documents the binary-einsum lowering
  explicitly for WebGPU; CUDA `dot_general` is native).
* The repo's own Gram prototype comment (`observables.rs:504`) records the relevant issue: a
  general einsum backend is free to change rounding and signed zeros, so the CPU C-order path
  must keep its explicit loops; einsum is only for accelerated paths.
* No recognition of the symmetric `A A^T` (SYRK) pattern is documented; the product costs
  2x the flops of `dsyrk`.

### 4.6 Complex dtype, determinism, transfer

* Complex: `C32`/`C64` are first-class dtypes for tensors, einsum, `dot_general` and linalg
  (CPU and CUDA). Complex `exp/log/trig` are unsupported on CUDA (not needed on the device
  by mvmc: log/exp of the weights stay on the host).
* **Determinism and reduction order: not documented.** A search of the upstream guides and
  the 0.7.1 sources finds no contract for the summation order of `dot_general`/`reduce_sum`,
  no deterministic-mode flag, and no statement about run-to-run reproducibility on CUDA
  (library algorithm and workspace choices may differ; not verified). `choosing-a-backend.md` says
  the faer provider is "the default choice when placement, reproducibility, and predictable
  nesting matter", which only covers CPU thread placement. External BLAS providers own their
  thread pools; CPU results can differ between faer and OpenBLAS.
* Host/device transfer: explicit `tenferro_gpu::cuda::upload_tensor(backend.runtime(), &cpu)`
  and `download_tensor(backend.runtime(), &gpu)`; `cuda_devices()`, `gpu_available()`.
  Eager CUDA launches are asynchronous; the host waits at download or host inspection;
  `EagerRuntime::synchronize()` is the explicit barrier. Host slice access on a GPU tensor
  (`host_data()`, `as_slice`) is an error. No pinned-memory API, no asynchronous
  download with an event handle, and no partial/sub-region download are documented.
  `SlaterElmFlat`/`InvMColMajor` call `host_data().expect(...)`, so today they are host-only
  by construction.
* Extension point for missing kernels: `tenferro_gpu::cuda::raw` /
  `CudaBackend::with_backend_session -> with_cuda_exec_session -> CudaExecSession::with_raw`
  (load PTX/CUBIN or NVRTC, launch on the session stream, tensor-owned allocations); upstream
  issue #1597 designs a public external kernel API across CUDA, CubeCL, WebGPU, ROCm and
  multi-GPU. This is the supported way for mvmc to add a Pfaffian kernel without forking
  tenferro.

### 4.7 Gaps and draft upstream feature requests (not filed)

Ordered by value to mvmc-rs.

1. **Batched skew-symmetric LTL^T (Parlett-Reid) factorization, Pfaffian and skew inverse**
   (`skew_ltl`, `pfaffian`, `skew_inv`; F64 and C64; trailing batch dims `[N,N,B..]`;
   CPU and CUDA; returns Pfaffian value (or sign plus log-abs) and a zero-pivot status per
   batch element rather than failing the batch). Reference semantics: PFAPACK
   `dsktrf/zsktrf`, `dsktri` (`extern/mVMC-1.4.0/src/pfapack`), `n` = 16-1 024, batches of
   1e3-1e5.
2. **A reduction-order and determinism contract.** Document the summation order of CPU
   `dot_general`/`reduce_sum` (per provider), and add an execution policy (for example
   `ExecutionPolicy::Deterministic`) that on CUDA forbids split-K/atomics and fixes
   algorithm and workspace selection, guaranteeing bitwise run-to-run reproducibility for a
   fixed device, driver, library versions and shapes. Expose the selected algorithm so that
   tests can record it.
3. **CUDA coverage and batching documentation and tests for `inv`, `det`, `slogdet`, `lu`
   (batched), `solve` with many right-hand sides.** State the batch axis convention per op in
   the guide and add a coverage table row for each.
4. **Symmetric rank-k / Gram contraction.** Recognize `"ij,kj->ik"` with the same operand (or
   expose `syrk`) on CPU and CUDA (cuBLAS `dsyrk/zherk`), halving the SR S-matrix flops, and a
   `cholesky_solve` (`potrs`) helper over a stored factor.
5. **Asynchronous host transfer.** Pinned host buffers; `download_tensor_async` returning an
   event/future; sub-region download (for example one scalar per batch element) so a
   walker-batched sampler downloads `B` weights per step instead of whole tensors; and
   upload of a small index tensor into a preallocated device buffer.
6. **Replay of small fixed op sequences with low launch overhead.** CUDA-graph capture or an
   equivalent prepared-sequence API for a fixed-shape session (gather, batched GEMV, rank-2
   update, weight reduction) so that per-step launch cost is a single graph launch. The
   existing `ConcreteEinsumPlan` covers one einsum only.
7. **Gather/index ergonomics for batched two-index gather**: `A[b, idx_i[b,k], idx_j[b,l]]`
   in one op, and `I64` operands for `gather`/`scatter` on CUDA (currently F32/F64/I32/Bool/
   C32/C64 operands only; `I64` operands not implemented).
8. **Complex `exp`/`log` on CUDA** (low priority; mvmc keeps these on the host).
9. **Publish tenferro with `lru >= 0.18.5`** (upstream issue #1958) so that the local
   lru patches (issue #192) can be removed before adding `tenferro-gpu`. Done: registry
   tenferro resolves `lru 0.18.5` and the snapshots were removed in #644.

## 5. Design

### 5.1 Principles

* **Authority.** The C-order CPU implementation is the numerical and RNG reference. Any
  accelerated implementation is checked against it (section 5.6); nothing in the CPU path is
  replaced, reordered or made generic over a tensor backend.
* **Stage-level dispatch.** The backend trait operates on whole stages over batches, never
  on scalar loops, so that launch and transfer costs amortize and the CPU implementation
  remains the existing hand-written loops.
* **Device residency.** State that is read and updated every MC step (`S`, `invM`, `pf`)
  lives on the device between steps. The host sends proposals and receives scalar
  weights; it never copies planes.
* **No GPU in normal CI.** GPU code is behind cargo features and optional gates; CPU tests
  neither compile nor link tenferro GPU crates. Per `AGENTS.md`, nothing here changes
  `c_toolbox/` independence.
* **No silent fallback.** Following tenferro, an unsupported op on a selected device is an
  error; the runner chooses CPU or accelerated explicitly (`MVMC_BACKEND`/CLI option,
  default CPU).

### 5.2 Backend abstraction in mvmc-core

A single trait in a new module `crates/mvmc-core/src/backend/` (name provisional), implemented
by `CpuCOrder` (the current code, unchanged) and by `Tenferro<B>` (accelerated, feature
gated). Method granularity (all take batch dims explicitly):

```text
trait VmcBackend {
    // state that lives with the backend (host Vec for CpuCOrder, device tensors otherwise)
    type SlaterTable;   // S      [(2 Nsite)^2, NQP]
    type InverseSet;    // invM   [n, n, NQP, B], pf [NQP, B]
    type SampleStore;   // O      [1 + NPara, NS]

    fn upload_slater(&mut self, host: &SlaterElmFlat<f64>) -> Self::SlaterTable;        // once per SR step
    // (1) Pfaffian + inverse for B configurations x NQP planes; status per plane
    fn pfaffian_inverse(&mut self, s: &Self::SlaterTable, ele_idx: &[i64] /* [n,B] */)
        -> (Self::InverseSet, BatchStatus);
    // (3)+(5) proposals: B moves -> B scalar weights, one device->host transfer
    fn propose_hops(&mut self, inv: &Self::InverseSet, s: &Self::SlaterTable,
                    moves: &[Hop] /* B */, qp_weights: &[Complex64]) -> Vec<Complex64>;
    // (4) apply accepted moves only (mask of B)
    fn apply_hops(&mut self, inv: &mut Self::InverseSet, s: &Self::SlaterTable,
                  moves: &[Hop], accepted: &[bool]);
    // (7)(8)(9) measurement tables for NS saved configurations
    fn local_energy_table(&mut self, ...) -> Vec<Complex64>;
    fn slater_diff(&mut self, ...) -> Self::SampleStore;
    // (11)(13)(14)(15) SR
    fn sr_gram(&mut self, o: &Self::SampleStore, w: &[f64]) -> SrMatrices;
    fn sr_solve(&mut self, s: SrMatrices, g: &[f64]) -> Result<Vec<f64>, SrError>;
    fn sr_cg_matvec(&mut self, ...) -> ...;
}
```

Where tenferro tensors flow:

* `SlaterTable`, `InverseSet`, `SampleStore` are `tenferro_tensor::Tensor` (runtime dtype,
  F64 or C64) owned by the accelerated backend; `TypedTensor` stays the host-side storage
  for the CPU path (`state.rs:43`, `:171`), which already exposes column-major buffers.
* SR matvec/Gram/force and the local-energy tables use `dot_general`/einsum
  (`DotGeneralConfig` batch dims over QP and sample).
* The Pfaffian/inverse uses a kernel that tenferro does not have yet (4.4): either the
  upstream op (request 4.7-1) or an external CUDA kernel launched through
  `CudaExecSession::with_raw` (4.6) behind the same trait method.
* Host stays authoritative for: SFMT draws, candidate generation, Metropolis decision, proj
  counts, parameter update order, file output, MPI reduction.

Dispatch granularity is chosen per stage, not per operation: the runner calls
`backend.pfaffian_inverse` once for all `NS*B` saved configurations of an SR step (one launch
of `NQP*NS*B` planes) instead of once per sample.

### 5.3 CPU C-order path stays authoritative

* `CpuCOrder` keeps the current functions (`calc_m_all_real`, `update_m_all_real_flat`,
  `calculate_new_pf_m2_real_flat`, `dsyrk`, `dpotrf`, `dgemv`) verbatim with their
  operation order (`#358`) and Rayon inner threading (`#360`, `#361`).
* The existing worker-invariance tests, fixtures and 20-step repeatability tests continue to
  run only against `CpuCOrder`, and the default build/tests never select the accelerated
  backend.
* The accelerated backend may reorder sums (GEMM tiling, parallel reductions, different
  Pfaffian algorithm structure) under the tolerance policy of section 5.6. It must never
  change RNG draw order or count (draws live on the host), and may change Metropolis
  decisions only through a documented, located numerical acceptance divergence.
* tenferro's CPU backend (faer) is **not** a substitute for the reference. It is used in the
  accelerated path's CPU smoke tests (the same code on `CpuBackend`), which lets the
  accelerated code be verified without a GPU.

### 5.4 Data layout

* Column-major throughout (tenferro and the existing `InvMColMajor`/`SlaterElmFlat`), batch
  dimensions **trailing** (tenferro convention), so a batch slice is contiguous.
* Device layout (accelerated path only):

| tensor | shape (col-major) | note |
| --- | --- | --- |
| `S` Slater table | `[2Nsite, 2Nsite, NQP]` | same bytes as `SlaterElmFlat` `[(2Nsite)^2, NQP]`; refreshed once per SR step (item 17) |
| electron sites | `[n, B]` (i64 or i32) | `ele_idx` per walker; host-built, small |
| `M`/`invM` | `[n, n, NQP, B]` | **no pad slot**: the CPU layout `[n^2+1, NQP]` appends a Pfaffian pad per QP (`state.rs:179`); the batched layout keeps `pf` separately as `[NQP, B]` so the planes reshape to tenferro batch dims without a copy. A host conversion helper maps between the layouts for tests |
| `pf` | `[NQP, B]` | |
| QP weights | `[NQP]` (C64) | `w_qp` for `calculate_ip` |
| O store | `[1 + NPara, NS]` (F64 or C64) | already the existing `sr_opt_o_store*` layout `[component, sample]` |
| SR matrices | `[n_smat, n_smat]`, `[n_smat]` | `n_smat <= NPara` after the cut |

* Assembly of `M[qp]` from `S` is two index gathers with host-built index vectors (the
  `rs_i = ele_idx[i] + spin*Nsite` map of `pfaffian.rs:973`), executed on the device.
* Precision: F64/C64 only. F32/C32 (the only WebGPU precision) is not acceptable for the
  Metropolis weights and Pfaffians at the target tolerances; a mixed-precision sampler is out
  of scope until the F64 path is characterized.
* Memory per SR step (F64): `invM` for all saved samples `n^2 * 8 B * NQP * NS` = 4.9 MB /
  19.7 MB / 79 MB for L16 / L32 / L64 at `NQP=8`, `NS=300`, times `B`; O store
  `(1+NPara)*NS*8 B` under 1 MB per chain. A walker batch of `B` = 256 at L64 would need
  `B * 79 MB` (about 20 GB) only if all samples of all chains were held at once, so
  measurement is processed in chunks of samples.

### 5.5 Walker and sample batching, seeds, step protocol

Two independent batch axes:

* **Samples inside a chain** (`NS`): the saved configurations of one chain are independent
  for measurement. The loop in `crates/mvmc-core/src/run.rs:2827` (`accumulate_observables_local`)
  currently runs `calc_m_all` -> IP -> local energy -> Slater derivative -> O store once per
  sample; it can be restructured into batched stages over `NS` configurations
  (`NQP*NS` planes). This needs no change to RNG or to the sampling trajectory, only to the
  order of the measurement stages (and is therefore a pure reordering of independent work on
  the CPU path as well).
  **Implemented in #422** (`crates/mvmc-core/src/measurement_batch.rs`, loop in
  `run.rs::accumulate_observables_local`): stage A builds the Pfaffian/inverse tables for `B`
  samples, stage B runs the unchanged per-sample consumers in sample order, so all
  accumulation orders and outputs are independent of `B`
  (`MVMC_RS_MEASURE_BATCH`, default 4; `B = 1` is the former serial order). All modes are
  covered (real, complex, FSZ, DH, RBM, OptTrans, PhysCal Green and Lanczos). The CPU slots
  keep the working layout and are swapped into the state (no copy); `BatchedPlanes::pack`
  produces the device layout `[n,n,NQP,B]` / `[NQP,B]` (trailing batch, column-major). A first
  variant that copied every sample into and out of that layout cost 2.7 % on L32, so it is
  not on the CPU hot path. Local energy, Green functions and the Slater derivative are still
  per-sample in stage B (phase 4).
* **Chains (walkers)** (`B`): Metropolis sampling is sequential within a chain. Independent
  chains, each with its own SFMT stream, are the only way to fill a device during sampling.

C seed contract (authoritative): `init_gen_rand(RndSeed + group1)` with
`group1 = rank0 / NSplitSize` (`extern/mVMC-1.4.0/src/mVMC/vmcmain.c:239-257`; Rust:
`resolve_rnd_seed`, `run.rs:1976`, `base.wrapping_add(group1)`, then `seeded_rng`). Ranks
inside one group share one stream and split the QP range; groups are independent chains.
The accelerated sampler therefore defines **walker `w` of a device as global group
`group_base + w`, seed `RndSeed + group_base + w`**, and every walker owns a host
`Sfmt19937Rng`. A run with `B` walkers on one device is, in terms of RNG, identical to a run
with `B` MPI groups of `NSplitSize` ranks, and each walker is reproducible against the CPU
implementation seeded the same way. `NSplitSize > 1` (QP split inside a group) maps to the
QP batch dimension of the same walker.

Step protocol for `B` walkers (the host loop stays in C order per walker):

1. For each walker the host draws update type and candidate exactly as `vmc_make_sample_*` does
   (`sampling/driver.rs:122`) and builds `Hop`s; walkers whose candidate is rejected before the
   weight evaluation draw nothing more, as in C.
2. `propose_hops` evaluates all valid proposals as one batched stage (`NQP` ratios each, QP
   weighted sum on device) and returns one complex scalar per walker.
3. For each walker the host computes the acceptance weight, draws `genrand_real2()` (the draw
   is unconditional for every valid candidate, `metropolis.rs:59`) and decides.
4. `apply_hops` applies the accepted subset (mask) as one batched rank-two update.

One device synchronization per step for all `B` walkers. Draw order and count per walker are
those of the CPU path given the same decisions; walkers do not share RNG state, so batching
cannot change any walker's stream. Steps stay in lockstep only for the device; walkers may
have different numbers of valid proposals in a step (masks), which affects throughput only.

### 5.6 Validation and tolerance strategy

All accelerated-vs-CPU comparisons use the explicit absolute/relative bounds approach of
`docs/NUMERICAL_COMPARISONS.md` (`|a-e| <= abs + rel*max(|a|,|e|)`, justified per operation,
no bitwise comparison of computed floating-point values).

Levels:

1. **Kernel tolerance tests** (fixed inputs, run on tenferro CPU backend in normal CI and on
   CUDA in the optional gate). Pfaffian: relative bound scaled by `n` and the Pfaffian
   conditioning, plus the identity `Pf(A)^2 = det(A)` as an independent check; inverse: the
   residual `||A * Ainv - I||` (independent of the CPU algorithm) and the skew structure
   `Ainv^T = -Ainv`; GEMM/einsum: operation- and dimension-dependent epsilon budgets as in the
   existing SR rows of the NUMERICAL_COMPARISONS table (sampled O/HO and Gram `1e-12`,
   solver budgets by dimension). Compare also to the CPU C-order result, not only to a
   tenferro CPU result.
2. **Teacher-forced trajectory replay.** The accelerated backend consumes the CPU
   trajectory's decisions (the accepted/rejected sequence and configurations) and reports
   the maximum deviation of `pf`, `invM`, ratios, weights, O store, S, g at every step or
   every K steps, so numerical drift is measured without a branching trajectory.
3. **First-divergence location for free-running comparison.** For each valid proposal record
   the acceptance weight, the draw and the decision margin `|w - draw|`. A decision flip is
   admissible only if the margin is below the demonstrated weight error and is reported with
   its step/walker/operation; any flip with a larger margin is a defect, as is any difference
   in RNG draw count on identical control paths. After a flip the trajectory is allowed to
   diverge (per `AGENTS.md`); comparison then reverts to same-implementation repeatability.
4. **Same-implementation reproducibility.** Accelerated run, same seed, same device and
   library versions: reproducible to the stated tolerance (bitwise only if upstream request 4.7-2
   lands and is verified; it is not assumed). The existing 20-step repeatability style is used.
5. **Statistical checks** (energy within error bars over many walkers) supplement 1-4 and
   never replace them.

RNG contracts (initialization, draw order and count, conversion, state) are tested on the host
sampler independent of the backend and must hold with the accelerated backend selected.
Tolerances are chosen from the first measured divergence and the problem scale, not tuned
upward; a tolerance must never hide an algorithm or RNG defect. References remain Linux
x86_64 for numerical reference; GPU results are labelled with device model, driver, CUDA and
cuBLAS/cuSOLVER versions and the tenferro version.

### 5.7 Build, features and CI

* The CUDA dependency tree lives in the standalone workspace `gpu/mvmc-gpu-cuda` (own lock
  file, excluded from the root workspace), so default builds and `Cargo.lock` never see it.
  The former `gpu-cuda` marker feature was removed in #643.
* The accelerated implementation is also compilable with the tenferro **CPU** backend
  (feature-independent module), so most of it is tested in normal CI.
* GPU execution is an optional gate like `.github/workflows/optional-gates.yml` (manual or
  self-hosted GPU runner), with `TENFERRO_REQUIRE_CUDA=1`-style hard failure when the gate is
  requested, and an explicit "skipped, no device" status otherwise (never a silent pass).
* Reference fixtures stay in `tests/fixtures/` and are produced separately; no test reads
  `c_toolbox/` (AGENTS.md).

## 6. Phased roadmap

Benefits are upper bounds from section 3.4 (before launch/transfer costs), for the Hubbard
benchmark class. "Needs" lists blockers.

| phase | scope | deliverable | expected benefit | needs |
| --- | --- | --- | --- | --- |
| 0 | design and inventory (this document) | `docs/design/gpu-readiness.md` | none | none |
| 1 | pathfinder: SR O store Gram, S/g assembly, Cholesky solve and CG matvec through tenferro `dot_general`/`cholesky`/`triangular_solve` on `CpuBackend`, behind the backend trait with a CPU-equivalence test | trait skeleton, device-residency API, first accelerated stage | 1.01x on the benchmark (SR < 1 %); large for `NPara` >~ 3e3 (Gram 1e10-1e12 flop/step) | none (tenferro 0.7.1 suffices) |
| 2 | batched `[n,n,NQP,B]` Pfaffian/inverse: sample-batched measurement stage; accelerated implementation through an external CUDA kernel or upstream op; CPU reference of the batched layout | `pfaffian_inverse` on CPU (reference) and CUDA | 1.8-1.9x (`[40]`), 2.4-2.7x with the sampler recalculation (`[34]`) | request 4.7-1 or an in-repo kernel via `CudaExecSession::with_raw`; request 4.7-5 helps |
| 3 | walker batching: multi-chain runner with `RndSeed + group` streams and the step protocol of 5.5; batched `propose_hops`/`apply_hops` | `B`-walker sampler | 4.4-8.9x (sampler ratios and rank-two updates); only profitable at `B` of the order of 1e2-1e3 | phase 2; request 4.7-5, 4.7-6 to cut per-step latency |
| 4 | local energy tables (batched GEMM `A[qp,m,site]`), Slater derivative and O-store on device; PhysCal Green functions | measurement stages on device | 8-19x cumulative (items 7, 9 plus all above) | phase 2; request 4.7-7 helps |
| 5 | multi-device and MPI interplay (one device per rank, group seeds across ranks), mixed precision investigation | scaling study | scale-out | phases 2-4 |

Gate for every phase: CPU path fixtures unchanged; accelerated stage matches the CPU path
within the section 5.6 tolerances; no change to the default build; optional gate recorded with
device/driver/library versions.

## 7. Proposed follow-up issues (to be filed)

Ordered by expected benefit; phase dependencies in parentheses.

1. Batched Pfaffian + inverse for `NQP*NS*B` planes on a GPU (phase 2): the largest single
   benefit (58-61 % of wall time at the benchmark sizes).
2. Sample-batched measurement pipeline on the CPU path with a batched layout and the backend
   trait (phase 2 enabler; pure reordering of independent work).
3. Multi-chain/walker batching runner with per-chain SFMT seeds `RndSeed + group` and
   one-sync-per-step protocol (phase 3).
4. Local-energy single-move ratio tables by batched GEMM and device Slater derivative (phase 4).
5. SR pathfinder: S/g/Cholesky/CG through tenferro on `CpuBackend` with a CPU-equivalence test
   (phase 1; lowest risk, first to land, small benefit on the benchmark).
6. Accelerated-backend validation harness: teacher-forced replay and decision-margin
   reporting, and the corresponding section in `docs/NUMERICAL_COMPARISONS.md`.
7. `gpu-cuda` feature and optional CUDA gate, including the (since removed, #644) lru
   patch interplay with `tenferro-gpu`.

(Items 1-2, 5-7 are independent enough to start in parallel; the sequence by dependency is
7, 5, 2, 1, 6, 3, 4. Full problem/acceptance text is in the pull request description.)

## 8. Risks and open questions

* The central risk is the missing Pfaffian kernel: an in-repo CUDA kernel (via
  `CudaExecSession::with_raw`) is a large piece of numerical work (pivoted skew LTL^T with
  panel updates); an upstream tenferro op would remove it from this repository.
* Latency-bound regimes (small `n`, few walkers) are slower on a GPU than on one CPU core;
  the roadmap measures the launch/sync floor in phase 3 before committing to the sampler.
* A deterministic mode is not available upstream; reproducibility on GPU is "same device,
  same library versions, to tolerance" until request 4.7-2 lands.
* Pivoting makes the factorization data-dependent: zero-pivot handling (status per plane, C's
  `info`/abort behavior and the "all zero" and non-finite checks of `pfaffian.rs:789`) must be
  expressed as per-plane status without failing the batch.
* The numbers in sections 3 and 5.5 are single-run, one-thread, shared-host measurements;
  device-side costs are estimates until measured on hardware.
* Mixing the (since removed, #644) patched tenferro crates with a registry `tenferro-gpu`
  needed a check that Cargo resolves a single `tenferro-runtime` and that the `lru`
  advisories stay closed (issue #192).

## 10. CPU validation harness and multi-chain runner

The `gpu-cuda` feature, the CUDA provider and the legacy CUDA gate of issue #420 were removed
in #643. The standalone `gpu/mvmc-gpu-cuda` workspace now holds only the device-resident
Opt/PhysCal runners ([gpu-resident-opt.md](gpu-resident-opt.md),
[gpu-resident-physcal.md](gpu-resident-physcal.md)); `scripts/run_cuda_gate.sh` runs their
CUDA tests.

### 10.5 Validation harness (issue #424)

`mvmc_core::accel_validation` implements the validation policy of section 5.6: teacher-forced
replay against the C-order oracle (pf, invM, weights, O store, S, g), per-proposal
weight/draw/margin recording with a decision-flip defect rule, 20-step repeatability and the
benchmark metadata block. It drives the unified `StageBackend` object of section 14 (a stage
that is not implemented reports `Unsupported`, never a CPU fallback). The CPU tenferro variant
runs in normal CI; the CUDA variant is the second ignored test of the CUDA gate (CUDA RTX 3060
run: S and g match the oracle, 0 flips, 0 defects, Pfaffian stage unsupported). The batched
Pfaffian backends of #423 are validated against pfapack in section 11.6 (the `BatchedStages`
adapter was removed in #775). The policy text is
in `docs/NUMERICAL_COMPARISONS.md`.

### 10.6 Multi-chain walker runner and device break-even (issue #425)

`mvmc_core::multichain` runs `W` independent PhysCal chains side by side
(`run_phys_cal_multichain`). The contract:

* **Seeds.** Walker `w` uses `RndSeed + group_base + w`, the C group seed
  (`init_gen_rand(RndSeed + group1)`, `resolve_rnd_seed`): `W` walkers on one process are the
  chains of `W` groups of a grouped C run. Each walker owns its host SFMT stream; a time-based
  seed (`RndSeed < 0`) is resolved once for all walkers (the C group broadcast).
* **Draw order and count.** Nothing is added, removed or reordered: a walker is the existing
  serial run with seed offset `group_base + w`. Tests (`crates/mvmc-core/tests/multichain.rs`)
  compare, for every walker, the complete final SFMT state (624 words and position), the number
  of consumed words, the recorded Metropolis `(weight, draw)` sequence and the whole sampling/
  observable state (`Debug` bytes) against that serial run; `W = 1` equals the plain serial
  run, and results do not depend on the worker pool size.
* **Thread budget.** One rayon pool over walkers (`threads`, default `min(W, cores)`), each
  walker single-threaded, BLAS pinned to one thread. A walker owns all of its working state
  (tables, scratch, RNG), the `tenferro-decision-rs` workspace pattern; nothing is shared
  mutably.
* **Batched stages.** `pack_walker_tables` packs the Pfaffian/inverse tables of all walkers in
  the `[n, n, NQP, W]` `BatchedPlanes` layout of #422 (walker `w` in slot `w`, tested against the
  walkers' own tables): the staging format for the batched Pfaffian/inverse of #423. Lock-step
  recomputation of the tables across walkers inside the sampler (one batched call per
  recalculation) is not wired: it only pays with device-resident planes (below), and the
  batched engine of #423 (PR #430) was not merged when this was written.
* **Decision margins.** `trace::start_decisions`/`finish_decisions` record every Metropolis
  `(weight, draw)` observationally (no RNG, numerical or state effect); `DecisionSummary` reports
  proposals, accepted, the smallest margin `|w - u|` and the near-flip count (margin below the
  1e-10 relative weight bound of the #424 harness). On the Heisenberg-chain fixture
  (121 254 proposals per walker, 200 samples) the smallest margin was 1.5e-7 to 3.2e-7, i.e.
  above a 1e-10 weight perturbation by three orders of magnitude, so a backend meeting the
  `accel_validation` bounds cannot flip a decision on this input.
* **Not covered.** Walker-parallel optimization (SR) needs the cross-walker reductions of the C
  group runs (`NSplitSize`); the runner covers the fixed-parameter sampling and measurement
  loop.

#### Device round-trip floor (measured)

RTX 3060, driver 580.178.04, CUDA driver API 13.0, toolkit 12.9, tenferro 0.7.1, Linux x86_64;
median of 30 after 5 warm-ups, pageable host memory, each step synchronized
(historical: the former `cuda_gate_roundtrip_floor` test, removed in #643).

| bytes | upload ms | upload GB/s | add+sync ms | download ms | download GB/s | total ms |
|---|---|---|---|---|---|---|
| 8 | 0.0704 | 0.00 | 0.0504 | 0.0715 | 0.00 | 0.1923 |
| 8192 | 0.1337 | 0.06 | 0.0901 | 0.1304 | 0.06 | 0.3542 |
| 65536 | 0.1782 | 0.37 | 0.0899 | 0.1369 | 0.48 | 0.4050 |
| 524288 | 0.6806 | 0.77 | 0.1019 | 0.2372 | 2.21 | 1.0196 |
| 4194304 | 3.8744 | 1.08 | 0.1582 | 1.0606 | 3.95 | 5.0932 |
| 33554432 | 73.7077 | 0.46 | 4.1402 | 25.0268 | 1.34 | 102.8748 |
| 134217728 | 295.5751 | 0.45 | 19.1972 | 102.9005 | 1.30 | 417.6728 |

The floor of one host-device round trip is about 0.19 ms (about 0.05 ms for a launch plus
synchronize, 0.07 ms each way for the smallest transfers). Upload saturates at about 1 GB/s
(0.45 GB/s beyond 32 MB), download at about 4 GB/s.

#### Break-even walker count

A walker-batched Pfaffian/inverse stage pays only if its cost, per step, beats the CPU doing
the same `W` walkers on `C` cores. The comparison below uses the measured single-thread CPU time
of the batched Pfaffian (`pfapack 1T`) and the CUDA kernel/total times of the batched engine of
#423 (`benchmark/gpu_pfaffian/results/pfaffian_batched.md` of PR #430, f64, `NQP = 8`, the
same host), expressed as the number of CPU cores the device replaces (`1T time of W walkers /
device time`):

| n | W | cores replaced, kernel only (planes already on the device) | cores replaced, with upload and download |
|---|---|---|---|
| 16 | 8 | 5.5 | 1.4 |
| 16 | 64 | 13.8 | 2.9 |
| 32 | 8 | 9.4 | 3.5 |
| 32 | 64 | 14.7 | 3.7 |
| 32 | 512 | 23.3 | 1.7 |
| 64 | 64 | 19.0 | 2.6 |
| 128 | 64 | 9.4 | 2.1 |

Reading: with transfers in every step the device replaces at most about 4 cores and below
about `W = 8` it replaces less than one (the 0.19 ms round-trip floor dominates the 0.05 to
0.4 ms CPU time of a single walker), so it never beats a walker-per-core CPU run on a host with
more than 4 cores. With the planes built and consumed on the device (kernel only) it replaces 14
to 24 cores for `W >= 64` at `n >= 32`, so the break-even is about `W = 8` against a single
core, about `W = 16` against 8 cores and unreachable against this 36-core host (a 3.4x to 7x
win over the all-core `rayon` column only at `W >= 64`, `n = 32`, and 1.4x to 3.6x for
`n >= 64`). RTX 3060 FP64 is 1/64 of FP32; a data-center GPU shifts these ratios. Numbers are
single-run on a shared host.

CPU walker scaling on the same host (`multichain_scaling_report`, Heisenberg-chain fixture,
200 samples per walker, one thread per walker, median of 5; ignored test, metadata block in its
output): the host was heavily loaded by other jobs (load average 58 to 81 on 36 threads), so
these are upper bounds on the cost of the runner itself, not a property of it.

| W | wall ms | ms per walker-chain | efficiency T(1)/T(W) |
|---|---|---|---|
| 1 | 1788.5 | 1788.5 | 1.00 |
| 2 | 1897.3 | 948.7 | 0.94 |
| 4 | 2126.0 | 531.5 | 0.84 |
| 8 | 3197.6 | 399.7 | 0.56 |
| 16 | 5761.5 | 360.1 | 0.31 |
| 32 | 15427.9 | 482.1 | 0.12 |

### 10.8 Multi-walker optimization with C-compatible reductions (issue #435)

`mvmc_core::multichain::run_para_opt_multichain` extends the #425 runner from fixed-parameter
PhysCal to the whole optimization (ParaOpt, `NSROptItrStep` SR steps). C runs `W` independent
chains as the `W` ranks of an ungrouped run (`NSplitSize = 1`): walker `w` samples its own chain
(seed `RndSeed + w`), `HO`, `OO`, the energy and the weights are summed over all ranks with
`MPI_Allreduce(MPI_SUM)`, every rank solves the same SR system and applies the same update,
and `SROptO` stays rank-local. The Rust optimizer is already written against the `Reducer`
trait, so the multi-walker run is the unchanged optimizer with `ThreadReducer`, an in-process
reducer in which `W` walker threads stand in for the MPI communicator (sums, broadcasts, MAX of
the comm1 INFO, barrier, `rank`/`world_size`/`seed_offset`). No SR code is duplicated, and the
collective sequence, seeds and draw order are those of the MPI run; the SR assembly can run
through the SR stages of #421 (tenferro only since #775).

* **Reduction order.** `ThreadReducer` sums in rank order as a left fold,
  `((v0 + v1) + v2) + ...`, identical on every walker and independent of thread scheduling.
  `MPI_Allreduce` leaves the order to the MPI library, so Rust and C can differ by last-bit
  roundoff for `W > 2` (`W <= 2` is a single sum of two terms; observed agreement is within the
  1e-13 + 1e-12 relative bound of `tests/fixtures/mpi_matrix_179/README.md` in every cell).
* **Collective storage (#550).** Each rank deposits into a reusable contribution buffer. The
  last arrival reduces once in rank order, and each rank copies only the result. A second
  barrier prevents reuse until all readers finish. This replaces cloning and reducing all
  `W` contributions independently on every rank: a vector of length `N` now costs `O(W*N)`
  copying and arithmetic, instead of `O(W*W*N)`. The same protocol serves sums, broadcasts
  and integer MAX. Regression coverage varies arrival order, message length, root and numeric
  type across repeated generations, including empty messages and non-associative sums.
  Contribution copies use one lock per rank; result copies share a read lock, so neither
  large copy serializes on the communicator mutex. Reduction still runs once in the same
  rank order. The separate reusable result adds `O(N)` storage; the final barrier protects
  both the contribution slots and the result across generations.
* **Threads.** The collectives need all walkers running, so one OS thread per walker is used
  (not a pool smaller than `W`); everything inside a walker is single-threaded. The SR tenferro
  backend is a process-wide, mutex-guarded runtime (one runtime built once), so walkers
  serialize on it during an SR solve; no collective is issued while it is held.
* **Not covered.** Intra-group splitting (`NSplitSize > 1`: QP/sample split of one chain over
  several ranks) is not a walker; the `W = ranks / NSplitSize` groups of such a C run compute the
  same chains and operands (test below) to reduction-order roundoff. Output files are written by
  walker 0 only, as the output root of the MPI run.

Validation (`crates/mvmc-core/tests/multiwalker_sr_435.rs`, no MPI, C or Julia needed):

* every ungrouped C cell of the #179 matrix with 2 and 4 ranks and width 1 (models real, cmp,
  FSZ with `NQPFull` 1 and 2, OptTrans; solvers direct `NStore` 0 and 1 and SR-CG; including
  the uneven-work cells) is reproduced per walker: `Counter[0..6]`, every saved `EleIdx` and the
  full SFMT state exactly, the reduced `<HO>`, `<OO>`, `<O>` (walker 0) and the step energy
  within the bound above (OptTrans real-mode derivative slots excluded as in the MPI gate,
  #370);
* two walkers equal the two groups of the 4-rank, `NSplitSize = 2` C cells (chains with seeds 0
  and 1: group leaders' configurations and RNG states exactly, reduced operands within the bound);
* `W = 1` is byte-identical to the serial optimization (output files except wall-clock timing
  files, the whole final state and the RNG) over four steps and 40 samples for real, cmp, fsz2
  and ot;
* beyond step 1 (ill-conditioned SR, #358) a four-step 4-walker run is bitwise repeatable and
  all walkers agree on the reduced energy; solver trajectories are not forced onto C;
* the same checks hold with the SR assembly on the tenferro backend (sampling and the reduced
  operands do not depend on the solver at step 1; `W = 1` equals the serial tenferro run);
* `ThreadReducer` collectives follow the MPI contract (rank-ordered sum, broadcast from the
  root, MAX, seed offsets).

## 11. Batched Pfaffian and inverse (issue #423)

Status: the CPU backends of `crates/mvmc-gpu` are current. The CUDA engine, its gate and its
benchmark (11.3, the former 11.4 and 11.7) belonged to the legacy route removed in #643; the
kernel source `pfaffian_batched.cu` is now compiled only into the resident interval module.
Related to #417 and #420.

### 11.1 API and layout

`mvmc_gpu::pfaffian_inverse_batched(&Backend, planes, n, nqp, batch)` takes a column-major
`[n, n, NQP, B]` batch of skew-symmetric `f64` or `Complex64` planes (plane `p = q + NQP*b`,
`n` even) and returns `pf [NQP, B]`, `inv [n, n, NQP, B]` and a per-plane `PlaneStatus`
(`Ok`, `ZeroPivot { row }` with pfapack's 1-based `INFO`, `NonFinite`). `inv` is the true
`A^-1` (`utu2inv`); the production sampler's final sign flip stays with the caller. For a failed
plane the inverse is zero-filled and a zero-pivot plane reports `pf = 0`. There is no silent
fallback: an unavailable backend is a typed `Error`.

| backend | where | what |
| --- | --- | --- |
| `CpuPfapack` | `crates/mvmc-gpu` (main workspace, normal CI) | pfapack per plane (`dsktf2`/`zsktf2`, `utu2pfa`, `utu2inv`), one workspace; bit-identical to calling pfapack |
| `TenferroNative` | `crates/mvmc-gpu` | batched Parlett-Reid / LTL^T written with tenferro tensors only (11.5) |

`mvmc-gpu` has no CUDA dependency. The rayon variant, the tenferro `ExtensionOp` variant and the
external-engine hook (`BatchedEngine`, `Backend::Engine`) were removed in #775: they duplicated the
pfapack reference and had no consumer. `gpu/mvmc-gpu-cuda` uses `mvmc-gpu` only as the CPU reference of its
resident interval tests (the former `Engine(&CudaEngine)` backend was removed in #643).

### 11.2 CUDA kernel design

Same math as pfapack, ported thread-parallel: one block per plane (32 to 256 threads), the plane
in global memory, `O(n)` vectors in dynamic shared memory, `n <= 1024`.

1. LTL^T, `k0 = n-1 .. 1`: first-index argmax of `|A[0..kk, k0]|` (`|re|+|im|` for complex, as
   `izamax`; NaN loses except at index 0, as in the scalar `v > colmax` scan) by a block tree
   reduction; the row/column swap with the upper-triangle sign twiddles of `dsktf2` (all swapped
   elements are disjoint, one barrier between swap and negation); the skew rank-2 update
   `A_ij = (A_ij + x_i t1_j) - y_i t2_j` over the strict upper triangle with threads striding
   `i + kk*j`; then the column scaling. A zero column records `INFO` once (the first met,
   scanning from `n`) and skips the step, like pfapack's `continue`.
2. Pfaffian: sequential product of `A[i, i+1]` and the pivot sign by thread 0, finiteness test.
3. Inverse (`utu2inv`): one thread per column for the unit upper-triangular inverse (back
   substitution into a workspace plane) and for the skew-tridiagonal solve, the composed pivot
   permutation built once in shared memory, and the final `M^T C` product with both
   permutations folded into the index map (one thread per output element).

NVRTC runs with `--fmad=false`, so the rank-2 update keeps pfapack's operation order. The
matrix stays in global memory, not shared memory: a complex `n = 128` plane is 256 KB (real
128 KB), above the 99 KB opt-in shared limit of sm_86, so the working set is served by L1/L2.
A shared-memory variant for small `n` is a possible later optimisation, not needed for the
numbers below. Planes are processed in chunks of at most 3 GiB of device buffers (work copy,
workspace, output).

tenferro raw API notes (0.7.1): `with_raw`, `compile_nvrtc`, `launch`, `upload_bytes`,
`alloc_output` and `download_tensor` are sufficient (no `cudarc` needed). `raw::Module` is
`!Send`, so it cannot live in the `Send`-only `Session::resource` cache; the module is compiled
once per `with_session` scope (tens of milliseconds, the driver caches the PTX JIT), and the
`CudaEngine` convenience wrapper recompiles on every call. `alloc_output` memory is
uninitialised (the kernel writes every output element). A kernel that updates its input in
place needs `DeviceBytes` (`upload_bytes` + `KernelArg::workspace`) because a `TensorRef` is
read-only. There are no pinned or asynchronous transfers (rates in 11.4).

### 11.3 Accuracy

#### Finite complex pivots in the resident sampler (#1383)

On an RTX 3060 at `763e8205`, the 2×2 skew plane with upper entry
`z = (1+i) 2^1023` exposed two failures. The sampling refactor rejected the
first pivot because its IZAMAX score overflowed. The normal resident rebuild
and standalone `pfinv_c64` returned success and Pfaffian `z`, but Smith's
denominator overflowed and the inverse was zero. The true reciprocal is
`(1-i) 2^-1024`. With `1.5 z`, the overlap's Euclidean norm also overflows,
so a successful rebuild could store an infinite log overlap. C 1.5.0's
[`CalculateLogIP_fcmp`](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/mVMC/qp.c#L146-L163)
computes `clog(ip)` directly. With a single rank and one unit weight,
the real part agrees with `1023.5 log(2) + log(1.5)`, about 709.8416044.

The numerator can overflow independently. Set `H = 2^1023` and take a
4×4 skew matrix with upper entries `A01 = b = (1.5+0.75i) H`,
`A02 = a = (1.5+1.5i) H`, `A23 = 1` and all other upper entries zero.
Then `Pf = b` and `(A^-1)13 = a/b = 1.2+0.4i`. The pivot scores tie at
infinity. With the first pivot b, Smith's denominator is finite at
`1.875 H` but the real numerator reaches `2.25 H`. A denominator-only
guard left the sampling refactor with a NaN Pfaffian and an invalid plane.

The block reduction checks each input component and keeps the original
first-index tie rule for all scores, including infinity. FP64 division
halves the terms of the numerator and denominator only if a Smith sum
or difference overflows. For a norm that overflows despite finite
components, the sampler computes the log of the half-scaled overlap and
adds log(2). Initialization, proposal, refactor and commit use the same
log function. The projection order and ordinary arithmetic stay unchanged.
The tenferro 0.15.1 CUDA API exposes
[`TensorElementwise::div_read`](https://github.com/tensor4all/tenferro-rs/blob/v0.15.1/crates/tenferro-gpu/src/cuda/structural.rs#L4828)
for host calls on device tensors. It cannot divide register values inside an executing
CUDA block, so the kernels share `rc_div` in the existing tenferro raw
session.

Run the following from `gpu/mvmc-gpu-cuda` on one CUDA device.

```sh
cargo nextest run --locked --lib --run-ignored all --test-threads 1 \
  --no-fail-fast --retries 0 --success-output immediate \
  -E 'test(pfaffian::rebuild_tests::extreme::)'
```

The 2×2 regression checks each component against the analytic value with an
8ε relative bound and two minimum subnormal quanta, then checks the diagonal
residual of `A A^-1` against 16ε. The log check allows 4ε relative error
for the rounded norm, log and addition. Tests cover both inverse signs,
true NaN and infinity, zero pivots, cross-warp ties, and preservation of
the last valid walker when a commit fails. The 4×4 test covers both
branches of Smith division. It bounds the unit-scale inverse entry error
by 16ε and the residual `|(b/H) (A^-1)13 - a/H|` by 32ε to allow for
the additional complex multiply and subtraction.

The timing test `ordinary_complex_rebuild_traffic_and_latency` measures
one resident rebuild of 64 walkers with two projections per walker.
For a control on `763e8205`, copy only `pfaffian_rebuild_tests.rs` and
`pfaffian_extreme_tests.rs` into `gpu/mvmc-gpu-cuda/src` in a separate
checkout. Run the command above with the filter
`test(ordinary_complex_rebuild_traffic_and_latency)` in each checkout.
Each process discards a warm-up batch and takes the median of nine
batches of 100, 40 or 12 rebuilds for n = 16, 64 or 128. Synchronization
brackets each batch. Status downloads occur after the timed region.
The test requires zero host transfers and synchronizations inside the
enqueue loop.

On Linux x86_64 with an RTX 3060 (driver 580.196.07), rustc 1.99.1 and
tenferro 0.14.0, five processes per version ran in ABBA ABBA AB order.
A is `763e8205` and B includes the range checks. Times are medians in µs
per rebuild with the minimum and maximum process medians in parentheses.

| n | A | B | Change |
|---:|---:|---:|---:|
| 16 | 286.05 (286.02–286.11) | 285.73 (285.72–285.74) | −0.11% |
| 64 | 4088.28 (4067.63–4088.89) | 4074.88 (4054.17–4075.10) | −0.33% |
| 128 | 24031.10 (23909.96–24031.78) | 23997.80 (23965.85–23998.37) | −0.14% |

The medians differ by less than 0.4% on this shared host. Both versions
issued zero transfers and zero synchronizations in the enqueue loop.

#### Historical standalone CUDA gate

Historical (gate removed in #643): `gpu/mvmc-gpu-cuda/tests/pfaffian_gate.rs` (32 random planes per size, NQP = 8, B = 4; RTX 3060), GPU
against `CpuPfapack`. `observed/allowed` is the worst of the inverse and Pfaffian relative errors
divided by `16 * n * eps * cond_F(A)` (`cond_F = |A|_F |A^-1|_F` of that plane), the standard
forward-error scale of a backward-stable inverse. The kernel uses pfapack's pivot rule and, with
`--fmad=false`, its real operation order, so the factor `16` is generous.

| dtype | n | max inverse rel. err | max Pf rel. err | max cond_F | observed / allowed |
| --- | ---: | ---: | ---: | ---: | ---: |
| f64 | 2 / 4 | 0 / 0 | 0 / 0 | 2e0 / 1.9e2 | 0 |
| f64 | 6 | 1.8e-16 | 0 (bit-identical) | 2.2e2 | 1e-3 |
| f64 | 16 | 8.9e-16 | 0 | 2.1e3 | < 1e-3 |
| f64 | 32 | 1.8e-15 | 0 | 4.7e4 | < 1e-3 |
| f64 | 64 | 3.8e-15 | 0 | 1.4e4 | < 1e-3 |
| f64 | 128 | 7.7e-15 | 0 | 8.3e4 | < 1e-3 |
| c64 | 2 | 2.0e-16 | 0 | 2e0 | 1.4e-2 |
| c64 | 4 / 6 | 1.7e-15 / 9.6e-16 | 1.7e-15 / 1.0e-15 | 2.1e2 / 9.9e1 | 4e-3 |
| c64 | 16 | 1.1e-14 | 1.2e-14 | 6.9e2 | 1e-3 |
| c64 | 32 | 8.6e-15 | 7.4e-15 | 6.1e2 | < 1e-3 |
| c64 | 64 | 6.3e-14 | 6.6e-14 | 4.4e3 | < 1e-3 |
| c64 | 128 | 3.3e-13 | 3.3e-13 | 1.9e4 | < 1e-3 |

The real Pfaffian is bit-identical to pfapack at every size (same pivots, same update order);
the real inverse differs only by the order of the dot products in the triangular inverse and in
the final product. The complex results differ through the division convention (pfapack uses
Julia's division, the kernel Smith's algorithm) and complex multiply association; they still
sit more than two orders of magnitude below the conditioning scale. Independent invariants of
the GPU result (not relative to the CPU result): `max|A A^-1 - I|`, the relative skew defect of
`A^-1` and `Pf^2 = det A` (dense LU on the CPU, sign included) are each below the same
`16 n eps cond` scale (`4x` for `Pf^2`). Zero-pivot planes (all zero; a zero row/column) report
`ZeroPivot`, a NaN plane a non-`Ok` status, neighbouring planes are unaffected, and CPU and GPU
statuses agree exactly. The tensor-native and `ExtensionOp` backends also agree with the kernel
(`1e-12` Pfaffian, `1e-11` inverse, `n = 16`).

Normal CI (no GPU) covers: CPU batched and `ExtensionOp` bit-identical to pfapack (real and
complex, `n = 2..32`); `Pf^2 = det`, `A A^-1 = I` and skew structure of every CPU backend; the
tensor-native backend against pfapack (real Pfaffian bit-identical, inverse relative error
`7e-18..1.4e-15`, complex `2e-16..6e-15`); statuses; shape errors.

### 11.5 tenferro-native CPU reference and its gaps

`TenferroNative` shows what a device-portable tenferro formulation looks like: all state in
tensors with the plane axis trailing, no per-plane host loop, one session per call. It uses
pfapack's pivot rule and the Fortran DSKR2 and ZSKR2 update order and
replaces the sequential kernels by whole-batch operations: the pivot search by `reduce_max` +
`compare` + `select` + `reduce_min`, the batch-varying row/column swap by one-hot `select`
masks and `reduce_sum`, the skew rank-2 update by broadcast elementwise operations with the
block re-skewed through `U = triu(1)` and `U - Uᵀ` (#1159), the unit upper-triangular inverse by
a single batched `triangular_solve_with` using `Uplo::Upper` and `Diag::Unit` (#914),
the skew-tridiagonal solve by row recurrences over `[1, n, P]` slices, and the final
pivot permutations by plane-indexed `gather` or batched one-hot `dot_general`.

Stability (issue #466). The first version expanded the unit upper-triangular inverse as
`(I+N)^-1 = prod_j (I + (-N)^(2^j))` (repeated squaring of the multiplier matrix). That is exact
in exact arithmetic but numerically unstable: the entries of the powers of `N` grow exponentially
with `n` and the factors cancel, so the identity residual `max|A A^-1 - I|` of random skew
planes grew from 3e-14 (n = 32) through 4e-12 (c64, n = 64) to 1e-8 (c64) / 1e-9 (f64) at
n = 128 while pfapack stayed at 3e-14 (the c64 n = 128 difference to pfapack, 1.2e-7, exceeded
`16 n eps cond` = 2.3e-9). The cause was neither the pivot rule (the factor and the Pfaffian
agree with pfapack to 1e-14) nor the bound or the condition estimate (`cond ~ 1e3`). Back
substitution has the stability of `dtrtri`: n = 128 now gives residual 1e-14..3e-14 and
difference to pfapack 4e-15..2e-14, in both dtypes; the `16 n eps cond` bound is unchanged and
`native_inverse_is_stable_at_large_n_real_and_complex` also bounds the residual.

**Shared superdiagonal (#1359).** The CPU reference now calls tenferro
0.14's `extract_diagonal_read` on the shifted upper factor once. The
Pfaffian multiplies every other entry in order. The inverse reuses the
same entries as forward denominators and their negatives in the recurrence.
This saves `n - 1 + n/2` session calls per batch. The timings are comparable
on the shared host. The resident CUDA kernels are unchanged.

For `7a24056e` and `79eb43f6`, use the #914 inputs and complete API calls
described below with `test-fast`, rustc 1.99.1 and serial tenferro CPU 0.14
on witch (Linux x86_64, Xeon E5-2699 v3, CPU 13). Time with `Instant` after
one warmup. Average 50, 8 and 3 calls for orders 2, 16 and 64 respectively.
The table gives the median milliseconds per call over five processes per
revision (ABBA, ABBA, AB). Collect session counts separately.

| n | P | dtype | operations before → after | ms before → after |
| --- | --- | --- | --- | --- |
| 2 | 8 | f64 | 127 → 125 | 0.765 → 0.765 |
| 2 | 8 | c64 | 133 → 131 | 0.846 → 0.840 |
| 16 | 8 | f64 | 1457 → 1434 | 8.677 → 8.671 |
| 16 | 8 | c64 | 1547 → 1524 | 9.916 → 9.925 |
| 64 | 2 | f64 | 6017 → 5922 | 41.093 → 41.211 |
| 64 | 2 | c64 | 6395 → 6300 | 54.088 → 53.908 |

For #914 we measured complete `Backend::TenferroNative` calls before
(`0fdaa5c1`) and after switching to the batched triangular solve.
Use `testkit::random_planes(n, P, 11 + n as u64)` and call
`pfaffian_inverse_batched` with NQP 1 and batch P. The table shows the
median of three alternating runs in milliseconds of calling-thread CPU
time (one warmup and 8, 3 or 1 timed calls for n = 16, 64 or 128,
respectively). We used Linux x86_64, Xeon E5-2699 v3, rustc 1.99.1,
`test-fast` and tenferro 0.13.0's serial faer provider on a shared host.
`MVMC_GPU_NATIVE_OPCOUNT=1` counts calls to the session separately.
The resident CUDA sampler does not use this reference backend.

| n | P | dtype | operations before → after | ms before → after |
| --- | --- | --- | --- | --- |
| 16 | 8 | f64 | 1744 → 1616 | 21.69 → 20.36 |
| 16 | 8 | c64 | 1834 → 1706 | 24.54 → 23.24 |
| 64 | 2 | f64 | 7264 → 6704 | 106.08 → 101.98 |
| 64 | 2 | c64 | 7642 → 7082 | 141.51 → 140.74 |
| 128 | 2 | f64 | 14624 → 13488 | 431.36 → 424.10 |
| 128 | 2 | c64 | 15386 → 14250 | 642.20 → 618.30 |

The final symmetric permutation originally took six session operations with
indexed gathers and eight with dense one-hot products (#918). After #1419
these take five and four session operations respectively. Two gathers cost
O(n² P) and reuse the same `[2,n,P]` source-index and plane pairs. They
require the CPU `dtype-i64` feature even for i32 inputs because tenferro
0.13 normalizes indices to i64. The general gather kernel costs more per
element than a small matrix product. The reference selects gathers from
n = 512 for real planes and n = 256 for complex planes, based on these
measurements. Both routes use public tenferro operations.

The table isolates the permutation, including construction of the index
pairs or dense matrix. It uses the #914 host and CPU timing protocol with
two planes and `idx[i,k] = (i + k + 3) % n`. Each method ran once to warm
up, then the indicated number of times. The reported time is the median
of three runs, in milliseconds per permutation of both planes. The crossover
can vary with the host and load.

| n | repetitions | f64 dense | f64 gather | c64 dense | c64 gather |
| --- | --- | --- | --- | --- | --- |
| 64 | 100 | 0.31 | 0.99 | 0.66 | 0.99 |
| 128 | 40 | 1.40 | 3.75 | 4.47 | 3.73 |
| 256 | 12 | 10.00 | 14.39 | 31.12 | 14.78 |
| 384 | 5 | 31.40 | 30.08 | 102.89 | 32.59 |
| 512 | 3 | 77.45 | 57.21 | 240.88 | 55.59 |
| 768 | 1 | 262.30 | 125.41 | 819.74 | 129.97 |

The relative order varied across repetitions at c64 n = 128 and f64
n = 384. The thresholds use the next measured sizes where all three
runs favored gathers.

We also checked full `Backend::TenferroNative` calls at each threshold with
two random planes, seed `11 + n`, and the existing #466 bounds. The largest
identity residuals were 8.76e-14 (c64, 256) and 1.77e-13 (f64, 512).
The corresponding full session counts were 28,584 and 54,190.

Historical cost before #914 was about 100 session operations per elimination step
(137 / 568 / 1631 / 2482 operations for
`n = 2 / 6 / 16 / 24`; `MVMC_GPU_NATIVE_OPCOUNT=1` prints the count); 10 to 15 us per operation
when the tensors are tiny (`n = 16`, 8 planes: 17 to 21 ms) and about 1 ns per element-operation
when they are large, so it is 20 to 400x slower than the pfapack loop (rows `-`: not run) and
only a semantic reference. `TENFERRO_PROFILE_EAGER_OP_AGG` instruments only `tenferro-ad` eager
tensors, not session operations (`TENFERRO_PROFILE_CPU_SESSION` exists for whole-session
sections), so the counts are our own. The `ExtensionOp` backend pays about 8 ms per call for the
runtime build and graph compile plus one input and one output copy, then runs pfapack at full
speed: 1.2 to 2.6x of the pfapack loop for 512 to 4096 planes. It is the route that keeps the
fast kernel inside a tenferro session.

Gaps found while writing both (candidates for upstream requests, none filed here):

* no argmax / first-index-of-max operation; worked around with four operations
  (tensor4all/tenferro-rs#1976);
* no in-place row/column swap with batch-varying indices (StableHLO `gather` here
  has no operand batching dims); worked around with one-hot masks, `select` and `reduce_sum`, an
  `O(n^2 P)` pass per step instead of `O(n P)` (tensor4all/tenferro-rs#2008);
* `Tensor` is not `Clone` (only a deep `duplicate`), so reusing an intermediate in two places
  is awkward; a cheap shared handle would avoid it;
* #1159 resolves the triangle axis question. Tenferro 0.14 specifies the first two
  axes for `triu`. The trailing plane axis is preserved for real and complex tensors.
  A single `dynamic_update_slice` uses the same starts on every plane, so it
  handles the fixed side of each swap. The other side still needs a per-plane mask.
* `GraphCompiler::compile_with_input_specs` takes one output, so a multi-output extension op
  with a runtime-bound input cannot be compiled once and re-run (the plane tensor is attached as
  a concrete leaf: one input copy and a compile per call);
* `|re| + |im|` (`izamax`) needs complex-to-real `cast`; it projects the real part as needed,
  but there is no documented `real`/`imag` operation;
* `define_extension_runtime!` needs a runtime built with `runtime_engine_registration_with_id`
  plus `install_extension_module`; the required wiring is not documented next to the macro;
* CUDA: no pinned or asynchronous host transfers (0.5 to 0.8 GB/s measured), `Module` is
  `!Send` and so cannot be cached in `Session::resource`, and `raw` has no way to opt in to more
  than 48 KB of dynamic shared memory (`cuFuncSetAttribute`).

#### Tenferro slice updates (#1159)

The concrete CPU tensor API in tenferro 0.14 accepts `dynamic_update_slice`
with a rank-one i64 start vector. The existing `dtype-i64` feature suffices.
Fixed swap destinations, the re-skewed block, multipliers and final index
rows use these updates. The triangular solve gets its batched identity from
`embed_diagonal_read`. No matrix-sized boolean masks are built on the host.
The per-plane zero-pivot `select` still skips the entire elimination step
for a zero column, including any temporary results of division by zero.
The production colmat dispatch and resident CUDA transfers are unchanged.

We compared `a742edc6` with these changes using the #914 protocol above,
tenferro 0.14.0 and CPU affinity fixed to one logical CPU. Session counts
come from separate runs. Shared-host load varied substantially, so use the
timings as a check for regressions only.

| n | P | dtype | operations before → after | ms before → after |
| --- | --- | --- | --- | --- |
| 16 | 8 | f64 | 1616 → 1457 | 10.29 → 8.78 |
| 16 | 8 | c64 | 1706 → 1547 | 11.53 → 10.26 |
| 64 | 2 | f64 | 6704 → 6017 | 54.42 → 42.14 |
| 64 | 2 | c64 | 7082 → 6395 | 69.18 → 55.11 |
| 128 | 2 | f64 | 13488 → 12097 | 215.01 → 167.31 |
| 128 | 2 | c64 | 14250 → 12859 | 408.18 → 293.10 |

#### Broadcast read views on the CPU reference (#1419)

In tenferro 0.15.1, explicit `broadcast_in_dim` on `CpuEngine` copies into
an owned output. Binary arithmetic, `compare` and `where_select` already
align trailing axes through zero-stride read views. Each `[P]` operand
therefore works across all rows and columns. In the rank-2 update a
`[k, 1, P]` column times a `[k, P]` row produces the required outer product.
`Tensor::try_reshape_in_place` changes singleton axes on compact host
results. The update still evaluates `(A + x t1) - y t2` in that order.
The single-plane regression checks both the Pfaffian and an inverse entry
on a 4×4 input where grouping the two products first loses the real part.

For the dense permutation path each complete batch used `23n - 5` explicit
broadcasts and `14n - 14` session reshapes. Only one explicit broadcast
remains to initialize the per-plane permutation. The gather path also
expands the plane indices for concatenation. The measured session count
decreases by `37n - 20` on every dense case below. It counts calls through
`Ops::s`, excluding host constructors and metadata changes.

We used serial tenferro 0.15.0 on a shared Linux x86_64 Xeon E5-2699 v3
with rustc 1.99.1. A is `646d75b7` with the same benchmark example copied
in and B includes #1419. Use the #914 inputs and run ABBA three times per
case. Each process warms up once, then averages 50, 8, 3 or 1 complete
calls for n = 2, 16, 64 or 128 respectively. The table gives medians over
six processes per version. Peak RSS covers the entire process, including
the warmup. It rose slightly on the smallest cases. The f64 timings at
n = 16 overlap (8.03–8.34 and 7.89–8.20 ms). The resident CUDA sampler
does not call this CPU backend.

| n | P | dtype | session calls A → B | ms/call A → B | peak KiB A → B |
| --- | --- | --- | --- | --- | --- |
| 2 | 8 | f64 | 125 → 71 | 0.741 → 0.676 | 12240 → 12816 |
| 2 | 8 | c64 | 126 → 72 | 0.829 → 0.731 | 13084 → 13368 |
| 16 | 8 | f64 | 1422 → 850 | 8.141 → 7.994 | 14882 → 14938 |
| 16 | 8 | c64 | 1437 → 865 | 9.405 → 8.820 | 15586 → 15328 |
| 64 | 2 | f64 | 5862 → 3514 | 38.907 → 36.238 | 20236 → 19872 |
| 64 | 2 | c64 | 5925 → 3577 | 51.491 → 46.568 | 19008 → 18434 |
| 128 | 2 | f64 | 11782 → 7066 | 133.567 → 117.070 | 55674 → 53712 |
| 128 | 2 | c64 | 11909 → 7193 | 212.489 → 181.357 | 33260 → 30216 |

For each version, run the example with arguments `dtype n P calls` and
collect the session count separately.

```sh
cargo build --locked -p mvmc-gpu --profile test-fast --example tenferro_native_bench
bench=target/test-fast/examples/tenferro_native_bench
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/usr/bin/time -f %M taskset -c 8 "$bench" c64 128 2 1
MVMC_GPU_NATIVE_OPCOUNT=1 taskset -c 8 "$bench" c64 128 2 1
```

### 11.6 Validation harness (#424) and the invM convention

Until #775, `mvmc_gpu::stages::BatchedStages` implemented `PfaffianStages` on every batched
backend and `crates/mvmc-gpu/tests/accel_harness.rs` ran the teacher-forced replay with the flip
detector on the CPU variants (0 flips, 0 defects, Pfaffian bit-identical for pfapack/`ExtensionOp`,
inverse max abs 5.7e-14 for tensor-native, minimum decision margin 5.1e-3). #775 removed the
adapter and that harness with the duplicate backends; the remaining `TenferroNative` is checked
against `CpuPfapack` directly (`crates/mvmc-gpu/tests/tenferro_native.rs`, `cpu_backends.rs`).

Sign convention: the harness oracle returns the true inverse `X^-1` (`X * inv = I`), and so does
`pfaffian_inverse_batched` (`utu2inv` output, no flip), so the mapping to the harness is the
identity (the former `inv_convention_matches_the_oracle` checked it bitwise against the PfaPack
stage). mVMC's
`invM` is the negative: `calc_m_all_real` / C `CalculateMAll` end with
`M_DSCAL(&nsq, &minus_one, invM, &one)`, hence `invM = -inv` while `pf` is unchanged.
A production integration must apply that flip when storing into the sampler tables.

## 12. SR pathfinder through tenferro (issue #421)

Status: implemented; the only production SR since #775 (`MVMC_RS_SR_BACKEND` was removed and
the C-order SR moved to `crates/mvmc-core/tests/support/c_order_sr.rs` as a test reference). This also starts the stage-level backend trait of section 5.2.

### 12.1 What exists

* `crates/mvmc-core/src/sr/backend.rs`: trait `SrStages` (formerly `SrBackend`, section 14) with the stages `gram_real`,
  `gram_complex`, `assemble_s_g`, `cholesky_solve`, `cg_local_product`. `COrderSr` was the former
  inline code moved behind the trait without changing an operation (until #775 its outputs
  were byte-identical, checked by the full fixture suite; it is now a test reference). `TenferroSr` uses tenferro eager ops:
  `dot_general` (Gram, CG, outer product), elementwise `sub`/`mul` (S and g assembly),
  `cholesky` plus two `triangular_solve` (solve) on the tenferro CPU runtime. (The device
  placement and its CUDA gate were removed in #643.)
* Hook points: `finalize_oo_store[_real]` (Gram), `sr.rs` (S/g and solve, real and complex
  layouts), `sr_cg.rs` (`SampledSrOperator`: one backend handle and one operand version per
  solve). The MPI reduction, the sequential dots and the mean/diagonal corrections of the CG
  product stay on the host in C order.
* tenferro lessons applied: faer provider only (`cpu-blas` breaks CPU linalg; `autodiff` is
  required for `EagerTensorLinalgExt`); one process-wide runtime built on first use and one
  handle per SR solve; the constant CG operand (`[O_r | O_i]`) is cached under an explicit
  version counter (`TenferroStats::cg_uploads`); host tensors are never created for device
  runs (scalars are uploaded as constant vectors, which CUDA requires); results are explicit
  errors, never a silent C-order fallback.
* Not used: `ConcreteEinsumPlan` + `execute_into`. All contractions are single binary
  `dot_general` calls, whose plan is built inside the eager runtime; a plan adds nothing for
  one-shot shapes and the per-call cost is dominated by tensor upload (below).

### 12.2 Complex Gram sample order (`observables.rs`, formerly `sr_store_gram_julia`)

The authoritative complex finalizer sums every Gram entry sequentially over samples. A general
GEMM may reassociate the sample sum and change both the rounding and the sign of exact zeros,
which changes the direct SR input even for an identical RNG trajectory. Decision: the default
path keeps the sequential order (`c_order_gram_complex`); the tenferro path uses blocked GEMM
order and is validated per entry by `2 gamma_{samples+3} sum |O_is||O_js|`, i.e. only the
reassociation error is allowed. The real Gram already follows C/Julia (`dsyrk`, upper triangle
mirrored); the tenferro real Gram mirrors the upper triangle the same way.

### 12.3 Equivalence and measurements

Tolerances and derivations are in `docs/NUMERICAL_COMPARISONS.md` (row "tenferro SR backend vs
C order"). Measured: Gram, solve and CG product differ from C order by 1e-15..1.5e-13 relative;
S and g assembly agree exactly. CG runs amplify any rounding (one-ulp sample noise moves the
C-order solution by 1e-4..7e-4 at `max_iterations = n`), so step-by-step CG trajectories are not
compared; the test bounds the backend difference by that measured spread.

CPU (release, 1 thread, `cargo run --release -p mvmc-core --example sr_backend_bench`, median of
7, ms, C order / tenferro cpu-faer):

| NPara | samples | Gram | S,g assembly | Cholesky solve | CG matvec |
|---:|---:|---|---|---|---|
| 388 | 300 | 2.18 / 8.72 | 0.69 / 12.02 | 2.14 / 6.01 | 0.113 / 0.238 |
| 1000 | 2000 | 82.95 / 210.66 | 3.82 / 40.68 | 13.89 / 29.27 | 2.300 / 2.353 |
| 3000 | 300 | 116.94 / 408.40 | 139.69 / 512.10 | 288.80 / 566.83 | 0.539 / 0.819 |
| 3000 | 6000 | 1402.24 / 5334.11 | 138.81 / 520.99 | 290.69 / 575.61 | 25.661 / 28.631 |

On one CPU thread the tenferro path is 1.1-4x slower than OpenBLAS/LAPACK: faer GEMM instead of
SYRK (half the flops), and every stage pays eager tensor upload and download (about 1.5 ms per
388x388 tensor, against 0.2 ms for the elementwise op itself). It is a feasibility path, not a CPU
speed-up; the benefit is the device run below. `TENFERRO_PROFILE_EAGER_OP_AGG=1` only reports
`nary_op` sections, so the per-op costs above were measured directly.

The table above predates tenferro 0.13 and the direct-API stages. Since issue #753 the stages run
tenferro's direct (non-AD) API on borrowed views with one engine borrow per stage, with no eager
upload or download, the CG product uses the vector-first contraction and the assembly is the
C-order single pass; the current single-thread measurements (CG matvec 1.04-1.27x C order,
assembly at C order) are in
[`benchmark/tenferro_sr_direct/README.md`](../../benchmark/tenferro_sr_direct/README.md).

Historical CUDA measurement of the removed device placement (2x RTX 3060, FP64 at 1/64 of FP32 rate, driver 580.178.04, CUDA 13.0 driver API, NVRTC
12.9, cuBLAS 12.9.2, cuSOLVER 11.7.5, tenferro 0.7.1; `scripts/run_cuda_gate.sh docker`, median of
3 after 1 warm-up, host-to-host ms per stage including upload, synchronized compute and
download; the machine has 36 CPU threads that the C-order and tenferro-CPU columns may use):

| NPara | samples | Gram C / CUDA | Cholesky solve C / CUDA | CG matvec C / CUDA (operand upload once) |
|---:|---:|---|---|---|
| 388 | 300 | 7.41 / 2.99 | 2.81 / 30.94 | 0.10 / 0.98 (0.52) |
| 1000 | 2000 | 128.2 / 82.6 | 28.2 / 14.8 | 3.32 / 0.59 (64.6) |
| 3000 | 300 | 241.0 / 363.3 | 614.9 / 439.9 | 0.66 / 0.78 (11.5) |
| 3000 | 6000 | 3024.6 / 1246.5 | 370.4 / 339.3 | 28.4 / 1.31 (467) |

All CUDA stages agree with C order to <= 6.5e-15 relative (bounds 1e-8..1e-15, all "ok"). The
CUDA gain appears for the large-sample Gram and the cached CG matvec; solve is at parity at
`NPara` 3000, and S/g assembly is transfer-bound (4 uploads of `n^2` doubles), which is why the
next step is device residency of `OO`/`S` across stages rather than faster single stages.

## 13. Device-resident lock-step multi-walker sampler (issue #434)

Removed in #643 together with the CPU-side lock-step driver (`device_sampler`) and the
`MVMC_RS_SAMPLER_BACKEND` selector. The historical measurements remain in
`benchmark/gpu_device_sampler/results/`.

## 14. Unified stage backend (issue #437)

Status: implemented. The two overlapping traits of #421 (`SrBackend`) and #424
(`AcceleratedStages`) are replaced by one layering, so the validation harness drives the same
objects that production selects ("validated means deployed").

### 14.1 Layering

* Stage traits, each with host-slice inputs and outputs and `StageError::Unsupported` for a
  stage a backend cannot run (never a CPU fallback):
  * `mvmc_core::sr::backend::SrStages`: Gram, S/g assembly, Cholesky solve, CG product and the
    composite `sr_s_g` stage of the harness;
  * `mvmc_core::stage_backend::PfaffianStages`: batched Pfaffian and inverse
    (`pfaffian_inverse_batch` over `planes` planes with a per-plane `PlaneOutcome`, plus a
    single-plane convenience).
* `mvmc_core::stage_backend::StageBackend<'a>`: the single backend object composing one
  implementation per stage trait (`sr()`, `pfaffian()`, `label()`, `provider()`). Mixed
  backends are expressed by composition (`with_pfaffian`).
* Selection: since #775 there is one production backend. `acquire()` returns a handle to the
  process-wide shared tenferro instance (built once); `StageBackendKind` (C-order CPU or
  tenferro CPU), `MVMC_RS_SR_BACKEND` and the `c-order` measurement values were removed. The
  CUDA kind was removed in #643.
* Harness: `accel_validation::{replay, repeatability, bench_stages}` take a `StageBackend`; the
  oracle is `accel_validation::reference_backend()` (PfaPack Pfaffian stage, C-order
  measurement) and `reference_sr_s_g` for S and g.

### 14.2 Where things went

| before | after |
| --- | --- |
| `SrBackend` (#421) | `SrStages` (+ `provider`, `stats`, `sr_s_g`) |
| `SrBackendKind`, `acquire`, `set_sr_backend_override` | `stage_backend::acquire` (`StageBackendKind` and the override removed in #775) |
| `AcceleratedStages::{pfaffian_inverse, sr_s_g}` | `PfaffianStages::pfaffian_inverse[_batch]`, `SrStages::sr_s_g` |
| `CpuOracle` | `accel_validation::reference_backend()` (`TenferroPfaffian`, `COrderMeasurement`); SR: `accel_validation::reference_sr_s_g` (#775) |
| `TenferroCpuStages`, `gpu::stages::EagerStages` | `TenferroSr` (host or device placement) |
| `BatchedStages` (`impl AcceleratedStages`) | removed in #775 (no consumer) |

### 14.3 Adding a stage

Define a stage trait next to its data types (`Unsupported` default), add one slot and one
accessor to `StageBackend`, implement the oracle in `accel_validation::reference_backend` first, and extend
the harness replay to compare it; the production SR path is the model
(`stage_backend::acquire`).

### 14.4 Measurement stage A through the stage backend (issue #422)

`measurement_batch::stage_a_pfaffian` routes the table construction of the batched measurement
(stage A of #428) through `PfaffianStages::pfaffian_inverse_batch`: the real, non-FSZ stage A
assembles the planes of a whole batch in the batched layout `[n, n, NQP * B]` (the formula of
`assemble_inv_m_real`, `X[msj, msi] = -S[rsi, rsj]`), makes one backend call, and stores mVMC's
`invM = -X^-1` with `pf` unchanged (the stage returns the true inverse `X^-1`; the sign flip is
`calc_m_all_child_real`'s `M_DSCAL(.., -1, ..)`). A failing plane (zero pivot, non-finite
Pfaffian, all-zero plane, out-of-range site) fails its whole sample like `calc_m_all_real`.

* Selection: none since #785. Real, non-FSZ stage A always uses the stage; complex and FSZ
  samples use the C-order `calc_m_all_*` per sample. (Before #785,
  `MVMC_RS_MEASURE_PF_BACKEND=calc-m-all|tenferro` chose it, default `calc-m-all`.)
* Validation: the stage is the same PfaPack sequence and is byte-identical to
  the default for batch sizes 1, 3 and all samples (optimization with DH/Gutzwiller/Jastrow and
  PhysCal with Green and Lanczos; `measurement_batch_422.rs`); the table values equal
  `calc_m_all_real` (unit test).
* Not done: complex/FSZ Pfaffian stages, performance tuning of the batched call (correctness
  first).

### 14.5 Measurement stage B through the stage backend (issue #518)

`measurement_backend::TenferroMeasurement` implements
[`MeasurementStages`](crate::stage_backend::MeasurementStages) (the #519 seam) with tenferro
eager ops on one CPU `EagerRuntime` (the CUDA placement was removed in #643).

* Formulation: the local energy keeps the C `CalHamiltonian1` fast path — the diagonal terms
  and the per-term projection ratios stay host scalar code — and evaluates the per-term `new_ip`
  ratio for every transfer term at once as batched `dot_general` products over the electron-slot
  axis (the "ratio table"). The Slater derivative (`ReturnSlaterElmDiff`) re-associates the
  per-QP scatter and QP fold into per-translation-sector reductions
  `A[block,msi,msj] = sum_qp weight*pf*sp*inv_qp[msi,msj]` (one `dot_general` per sector) plus
  the unchanged host orbital scatter and `* reciprocal(ip)` normalization.
* Supported class: real, non-FSZ, no RBM, no two-body Green terms (PairHop/Exchange/InterAll)
  and the real `CalH1` fast path available. Complex/FSZ/RBM/two-body inputs are a hard
  `StageError::Unsupported`; the runner refuses a non-C-order stage-B consumer in complex/FSZ
  mode instead of falling back (never a silent CPU result).
* Validation: `crates/mvmc-core/tests/measurement_tenferro_518.rs` compares the tenferro CPU
  stage against `COrderMeasurement` on a real L=16 Hubbard sample: the local energy matches to
  6.8e-16 relative deviation and the 128-component Slater derivative to 8.9e-16 absolute
  deviation against the bound `abs 1e-13 / rel 1e-13`, plus an end-to-end two-step optimization
  against the C-order consumer (bound `abs 1e-11 / rel 1e-8`).
* Not done: RBM/two-body Green terms and complex/FSZ stage B.

## 15. Legacy C-order GPU stage route (issues #447, #452, #475, #517, #518, #519)

The device-resident SR pipeline, the CUDA production sampler, the device-resident
measurement and the A100 evaluation milestones of these issues ran the C-order/SFMT
`StageBackend` route (`MVMC_RS_*_BACKEND=cuda`). That route was unmaintained after #640 and
was removed in #643; the resident Opt/PhysCal runners under the Julia GPU contract replace
it. The recorded measurements remain in the dated `benchmark/*/results/` directories.

## 9. Japanese summary / 日本語要約

目的: mvmc-rs のテンソル形状の演算を、将来 GPU へ移せるように tenferro-rs 経由で表現するための
設計と棚卸し (issue #417)。コード変更はなく、C 順序の CPU 実装が引き続き数値・RNG の基準です。

* 棚卸し (Hubbard 鎖 L=16/32/64、1 スレッド、リリース版 CLI): 実行時間の大半は
  Pfaffian/逆行列 (測定側 `CalculateMAll` が 43-45 %、サンプラ側の再計算が約 16 %)、
  サンプラの rank-1 更新と比 (16-30 %)、局所エネルギー + Slater 微分 (6-10 %)。SR の S 行列・力・
  Cholesky は 0.2-0.3 % (O ベクトル保存と Gram 積を含めても 0.6-1.5 %) に過ぎず、`NPara` が
  数千以上で初めて支配的になります。
* tenferro-rs 0.7.1: バッチ付き `dot_general`/einsum、F64/C64、`cholesky`/`solve`、CUDA
  (cuBLAS/cuSOLVER/cuTENSOR)、明示的な upload/download があり、SR/CG は載せられます。
  一方、歪対称行列の LTL^T 分解・Pfaffian が無く、加算順序や決定性の保証が文書化されておらず、
  非同期転送もありません。これらを上流への機能要望として整理しました (4.7)。
* 設計: 粗い粒度 (ステージ単位) の backend trait。CPU の C 順序実装は変更せず基準として残し、
  加速実装は追加の実装として tolerance で検証します。データ配置は列優先で、バッチ次元は末尾
  (`[n,n,NQP,B]`)。複数チェーン (walker) は C の seed 規約 `RndSeed + group1` に従い、各 walker が
  ホスト側に独自の SFMT 状態を持ち、1 ステップにつきデバイスとの同期は 1 回です。1 本のチェーンだけでは
  GPU は CPU 1 コアより遅く、数百 walker 規模で初めて有利になります。
* 検証: NUMERICAL_COMPARISONS.md の絶対/相対許容誤差、教師強制リプレイ、採択判定の margin
  (`|w - draw|`) 記録、最初の乖離の特定。RNG の初期化・消費順序・回数は backend に依存せず厳密に維持します。
* ロードマップ: (1) SR/CG の pathfinder、(2) バッチ Pfaffian/逆行列、(3) walker バッチ、
  (4) 局所エネルギーのテーブル化、(5) マルチデバイス。ベンチマーク規模での Amdahl 上限は、
  Pfaffian 段階で約 2 倍、サンプラ込みで 4-9 倍、測定込みで 8-19 倍 (転送・起動コスト前)。
* 追記 (2026-10-11, #475/#485): A100 80GB で `#450` suite の `--full` を完走し、**270 PASS /
  0 FAIL / 0 ERROR** (数値は全ファミリ正しい; `sampler_resident_inverse` の #465 も A100 では PASS)。
  64 コア基準では sampler は依然負けますが、原因は転送 (カーネルの 1.1-9.3 倍) とホスト側 RNG 仕事・
  1 ラウンド 31-70 us の固定費で、**カーネル単体は全 64 コアより 3-5 倍速い**。CPU 基準を
  **1 スレッドと 4 スレッド** (`MVMC_BENCH_CPU_CORES`) に限定した上で、**変分最適化 (SR) と
  PhysCal を可能な限り GPU 上で実行する**方針へ。#434 (サンプラ: デバイス側 projection、カーネル調整、
  CUDA Graph/persistent kernel、state-machine walker) と #426 (バッチ局所エネルギー、デバイス
  Slater 微分、デバイス O store) を再開し、測定 (`CalculateMAll`/`LocEnergyCal`/`CalculateGreenFunc`)
  と SR (`StochasticOpt`) の常駐化まで拡張します。C 順序 CPU を基準に #424 harness で検証します (16 節)。
* 追記 (2026-10-12, #517 milestone 3, 16.10 節): 本番デバイスサンプラのホップ単価を計測し、
  (1) `k_accept` (rank-2 逆行列更新) を分割不要の行ループ (除算なし・完全合体アクセス、512 スレッド)
  に書き換えて **2.8 倍** (n=448: 219 us → 78 us/採択)、(2) 再計算カーネル `pfinv_f64` に
  1024 スレッドの wide 版を追加 (**1.26 倍**、8 プレーンのみのため 8 SM しか使えない場合)、
  (3) 本番 walker のスピンを 200 us に延長して park/unpark を削減。Opt L=448 の `VMCMakeSample`
  は 14.61 s → **7.88 s** (1.85 倍)、`All` 16.88 → 10.06 s。PhysCal L=448 は 23.52 → 12.70 s、
  37.57 → 26.37 s。4 スレッド CPU 比 **3.94 倍 / 2.71 倍**。出力は同一測定 backend 上で
  c-order と **バイト一致**。20 倍には 1 ホップあたり ~5 us が必要で、RNG をホストに置く契約では
  デバイス側で判定ループを回せないため到達不可能です (16.10.5)。
* 追記 (2026-10-12, #517 milestone 4, 16.11 節): 本番単一 chain を **walker のスレッド上で直接**
  device service に接続する inline stage (`run_lockstep_real_one_inline`) を追加し、ホップごとの
  channel send・reply slot のロック・wake・返信 Vec コピーを除去しました。Opt L=448 は
  `VMCMakeSample` 7.89 → **7.63 s**、`All` 10.08 → 9.81 s。PhysCal は 12.93 → 12.46 s、27.75 →
  27.25 s。4 スレッド CPU 比 **2.75 倍 / 2.29 倍** (本ホストの CPU 基準は #537 ホストより速い)。
  出力は c-order と **バイト一致** (Opt 7/7、PhysCal 20/20 を 3 ラウンド、CUDA graph 経路も同様)。
  CUDA graph の single-walker fast lane も実装・計測しましたが、ホスト側 launch 費は採択カーネルの
  背後に隠れており **1.5 %** にとどまるため既定 off (`MVMC_RS_SAMPLER_GRAPH=1`) です。採択カーネルは
  8 プレーンでは **レイテンシ律速** (SM あたり占有率 25 %) で、ベクトル位相の 2 列/スレッド + `double2`
  化で単体 81.9 → 37.9 us になりますが、融合カーネルは逆に悪化 (81-117 us) し、2 カーネル分割
  (63.5 us、ビット一致) は追加 launch・分岐対応のため未統合です。プロンプトの共有メモリ・タイル化は
  1 プレーン 1.6 MB が SM あたり 164 KB に入らず、順序を保ったまま交通量を削減できないため不採用です。
* 追記 (2026-10-12, #517 milestone 5, 16.12 節): PhysCal の Green 関数を**デバイスで**計算する
  (`GreenOutput`/`measure_green`/`resident_green` の seam、ホストで項分類と射影比、`km_green_two` が
  ランク 2 の `b^T M a`)。サンプラもデバイス常駐のときは逆行列プレーンのダウンロードも省略します。
  PhysCal L=448 の `All` は 27.77 → **15.60 s** (1.78 倍)、ホスト Green 8.02 → **0.67 s**、
  `CalculateMAll` 5.42 → **1.68 s**。4 スレッド CPU 比は Opt **4.29 倍**、PhysCal **4.76 倍** (1 スレッド
  4.23/4.71 倍)。出力は c-order サンプラと **バイト一致** (Opt 7/7、PhysCal 20/20 を 3 ラウンド;
  ダウンロード有無もバイト一致)。C 順序との測定偏差は最大絶対 2.33e-10 (エネルギー)、相対 6.20e-10
  (桁落ちする微小な直接 2 体 Green) で、`|v|>1e-6` で相対 1e-6 を超えるトークンはありません。
  再計算 (`pfinv_f64_wide`) の面内並列化は、順序を保つ cooperative-grid 分割が原理的には可能
  (ピボット規則・要素ごとの式は順序保存) ですが、cudarc 0.19 に cooperative launch が無く、
  上限も `VMCMakeSample` の約 6 % (0.6 s/7.62 s) と小さいため**未採用** (不正確な版は入れていません)。
  20 倍には依然デバイス側の判定ループが必要で、単一 chain では到達しません (16.10.5)。
