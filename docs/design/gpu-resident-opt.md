# GPU-resident Opt (#560)

The [GPU build guide](../../gpu/mvmc-gpu-cuda/README.md#build) covers
the pinned Rust compiler and NVPTX target. The [host runner](../../gpu/mvmc-gpu-cuda/src/opt.rs)
launches the [Rust device kernels](../../gpu/mvmc-gpu-cuda/device/src/lib.rs) on the tenferro stream.

## Command-line optimization

```sh
mvmc-cuda resident-opt opt/namelist.def optimized --steps 2000 --seed 79
mvmc-cuda resident-opt refine/namelist.def refined optimized/zqp_opt.dat --steps 300
mvmc-cuda resident-physcal measure/namelist.def refined/zqp_opt.dat measured
```

`resident-opt` (#728) uses `NVMCSample` walkers and `NSROptItrStep` steps.
Both ensembles print the resolved seed when RndSeed is negative and
`--seed` is absent. Use `--seed N` with the printed UInt32 value to replay. Default interval
is `NVMCInterval * Nsite` proposals per walker; default warmup is
`NVMCWarmUp * NVMCInterval * Nsite`. Options `--walkers`, `--steps`, `--seed`,
`--device`, `--warmup` and `--interval` override these settings. The two length
overrides count proposals, not sweeps. `sampling.txt` records resolved lengths,
seed, device, solver and cuRAND XORWOW. Output directories must be new.

### Fixed-particle binary parameter history (#1353)

Use `mvmc-cuda resident-opt NAMELIST NEW_OUTPUT_DIR --steps 2 -b` to add
`HEAD_varbin_NNN.dat`. HEAD is `CDataFileHead` (default `zvo`), and NNN
is the zero-padded `NDataIdxStart`. Two native 32-bit integers give
`NPara` and the actual step count including any override. Each step
contains all parameters in C order as native real and imaginary doubles.
Real calculations emit zero imaginary components.

C 1.5.0 calls `outputData` before the SR solve in `vmcmain.c`. The first
record therefore contains the initialized, synchronized parameters.
The post-update restart files and energy report are unchanged. On one
or two devices the solver rank copies a column into a tenferro tensor
before each solve and downloads the history once at completion. Budget
8 bytes per parameter per step for real models or 16 for complex models
on the solver device. The default run does not allocate this tensor.

### Two-device direct Opt (#1244)

With `NSplitSize=2` in modpara, run
`CUDA_VISIBLE_DEVICES=0,1 mvmc-cuda resident-opt namelist.def optimized --seed 79`.
The two visible devices starting at `--device` must be distinct and have the
same compute capability. The CLI records both ordinals in `sampling.txt`.
The ordinary API and the restart API share the driver.

This mode supports fixed-particle real and complex normal and general orbitals, direct SR
(`NSRCG=0`), at least two walkers and one or more projection
planes. The [two-device PhysCal sampling restrictions](gpu-resident-physcal.md#two-device-indexed-bins-1242)
apply, including paths 0–2 and 4–6 for normal orbitals and 0–5 for general orbitals. Each sampler keeps a full replica and uses
immediate updates. The extra observation state increases device memory use.

After synchronized proposals, each device refactors all planes for its own
C SplitLoop range of walkers. The peer sends contiguous raw log derivative
and energy columns to the root in walker order. The root captures energy
before the update, forms global means and uses tenferro
`dot_general_read_into` for Gram and HO with the same unavailable-backend
fallback as the single-device driver. A single global direct solve preserves
between-range covariance. The root records the post-gauge parameters and
broadcasts them to refresh the peer's projection and Slater tables. Both
devices rebuild their sampler at the step boundary. The peer reports any
final refresh failure before the runner returns.

`MVMC_GPU_SPLIT_METRICS=1` prints explicit raw traffic for each step. On
two RTX 3060 cards with 33 walkers, four planes, 17 parameters and four
proposals after warmup, each worker used six uploads, six downloads,
12 event waits and five stream synchronizations per step. The root uploaded
4,568 bytes and downloaded 2,256 bytes. The peer transferred the reverse.
The first step with 128 extra warmup proposals used 134 transfers in each
direction and the same five synchronizations. Setup and result transfers
are outside these counts. The host coordinates submissions and stages DMA
without reading proposals or solving SR.

Run the feature-gated checks from `gpu/mvmc-gpu-cuda` with
`cargo nextest run --locked --features two-gpu-tests --lib --run-ignored all -E 'test(two_gpu_)' --test-threads 1`.
They exercise a 1+2 plane split and 16+17 walker split.

#### Single-plane direct Opt (#1302)

With one plane both devices run the same local sampler (#1298). Each
observes its own walker range. Derivative gathering, tenferro Gram and
energy products, the global direct solve and parameter broadcast are
unchanged. There is no proposal traffic between devices.

For real single-plane Opt on either device count, initialization uses the
real Lanczos inverse check (#1304). On the four-site real input, occupying
sites 0 and 1 with both spins gave a rounded Pfaffian of −1.78 × 10⁻¹⁵
and a maximum inverse entry of 2.25 × 10¹⁵ before the first proposal.
Retry the initial draw if the rounding bound for a unit diagonal entry
of A times its inverse reaches one. The bound is the absolute dot product
sum times n u / (1 − n u), with u = 2⁻⁵³. This leaves subsequent rebuilds
and acceptance decisions unchanged.

Using the [C 1.5.0 input variants](../../tests/fixtures/lanczos2_809/GROUPED_OPT.md)
with 99 GPU samples, run resident-opt with
`--walkers 33 --samples-per-walker 3 --seed 79`. Across real and complex
inputs, both NStore settings and both reweight settings, the largest
absolute difference in numeric output between one and two RTX 3060s was
below 1.34 × 10⁻¹⁵ over three steps and 4.89 × 10⁻¹⁵ over three more
from each run's restart file. Each device made four uploads, four
downloads and four synchronizations per step. The root uploaded 7,360
bytes for real and 28,576 for complex input, plus 408 with reweighting.
It downloaded 152 and 288 bytes respectively. The peer reversed these
directions.


#### BackFlow on two devices (#1277)

Use the [same inputs as indexed PhysCal](gpu-resident-physcal.md#backflow-on-two-devices-1275)
with `NVMCCalMode 0` and `NSRCG 0`. Each device copies its walkers' spin
occupations before rebuilding the observation matrices. The existing
parameter broadcast includes every BackFlow coefficient. The peer uses
the updated vector directly when rebuilding its sampling matrices.
Both real and complex inputs use the complex tenferro Gram and energy
products. Real input leaves imaginary derivative columns zero (#1278).

For an RTX 3060 pair, copy `tests/fixtures/backflow_805/inputs` and use
`namelist_ap_complex.def` with `complex.dat`. Set `NSROptItrStep 20`,
`NSROptItrSmp 3`, `NVMCSample 99` and compare `NSplitSize 1` and `2`.
Repeat with `reweight 1`. For general orbitals use
`backflow_opttrans_809/namelist_phys.def` and `initial.dat` without
reweighting. Give each run a fresh output directory.

```sh
MVMC_GPU_SPLIT_METRICS=1 mvmc-cuda resident-opt namelist_ap_complex.def out complex.dat \
  --walkers 33 --samples-per-walker 3 --warmup 8 --interval 4 --steps 20 --seed 79
```

The largest absolute differences across all three comparisons were
5.11 × 10⁻¹⁵ for the energy history and 1.15 × 10⁻¹³ across both restart
records (rounded up). In the last ordinary AP step the root uploaded
55,936 bytes and downloaded 13,104 bytes in 16 calls each, with five
synchronizations. Reweighting added 408 upload bytes for the peer's
51 weights. The general case used 70,816 and 6,976 bytes respectively
with the same call and synchronization counts.

#### General orbitals on two devices (#1273)

For real and complex general orbitals (FSZ), each saved label includes
the spin offset. Each observation shard uses those labels to reconstruct
the full spin-orbital matrix and its derivatives. KondoGC path 3 can
change local spins. The orbital and filling restrictions for paths 0–5
are the same as for [indexed PhysCal](gpu-resident-physcal.md#general-orbitals-on-two-devices-1271).
The root reuses the normal driver’s tenferro contractions and direct solve.
A signed OptTrans sector may span both devices.

The `two_gpu_fsz_direct_stages` test replays supplied and generated
proposals on the CPU, compares energy and derivative rows and checks
the SR residual. The 20-step restart test covers real and complex
signed OptTrans, with and without reweighting. It compares repeated runs
against a single GPU with detached observations and the CPU restart writer.

For the two RTX 3060 comparison, copy each of the five L16 and Kondo
fixtures listed in the [FSZ PhysCal check](gpu-resident-physcal.md#general-orbitals-on-two-devices-1271).
Keep optimization mode, set `NSROptItrSmp 3` and `NVMCSample 99`, and
run each with `NSplitSize 1` and `NSplitSize 2`. Repeat with `reweight 1`
using a fresh output directory each time.

```sh
CUDA_VISIBLE_DEVICES=0,1 MVMC_GPU_SPLIT_METRICS=1 mvmc-cuda resident-opt namelist.def out \
  --seed 79 --walkers 33 --samples-per-walker 3 --warmup 8 --interval 4 --steps 20
```

Across the five inputs, absolute differences between one and two devices
were below 1.23e-12 for the 20 energies and 1.79e-12 for final and averaged
restart fields. The largest differences occurred on unweighted real Hubbard.
The single GPU can use incremental inverses while the split observer
refactors each configuration. With reweighting both observers refactor
and the reported fields agreed to the printed precision.

At step 20 each GPU used 16 uploads, 16 downloads and five stream
synchronizations. For KondoGC the peer sent 22,860 observation bytes
and the root returned 444 parameter and status bytes. For complex Hubbard
the corresponding counts were 90,588 and 884 bytes. Reweighting added
408 observation bytes in each case.

#### Complex normal orbitals on two devices (#1269)

For P complex parameters, the global direct solve uses 2P real slots.
Each rank computes its own derivative and local energy rows. The root
places the real rows for every window before the imaginary rows, preserving
the single-device layout `[Re O; Im O]` and `[Re E; -Im E]`. A sample has
one weight shared by both rows. The same tenferro contractions produce
the real Gram matrix and the energy product for the global solve.

After normalization the root sends the interleaved complex parameters.
Both samplers use the real projection components and the same complex
product for OptTrans. The RBM block retains both components. The peer
rebuilds its tables without repeating normalization. Split SR-CG remains
excluded by C 1.5.0 (`readdef.c`, lines 1949–1956).

To compare one and two RTX 3060s, copy
`gpu/mvmc-gpu-cuda/tests/fixtures/complex/hubbard_complex_L16`. Set
`NMPTrans -2`, `NSPGaussLeg 1`, `NSROptItrSmp 3`, `NVMCSample 99` and
`NDataQtySmp 2`. In `qptransidx.def` change row `1 0 3 1` to `1 0 3 -1`.
Use `NSplitSize 1` and `NSplitSize 2`, then repeat with `reweight 1`,
choosing a new output directory for each run.

```sh
CUDA_VISIBLE_DEVICES=0,1 MVMC_GPU_SPLIT_METRICS=1 mvmc-cuda resident-opt namelist.def out \
  --seed 79 --walkers 33 --samples-per-walker 3 --warmup 8 --interval 4 --steps 20
```

Across both weighting modes, maximum absolute differences were below
2.23e-15 for the 20 energies and 2.49e-14 for the final and averaged
restart fields. At step 20, each GPU used 16 uploads, 16 downloads and
five stream synchronizations. Each sent and received 6,336 sampling
bytes. The peer sent 41,628 observation bytes, or 42,036 with reweighting
(17 weights per window). The root returned 404 bytes for the 25 complex
parameters and its status.

#### Signed OptTrans on two devices (#1250)

Both devices use C 1.5.0 sector-major ordering, including when a split
cuts through a sector. A rank can have zero partial overlap. Only the
full signed sum enters the Metropolis decision. The derivative of a
zero-weight sector still uses its fixed-weight Pfaffian sum.

The root normalizes the OptTrans coefficients once and includes them in
the existing post-gauge parameter broadcast. The peer uses the same CUDA
product as the root to rebuild the signed weights from the parameter tail
and fixed weights before refreshing its sampler. At the start of each
step each device copies the current weights into its detached measurement
state. This adds no host read or expanded weight table transfer. The
global SR products continue to use tenferro.

On two RTX 3060 cards, copy the `hubbard_opttrans_L16` fixture from
`gpu/mvmc-gpu-cuda/tests/fixtures/opttrans`, set `NSplitSize 2` and
`NSROptItrSmp 3`, then run from that directory with both GPUs visible.

```sh
MVMC_GPU_SPLIT_METRICS=1 mvmc-cuda resident-opt namelist.def out \
  --seed 79 --walkers 33 --samples-per-walker 3 --warmup 8 --interval 4 --steps 20
```

The final step used 16 uploads and 16 downloads per GPU, with five stream
synchronizations. The root uploaded 49,864 bytes and downloaded 38,256
bytes. The peer transferred the reverse. The broadcast accounted for
228 bytes from the root (28 doubles and one status word) and four bytes
from the peer. Setup and final result downloads are outside these counts.

#### Doublon-holon factors on two devices (#1252)

Both samplers use the single-device DH2 and DH4 neighbor tables and
log-ratio calculation. An exchange leaves the charge at each site
unchanged. Each observation state recomputes the projection counts from
its saved labels. The root applies the DH gauge before broadcasting the
parameters. No DH counters cross devices during sampling.

To reproduce the run above with both factors, start with the files from
`tests/fixtures/dh/hubbard_dh_L16` under the CUDA crate. Copy
`opttrans.def` from `hubbard_opttrans_L16`, append `OptTrans opttrans.def`
to `namelist.def`, and make the same two modpara changes. With the same
command, step 20 on two RTX 3060 cards used 16 uploads and 16 downloads
and five stream synchronizations per GPU. Sampling exchanged 38,016
bytes each way per GPU. Including observation gathering and parameter
broadcast, the root uploaded 58,840 bytes and downloaded 38,432 bytes.
The peer transferred the reverse.

For indexed PhysCal set `NVMCCalMode 1`, `NVMCSample 99` and
`NDataQtySmp 2` in that input and run the following command.

```sh
MVMC_GPU_SPLIT_METRICS=1 mvmc-cuda resident-physcal namelist.def out/zqp_opt.dat bins --walkers 33 --c-bins -b
```

The second bin took 48 uploads (152,064 bytes), 50 downloads (152,236
bytes) and four stream synchronizations per device.

#### Real RBM on two devices (#1253)

The two samplers use the single-device charge, spin and general RBM
kernels. Each measurement window copies the incremental hidden fields
for its walker range within the same GPU. This preserves the rounding
history of accepted updates. Physical-only factors need no field copy.
After SR, both devices refresh the weights from the parameter vector and
recompute the fields for their current labels. The detached observation
states refresh their weights at the start of the next step. Neither field
updates nor measurement snapshots require extra host communication.
The global Gram and energy products still use tenferro.

For the same Opt and indexed PhysCal commands and modpara changes as
above, start with `tests/fixtures/rbm/hubbard_rbm_L16` in the CUDA crate
and use its original namelist. On two RTX 3060 cards, step 20 had 16
uploads and 16 downloads per GPU and five stream synchronizations. The
root uploaded 54,304 bytes and downloaded 13,496 bytes. The peer transferred
the reverse. Sampling accounted for 12,672 bytes in each direction per GPU.
The second PhysCal bin used 48 uploads (50,688 bytes), 50 downloads
(50,860 bytes) and four stream synchronizations per device.

#### Local spins and exchange sampling (#1256)

For mixed local and itinerant electrons use path 1 (hop or exchange) or
path 2 (exchange). When all electrons are localized, C 1.5.0 requires
path 2. The existing input checks also restrict explicit `InUpdateWeight`
to exchange alone for normal orbitals. Real RBM excludes path 2.

Both ranks pass the existing local-spin mask to the same proposal kernel.
A hop from a localized electron is rejected. The destination rank counts
only vacant itinerant sites of that spin. A valid exchange interchanges
opposite spins without changing the charge on either site. The mask stays
on each GPU throughout sampling.

Repeat the DH example's commands and modpara changes with the original
namelist in `tests/fixtures/localspin/heisenberg_chain_L64` under the CUDA
crate and set `NVMCWarmUp 0` for PhysCal. On two RTX 3060 cards the last
Opt step used 16 uploads, 16 downloads and five stream synchronizations
per device. The root uploaded 52,672 bytes and downloaded 13,464 bytes.
The peer transferred the reverse. Sampling used 12,672 bytes each way per
GPU. The largest absolute energy difference across the 20 steps compared
with `NSplitSize 1` was 1.42 × 10⁻¹³. The second PhysCal bin used 192
uploads (202,752 bytes), 194 downloads (202,940 bytes) and four stream
synchronizations per GPU.

With the same commands and the original `kondo_chain_L64` inputs, the
largest absolute energy difference was 1.97 × 10⁻¹². The final step also
used 16 uploads, 16 downloads and five stream synchronizations per device.
The second PhysCal bin used 384 uploads and 386 downloads per device.

#### Projected proposals on two devices (#1260)

Both devices use the [projected packet format](gpu-resident-model-support.md#projected-update-paths-46)
of the single-device sampler. The same packet is read when producing and
consuming a proposal. Packet width controls the number of complete hops
per fill, the cuRAND draw count and each hop offset. Only the candidate
Pfaffians cross devices. The sampler checks supplied lengths before the
first exchange and rejects a positive interval with no space for one hop.

To reproduce the four-site checks, copy `tests/fixtures/projected_update_809/tj`
for paths 4 and 5 and `pair` for path 6. Edit both `modpara_opt.def` and
`modpara.def` in each copy. Set `NExUpdatePath` to the target path,
`NLanczosMode 0`, `NSplitSize 2`, `NSROptItrStep 20`, `NSROptItrSmp 3`,
`NVMCSample 99` and `NDataQtySmp 2`. For the pair fixture set `NMPTrans 2`
and use two copies of the identity translation, each weighted 0.5
(`NQPTrans 2` in `qptransidx.def`). This preserves the original overlap.

```sh
export CUDA_VISIBLE_DEVICES=0,1 MVMC_GPU_SPLIT_METRICS=1
mvmc-cuda resident-opt namelist_opt.def out initial.def --seed 79 \
  --walkers 33 --samples-per-walker 3 --warmup 8 --interval 4 --steps 20
mvmc-cuda resident-physcal namelist.def out/zqp_opt.dat bins --walkers 33 --c-bins -b
```

On two RTX 3060 cards, step 20 used 16 uploads, 16 downloads and five
stream synchronizations per device. The second PhysCal bin used 12
uploads, 14 downloads and four synchronizations per device. The table
compares energy histories against a separate run with `NSplitSize 1`.
Sampling bytes are per GPU in each direction for the last Opt step.

| Path | Words per proposal | Sampling bytes | Maximum absolute energy difference |
| --- | ---: | ---: | ---: |
| 4 | 21 | 12,672 | 1.96 × 10⁻¹⁴ |
| 5 | 22 | 12,672 | 5.33 × 10⁻¹⁵ |
| 6 | 20 | 3,168 | 2.44 × 10⁻⁹ |

For path 6, `two_gpu_pair_refactor_trajectory` isolates the rounding
difference on one GPU. The ordinary optimizer measures with incrementally
updated inverses. A split worker must refactor the full set of planes on
a detached copy. With the same labels the first step's maximum differences
were 1.33 × 10⁻¹⁵ in local energies and 1.11 × 10⁻¹⁶ in derivatives.
The SR update amplified parameter differences from 1.49 × 10⁻¹¹ to
1.75 × 10⁻⁹ at zero-based step 10. The two observation schedules retained
the same configurations through all 60 windows. With detached refactoring
on both sides, the single-device reference and split optimizer agree
within the existing 10⁻¹² absolute and relative bounds on energies and
final parameters.

#### Reweighting on two devices (#1263)

Set `reweight 1` to use the [sample weight calculation](gpu-resident-physcal.md#sample-reweighting-1110)
on each observation range. The peer appends its filtered FP64 weights
to the same packet as the derivative columns and energies. The root sums
all weights across both ranks and all windows before computing weighted
means, the tenferro Gram and HO products, and the restart diagnostics.
One rank or window may contribute zero weight. A zero total fails the step.

For the four-site Twist input in [two-device indexed bins](gpu-resident-physcal.md#two-device-indexed-bins-1242),
set `NVMCCalMode 0`, `NSROptItrStep 20`, `NSROptItrSmp 3` and
`NSplitSize 2`. Compare `reweight 0` and `reweight 1` in separate directories.

```sh
MVMC_GPU_SPLIT_METRICS=1 mvmc-cuda resident-opt namelist.def out zqp_opt.dat \
  --seed 79 --walkers 33 --samples-per-walker 3 --warmup 8 --interval 4 --steps 20
```

On two RTX 3060 cards, the root received 7,764 bytes of observation
data per step instead of 7,356. The 408 additional bytes hold 17 weights
per window for three windows. Step 20 used 16 uploads, 16 downloads
and five stream synchronizations per GPU in both runs. Sampling exchanged
6,336 bytes each way per GPU. Switch back to `NVMCCalMode 1` and pass
`out/zqp_opt.dat` to PhysCal to check the indexed output.

#### Multiple windows on two devices (#1246)

Use `--walkers W --samples-per-walker K` to collect W × K samples per
SR step. After a single initial warmup, each window advances the same live
chains by one interval. A separate observation state refactors the current
labels on each device. Its factors never replace the sampler's cached
inverses. The root appends both ranges in walker order at offset W × window.
The peer reuses its packet and local sample storage. The root keeps all
derivative and energy columns for the global tenferro contractions. Both
devices reuse pinned transfer slots and events across windows. The solve,
restart capture and parameter broadcast run once per step.

For a fixed sample count, fewer walkers reduce sampler and observation
memory per device. Both devices still hold complete sampler replicas and the
root's SR matrix and sample columns retain their full size. Changing W
also changes the chains and the assignment of random words. Compare
numerical results with the same W and K on both implementations.

For example, copy `benchmark/hubbard_chain/inputs/hubbard_chain_L64` to a
scratch directory, change `NSplitSize` to 2 and run there with two RTX 3060
devices visible and the CUDA libraries configured.

```sh
export CUDA_VISIBLE_DEVICES=0,1 MVMC_GPU_SPLIT_METRICS=1
for k in 1 3; do
  mvmc-cuda resident-opt namelist.def "out$k" --seed 79 --steps 3 \
    --warmup 8 --interval 4 --walkers "$((513 / k))" --samples-per-walker "$k"
done
```

The following Linux measurements use the maximum observed per-process
`nvidia-smi` memory sample per GPU, polling with 100 ms sleeps during each
run. Shorter allocation peaks may be missed. Transfer counts cover the
final step, excluding setup and warmup.

| W × K | Root MiB | Peer MiB | Root upload / download bytes | Uploads and downloads per direction per GPU | Stream synchronizations per GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 513 × 1 | 1,054 | 928 | 865,456 / 68,776 | 6 | 5 |
| 171 × 3 | 530 | 406 | 868,576 / 68,784 | 16 | 5 |

The peer transfers the reverse byte counts. With an odd walker count the
peer receives one additional walker per window. This accounts for a small
increase in column transfers alongside the additional status exchanges.

### Multiple samples per walker ([#741](https://github.com/AtelierArith/mvmc-rs/issues/741))

For canonical Opt, `--samples-per-walker N` takes a positive integer and
defaults to 1. Grand-canonical Opt has a separate schedule and rejects
this option. For example, 1,600 walkers taking 30 samples each supply
48,000 samples per SR step.

```sh
mvmc-cuda resident-opt opt/namelist.def optimized-48k \
  --walkers 1600 --samples-per-walker 30 --steps 1 --seed 79
```

Warmup runs once before the first step. Each step holds the parameters
fixed while repeating the interval and measurement N times. Each
measurement window contributes one sample per walker in walker order.
Rows from window 0 precede those from window 1, and so on. Both direct
SR and SR-CG use all rows for one update. The next step continues from
the current ensemble. With `--interval 0`, repeated measurements use
the same configurations. The canonical `sampling.txt` records
`samples_per_walker` and `samples_per_step` alongside `walkers`.

#### 48,000 samples on an RTX 3060

On witch, reuse the pp_L16_U4_NP setup from the memory check below
with NVMCCalMode 0, NVMCSample 24000 and RndSeed 314159. The explicit
walker count overrides NVMCSample. Build mvmc-cuda with the test
profile and run in the prepared input directory with fresh outputs.

```sh
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for steps in 1 2; do
    mvmc-cuda resident-opt namelist.def "out-$steps" zqp_opt.dat \
        --walkers 2000 --samples-per-walker 24 --steps "$steps"
done
```

Both runs completed on one 12 GiB RTX 3060 and recorded
`samples_per_step 48000` in sampling.txt. Each walker took 256 warmup
proposals and 256 proposals between observations. The first energy
before the update was −218.23704043179 in both runs to the digits
shown. The two-step run reported −217.70773199641 for its second step.
These short runs check capacity and output. They do not establish
convergence or throughput on a 40 GB accelerator.

The resident multi-window tests independently submit three single
windows on the same seed. They check walker configurations, acceptance
counts, the next 16 XORWOW words, all sampled rows and the SR residual.
The direct solver still uses the shared tenferro SR contractions and
their existing provider fallback. No window products are summed on the
host. Real and complex tests observed zero transfers and one terminal
synchronization in the optimization loop. Separate checks cover SR-CG
and BackFlow with different weights in each window.


Opt and PhysCal each accept up to 2,147,483,647 proposals **per walker**
for each warmup or interval. The acceptance counter has this limit.
An ordinary proposal uses five XORWOW words (20 bytes) per walker.
The resident tape holds whole ensemble hops up to 64 MiB or a single
hop if that needs more space. Projected paths use their own [packet
widths](gpu-resident-model-support.md#projected-update-paths-46) under
the same budget. The product of walkers, proposals and words no longer
needs to fit in a signed 32-bit index. Other state and output arrays
still require sufficient device memory and valid kernel dimensions.

### Device memory before walker initialization

For canonical resident Opt and PhysCal, four dense matrices per walker
and QP plane dominate memory. With n electrons the matrices alone need
32 × n² bytes per real plane or 64 × n² bytes per complex plane.
For 256 electrons and 32 real planes this is 64 MiB per walker.
Reducing the interval or warmup affects tape size and leaves those
matrices unchanged.

The [startup check](../../gpu/mvmc-gpu-cuda/src/opt/memory.rs) estimates
a lower bound before allocating the walker arrays. It includes the common
Slater table, Pfaffians, delayed updates where allocated, repair history,
proposal tape, initialization arrays, derivative and energy rows, and
the direct SR Gram matrix or SR-CG buffers (#1330). CG includes the active
indices, solver vectors and status, one residual trace per possible solve
(two with fallback), and one FP64 entry per stacked sample row. The trace
length is the iteration limit plus one, even if CG converges early.
Each check reads `CudaRuntime::memory_info().device_free_bytes` on the
selected device, outside its raw scope. Opt creates the cached cuBLAS
handle first so its memory is already charged. Allocator reservations
are excluded from the free budget. The query adds no explicit stream
wait. See the [0.15 API audit](tenferro-015.md).

On failure the message gives the largest smaller walker count within
this estimate. For canonical `--c-bins`, it considers only divisors of
`NVMCSample`, recomputing window buffers and tape capacity for each
candidate. On two devices, the initial check includes the full sampler
plus the local measurement shard. The latter duplicates fixed tables,
uses its own range of walkers, and needs no proposal tape. A second check
uses current free memory just before allocating the shard.
A split run reports global walker counts of at least two,
even when the failed allocation is for a local measurement shard. Zero
means no candidate fits. Each device reports its own upper bound based
on currently free memory. Allow room for model
tables, observable buffers, solver workspace, driver overhead and other
processes. Tape capacity is recalculated for each candidate because
smaller ensembles can hold more complete hops. Increasing the number of
samples per walker leaves the number of resident walker matrices unchanged.
The derivative matrix D and local energy vector E grow with the total
sample count S. With P real SR components they use 8 × S × (P + 1) bytes
for real inputs and twice that for stacked complex rows.

For [#972](https://github.com/AtelierArith/mvmc-rs/issues/972), use
`benchmark/square_hubbard_a100` from commit `7b93c392` on gpu_test_misawa.
Run generate_green_defs.py with `--L 16 --origins sublattice` on the
pp_L16_U4_NP and pp_L16_U4_SP inputs. Set NDataQtySmp, NVMCWarmUp and
NVMCInterval to 1 and NVMCSample to the requested count. Use NVMCCalMode
1 for `resident-physcal namelist.def zqp_opt.dat OUT` or 0 for
`resident-opt namelist.def OUT zqp_opt.dat --steps 1`. The following
checks on witch used an RTX 3060 per case. Each run failed before
creating OUT. The reported limits depend on the free bytes at startup.

| Planes | Requested | Command | Minimum bytes | Free bytes | Walker upper bound |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 24000 | PhysCal | 51498321152 | 12343312384 | 5745 |
| 1 | 24000 | Opt | 51730542880 | 12343312384 | 5715 |
| 32 | 768 | PhysCal | 52038135808 | 12183404544 | 179 |
| 32 | 768 | Opt | 52055879712 | 12183404544 | 178 |


tenferro orders cuRAND fills and sampler launches on one CUDA stream.
Refills preserve word order, walker order and the ensemble RNG state.
The last chunk uses exactly the remaining words. At each chunk boundary
the large real Opt kernel flushes any pending delayed inverse updates,
so floating-point grouping can change on that path.

The optional `INITPARA` has the CPU CLI's initial-parameter role: it loads a
C record before explicit `In*.def` overlays and parameter normalization.
Without it, the library's automatic `initial.def` behavior applies.

Canonical `zqp_opt.dat` follows C 1.5.0 `vmcmain.c` and `avevar.c`.
Each retained step pairs its pre-update energy and second moment
`<|E_local|²>` with its synchronized parameters **after** the SR update.
The record contains those two quantities followed by the parameters in
projection/RBM/Slater/OptTrans order. Each quantity uses three C 18-digit
scientific fields for the real mean, imaginary mean and sample standard
deviation. The deviation uses squared complex distances from the mean and
divisor `count - 1`, with zero for a single step. The input must satisfy
`1 <= NSROptItrSmp <= NSROptItrStep`. The window covers the last
`NSROptItrSmp` steps, capped by the actual step count for shortened CLI
runs. See `restart_window` in `sampling.txt`.

`zqp_final.dat` uses the same layout for the final step alone. Both files
can serve as restart inputs. The CLI calls `run_gpu_para_opt_with_restart`
to obtain `OptResult.restart`. The standard library entry points leave
this field empty and avoid the window storage and summary download.

`zvo_out.dat` has a header and rows `(zero_based_step, energy_total_before_update)`.
`zvo_SRinfo.dat` has a header and rows
`(step, fallback_used, fallback_info, cg_info)`; the last column retains C's
first CG solve status. A missing fallback has `(fallback_used, fallback_info)
equal to `(0, 0)`. Direct SR writes zero status placeholders and is identified
in `sampling.txt`. These two history files have documented GPU layouts rather
than the full set of C diagnostic columns. The library API and persistent
benchmark workers retain their existing computation and timing scope.

## Library API

`mvmc_gpu_cuda::opt::run_gpu_para_opt_from_namelist` is the ensemble GPU Opt
entry point. It follows Julia GPU's lifecycle and returns the energy history
and final parameter vector:

```rust,ignore
use mvmc_gpu_cuda::opt::{run_gpu_para_opt_from_namelist, OptConfig};
let result = run_gpu_para_opt_from_namelist("namelist.def", OptConfig {
    device: 0,
    nsteps: 20,
    walkers: Some(320),
    samples_per_walker: 1,
    warmup: Some(128),
    interval: Some(128),
    seed: Some(79),
    ..Default::default()
})?;
```

Warmup and interval are proposal counts **per walker**. Omitted counts use
`NVMCSample`, `NVMCWarmUp * NVMCInterval * Nsite`, and `NVMCInterval * Nsite`.
The result reports `samples_per_step = walkers * samples_per_walker`.
Each energy is the total energy averaged over the samples of that step
before its parameter update. Divide by `Nsite` to obtain energy per site.
Parameters include the final SR
update and gauge normalization. The existing CPU/C-order runner remains a
separate API with its original numerical authority.

The reference is Julia-mVMC GPU commit
`47452f9061ec3de049d891a7aa7fd9cfeac228a4`. Setup uses its SFMT parameter
initialization, initial.def/input overlays, gauge and translation normalization.
Configuration initialization and sampling use one ensemble-owned cuRAND
XORWOW generator. Sampling uses the Julia cached sampler's empty-destination
proposal and log-space acceptance with the `1e-100` overlap floor (the default
Julia Opt proposal at L128). Each ordinary proposal reserves five device
UInt32 words. [Projected paths 4–6](gpu-resident-model-support.md#projected-update-paths-46)
reserve additional words for destination retries. The supplied-tape
sampler remains available for independent checks.

## Ownership and transfers

A run owns one walker ensemble, rather than a host optimizer per walker.
Configurations, occupancy, inverse/Pfaffian caches and RNG stay resident.
PhysCal refreshes the sampled positions’ factors on device for first Lanczos,
real SpinJastrow and [real spin projection](../../gpu/mvmc-gpu-cuda/tests/fixtures/sp746/README.md)
before evaluating Green ratios. Other measurements can consume the carried
inverse tables directly. Sparse Slater-basis
contraction produces derivatives on the GPU, followed by FP64 BLAS moments,
masked/stabilized covariance, native Cholesky solve, parameter gauge, Slater
assembly and inverse refresh. No large sensitivity matrix or host sample
collection is required.

Covariance preserves Julia's separately rounded mean outer product and
subtraction. Fusing these into an FMA would create a spurious variance for a
single sample, activating rows that should be identically zero. The pruning
diagonal and solver matrix share this operation, with a one-walker regression.

On one GPU, `State::run` uses one raw scope for SR-CG and the cuBLAS
direct path. For tenferro contractions, `run_with_tensor_products` submits
the observation and update kernels in separate nonblocking scopes around
each step's products. Both paths keep warmup and optimization on the device,
with one final stream wait and no explicit host/device copies in the loop.
Setup uploads the model once. Initialization reads one pending count per
attempt. After checking the [device status](#resident-failure-codes),
`State::result` reads the energy history and parameters, plus CG diagnostics
and restart data when requested. RawExec counters measure explicit copies
and waits, excluding provider internals and kernel arguments.

Compiled modules and native handles are tied to an exact tenferro runtime
identity. A thread-local runtime cache retains this identity per selected
device, avoiding repeated compilation on consecutive API calls. RNG and model
arrays belong to individual calls and are not stored in this cache. Tests
interleave seeds and device ordinals to check isolation.

On Linux the first successful device open enters a tenferro raw
scope via `with_current_context` before registering the engine cache
for thread-local destruction (#1106). This lets cuTENSOR destroy plans
while tenferro can still track raw scopes. An invalid device lookup
leaves the cache uninitialized. The setup call enqueues no work and
adds no transfers inside the optimization loop. The worker-exit test
`resident_cached_runtime_releases_vendor_handles_on_worker_exit` exercises
a bad ordinal, a direct tensor product and a cache hit before joining.
Set `TENFERRO_CUTENSOR_PATH` to the cuTENSOR shared library to require
that provider during the test.

For real Opt matrices of side 128 or larger, [delayed sampling](../../gpu/mvmc-gpu-cuda/device/src/interval/delayed.rs)
can retain four accepted rank-two updates as vectors before materializing
the inverse. Ratios account for every pending correction, including
the separate electron-slot unit vectors.
Each return, partial interval and rebuild boundary flushes the queue. A second
inverse buffer uses the existing factorization output allocation, whose lifetime
does not overlap sampling; only small per-walker vector packets are added.
The resident kernel uses up to four warps per walker. The number of QP groups
depends on the [total shared memory per block](gpu-resident-model-support.md#interval-launch-limits).
It preserves the proposal tape and acceptance rule.

For the same real matrix sizes, the sampler tries
[paired skew elimination](../../gpu/mvmc-gpu-cuda/device/src/interval/paired.rs)
when shared memory permits. It holds up to four rank-two elimination changes
there and grows the inverse two columns at a time. A failed factor, nonfinite
inverse, or projected overlap cancellation above 1024 triggers the conventional
factorizer on the device before publication. The cancellation threshold follows
Julia's conservative fallback policy; it is not a universal forward-error bound.
Smaller matrices retain the original operation order. FMA and warp reductions
on the larger-matrix path change rounding, with independent CPU factorization,
inverse residual, supplied-tape and complete Opt numerical checks under #550.

## Supported scope and checks

The current runner requires Gutzwiller/Jastrow projection, `NExUpdatePath`
0, 1 or 2 (3 with general orbitals), or [projected paths 4–6](gpu-resident-model-support.md#projected-update-paths-46)
for real or complex orbitals without local spins or BackFlow. General orbitals allow paths 4 and 5.
Path 6 requires normal orbitals. For two devices see [direct Opt](#two-device-direct-opt-1244). Normal orbitals
need `2Sz=0` and conserved spin in each operator pair. SR is direct (`NSRCG=0`) or C's conjugate
gradient (`NSRCG≠0`, #670). Local spins (#660), DH2/DH4 doublon-holon
factors (#665), RBM factors (#667, #1037) and OptTrans weights (#674, #1031) are
supported with real normal orbitals. Complex normal orbitals (#678) are
supported with Gutzwiller/Jastrow and DH2/DH4 factors, complex QP weights and
coefficients, OptTrans (#1031), local spins, exchanges and direct SR or [SR-CG](#complex-sr-cg-1109). Real general orbitals / FSZ (#714) are
supported with Gutzwiller/Jastrow factors, OptTrans, any `2Sz`, local spins, exchanges,
local spin flips (`NExUpdatePath=3`, path 2 with `2Sz=-1`), spin-flip
operators and direct SR or [SR-CG](#real-fsz-sr-cg-1105). Complex FSZ (#714) is supported with
Gutzwiller/Jastrow and DH2/DH4 factors, OptTrans, complex QP weights and coefficients, exchanges,
local spin flips and direct SR or [SR-CG](#complex-sr-cg-1109). Grouped execution returns errors.

### General orbitals / FSZ (#714)

Julia GPU rejects FSZ ("CUDA requires sz-conserved orbitals",
`ext/cuda_state.jl:38`), so this is new functionality validated against the
Rust CPU C-order FSZ path. The physics is C's real FSZ path
(`iFlgOrbitalGeneral=1`, `AllComplexFlag=0`): `UpdateSlaterElm_fsz`,
`CalculateMAll_fsz_real`, `vmcmake_fsz_real.c`, `pfupdate_fsz_real.c`,
`calham_fsz_real.c`, `locgrn_fsz_real.c`, `SlaterElmDiff_fsz` and
`calgrn_fsz.c`.

- **Encoding.** An FSZ walker slot stores `rs = site + spin*Nsite` (C
  `EleIdx + EleSpn*Nsite`), so the spin belongs to the electron and can
  change. Kernels that map a slot to its Slater row take a split index: `Ne`
  for normal walkers and `2Ne` for FSZ walkers. The rebuild, the paired
  factor, the counters, the derivative contraction and the cofactors are
  otherwise unchanged. The ratio and rank-two update see only `(msa, rs)`;
  C `CalculateNewPfM2_fsz` and `UpdateMAll_fsz` are the normal formulas on
  `rs`. The delayed queue and the paired factor (`2Ne >= 128`) are reused
  unchanged.
- **Slater tables.** `opt_slater_f` writes every entry of the `2Nsite x
  2Nsite` plane, `S[q][rsi][rsj] = F[a] s_a - F[b] s_b`, from the model's
  translated general orbital indices and signs (C `UpdateSlaterElm_fsz`).
  There is no spin projection: C forces `NSPGaussLeg=1` for general orbitals
  (`readdef.c:703-707`), and so does the Rust parser (#721). The sparse
  derivative basis is `dS/dF` of the same tables, so `opt_derivatives`
  evaluates C `SlaterElmDiff_fsz` unchanged.
- **Initialization.** The Julia label-permutation contract with C
  `makeInitialSample_fsz` spins: labels below `Ne + 2Sz/2` (`Ne` for
  `2Sz=-1`) are up. For `2Sz ∈ {0,-1}` the draws equal those of the normal
  contract.
- **Proposals.** For paths 0–3 without [explicit weights](gpu-resident-model-support.md#explicit-path-2-update-weights),
  [`Proposer::ordinary`](../../gpu/mvmc-gpu-cuda/device/src/interval/proposal.rs) uses five words.
  Word 0 picks the slot `w0 % (2Ne)` and word 4 is the acceptance uniform.
  Word 3 selects exchange if `u3 < p_ex`, local spin flip if
  `u3 < p_ex + p_lsf`, and a hop otherwise. `(p_ex, p_lsf)` is `(0, 0)`,
  `(0.5, 0)` and `(1, 0)` for paths 0-2, `(0.5, 0.5)` for path 2 with
  `2Sz=-1`, and `(0.25, 0.25)` for path 3 (KondoGC: hop 1/2, then exchange or
  flip 1/2 each). Paths 0-2 keep the Julia exchange threshold.
  - `2Sz ≥ 0`: a hop keeps the slot's spin (C `makeCandidate_hopping_csz`),
    destination rank `w2` among the empty non-local sites of that spin.
  - `2Sz = -1`: word 1's top bit stands for C's `genrand_real2()<0.5` in
    `vmcmake_fsz.c`. With 0 the electron hops to any empty non-local
    `(site, spin)` (`makeCandidate_hopping_fsz`); with 1 a conduction spin
    flips in place (`makeCandidate_LocalSpinFlip_conduction`).
  - An exchange uses partner slot `w2 % (2Ne)` and requires opposite spins
    on two singly occupied sites (`makeCandidate_exchange_fsz`).
    For real Opt without local spins the [hop kernel](../../gpu/mvmc-gpu-cuda/device/src/interval/real.rs)
    uses C's two-electron ratio and inverse update (`CalculateNewPfMTwo2_real`
    and `UpdateMAllTwo_real`, #739) when the planes permit it.
    Complex Opt and local-spin Opt use full Pfaffians and refactor on accept.
  - Local spin flip: the slot's spin turns in place, valid on a local-spin
    site (`makeCandidate_LocalSpinFlip_localspin`). It is a one-slot move,
    scored and updated as a hop (C `CalculateNewPfM2_fsz`,
    `UpdateMAll_fsz`).
  - An invalid proposal consumes its five words and is skipped. This keeps
    every proposal symmetric. C redraws until a candidate is valid, which is
    not symmetric for the conduction flip and the exchange; the GPU contract
    does not reproduce that.
- **Projection.** An on-site spin flip or exchange preserves the
  Gutzwiller and charge Jastrow counters. It can change the
  [spin Jastrow factor](../../gpu/mvmc-gpu-cuda/device/src/interval/projection.rs). A spin-changing
  hop between sites also changes charge as an ordinary hop does.
- **Operators.** FSZ operators hold `rs` positions, `(dest1, src1, -,
  dest2, src2, -, pairs)`. Spin-flip Transfer (C `GreenFunc1_fsz2`),
  spin-changing InterAll (`GreenFunc2_fsz2`), OneBodyG with `s≠t` and
  general TwoBodyG/TwoBodyGEx use the normal resolve/ratio kernels, with
  [`resolve`](../../gpu/mvmc-gpu-cuda/device/src/opt/moves.rs) looking up both spins in the slot map.
- **SR and gauge.** Direct SR and C `SyncModifiedParameter` (Slater rescale)
  are unchanged.
- **Complex FSZ** (sub-milestone (c), C `vmcmake_fsz.c`, `pfupdate_fsz.c`,
  `calham_fsz.c`, `locgrn_fsz.c`): the complex tables of the complex normal
  path (#678) with `rs`-encoded slots. `opt_slater_f_c` builds the complex
  table. The complex sampler draws FSZ proposals through the shared
  `Proposer::ordinary` or [`Proposer::projected`](gpu-resident-model-support.md#general-orbitals-on-paths-4-and-5).
  It applies immediate rank-two updates as for complex normal orbitals.
  The complex energy, Green, derivative and cofactor kernels take the
  same split index and `rs` operators. C `SlaterElmDiff_fsz`
  writes `O` and `i O` into the two component slots, as `SlaterElmDiff_fcmp`
  does, so the complex SR system (`2*NPara` real components) is unchanged.
  Real and complex walkers use the same local mask, including KondoGC
  and weighted local and pair flips (#1027).
- **Not supported with FSZ** (rejected before allocation): RBM (C FSZ has
  none).
  Normal orbitals with `2Sz≠0` or `NExUpdatePath=3` stay
  rejected, because C requires general orbitals for them
  (`readdef.c:691-696`; the normal C sampler has no local spin flip).

See `gpu/mvmc-gpu-cuda/tests/fixtures/fsz/README.md` for inputs, bounds and
timings.

### Complex normal orbitals (#678)

Julia GPU rejects complex parameters (`ext/cuda_state.jl:39`), so this is new
functionality validated against the Rust CPU C-order complex path. The
sampler keeps the Julia GPU tape contract. The physics is C's complex normal
path (`AllComplexFlag≠0`):

- **Layout.** Parameters, Slater tables, inverses, Pfaffians, QP weights,
  overlaps and Hamiltonian coefficients are interleaved `(re, im)` FP64
  pairs ([`Complex`](../../gpu/mvmc-gpu-cuda/device/src/pfaffian/scalar.rs)). As in C `LogProjVal` and
  `LogProjRatio`, projection factors use the real components. The gauge
  refreshes the sampler's real projection copy.
- **Rebuild.** [`interval_complex_factor`](../../gpu/mvmc-gpu-cuda/device/src/interval/rebuild.rs)
  gathers each occupied plane `A`. For ordinary Slater tables it writes
  `A[i,j] = -S[rs[j],rs[i]]` without conjugation. It calls
  [`body_c64`](../../gpu/mvmc-gpu-cuda/device/src/pfaffian/batched.rs), which also backs the standalone
  `pfinv_c64` entry. Even orders from 64 try paired panels first.
  Smaller planes and failed panel attempts use the upper-triangle
  PFAPACK sequence. For a valid plane, `interval_complex_commit` stores
  `Pf(A)` unchanged and negates the inverse, giving `InvM = -A⁻¹`.
  It records validity per plane and requires a finite nonzero total overlap.
  BackFlow also requires every factorization to succeed.
- **Sampling.** [`interval_complex_hop` and its variants](../../gpu/mvmc-gpu-cuda/device/src/interval/complex.rs)
  use the same proposal selector as real walkers. For a single hop on
  valid planes without BackFlow, the Rust port of C `CalculateNewPfM2` uses the stored
  column `InvM[j,a]` to form `-Pf(A) sum_j InvM[j,a] S[rs[a],rs[j]]`.
  The log acceptance ratio doubles the sum of the projection change,
  the real RBM log change and the change in `log(|ip| + 1e-100)`.
  The rank-two update is immediate. Exchanges and walkers with invalid
  planes use [full Pfaffians](../../gpu/mvmc-gpu-cuda/device/src/pfaffian/dense.rs)
  and refactor on acceptance.
- **Observables.** Operator values are C `locgrn.c`'s
  `conj(ProjRatio ip_new / ip)`, i.e. `<psi|O|x>/<psi|x>`; the local energy is
  `sum_t c_t v_t` with complex Transfer/InterAll coefficients (C `calham.c`).
  PhysCal's TwoBodyGEx row is C `calgrn.c`'s `G1[idx0] conj(G1[idx1])`, and
  `PhysCalResult` reports the imaginary parts in `*_imag`.
- **Derivatives.** C `SlaterElmDiff_fcmp`: `O_k = -sum W_q coeff Pf_q
  invM[j][i] / ip` for d/dRe, and `i O_k` for d/dIm; the projection slots are
  the counters and 0 (C `vmccal.c`). Invalid planes use the exact complex
  minors.
- **SR.** C's complex `StochasticOpt` solves a real system over `2*NPara`
  components: `S_ij = Re<O_i^* O_j> - Re<O_i> Re<O_j>` and
  `g_i = -2 dt (Re<e O_i> - Re<e> Re<O_i>)` (`stcopt.c`, `stcopt_dposv.c`).
  With the stacked real matrix `D = [Re O; Im O]` (`2W x 2NPara`),
  `Re<O_i^* O_j> = (D^T D)_ij / W`, `Re<O_i>` is the mean of the first `W`
  rows and `Re<e O_i> = (D^T [Re e; -Im e])_i / W`. The direct-SR kernels and
  the Cholesky solve run unchanged on `D`; the parameter update adds the
  solution to the interleaved parameters, slot for slot.
- **Gauge.** C `SyncModifiedParameter` with complex parameters (`opt_gauge_c`):
  `shiftGJ` on the real parts, then the Slater block scaled by
  `D_AmpMax / max|z|` (`cabs`).
- Complex Opt supports direct SR and SR-CG (#1109), including BackFlow (#1113). PhysCal ignores `NSRCG`.
  A complex `ParaQPTrans` weight in real mode stays rejected; C's real path
  and Julia GPU take its real part.

See `gpu/mvmc-gpu-cuda/tests/fixtures/complex/README.md` for inputs, bounds
and timings.

### Doublon-holon factors DH2/DH4 (#665)

Julia GPU rejects DH (`ext/cuda_state.jl:41-42`), so this is new functionality
validated against the Rust CPU C-order path. The sampler keeps the Julia GPU
tape contract; the physics follows C `projection.c` and `parameter.c`:

- Setup uploads DH2 `[n2][Nsite][2]` followed by DH4 `[n4][Nsite][4]`.
  [`resident_dh_index`](../../gpu/mvmc-gpu-cuda/device/src/resident/occupation.rs) skips singly occupied
  centers. For table `x` among `N` tables of the same width it selects
  `offset + x + (charge/2 + 2*count)*N`. A holon counts neighboring doublons
  and a doublon counts neighboring holons, as in C `MakeProjCnt`.
- Real and complex FSZ (#1009, #1029) use the same tables and counters. To reconstruct the
  pre-hop occupation, the sampler restores the source spin and clears the
  destination spin independently. An on-site spin flip preserves charge.
  The tenferro stream retains the tables and runs the existing counter
  kernels. Site-dependent integer bin selection and ordered reductions
  stay in CUDA, with no per-hop transfer or additional solver.
- `opt_counts` adds the DH counters; projection derivatives are the counters.
- For a hop, [`Projection::dh_change`](../../gpu/mvmc-gpu-cuda/device/src/interval/projection.rs)
  sums `P[after] - P[before]` over every table and center in a fixed
  reduction order. An exchange changes no DH counter.
  [`Projection::delta`](../../gpu/mvmc-gpu-cuda/device/src/opt/moves.rs) includes the same change for
  one- and two-move operators in the Hamiltonian, Green functions and
  full-Pfaffian fallback.
- `opt_gauge` and `opt_gauge_c` apply C `SyncModifiedParameter`: `shiftDH2`/`shiftDH4` per
  d/h generator, the summed shift added to the Gutzwiller factors, then
  `shiftGJ`, with the flags of C `SetFlagShift`.
- Complex models (#1029) read the real component of each DH parameter as in
  C `LogProjRatio`. The shared gauge routine shifts only those components
  and leaves the imaginary parts intact. The DH block follows charge and
  spin Jastrow. Only charge Jastrow participates in the GJ shift.
  The same occupation counters apply to spin-changing FSZ moves and to
  projected pair hops, which restore both spins when computing the old counts.

See `gpu/mvmc-gpu-cuda/tests/fixtures/dh/README.md` for inputs, bounds and timings.

### RBM correlation factors (#667, #1037)

Julia GPU rejects RBM (`ext/cuda_state.jl:40`), so this is new functionality
validated against the Rust CPU C-order kernels. The sampler keeps the Julia GPU
tape contract. C 1.5.0 includes the RBM factor in sampling and local
energy for both real and complex normal orbitals (#818). The earlier
real-path omission in C 1.4.0 is historical.

- The parameter layout is C's: projection, RBM (`NRBM`, nine sections in C
  order), Slater, optional OptTrans. RBM requires normal orbitals without
  BackFlow. Generic `Nneuron` adds neutral fields (#1119). Complex PhysCal
  also supports first-step Lanczos modes 1 and 2 (#1039). Every
  present section must be completely mapped, as the C readers require.
- Index tables (physical counters per site, family, hidden coefficient and
  couplings per neuron) and the coefficients are uploaded once at setup
  for the [resident RBM routines](../../gpu/mvmc-gpu-cuda/device/src/resident/rbm.rs). Each walker
  keeps its hidden fields `theta[w][h]` on the device.
- `opt_rbm_theta` evaluates C `MakeRBMCnt` after initialization and after
  every SR update (C rebuilds at each `VMCMakeSample`); an accepted hop or
  exchange applies C `UpdateRBMCnt` (an exchange is two hops). Both use C's
  operation order without FMA for each component.
- A proposal adds C `LogRBMRatio` to the projection log-ratio: the physical
  layer in counter order, and for each real neuron `|θ'|-|θ|+log((1+e^{-2|θ'|})/(1+e^{-2|θ|}))`,
  reduced over the block. C takes one `log` per block product instead; the
  complex path folds by the sign of the real part and accumulates complex
  log ratios per neuron. Only the real part enters acceptance. Green functions
  include the phase before conjugating the complete ratio, so multiples of
  2π from the principal logs cancel. The kernels apply the ratio to one- and
  two-move operators (right pair first), so energies, Green functions and the
  full-Pfaffian fallback include it.
- For same-spin `c†ᵢ cⱼ c†ₖ cₗ`, C 1.5.0 `GreenFunc2` reduces a surviving
  term with `j=k` to `l→i` and one with `i=l` to `j→k` with a minus sign
  (#1124). The Pfaffian slot permutation supplies the sign. Both CUDA paths
  apply only the reduced hop to the saved field. Passing through the shared
  site can lose a unit bias when its charge coupling is 2⁵⁴. This local
  choice of indices depends on fermionic operator order and needs no
  tensor contraction, global scratch or additional tenferro launch.
- `opt_rbm_diff` uses the C `RBMDiff` order for tied indices. Complex mode
  writes both O and i O to the stacked real and imaginary rows consumed by
  the tenferro SR products. After SR the gauge leaves RBM unchanged and
  refreshes both lanes of the device coefficients before rebuilding fields.

The CUDA backend of tenferro 0.15.1 exposes
[`tanh_read`](https://github.com/tensor4all/tenferro-rs/blob/v0.15.1/crates/tenferro-gpu/src/cuda/structural.rs#L7759)
and [`scatter_read`](https://github.com/tensor4all/tenferro-rs/blob/v0.15.1/crates/tenferro-gpu/src/cuda/structural.rs#L6112).
The upstream `t4a-cuda-kernels` 0.5.1 package uses atomic additions for
repeated indices in its additive scatter (`cuda/src/gather_scatter.cu`).
The [Rust derivative kernel](../../gpu/mvmc-gpu-cuda/device/src/opt/derivatives.rs)
evaluates complex tanh with scaled sinh and cosine terms and
accumulates tied coefficients in C order without another device buffer.
The Opt and PhysCal `complex_tests` combine the L16 inputs with all nine
RBM sections, including imaginary coefficients, and check supplied proposals
and nonzero phases against the CPU. The full-endpoint test checks one-,
two- and three-hop operators with independent recounts.

See `gpu/mvmc-gpu-cuda/tests/fixtures/rbm/README.md` for inputs, bounds and timings.

[Additional and wide neurons](../../tests/fixtures/rbm_818/neuron-counts.md)
cover initialization, C RNG checks and a 4097-neuron charge layer. The
real initializer divides by the sum of all four neuron counts. Only
families with hidden biases or couplings need device fields. The
allocation estimate includes the index table, separate coefficient
buffer and each walker’s hidden fields. The host checks the x grid size
before allocation. The `opt_rbm_theta` kernel uses a `usize` linear index.

### OptTrans weights (#674)

Julia GPU rejects variational OptTrans (`ext/cuda_state.jl:43`), so this is
new functionality validated against the Rust CPU C-order kernels. The sampler
keeps the Julia GPU tape contract; the physics follows C `qp.c`, `slater.c`,
`vmccal.c` and `parameter.c`:

- **Layout.** The `NQPOptTrans` weights are the last parameter block, after
  projection, RBM and Slater (C `setmemory.c:334`). The planes are
  `NQPFull = NQPFix * NQPOptTrans` with `q = opt*NQPFix + NSPGaussLeg*mp + sp`.
  Each Slater table composes the OptTrans map before QPTrans, with both signs
  (C `slater.c:52-90`); setup builds the plane index tables once.
- **Weights.** The fixed weights `QPFixWeight` are uploaded once at setup.
  `opt_gauge` and `opt_gauge_c` apply C 1.5.0 `UpdateQPWeight` (`qp.c:236-247`),
  `QPFullWeight[i*NQPFix+j] = OptTrans[i] * QPFixWeight[j]`, after every SR
  update and before the rebuild, so sampling, energies and derivatives always
  use the current weights. There are no new transfers.
- **Derivatives.** `opt_derivatives` writes C `calculateOptTransDiff`
  (`vmccal.c:1023-1039`), `O_i = sum_j QPFixWeight[j] Pf[i*NQPFix+j] / ip`,
  summed in C's order and divided as C does. An invalid plane publishes
  `Pf = 0` (#573). Complex derivatives store both `O_i` and `i O_i` (#1031).
  The Slater derivatives use every composed plane in both normal and FSZ
  models, as in C 1.5.0 `SlaterElmDiff_fcmp` and `SlaterElmDiff_fsz` (#1032).
- **Gauge.** In C 1.5.0 `SyncModifiedParameter` (`parameter.c:222-247`), the Slater
  rescale covers the Slater block only, and then
  `OptTrans *= 1/max|OptTrans|`. If the maximum is zero, the weights are not
  scaled, as in the Rust C-order sync (C would divide by zero).
- **Activation and flags.** An `OptTrans` definition activates the weights
  in resident execution. C uses `-o`. C 1.5.0 `GetInfoOptTrans` sets the real
  component flag of each weight and clears the imaginary flag. An imaginary
  component from a complex restart or overlay participates in the overlap
  and normalization. It receives no independent SR update.
- **Conditioning.** For multiple static planes, one device warp per plane
  checks the largest absolute components of the occupied matrix and inverse
  once per measurement. If their product times `2*Ne*epsilon` reaches one,
  the walker uses full endpoint Pfaffians for operator ratios. This avoids
  cancellation between inverse products on nearly singular planes. The mask
  costs four bytes per plane and leaves sampling and cofactor flags unchanged.

PhysCal uses the normalized input weights (C normalizes them at setup for both
modes, `vmcmain.c:278`) and never changes them. See
`gpu/mvmc-gpu-cuda/tests/fixtures/opttrans/README.md` for inputs, bounds and
timings.

### SR-CG (`NSRCG≠0`, #670, #694)

Julia GPU Opt rejects CG SR (`ext/cuda_runners.jl:27-28`). The Rust CPU
`mvmc_core::sr::cg::SampledSrOperator` and the [Rust device kernels](../../gpu/mvmc-gpu-cuda/device/src/opt/cg.rs)
follow C `StochasticOptCG_real` and `StochasticOptCG` (`stcopt_cg_impl.c`).
The [host driver](../../gpu/mvmc-gpu-cuda/src/opt/cg.rs) enqueues the following stages.

- `cg_moments` forms `<O>`, `<OO>_ii`, `<HO>` and `<H>`. One thread per
  parameter sums the samples in order. Unit weights give `Wc` equal to the
  sample count. Reweighted runs use the sum of the sample weights.
- `cg_prepare` applies C's diagonal cut. The maximum is non-absolute and
  starts at `S_00`; a parameter is cut when `S_ii < max * DSROptRedCut`, and
  `OptFlag` also applies. It then forms `g = -(2 dt)(<HO> - <H><O>)` and sets
  `x = 0`, `d = r = g`, `delta = r.r`. The threshold is
  `DSROptCGTol^2 nSmat^2` and `max_iter` is `NSROptCGMaxIter` or `nSmat`.
- Each iteration forms `q = S d`. With one derivative column per sample,
  `cg_ty` computes `y = O^T d` and `<O>.d`. Then `cg_oy` computes
  `q = O y / Wc - (<O>.d)<O> + DSROptStaDel diag(S) d`.
  In plain CG, `cg_iterate` updates `alpha`, `x`, `r`, `beta`,
  `delta = beta*delta` and `d`.
- Every 20th iteration, `cg_alpha` runs instead, followed by `r = g - S x`
  (`cg_refresh`), as in C.
- A mask selects the same active entries as C's compacted index arrays.
  Inactive entries contribute zero. The Rust kernels round products
  separately before adding them in the elementwise updates.

**Residency.** The device sets a stop flag on breakdown, when
`iter >= max_iter` or when `abs(delta) < threshold`.
The host enqueues an upper bound, `NSROptCGMaxIter` or `np >= nSmat`
iterations. Once the flag is set, the remaining kernels return at once, so
there is no per-iteration host read.

- The 20-step loop has no explicit transfers and one synchronization.
  These counts exclude setup and the final result reads.
- CG never forms the `np x np` Gram matrix or the Cholesky workspace.
- Scratch includes `7 np + rows` doubles, an active mask, solver state and diagnostics.
  For ordinary real inputs `np = NPara` and `rows` is the sample count.
  Complex inputs double both dimensions.
- The no-op tail costs about 3 launches per iteration. At L128
  (`nSmat = 772`, about 470 iterations) a solve takes 12 ms.

**Results and failures.** `OptResult::cg_iterations` returns C's iteration
count or status for each step. `OptResult::cg_no_active` and the trailing
`cg_no_active` column of resident `zvo_SRinfo.dat` distinguish an empty
active set from an active solve that converges in zero iterations. Both
have C CG info 0. If any step was empty, the runner emits the C 1.5.0
warning once after the final result read. The device carries the marker in
the existing per-step status, with no additional transfers or synchronization.
`cg_finish` records the first solver's status and the optional fallback
status separately. On a failed final solve with `NSRCGAbortOnFail` enabled,
it sets `RESIDENT_CG_FAILED` (8). Otherwise a nonfinite active increment
sets `RESIDENT_CG` (7), corresponding to C's `info=1`. Both errors prevent
the parameter update.

### Direct SR Cholesky on tenferro 0.13.0 (#860)

The comparison below records the 0.13.0 investigation. The
[current GPU workspace](../../gpu/mvmc-gpu-cuda/Cargo.toml) pins tenferro 0.17.0
(see the [0.17 audit](tenferro-017.md)).
Resident direct SR keeps the upper-triangle `Dpotrf/Dpotrs` sequence in
`tenferro-ext`. Its two device status words are consumed by `opt_update`
on the same stream before parameters can be published. The production
runner reads the latched failure only when collecting the final result.

The public tenferro-linalg 0.13.0 CUDA Cholesky clones the input to device
workspace, calls lower-triangle `potrf`, downloads the device I32 solver
status and synchronizes that stream before returning the result. A single
unbatched factorization therefore requires one 4-byte status download and
one host wait even when its inputs and factor are GPU tensors. Two public
triangular solves can consume that factor on the device, but cannot remove
the earlier wait. The public factorization also converts a positive info
value into a host nonconvergence error, discarding the leading-minor index.
See [the GPU factorization source](https://docs.rs/crate/tenferro-linalg/0.13.0/source/src/gpu/linalg.rs)
and [the raw download implementation](https://docs.rs/crate/tenferro-gpu/0.13.0/source/src/cuda/raw.rs).

The ignored CUDA comparison uses well-conditioned FP64 systems with known
solutions. It resets the raw operands from device copies before each
in-place solve and checks both results outside the timed region. The
upper-only control supplies an inconsistent lower triangle. The raw
upper solve succeeds, while the public lower factorization returns a host
nonconvergence error. For a separate indefinite system, the raw path
returns factorization status 2 and solve status 0 in the two device words.

| Matrix dimension | Raw upper factor and solve (µs) | Public lower factor and two triangular solves (µs) |
| ---: | ---: | ---: |
| 64 | 286 | 374 |
| 256 | 636 | 1,274 |
| 768 | 4,237 | 7,250 |

Measurements are wall time per solve, medians of seven warmed batches
of 16 solves on witch (RTX 3060, CUDA 12.9.1, driver 580.196.07,
Rust 1.99.1, `test` profile). The host was shared with other builds.
The raw timing includes its device copies and one terminal synchronization
per batch, with zero host transfers. The public timing includes its per-factor
status wait and one terminal synchronization per batch. Setup and final
validation transfers are outside both timings. This is a solver comparison
using synthetic systems rather than an end-to-end Opt benchmark.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 cargo nextest run \
  --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --locked \
  --test cholesky_residency --run-ignored all --success-output final
```

A tenferro replacement needs a public same-stream FP64 factor/solve entry
with an explicit upper triangle, caller-owned or reusable device workspace,
and device-resident factorization and solve status words. Its call must
enqueue without downloading status or synchronizing the stream so the
parameter-update kernel can inspect both words. Compare the resulting
numerics, failure propagation and warmed end-to-end resident Opt timing
before replacing the current calls.

**Validation** (`opt::cg_tests`). The references are the CPU CG on the GPU's
own derivatives and energies, and a second CPU run with the samples in
reverse order. The reordered run is the same operator with a different
summation order, so it measures CG's own rounding sensitivity.

- **Moments and gradient.** These match the host C-order sums within 4-8 ulp
  (same operations in the same order). The active set and `nSmat` are exact;
  the cut margin is reported.
- **Stopping rule.** It is checked exactly on the device's own `delta`
  trace: every completed iteration started at `delta >= threshold`, and the
  loop ended at `max_iter` or below the threshold.
- **Iteration count.** It equals the CPU count whenever the stop falls in
  the deterministic regime. This holds for `NSROptCGMaxIter` 7, 25 and 40,
  for tolerances 1e-4 and 2e-5 (3 and 10 iterations), and for 1e-3
  (0 iterations).
- **Deterministic regime.** The two runs differ only in reduction order, a
  relative perturbation of at most `(W + nSmat) eps` per operation. The
  per-iteration `delta` must agree within `8 k kappa (W + nSmat) eps`. Here
  `kappa <= 2 lambda_max / (DSROptStaDel min S_ii)`; the lower eigenvalue
  bound is rigorous because the covariance is positive semidefinite, and
  `lambda_max` comes from power iteration. Observed: L16 3e-9 against a
  budget of 7e-7 through iteration 21, and L128 4e-5 against 1e-4 through
  iteration 33.
- **First divergence.** Once `||r||` has fallen well below `||g||`, CG
  amplifies rounding about 10x per iteration. The CPU's reordered run then
  diverges from the CPU run as much as the GPU does: from iteration 22-23
  (L16), 12 (DH L16), 17 (RBM L16) and 34-35 (L128). The first jump comes
  from the explicit residual refresh at iteration 20. Iterates are compared
  only before the reordered run reaches 1/64 of the budget.
- **After the divergence.** Counts that end inside the amplifying regime
  differ legitimately. With the default tolerance at L128 they are GPU 440
  and CPU 473 (the reordered CPU run also differs), and both runs satisfy
  C's stopping rule.
- **Solution.** With true residuals `r = g - S x` evaluated on the host,
  `||x_gpu - x_cpu|| <= (||r_gpu|| + ||r_cpu||) / lambda_min`. Observed
  relative differences are 1.5e-3 (L16, 100 iterations) and 7.6e-4 (L128)
  after the divergence, and below 6e-15 when the run ends first.
- **Residual drift.** The device's true residual stays within its
  recurrence residual plus `8 k (W + nSmat) eps (||S|| ||x|| + ||g||)`.
- **Failure and repeatability.** A NaN local energy gives a NaN `delta`,
  which never passes C's stop test. The run reaches `max_iter`, the device
  latches status 7, and the parameters are unchanged. 20-step runs repeat
  exactly after an interleaved run.

**CG products and early stop** (#859). The resident CG keeps `cg_ty` and
`cg_oy`. Both kernels read the device stop flag before reading the sampled
matrix. The host submits a bounded iteration envelope once, including the
optional fallback. Public tenferro 0.13.0 TensorDot cannot predicate the
contraction on that device flag. A host-side predicate would need a transfer
and a synchronization inside the loop.

The test `resident_cg_tensor_product_active_and_stopped_costs` compares the two
guarded kernels with unconditional public typed FP64 `O^T v` and `O y` on
64-walker inputs. Inactive rows in `v` are zero. An untimed correction applies
the nonzero sample mean, inverse walker count, diagonal shift and output mask
and checks the resulting product against the existing kernels. The timed
public pair is a lower bound for a complete device implementation. The stopped
control checks that the guarded kernels preserve the output. Every measured
batch moves zero bytes across the host/device boundary and synchronizes once
at the end.

On a GeForce RTX 3060 with CUDA 12.9.1, cuTENSOR 2.9.0 and tenferro
0.13.0, these are the median host wall times per pair from seven warm
batches of 128 pairs:

| Parameters | Guarded active (µs) | Guarded stopped (µs) | Public pair (µs) |
| --- | ---: | ---: | ---: |
| 100 (L16 shape) | 11.833 | 5.237 | 14.890 |
| 772 (L128 shape) | 13.492 | 4.909 | 15.221 |

The public pair costs more even while CG is active, and costs 2.8–3.1×
as much after a stop. The same test timed two complete Opt updates with
64 walkers, warm after one untimed repetition, using a 25-iteration
envelope. With both solves reaching the cap (status `[-26, -26]`) or both
stopping immediately (status `[0, 0]`), the existing loop took 3.387 or
2.375 ms at L16 and 52.483 or 51.291 ms at L128. Sampling remains part of
these totals. Both cases moved zero bytes and synchronized once in the loop.

With CUDA and the cuTENSOR shared library available to tenferro, rerun the
measurement from the repository root using:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 cargo nextest run \
  --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --locked --lib \
  --run-ignored all --test-threads 1 --success-output final \
  -E 'test(resident_cg_tensor_product_active_and_stopped_costs)'
```

CG tests at L16 also compare the fixed-input CPU residual and status for
plain CG and DiagScale, including fallback in both directions and exhaustion
of both solves. A future public contraction could be reconsidered if the
backend supports device-conditioned execution with the same transfer budget.

**DiagScale, fallback and RescaleSmat** (#694). C 1.4.0 adds these to
`StochasticOptCG_real`; Julia GPU has none of them, so the reference is again
the CPU port (`SampledSrOperator::solve_variant` and `stochastic_opt_cg`).

- **DiagScale** (`NSRCG 2`, or `useDiagScale 1` with `NSRCG 1`;
  `stcopt_cg_impl.c:352-480`). `cg_prepare` sets `x = 0` and leaves the
  start to `r = g - S x`, formed by the operator kernels (`cg_ty`, `cg_oy`)
  as in C; `cg_diag_init` then forms `d = M^-1 r` and `delta = r.d`. The
  preconditioner is `M_ii = (1 + DSROptStaDel) S_ii`, clamped to
  `+-1e-12`, with `1 + DSROptStaDel` evaluated on the host as in C. Each
  iteration ends with `q = M^-1 r`, `delta_new = r.q`, `delta = delta_new`
  and `d = q + beta d` (`cg_direction` with `diag = 1`). The breakdown
  guards, the 20-iteration refresh and the status are those of the plain
  solve.
- **NSRCGFallback** (`:203-269`). The host enqueues a second bounded solve
  of the other variant. `cg_fallback` runs it only when the first status is
  negative; it then resets `x = 0` (C reinitializes `VecCG`) and keeps the
  first status. Otherwise every kernel of the second solve returns at once.
  `cg_finish` reports the first status as the `zqp_SRinfo.dat` info, as C
  does (`info = -(fallback_iter+1)`), and the fallback status separately
  (`OptResult::cg_fallback`). The abort policy follows C: without the
  fallback a failed solve aborts with `NSRCGAbortOnFail`; with it, the run
  aborts only when the fallback solve fails too.
- **RescaleSmat** (`:772-875`, called before `StochasticOptCG_real` by
  `stcopt_cg.c:58-61`). The Slater block is `Para + NProj + NRBM + NProjBF` to
  `+ NSlater`, before OptTrans (`cg::rescale_block`). The host skips the
  kernels where C returns at once (`NProj <= 0`, `NProj >= NPara`,
  `NSlater <= 0`). `cg_rescale` forms C's `get_absmax` over the projection
  and Slater variances. It returns without rescaling below `1e-10` for the
  projections and clamps the Slater maximum to `1e-10`. It then scales
  `<OO>_ii` by `rescaleOO`, `<O>` and `<HO>` by `rescaleO = sqrt(rescaleOO)`,
  recomputes the Slater variance, and divides the device Slater parameters by
  `rescaleO`. `cg_rescale_samples` scales the stored derivatives. The
  derivatives are recomputed at the next observation, as in C.
- **Scope.** Real and complex normal and general orbitals support CG. BackFlow Opt supports both solvers (#1113).

**Validation** (`opt::cg_tests`, #694). The checks of the plain solve apply
to each solve, with these additions:

- **Operator kappa.** For DiagScale, the budget uses the kappa of
  `M^-1/2 S M^-1/2`. Its lower eigenvalue bound
  `DSROptStaDel min_i S_ii / M_ii` is rigorous for the same reason as
  above; the upper one comes from power iteration. Observed kappa: 4.5e3
  (L16), 2.0e3 (DH L16), 2.8e3 (RBM L16) and 1.2e4 (L128), against 1.2e5 to
  1.9e6 for plain CG.
- **Statuses.** Iteration counts and statuses are exact whenever the stop
  falls in the deterministic regime. That covers DiagScale with
  `NSROptCGMaxIter` 7 and 40 and tolerances 1e-4 (5 iterations) and 1e-3
  (1 iteration: DiagScale's `delta_0 = r.M^-1 r` is still above the
  threshold, as on the CPU). A failure at the limit is also exact when the
  CPU's reordered run fails there with a margin above 1e3. The device
  fallback decision is checked exactly, and the test requires the first
  solve to be determined.
- **Fallback cases (L16).** These cases were checked:
  - Plain CG at `max_iter = nSmat` gives `-101`, then DiagScale converges.
  - DiagScale fails at `NSROptCGMaxIter 4` (`-5`), then plain CG converges
    in 3.
  - Both variants fail at `NSROptCGMaxIter 6`: info `-7`, fallback `-7`.
  - A converging first solve runs no fallback.
  - A NaN local energy fails both variants at `-(0+1)`. The run aborts by
    default with nothing published, or continues with `x = 0` under
    `NSRCGAbortOnFail 0`.
- **RescaleSmat.** The rescale decision is exact. The ratios agree with the
  host `get_absmax` ratio within `max a / max_proj + max a / max_slater +
  4 eps`, where `a` is the moment bound above; the observed difference is 0.
  The rescaled moments, stored derivatives and divided Slater parameters
  agree within the moment bounds plus that ratio error. Inputs: L16, DH L16
  (block 31..47), RBM L16 (85..101), OptTrans L16 (9..25) and L128
  (260..772), each with both variants. Two edited inputs cover C's
  data-dependent branches: zero projection derivatives (no rescale) and zero
  Slater derivatives (clamped, `rescaleOO = 1.7e10`).
- **Complete step.** `mvmc_core::sr::cg::stochastic_opt_cg` runs on the host
  moments and samples of the same step, covering RescaleSmat, the variant
  and the fallback. Its update equals the oracle's within 2 eps per
  parameter. The device parameters plus increment agree with it within the a
  posteriori solution bound plus the rescale rounding.
- **Observed.** DiagScale converges in 76 iterations on L16 (plain CG
  reaches its limit of 100) and in 21 on L128 (plain CG takes about 470). The
  GPU-CPU relative solution difference is below 1.3e-7 after DiagScale
  converges, and below 3e-12 when the solve ends in the deterministic regime.

**Timing** (RTX 3060, CUDA 12.9 image `b129bd583bbe`). The workload is seed
79, 64 walkers, warmup and interval of 128 proposals per walker, and 20 steps.
GPU times are warm complete namelist API calls
(`resident_cg_opt_repeats_twenty_steps`). The CPU time is the release `mvmc`
CLI (C-order runner, one thread, wall time including output). It runs with
`NVMCSample 64`, `NVMCWarmUp 1`, and `NVMCInterval 8` (L16) or `1` (L128).

| Workload | GPU CG | GPU direct | CPU CG | CPU direct |
|---|---|---|---|---|
| L16 (`nSmat` 100) | 0.14 s | 0.11 s | 0.45 s | 0.45 s |
| L128 (`nSmat` 772) | 1.49 s | 1.36 s | 14.7 s | 14.1 s |

At L128, the GPU runs 444-537 iterations per step and the CPU 509-684. The
counts differ because the samples differ.

After #694 the plain CG series is unchanged: L16 0.142 s and L128 1.484 s
warm, with the same per-step statuses. With `NSRCG 2`, `NSRCGFallback 1` and
`RescaleSmat 1`, L128 takes 1.39 s (19-24 DiagScale iterations per step, no
fallback) and L16 0.14 s. With plain CG, the fallback and RescaleSmat, L16
takes 0.17 s: every step falls back from `-101` to DiagScale. All of these
series keep 0 transfers and 1 synchronization.

### Local spins and exchange proposals (#660)

Real and complex walkers share the mask stored in a tenferro device buffer
(#1027). The complex sampler passes it to both block and warp variants
of the interval kernel. A weighted pair flip uses the partner site for the
second spin Jastrow change. Each spin turns in place.

The proposal mix follows Julia GPU (`ext/cuda_runners.jl:52-58`,
`cuda_sampling_update.jl:215-341`, pin `7314015`): the exchange probability is
0, 0.5 or 1 for `NExUpdatePath` 0, 1 or 2, decided by tape word 3
(`u32/2^32 < p`). This GPU contract does not reproduce the C `getUpdateType`
draw. A hop whose source is a local-spin site is invalid, and the empty
destination is ranked among the empty sites of that spin without a local spin.
An exchange picks the opposite-spin partner with word 2 and is valid when both
sites are singly occupied by opposite spins. Its overlap is recomputed from full
Pfaffians. Charge and doublon counts stay fixed, while spin Jastrow factors
can change. Accepted exchanges refactor the walker. On the real path queued
delayed updates are discarded rather than flushed, as for the #573 refactor.
Initialization ports `initial_configuration_kernel!`: a label permutation
assigns local-spin sites in site order, then each spin shuffles the remaining
sites. A uniform local-spin mask is uploaded once at setup, only when a local
spin exists; there are no new transfers during sampling. See
`tests/fixtures/localspin/README.md` for the Julia GPU fixtures and bounds. Hamiltonian
support includes Transfer, CoulombIntra/Inter, Hund, PairHop, Exchange and
spin-conserving InterAll. Failed state reconstruction or SR is reported. The per-family
[support matrix](gpu-resident-model-support.md) (#572) lists each rejected family,
its rejection site, CPU and Julia GPU status and the planned milestone order.

### Singular QP planes (#573)

An individual QP plane can be exactly singular while the weighted overlap
`sum_q w_q Pf_q` is finite and nonzero. The resident path follows the per-plane
recovery of the accepted Julia GPU reference (Julia-mVMC `7314015`):

- **Validity.** At a [scheduled rebuild](../../gpu/mvmc-gpu-cuda/device/src/interval/rebuild.rs),
  `valid[w][q]` requires a zero factorization status and a finite nonzero
  Pfaffian (`cuda_batched_inverse.jl:68`). A singular plane contributes zero.
  An invalid plane disables inverse updates for that walker. Ordinary
  sampling can continue if the total overlap is finite and nonzero.
  BackFlow and repair perform additional per-plane checks. Initialization
  resamples walkers with invalid planes (`cuda_initial_sampling.jl:118-153`).
  Initial real single-plane Opt also checks inverse conditioning (#1304).
- **Hops.** All-valid walkers use the inverse ratio and rank-two updates.
  - An accept whose candidate Pfaffian in some plane is zero or nonfinite
    refactors the walker inside the hop kernel instead of updating
    (`cuda_sampling_update.jl:343-371`).
  - A walker with an invalid plane computes every candidate Pfaffian directly
    and refactors on every accept (`:291-331`).
  - The [in-kernel refactor](../../gpu/mvmc-gpu-cuda/device/src/pfaffian/dense.rs) uses one block and
    per-walker scratch. It computes the Pfaffian and inverts the gathered
    plane by pivoted Gauss–Jordan elimination or a paired solve for selected
    extreme inputs. It checks the inverse for finite entries before
    publishing the negated, skew-symmetrized result. A refactor discards
    queued delayed updates and restarts the acceptance window.
  - Real walkers without local spins can use C's two-electron ratio and
    inverse update for an exchange (#739). They first flush pending delayed
    hop updates. Real drift repair also uses incremental exchanges with local
    spins. Complex exchanges and ordinary local-spin exchanges use full Pfaffians.
- **Energy/Green.** `opt_energy_fallback` evaluates every operator of such a
  walker with full Pfaffians of the moved configuration
  (`cuda_observables.jl:109-122,283-295`). Opt and PhysCal share it.
- **Derivatives.** For an invalid plane, `opt_cofactors` stores the exact
  cofactors `dPf(A)/dA(i,j) = (-1)^(i+j+1) Pf(A without rows/columns i,j)`
  (0-based `i<j`) where the inverse would otherwise be read
  (`cuda_sr.jl:154-187`). Valid planes keep `Pf * inverse`.
- **Failures.** A zero or nonfinite total overlap remains a hard failure and
  publishes nothing for that walker.
- **Cost.** Each fallback costs `O(n^3)` per term or per minor on one block,
  so it is meant only for exceptional walkers. On an RTX 3060, one invalid
  plane of one L128 walker adds about 5.5 s to an observation. The 8128 minors
  dominate that time. Walkers without an invalid plane skip the fallbacks after
  a mask check.

**Divergence from C.** C drops a sample whose `CalculateMAll` fails
(`vmccal.c:135-138`), and the Rust CPU/C-order path mirrors that
(`SlotStatus::Failed`). The resident GPU path follows Julia instead: such a
walker keeps contributing through cofactors and full Pfaffians. This is
deliberate under the GPU reference policy and does not change the CPU path.

### Resident failure codes

Opt and PhysCal share [one status word](../../gpu/mvmc-gpu-cuda/device/src/status.rs). Zero means
success. The first failure sets the word and later kernels preserve it.
The [host decoder](../../gpu/mvmc-gpu-cuda/src/interval/resident.rs) maps the codes to
`ResidentFailure`. The Opt result reader downloads this word first and
returns on failure without downloading the result vectors.

| Code | `ResidentFailure` | Cause |
|---|---|---|
| 1 | `Rebuild` | Failed walker rebuild or unusable total overlap |
| 2 | `Energy` | Invalid energy or observable |
| 3 | `Sr` | Direct SR factorization or solve failed |
| 4 | `Parameters` | Nonfinite parameter update |
| 5 | `Schedule` | Walkers still have proposals after the scheduled rounds |
| 6 | `Derivatives` | Nonfinite log derivative |
| 7 | `Cg` | Nonfinite active SR-CG increment |
| 8 | `CgFailed` | The final CG solve broke down or failed to converge with `NSRCGAbortOnFail` enabled |
| 9 | `BackflowImaginary` | A [real BackFlow FSZ Lanczos component](../../gpu/mvmc-gpu-cuda/device/src/opt/physcal/lanczos.rs) exceeded the imaginary-part tolerance |

`Initialization` reports an exhausted retry limit separately, without
a device code. The decoder preserves any unrecognized word as `Unknown(code)`.

### Validation and timing

The sampler rejects nonfinite proposal overlaps before committing the
configuration, inverse, Pfaffian or cached overlap (#564). Finite overlaps
retain log-space acceptance for extreme ratios and zero uniform draws.

Independent Julia fixtures cover L128 initialization, energy, derivatives and
one SR update, plus nonzero correlations and all 324 two-pair overlays on three
sites in an L64 model. See
[`opt_julia.md`](../../gpu/mvmc-gpu-cuda/tests/fixtures/opt_julia.md) for provenance
and bounds. Additional tests check the SR residual, failed-solve publication,
extreme log-space acceptance, transfer counts and repeated complete 20-step
optimizations. CPU workspace tests continue to check the C paths.

For a persistent-process E2E timing worker:

```sh
cargo build --release --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml \
  --example resident_opt_worker
# Send repetition numbers followed by "quit" on stdin.
gpu/mvmc-gpu-cuda/target/release/examples/resident_opt_worker \
  /absolute/input/namelist.def /absolute/results 320 20 128 128
```

Every timed call includes parsing, state construction, GPU initialization,
warmup, all Opt steps, final transfers and state destruction. The first call
includes kernel/library startup; warm calls reuse the execution runtime.
Result receipt serialization occurs after the timer.

### Real FSZ SR-CG (#1105)

C 1.5.0 (`fbe4d1da`) collects real general-orbital derivatives in
`vmccal_fsz.c`. The dispatch in `vmcmain.c` and `stcopt_cg.c` selects
CG by `NSRCG` and its real variant by `AllComplexFlag`. Resident Opt
now sends those same real derivative rows to the existing GPU CG solver.
`NSRCG 1` selects plain CG and `NSRCG 2` selects diagonal scaling.
Both retain the sampled rows even for `NStore 0`. BackFlow Opt supports both solvers (#1113).
PhysCal ignores the solver selection.

For a CLI check from `gpu/mvmc-gpu-cuda`, copy either
`tests/fixtures/fsz/hubbard_fsz_L16` or `tests/fixtures/fsz/kondo_fsz_2sz2`
to a temporary directory. In its modpara.def replace NSRCG with 1 or 2,
set NStore to 0 and append `NSROptCGMaxIter 500`. From that directory run

```sh
mvmc-cuda resident-opt namelist.def result --walkers 64 --steps 20 \
    --seed 79 --warmup 128 --interval 128
```

All four runs on witch (Linux x86_64, RTX 3060) recorded `solver cg`
and 20 successful steps in zvo_SRinfo.dat. The serial C executable with
one OpenBLAS thread also completed 20 steps in each case. The GPU uses
XORWOW and C uses SFMT. These jobs check the input contract and convergence.
With the default active-dimension iteration limit, both plain CG inputs
stopped at the first update without publishing a GPU result. Setting
`NSROptCGMaxIter 80` and `NSRCGFallback 1` instead triggered successful
DiagScale recovery on all 20 steps in both implementations. The initial
info stays at −81, and the GPU records the second status separately.

The numerical comparison uses the same sampled derivatives and energies
for GPU and CPU C-order CG. The one-step test checks the active set,
rescaling, residual trajectory and parameter update. It also forces
failure of both solvers at a one-iteration limit. The multi-window
test combines three groups of 32 observations. The existing bounds on
reduction order and conditioning apply. For example, the Hubbard plain
solve took 138 GPU and 143 CPU iterations. Reversing only the sampled rows in the CPU
solve gave 138. The true GPU residual was 4.84e−9 and the relative solution
difference 1.21e−6 was within the 1.93e−3 residual-based bound.

The 20-step repeatability test compares energies, parameters and solver
statuses across an intervening run with a different seed. With the same
walker count and schedule as above and the input's original NStore, each
optimization loop issued zero explicit transfers and one synchronization.
Times below are single warm runs in seconds with tenferro 0.14.0 and
cuTENSOR 2.9.0. E2E includes setup and result download.

| Input | Controls in addition to the 500 iteration limit | E2E | Loop |
| --- | --- | ---: | ---: |
| Hubbard, unconstrained spin | Plain | 0.145 | 0.140 |
| Kondo, 2Sz=2 | DiagScale, RescaleSmat, fallback enabled | 0.247 | 0.242 |

The CG product comparison was repeated on the same
device with tenferro 0.14.0. The public pair lacks the device stop flag,
mask and covariance correction. Keep the two guarded kernels on the
tenferro stream. Median microseconds per pair over seven warm batches of
128 pairs with 64 walkers were

| Parameters | Active | Stopped | Public TensorDot |
| ---: | ---: | ---: | ---: |
| 55 (FSZ inputs) | 14.258 | 10.492 | 26.664 |
| 100 | 16.468 | 9.979 | 27.246 |
| 772 | 18.635 | 10.149 | 24.984 |

To reproduce, set TENFERRO_CUTENSOR_PATH to libcutensor.so.2 and run
from `gpu/mvmc-gpu-cuda`

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 --success-output immediate \
  -E 'test(resident_cg_real_fsz) | test(resident_multi_window_cg) | test(resident_cg_opt_repeats_twenty_steps) | test(resident_cg_tensor_product_active_and_stopped_costs)'
```

### Complex SR-CG (#1109)

C 1.5.0 selects the complex solver for complex normal and general orbitals.
The resident solver treats the real and imaginary parts of each parameter
as separate components with separate flags. For W samples it uses the
existing two blocks of W derivative rows and energy [Re E, −Im E].
Each sample contributes Re O to the mean, |O|² to the diagonal and
Re(E O) to the energy product. The products use both blocks and divide by
W. Slater rescaling acts on both rows and both components per parameter.
The default iteration limit is the active dimension, so the host reserves
up to 2*NPara iterations plus the initial residual.

For a serial C check, copy the complex/hubbard_complex_L16 and
fsz/hubbard_fsz_complex_L16 fixtures to temporary directories, create
output/ and run vmc.out namelist.def with one OpenMP and BLAS thread.
Set NSROptCGMaxIter to 500 and sweep NSRCG 1/2 and RescaleSmat 0/1.
All eight runs completed 20 updates. C uses SFMT and the GPU uses XORWOW.

On RTX 3060, resident_cg_complex_matches_cpu_c_order runs the CPU solver
on the same samples. Plain CG with 64 samples kept 41 and 101 components
respectively. CPU/GPU iteration counts were 71/72 and 198/198. Reduction
order affects the final residual, so the test checks the true residual
and component updates. With 192 samples across three measurement windows,
DiagScale and RescaleSmat took 33 and 45 iterations on both backends.
Caps of 50 and 110 triggered fallback with first statuses −51 and −111.
Both recovered. A one-iteration cap also exercises failed fallback.

The 20-step repeatability test with 64 walkers and a cap of 500 measured
warm end-to-end times of 1.840 s for normal plain CG and 0.334 s for FSZ
DiagScale with rescaling and fallback enabled. Both loops recorded zero
explicit transfers and one synchronization. The product benchmark above,
repeated with 128 rows on tenferro 0.14.0, measured the following medians
in microseconds per pair.

| Components | Active | Stopped | Public TensorDot before mask and covariance correction |
|---|---:|---:|---:|
| 50 | 19.24 | 9.40 | 24.72 |
| 110 | 23.74 | 9.53 | 24.95 |

Keep the two products on the tenferro stream with device-side early
return. Public TensorDot cannot use the solver's device stop flag.

### BackFlow SR-CG (#1113)

BackFlow uses complex storage for both input types. For real input the
solver uses the C real dimension for the iteration cap, zeros imaginary
derivatives and excludes the padding slots from the variance cut. It
contracts only the real sample rows. Complex input keeps both stacks and
the per-component optimization flags. Rescaling skips the BackFlow
parameters between the projections and Slater block and stops before
OptTrans. Normal orbitals can use sample reweighting.

The same guarded products as [complex SR-CG](#complex-sr-cg-1109) keep
the convergence decision and covariance correction on device. Public
tenferro 0.14 TensorDot cannot condition these contractions on that flag.
The [CPU replay](backflow-cg.md) traces differences from C 1.5.0 through
tenferro LU and the sampled products, including recovery with DiagScale.

Run the following in `gpu/mvmc-gpu-cuda` with CUDA available.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 --success-output immediate \
  -E 'test(resident_cg_backflow) | test(resident_backflow_cg)'
```

The CPU comparison uses 64 identical GPU samples for each solve, covering
real and complex normal, fixed-spin and free-spin general orbitals, with
and without rescaling. A one-iteration limit tests failure of both solves.
The normal rescaling cases inject nonuniform weights and a zero-weight
sample with NaN data. At a cap of 40, real fixed-spin CG records −41
and the DiagScale retry converges on both CPU and GPU.
On RTX 3060 the repeated seed 79 run after seed 83 took 117 and 262 ms
for real and complex normal orbitals, 163 and 171 ms for real fixed and
complex free general orbitals (20 DiagScale updates, 64 walkers, interval
16, warmup 32). These loop times exclude setup and result retrieval.
Each loop recorded zero uploads, zero downloads and one synchronization.
