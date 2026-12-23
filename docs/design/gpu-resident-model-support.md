# Resident GPU model-family support matrix (#572)

See the [C 1.5.0 audit](c-1.5-audit.md) for the current feature boundaries and the distinction between device kernels and public runners.

This page lists the model families and options accepted or rejected by
the resident CUDA APIs: `mvmc_gpu_cuda::opt::run_gpu_para_opt_from_namelist`
([GPU-resident Opt](gpu-resident-opt.md)) and
`mvmc_gpu_cuda::physcal::run_gpu_phys_cal_from_namelist`
([resident GPU PhysCal](gpu-resident-physcal.md)). Stabilized PhysCal uses
the separate canonical and grand-canonical drivers selected by
[`resident-physcal`](gpu-resident-physcal.md#stabilized-cli-checks-824). It compares each family with
the CPU C-order Rust runner and with the upstream Julia GPU extension. Treat it
as a gap analysis. It does not claim that a rejected family is easy to add, or
that Julia GPU supports it.

Sources used (checked 2026-11-04):

- Rust: `main` at `2f5755a5`, standalone workspace `gpu/mvmc-gpu-cuda`.
- Julia: the `extern/Julia-mVMC` pin `73140156ce813efb8b528516b4a9b5640247f23b`.
  "Julia GPU" means the CUDA extension `MVMCOptimizers.jl/ext/*.jl`.
  "Julia CPU" means `MVMCOptimizers.jl/src/*.jl`. The resident numerical
  references remain the recorded revisions `47452f90…` (Opt) and
  `61103114…` (PhysCal). A family taken from a newer pin must record its own
  revision.
- Pin update (2026-11-06, #725): the submodule now pins `6d73c187`. Between
  `7314015` and `6d73c187`, `ext/*.jl` and `src/gpu.jl` differ only by one
  comment in `ext/cuda_slater_assembly.jl`. The Julia GPU column and its
  `ext/` line citations therefore hold at both pins. The shared entry check
  `validate_supported_modpara` follows C 1.4.0 at the new pin (see
  `docs/PROJECT_DECISIONS.md`, "Julia reference pin").
- C: `extern/mVMC-1.4.0` (`v1.4.0`, `e83aa6cb`), `src/mVMC/*.c`.

Authority follows AGENTS.md. For a resident GPU path, Julia GPU is the accepted
numerical and RNG reference wherever it implements the feature. The CPU
C-order runner remains C-authoritative for physics. If Julia GPU does not
implement a family, a resident implementation is **new functionality**. Its
device RNG/proposal contract must extend the Julia GPU tape contract. Its
physics (projection factors, ratios, derivatives, energies) must be validated
against the C-order Rust runner, using deterministic per-configuration
quantities rather than sampled trajectories.

## Where rejection happens

Antiperiodic translation projection (#730): resident Opt and PhysCal retain
the sign of `NMPTrans`; only the QP plane count uses its magnitude.
`translated_site` therefore includes `QPTransSgn` exactly when `NMPTrans < 0`,
as in C 1.4.0 `readdef.c:920-925`. Both normal and FSZ Slater tables feed
these signs into the derivative basis, including composed OptTrans sectors.
The host tests in `opt/antiperiodic_tests.rs` construct an L16 AP ring with
four translations (`NMPTrans=-4`) and check Opt/PhysCal normal, FSZ and
OptTrans sign tables. The CUDA test compares projected overlap, local energy
and derivatives against the CPU C-order kernels on the same configuration;
it also verifies that dropping the signs changes the energy. The bounds
scale with the matrix condition number and FP64 rounding. These are kernel
regressions. The benchmark AP/P square L8 and L16 inputs are also covered by
`resident_square_ap_p_sign_tables_match_original_input` and CUDA Opt/PhysCal
per-configuration overlap and local-energy tests. The fixture and source
hashes are in `gpu/mvmc-gpu-cuda/tests/fixtures/antiperiodic/`; its README
distinguishes development-build input provenance from the CPU C 1.4.0 numerical
reference. The [A100 L8 rerun](https://github.com/AtelierArith/mvmc-rs/issues/730#issuecomment-7126450342)
found energy per site, double occupancy and spin structure factor within
0.36 standard errors of the C reference. The L16 comparison on RTX 3060
checks one configuration. The A100 L16 statistical run remains outstanding.

Both APIs prepare the model on the host before opening a CUDA engine.
[`Model::prepare_for_execution`](../../gpu/mvmc-gpu-cuda/src/opt/model.rs) starts these checks.

1. For PhysCal with Lanczos, require `NVMCCalMode=1`.
2. Run the shared CPU validator `mvmc_core::validation::validate_para_opt`
   (Opt) or `validate_phys_cal` (PhysCal).
3. Check resident update paths, spin sectors and split size.
   For `NSplitSize=2`, [`partition::validate`](../../gpu/mvmc-gpu-cuda/src/opt/partition.rs)
   applies the additional two-device restrictions before device selection.
   Real and complex FSZ support SR-CG including BackFlow (#1105, #1109, #1113).
   The shared validator already rejects an odd `2Sz`, and the parser resets
   `NSPGaussLeg` to 1 for general orbitals, as C does (#721).
4. Model construction checks in `from_data_with_derivatives`: the FSZ
   spin-sector check, the FSZ family check (RBM, #714),
   finite real parameters in real mode, the RBM combination restrictions (#1037),
   projection layout, complex QP
   weights and coefficients (real mode), and operator spin conservation for
   normal orbitals.
5. For PhysCal, [`Operators::prepare`](../../gpu/mvmc-gpu-cuda/src/opt/physcal.rs) validates
   the measured operators before `with_runtime`.

Opt and PhysCal check the geometry in `State::checked_geometry`. Sampler
preparation validates the [device limits](#interval-launch-limits) before
allocating or uploading walker state.

After installing the [Rust device compiler](../../gpu/mvmc-gpu-cuda/README.md#build),
run the [model scope tests](../../gpu/mvmc-gpu-cuda/src/opt/scope_tests.rs) and
[Green-function spin checks](../../gpu/mvmc-gpu-cuda/src/opt/physcal/tests.rs)
from the repository root. These checks require no GPU.

```sh
cargo nextest run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --locked --lib \
  -E 'test(opt::scope_tests::) | test(physcal_operator_validation_precedes_cuda_allocation)'
```

## Interval launch limits

The [interval sampler](../../gpu/mvmc-gpu-cuda/src/interval/launch.rs)
uses up to 48 KiB of shared memory per block (#1457). The geometry queries
`shared_bytes()` and `qp_groups()` estimate the dynamic scratch and group
count for the legacy entry before the kernel is loaded.

During preparation the sampler queries each loaded Rust PTX entry through
`tenferro_ext::raw_exec::Function::attributes` on the owning tenferro engine.
The dynamic budget is the smaller of the driver's maximum dynamic allocation
and 48 KiB minus that entry's static allocation. The block must also fit
the entry's thread limit. These checks run in the existing preparation
scope and the sampler retains the resulting configuration. An interval
step needs no additional transfers, attribute queries or synchronization.

| Entry | QP groups | Fallback |
|---|---:|---|
| Legacy real | Up to eight | Halve the group count until the scratch fits |
| Resident real | Up to four | Halve the group count until the scratch fits |
| Resident complex | One or four | Retry with the single-group kernel |

Complex warp updates retain their 32 KiB dynamic budget. For multiple
split planes, the same layout must work for the split kernel and the
ordinary kernel used by zero-hop windows. Switching complex specializations
requires checking both replacement functions. A single-plane run always
uses the ordinary kernel.

For 370 electrons and four projection planes, a real resident block needs
48,960 dynamic bytes at four groups. Reducing to two groups needs 25,264
bytes. If one group still exceeds the budget, preparation reports the
dimensions and limiting resource before any sampler upload. Device-specific
errors include the kernel name and its actual limits.

Run the boundary checks on a CUDA host from `gpu/mvmc-gpu-cuda` with
`cargo nextest run --locked --lib --run-ignored all -E 'test(shared_limit)'`.
The supplied-tape cases check particle sites, acceptance, Pfaffians,
inverse entries, overlap, transfer volume and the RNG state. Each device
exercises both split slices locally. The separate `two-gpu-tests` suite
checks communication between devices.

## Matrix

Abbreviations: **S** supported, **R** rejected before device allocation,
**n/a** not an input of that path.

| Family / option | Resident Opt | Resident PhysCal | CPU C-order Rust | Julia GPU (pin `7314015`) | Authoritative reference for a GPU implementation | Fixture / invocation | Known restrictions |
|---|---|---|---|---|---|---|---|
| Grand canonical | **S** via resident-opt for dense SR including real DH2 and DH4 | **S** via resident-physcal for indexed bins including TwoBodyGEx, Twist and [two-device measurements](gpu-grand-canonical.md#two-device-gc-physcal-1295) | S | n/a | C 1.5.0 GC | [GC support and verification](gpu-grand-canonical.md) with `tests/fixtures/gc_811` | See the GC support table for restrictions. |
| Real normal orbitals, Gutzwiller + Jastrow | **S** | **S** | S | **S**: `validate_cuda_data` accepts (`ext/cuda_state.jl:36-51`); projection tables `cuda_state.jl:109-111` | Julia GPU `47452f90` (Opt) / `61103114` (PhysCal) | `gpu/mvmc-gpu-cuda/tests/fixtures/opt_julia_l128.txt`, `opt_julia_operators.txt`, `physcal_julia_l128.txt` (provenance `opt_julia.md`, `physcal_julia.md`); `cargo test --release --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --lib opt:: -- --ignored` on a host with the CUDA libraries | An exactly singular QP plane recovers per plane while the total overlap stays finite and nonzero; a zero or nonfinite total is a sticky typed failure (#573). `2·NElec ≤ 1024` ([`pfaffian::MAX_N`](../../gpu/mvmc-gpu-cuda/src/pfaffian.rs)). [Total shared memory per block](#interval-launch-limits) ≤ 48 KiB |
| Hamiltonian: Transfer, CoulombIntra/Inter, Hund, PairHop, Exchange, InterAll | **S** for spin-conserving pairs, real coefficients in real mode and complex Transfer/InterAll coefficients in complex mode (#678); spin-flip Transfer and spin-changing InterAll **S** with general orbitals (#714); **R** spin-flip pairs with normal orbitals, a complex coefficient in real mode | same as Opt | S, including complex values; spin-changing InterAll only with `2Sz=-1` (`validation.rs` `validate_inter_all`, C `readdef.c:2865`) | **S** for the same subset; rejects complex/spin-flip Transfer and InterAll (`ext/cuda_observables.jl:22-23`, `:38-41`) | Julia GPU | `opt_julia_operators.txt` covers all 324 two-pair overlays on three L64 sites ([`resident_opt_matches_julia_general_operators`](../../gpu/mvmc-gpu-cuda/src/opt/tests.rs)); spin-flip pairs: `tests/fixtures/fsz/hubbard_fsz_L16` (#714) | Spin-flip operators need general orbitals (FSZ `rs` operator encoding) |
| Green functions (OneBodyG, TwoBodyG, TwoBodyGEx) | n/a | **S** for spin-conserving pairs; spin-flip pairs **S** with general orbitals (#714, C `calgrn_fsz.c`); **R** spin-flip pairs with normal orbitals (`Operators::prepare`) | S | **S** for spin-conserving pairs (`ext/cuda_observables.jl:48`) | Julia GPU, except the C-canonical TwoBodyGEx one-body list (see `gpu-resident-physcal.md`) | `physcal_julia_l128.txt`; [`physcal_operator_validation_precedes_cuda_allocation`](../../gpu/mvmc-gpu-cuda/src/opt/physcal/tests.rs) (host-only rejection) | Output is ensemble means, not C-format files |
| QP: `NSPGaussLeg`, `NSPStot`, `NMPTrans`, `TransSym` | **S**, [`Model::from_data_with_derivatives`](../../gpu/mvmc-gpu-cuda/src/opt/model.rs) multiplies the spin, translation and OptTrans sector counts, each at least one; a negative `NMPTrans` preserves the antiperiodic boundary signs (#730) | **S** | S (C `qp.c:50-80`; anti-periodic sign from `readdef.c:920-925`) | **S** (`cuda_state.jl:98`) | Julia GPU | L64/L128 baselines; L16 AP ring (normal/FSZ/OptTrans); AP/P square L8 and L16 inputs in `tests/fixtures/antiperiodic/` (`NMPTrans=-4`, Opt/PhysCal) | **Gap:** no resident fixture for `NSPStot≠0` or `NSPGaussLeg=1`; `NMPTrans=2` is covered only by the complex fixtures (#678). A complex `ParaQPTrans` weight is **S** in complex mode (C `CalculateIP_fcmp`, #678) and **R** in real mode, where C (`qp_real.c:43`) and Julia GPU (`cuda_state.jl:70`, `:102`) take the real part without warning. Rust is deliberately stricter |
| `OptTrans` (variational QP, `NQPOptTrans>1`) | **S** for real and complex normal and general orbitals (#674, #1031) | **S** (#674, #1031), weights fixed at their normalized input values | S (`crates/mvmc-core/tests/opttrans.rs`, `tests/fixtures/opttrans/`). The CLI activates it with `-o` and optimizes the real weight components (#676, C 1.5.0) | **R**: "CUDA variational OptTrans is not supported" (`ext/cuda_state.jl:43`); Julia CPU only | No Julia GPU. C `qp.c` `UpdateQPWeight`, `slater.c` plane composition, `vmccal.c` `calculateOptTransDiff` and `parameter.c` normalization, through the Rust CPU C-order kernels; the sampler keeps the Julia GPU tape contract | `gpu/mvmc-gpu-cuda/tests/fixtures/opttrans/` (L16 doped with exchanges, L128 with the delayed queue; three nonidentity-permutation sectors); tests `opt::opttrans_tests`, `opt::physcal::opttrans_tests`, host-only `scope_tests`; provenance in its `README.md` | An `OptTrans` definition activates the weights and the resident SR optimizes their real components, as in Julia. C 1.5.0 sets the same component flags in `GetInfoOptTrans`. `NQPFull = NQPFix * NQPOptTrans` planes multiply the sampler and inverse cost |
| Doublon-holon DH2 / DH4 | **S** (#665, #1029, #1117) | **S** (#665, #1029, #1117) | S (`dh2_runtime.rs`, `dh4_runtime.rs`, `tests/fixtures/dh2`, `dh4`) | **R** (`ext/cuda_state.jl:41-42`, `:48-49`); Julia CPU only | No Julia GPU. Rust CPU C-order (`projection.c`, `parameter.c`) for counters, ratios, derivatives, energies, Green functions and the DH gauge; the sampler keeps the Julia GPU tape contract | `tests/fixtures/dh2/production_real`, `dh4/production_dh4_real`, `gpu/mvmc-gpu-cuda/tests/fixtures/dh/` (L16 doped with exchanges, L128 with the delayed queue); tests `opt::dh_tests`, `opt::physcal::dh_tests`; provenance in its `README.md` | DH counters are recomputed over every (table, center) item per proposal and operator, `O((n2+n4) Nsite)`. SR activity and the GJ/DH2/DH4 gauge use the raw C `OptFlag` exactly-one contract (`stcopt.c:112`, `parameter.c:255-313`): flags `0`, `2`, `-1` and missing flags are fixed, as on the CPU (#700; host `scope_tests`, device `resident_opt_dh_noncanonical_flags_match_cpu_c_order`) |
| RBM (Charge/Spin/General layers) | **S** for real and complex normal orbitals without BackFlow (#667, #1037) | **S** for ordinary measurements and complex first-step Lanczos modes 1 and 2 (#667, #1037, #1039) | S (`rbm_production.rs`, `rbm_vs_julia.rs`, `c_rbm_*.rs`). Both paths include the factor in C 1.5.0 | **R**: "CUDA RBM is not supported" (`ext/cuda_state.jl:40`); Julia CPU only | No Julia GPU. C `rbm.c` on the normal paths (`vmcmake.c`, `calham.c`, `calgrn.c`, `vmccal.c`) with real or complex coefficients, through the Rust CPU C-order kernels; the sampler keeps the Julia GPU tape contract. | `gpu/mvmc-gpu-cuda/tests/fixtures/rbm/` (L16 doped with exchanges, L128 with the delayed queue; all nine sections, tied indices); tests `opt::rbm_tests`, `opt::physcal::rbm_tests`, Opt and PhysCal `complex_tests`, host-only `scope_tests`; provenance in its `README.md` | Complete mappings. [Additional and wide counts](../../tests/fixtures/rbm_818/neuron-counts.md) (#1119). Per-walker hidden fields use only mapped families. Before allocation, `validate_rbm_tables` checks the family-tag segment against `0..=2` and the coefficient segments against `[-1, NRBM)` separately (#701) |
| SpinJastrow | **S** (#851) | **S** (#851) | S for real projection coefficients | n/a | C-order CPU and supplied tapes | See [#877](https://github.com/AtelierArith/mvmc-rs/pull/877) |
| Complex normal orbitals or parameters (`AllComplexFlag≠0`) | **S** (#678): Gutzwiller/Jastrow, DH2/DH4 (#1029), OptTrans (#1031), complex QP weights and coefficients, `NExUpdatePath` 0–2 and 4–6, local spins on paths 0–2 (#1027), direct SR; complex general orbitals / FSZ too (#714 (c)); normal-orbital RBM (#1037), [SR-CG](gpu-resident-opt.md#complex-sr-cg-1109) | **S** (#678), same families plus pure-spin second-step exchange (#1024); `NSRCG` ignored | S | **R**: "CUDA runner requires real parameters" (`ext/cuda_state.jl:39`, `:108`); Julia CPU only | No Julia GPU. C's complex normal path (`CalculateMAll_fcmp`, `pfupdate.c`, `vmcmake.c`, `calham.c`, `locgrn.c`, `calgrn.c`, `SlaterElmDiff_fcmp`, `stcopt.c`/`stcopt_dposv.c`, `parameter.c`) through the Rust CPU C-order complex kernels; the sampler keeps the Julia GPU tape contract | `gpu/mvmc-gpu-cuda/tests/fixtures/complex/` (L16 doped with exchanges, L128; complex orbitals, Transfer phase, InterAll, `TransSym` weight `0.6+0.8i`); tests `opt::complex_tests`, `opt::physcal::complex_tests`, host-only `scope_tests`; provenance in its `README.md` | Immediate C rank-two updates only (no delayed queue or paired factor); complex SR solves C's `2*NPara` real system on stacked `[Re O; Im O]` rows. [Total shared memory per block](#interval-launch-limits) ≤ 48 KiB |
| `2Sz ≠ 0` | **S** with general orbitals (#714): even `2Sz`, C `makeInitialSample_fsz` spins (`Ne + 2Sz/2` up) and spin-conserving hops; **R** with normal orbitals (`model.rs`, C `readdef.c:691-696` requires general orbitals) | **S** / **R**, as Opt | S; the CPU validators also accept normal orbitals with `2Sz≠0`, which C rejects | **R**: "CUDA requires 2Sz=0" (`ext/cuda_state.jl:46`) | No Julia GPU. C FSZ path (see the next row) | `gpu/mvmc-gpu-cuda/tests/fixtures/fsz/kondo_fsz_2sz2` (8+8-site Kondo, `2Sz=2`, AP+P orbitals); normal rejection in `scope_tests.rs` | An odd `2Sz` other than -1 is rejected (C `readdef.c:697`) |
| General orbitals / FSZ (`OrbitalGeneral`, `OrbitalParallel`, `2Sz=-1`) | **S** (#714): real parameters with Gutzwiller/Jastrow and DH2/DH4 (#1009), OptTrans (#1031), any `2Sz`, `NExUpdatePath` 0-3, local spins and local spin flips, spin-flip Transfer/InterAll, direct SR and [SR-CG](gpu-resident-opt.md#real-fsz-sr-cg-1105); complex parameters (C `AllComplexFlag≠0`) with the same families (#1027, #1029, #1109); **R** RBM | **S** (#714), same families, spin-flip Green functions | S (`real_fsz_*.rs`, `complex_fsz_sampling.rs`, `ctest_general_reference.rs`) | **R**: "CUDA requires sz-conserved orbitals" (`ext/cuda_state.jl:38`); Julia CPU only | No Julia GPU. C 1.4.0 FSZ path, real (`UpdateSlaterElm_fsz`, `CalculateMAll_fsz_real`, `vmcmake_fsz_real.c`, `pfupdate_fsz_real.c`, `calham_fsz_real.c`, `locgrn_fsz_real.c`, `SlaterElmDiff_fsz`, `calgrn_fsz.c`) and complex (`CalculateMAll_fsz`, `vmcmake_fsz.c`, `pfupdate_fsz.c`, `calham_fsz.c`, `locgrn_fsz.c`), through the Rust CPU C-order FSZ kernels; the sampler extends the Julia GPU tape contract ([`Proposer::ordinary`](../../gpu/mvmc-gpu-cuda/device/src/interval/proposal.rs)) | `gpu/mvmc-gpu-cuda/tests/fixtures/fsz/` (L16 doped `2Sz=-1` with spin-flip terms and exchanges, `2Sz=2` Kondo, L128 with the delayed queue, KondoGC and Heisenberg chains with local spin flips, complex L16/L128 chains); tests `opt::fsz_complex_tests`, `opt::physcal::fsz_complex_tests`; tests `opt::fsz_tests`, `opt::physcal::fsz_tests`, host-only `scope_tests`; provenance in its `README.md` | Slots hold `rs = site + spin*Nsite`. Invalid proposals are skipped (symmetric proposals); C redraws until a candidate is valid. C forces `NSPGaussLeg=1` (`readdef.c:703-707`), and so does the Rust parser (#721) |
| Local spins + exchange proposals (`NLocalSpin>0`, `NExUpdatePath=1,2`) | **S** (#660, #1027); with general orbitals, the FSZ exchange of C `makeCandidate_exchange_fsz` (#714) | **S** (#660, #714, #1027) | S | **S**: `NExUpdatePath ∈ 0:2` (`ext/cuda_state.jl:47`), mapped to exchange probability 0 / 0.5 / 1 (`cuda_runners.jl:52-58`); local-spin initialization and validation (`cuda_initial_sampling.jl:13-33`, `:85-87`, `cuda_runners.jl:60-75`); local-spin-aware hopping and exchange proposals in the cached sampler (`cuda_sampling_update.jl:215-230`, `:264-290`). An exchange proposal recomputes the overlap cooperatively (`:327`), and an accepted exchange forces a refactor (`:341`) | Julia GPU `7314015`. The exchange decision uses tape word 3 (zero-based; `u32/2^32 < p`). That is the GPU contract and does not match the C `getUpdateType` `genrand_real2` draw (`vmcmake.c:797-825`) | New Julia GPU fixtures `gpu/mvmc-gpu-cuda/tests/fixtures/localspin/` (Heisenberg L64 all exchanges; Kondo 64+64 sites, `2Ne=128`, mixed moves, delayed queue), Opt and PhysCal flavors, provenance in its `README.md`; tests `opt::localspin_tests`, `opt::physcal::localspin_tests`; host-only `scope_tests` | Infeasible local-spin filling (`nlocal ≤ 2Ne ≤ 2Nsite−nlocal`, `cuda_initial_sampling.jl:87`) is rejected on the host. A local-spin exchange keeps full-Pfaffian proposals and one in-kernel `O(nq·n³)` refactor per accepted walker; without local spins the ratio and update are C's `O(nq·n²)` rank-two form (#739) |
| `NExUpdatePath=3` (KondoGC, local spin flip) | **S** with real and complex general orbitals (#714, #1027), and path 2 with `2Sz=-1`: C `getUpdateType` as one tape uniform (hop 1/2, exchange 1/4, local spin flip 1/4; path 2 exchange or flip 1/2), C `makeCandidate_LocalSpinFlip_localspin`; **R** with normal orbitals | **S** / **R**, as Opt | S, general orbitals (C `vmcmake.c:811-817`) | **R** (`ext/cuda_state.jl:47`) | No Julia GPU. C FSZ path (`vmcmake_fsz_real.c`) through the Rust CPU C-order FSZ kernels | `gpu/mvmc-gpu-cuda/tests/fixtures/fsz/kondo_fsz_kgc` (8+8 sites), `kondo_fsz_kgc_L128` (64+64, delayed queue), `heisenberg_fsz_L16` (path 2, `2Sz=-1`); `native13_initialization/inputs/KondoChain_fsz` stays rejected (complex orbitals) | A local spin flip is a one-slot move with a projection ratio of exactly one |
| CG SR (`NSRCG≠0`) | **S** (#670, #682, #694): device-resident C 1.4.0 `StochasticOptCG_real`: plain and DiagScale CG (`NSRCG=2`, `useDiagScale`), the `NSRCGFallback` rerun, `RescaleSmat`, the breakdown/limit status and `NSRCGAbortOnFail` ([`cg_finish`](../../gpu/mvmc-gpu-cuda/device/src/opt/cg.rs)); real normal and general orbitals (#1105), complex normal and general orbitals (#1109). [BackFlow SR-CG](gpu-resident-opt.md#backflow-sr-cg-1113) is supported | **S**: accepted and ignored, as in Julia GPU (#572 milestone 0) | S (`sr_cg.rs`, `pfaffian_cg.rs`) | Opt **R** (`ext/cuda_runners.jl:27-28`, `:154`). **PhysCal accepts and ignores `NSRCG`** (`cuda_runners.jl:27`: `physcal \|\| nsrcg == 0`) | Opt: no Julia GPU; C `stcopt_cg_impl.c` through the Rust CPU `SampledSrOperator`, applied to the GPU derivatives. PhysCal: Julia GPU | Benchmark L16/L128 chains and the DH/RBM/OptTrans L16 fixtures with `NSRCG 1` or `2`, `NSRCGFallback` and `RescaleSmat` (copied with edited `modpara.def`); tests `opt::cg_tests`, host-only `scope_tests` `resident_accepts_nsrcg_for_physcal_and_opt`, `resident_cg_rescale_block_follows_c_layout` | Validation rules and bounds in `gpu-resident-opt.md` (SR-CG section). `NSRCG≠0` retains sampled derivatives even with `NStore=0`. The host enqueues `NSROptCGMaxIter` (or `NPara` real, `2*NPara` complex) iterations per solve, twice with `NSRCGFallback` (the device runs the second solve only after a failed first one); after the device stops, each remaining iteration costs three no-op launches |
| Grouped / MPI (`NSplitSize>1`) | [Two-device direct Opt](gpu-resident-opt.md#two-device-direct-opt-1244) | [Two-device indexed bins](gpu-resident-physcal.md#two-device-indexed-bins-1242) | S with an MPI group communicator | **R** | C 1.5.0 partitions for QP planes and observations, GPU XORWOW proposals | `--features two-gpu-tests` with two matching GPUs | One process, `NSplitSize=2`, real and complex normal paths 0–2 (local spins on 1–2, #1256) and 4–6 (#1260), signed OptTrans (#1250), DH2/DH4 (#1252) and real RBM on paths 0–1 (#1253). Indexed bins support Twist (#1262) and [real and complex first-step Lanczos modes 1 and 2 with optional reweighting or real mode 1 guide sampling](gpu-resident-physcal.md#two-device-first-lanczos-step-1281), [general-orbital mode 1](gpu-resident-physcal.md#general-orbital-lanczos-1291), [BackFlow mode 1](gpu-resident-physcal.md#first-step-backflow-1293) and [two-device second-step hopping](gpu-resident-physcal.md#two-device-second-step-hopping-1294) and [single-plane exchange](gpu-resident-physcal.md#single-plane-physcal-1298). Both drivers support [single-plane sampling](gpu-resident-opt.md#single-plane-direct-opt-1302) and BackFlow (#1275, #1277). Both drivers support real and complex FSZ on paths 0–5 (#1271, #1273). Both paths support complex normal orbitals (#1267, #1269). Both drivers support reweighting (#1263). [GC measurements](gpu-grand-canonical.md#two-device-gc-physcal-1295) and [GC direct SR](gpu-grand-canonical.md#two-device-dense-gc-sr-1301) also support two devices. See linked scope for exclusions. |
| Lanczos (`NLanczosMode>0`) | [Classical first-step settings leave supported normal-orbital Opt unchanged](../../tests/fixtures/opt_lanczos_1228/README.md) | Partial. [Real first-step Lanczos for mobile, pure spin, Kondo, t-J and doublon-only systems with Transfer, PairHop, Exchange and spin-conserving InterAll, DH2, DH4 and OptTrans, including guided and corrected measurements](gpu-hubbard-lanczos.md), [pure-spin second-step exchange](gpu-hubbard-lanczos.md#second-step-exchange-1024), [second-step normal hopping](gpu-hubbard-lanczos.md#second-step-hopping-1023), [complex normal orbitals in modes 1 and 2](gpu-hubbard-lanczos.md#complex-normal-orbitals-1013), [real and complex general orbitals with DH2/DH4 and spin-changing Transfer in mode 1](gpu-hubbard-lanczos.md#general-orbitals-1005), [BackFlow mode 1](gpu-hubbard-lanczos.md#backflow-1015), [stabilized GC on one or two GPUs with optional exact refinement](gpu-gc-stabilized.md#two-device-stabilized-gc-1312) and [balanced stabilized sectors (mobile and pure spin sectors, including OptTrans and independent first-step mobile operators)](../../tests/fixtures/stabilized_809/MOMENTS.md) | S, PhysCal | R | C 1.5.0 and the first-step repair reference | Supplied tapes and C reports | [Streamed sectors tested through 513 sites](gpu-resident-physcal.md#wider-stabilized-lattices-1101). Device memory, index limits and the listed orbital and observable restrictions apply |
| Singular / near-singular QP planes | **S** per plane (#573): device validity mask, in-kernel refactor on accept, full-Pfaffian proposals/energy, exact-minor derivatives; zero or nonfinite total overlap is a sticky typed failure; nonfinite proposals rejected (#564) | **S** per plane (full-Pfaffian observables) | follows C: a failed `CalculateMAll` drops the sample (`vmccal.c:135-138`) | **S** per plane: validity (`ext/cuda_batched_inverse.jl:68`), forced refactor (`cuda_sampling_update.jl:343-371`), fallback observables (`cuda_observables.jl:109-122`, `:283-295`), minor derivatives (`cuda_sr.jl:154-187`); rejects zero or nonfinite initial overlaps (`cuda_runners.jl:62-63`) | Julia GPU `7314015` (deliberate divergence from C, `gpu-resident-opt.md`) | `interval/resident/tests.rs` and `opt/tests.rs` #573 tests (ports of `nodal_derivatives.jl`, `batched_inverse.jl`, `paired_sampling_inverse.jl`, `cached_sampling.jl`) | Fallbacks cost `O(n^3)` per term or minor on one block; for exceptional walkers only. See the gate below |


BackFlow with real DH2 and DH4 projections is supported for both orbital
families with real or complex inputs. See the [C comparisons and device
tests](../../tests/fixtures/backflow_dh_1117) for Opt, PhysCal and first-step Lanczos.

C 1.5 single-sector FSZ BackFlow permits `OptTrans` with `NLanczosMode=0`
and direct SR for Opt. Its translation composes with each fixed transformation,
including antiperiodic signs. The weight is normalized independently of Slater
and the fixed QP weights supply its derivative. Other BackFlow combinations
with OptTrans remain excluded. The C
`backflow_opttrans_809` fixture covers two fixed transformations and a
nonidentity optimized translation.


## Recommended milestone order

Each milestone adds one family to both APIs, unless it says otherwise. It
needs its own accepted implementation issue (per #572) and must meet the
#572 test criteria: fixed-tape, initialization, derivative, energy and SR
checks; repeated 20-step results; residual checks; same-implementation
repeatability; and the first numerical divergence. The L128 real baseline and
its zero-copy residency must not regress.

0. **Done — housekeeping (not a family): allow `NSRCG≠0` in resident PhysCal.**
   Julia GPU PhysCal accepts it (`cuda_runners.jl:27`). The shared predicate
   now checks `m.nsrcg` only for Opt, and `scope_tests.rs` covers both routes.
   It is host-only.
1. **Done in #660 — local spins + exchange proposals (`NExUpdatePath=1,2`, real normal
   orbitals; Heisenberg and normal Kondo).** This is the only rejected family
   that Julia GPU already implements, so independent tapes, initial
   configurations and stage values can come from Julia GPU, as for L128. The
   cost is moderate:
   - a local-spin mask buffer;
   - the local-spin initial-configuration rule;
   - empty-destination hopping restricted to sites without a local spin;
   - two-electron exchange proposals scored by full overlap recomputation, the
     Julia contract, which can reuse the existing rebuild/refactor kernels
     instead of a new rank-four update;
   - the exchange occupancy/count update.

   The tape word is already reserved. Open questions:
   - Delayed (Opt) and immediate (PhysCal) queues must flush around an
     exchange.
   - A large local-spin Julia GPU fixture has to be generated, because Julia
     GPU has stage-level coverage only (`parity.jl` 6-site).
2. **Done in #665 — DH2/DH4 (real and complex parameters, #1029).** No Julia GPU reference exists.
   The Slater, Pfaffian and sampler kernels are unchanged, so the work is
   limited to projection counters, log-ratios and derivative columns. These
   can be checked deterministically against the C-order projection
   (`dh2_runtime.rs`, `dh4_runtime.rs` fixtures). The sampler keeps the Julia
   GPU tape contract.
3. **Done in #667 — RBM (real).** This is similar to DH, but needs device theta caches and
   more derivative blocks. It has no Julia GPU reference, and C-order RBM is
   the physics reference.
4. **Done in #670 — CG SR for Opt (`NSRCG≠0`).** It has no Julia GPU reference;
   C `stcopt_cg_impl.c` defines the algorithm. The legacy stage-route kernels
   (`sr_device.rs`, `sr_kernels.cu`, removed in #643, kept in `cffc3dc5`) were
   not reused: they read every `ddot` on the host, one synchronization per
   iteration. The new kernels keep the stop decision on the device.
5. **Done in #674 and #1031 — OptTrans.** QP weights become optimized parameters after
   Slater. The device refreshes the full QP weights after every SR update.
   It has no Julia GPU reference; C `qp.c`/`vmccal.c`/`parameter.c` define the
   physics.
6. **Done in #678 — complex normal orbitals / complex parameters.** Complex
   rebuild Pfaffians/inverses, a complex sampler, complex local energies,
   Green functions and derivatives, and C's `2*NPara` real SR system. It has
   no Julia GPU reference; C's complex normal path defines the physics. Complex RBM
   follows in #1037. Complex Opt supports direct SR and CG (#1109).
7. **General orbitals / FSZ / `2Sz≠0` / `NExUpdatePath=3` (#714).** These
   need spin-flip moves and operators. This is the largest milestone, with
   no Julia GPU reference, split into sub-milestones:
   - **(a) Done — real FSZ / general orbitals, any `2Sz`.** `2Sz≠0` is folded
     into (a): with `rs`-encoded slots it only changes the initial spin
     labels, and the spin-conserving FSZ hop serves every even `2Sz`.
   - **(b) Done — local spin flips:** `NExUpdatePath=3` and path 2 with
     `2Sz=-1`.
   - **(c) Done — complex FSZ**, including local spins (#1027).

Resident optimization defaults to one device. To measure Lanczos
observables use [resident PhysCal](gpu-hubbard-lanczos.md) with
`NVMCCalMode=1`. The runner checks this declaration before resolving
sampler repair. Ordinary resident windows with `NLanczosMode=0` can still
reuse optimization inputs.

This order differs from the evaluation order suggested in #572 (projection,
RBM/DH, complex/FSZ, CG, exchange/local-spin). It puts exchange/local-spin
first because that is the only family with an existing Julia GPU reference. A
measured user demand may reorder milestones 2-7.

### Gate: #573 (singular QP policy)

#573 is a prerequisite gate for every family milestone.

- #573 adopted the Julia GPU per-plane policy. A singular plane is marked
  invalid, and its walker uses full-Pfaffian and exact-minor fallbacks.
  If the total overlap at a rebuild is zero or nonfinite, the
  [rebuild kernels](../../gpu/mvmc-gpu-cuda/device/src/interval/rebuild.rs) record `RESIDENT_REBUILD`
  (code 1) when no earlier error has been recorded. The host reports
  [`ResidentFailure::Rebuild`](gpu-resident-opt.md#resident-failure-codes)
  and withholds the failed result.
- Exchange moves, local spins and spin projection (`NSPGaussLeg>1`) increase
  the chance of reaching an exactly singular rotated plane.
- FSZ/general orbitals and OptTrans change the plane structure itself.

So no milestone may define its own recovery for singular planes. Each new
update path must keep the validity mask, send invalid walkers to the
fallbacks or the in-kernel refactor, and state with a test how it propagates
the status. The zero-pivot and status semantics that milestone 1 depends on
are now fixed.

## Projected update paths 4–6

Resident Opt and PhysCal support real and complex normal orbitals with `NExUpdatePath=4`,
`NLocalSpin=0`, and `0 < Ncond < Nsite`. The initialization draws one set
of distinct sites for both spin labels. Proposals use C mVMC 1.5.0's destination
retry cap, and measurement projects after the complete operator. A two-body
term can exchange an occupied pair of sites as long as its final occupation
has no doublon. PhysCal requires `NLanczosMode=0`.

The ensemble's XORWOW generator reserves `Nsite² + 5` words per walker and
proposal, organized by word, walker and proposal. A packet holds the slot
and spin, the destination attempts and the Metropolis word immediately
following a valid destination. An exhausted proposal uses no Metropolis
word. Unused packet words are skipped when moving to the next proposal.
The device reuses the tape in chunks when an interval's tape exceeds 64 MiB.
See the [C path-4 fixtures](../../tests/fixtures/projected_update_809/README.md).

Path 5 uses the same no-doublon sector and permits full filling. Its extra
packet word chooses an opposite-spin exchange for the lower half of the
uniform range or a projected hop for the upper half. Exchanges at full
filling still run when the hopping proposals exhaust their destination limit.

Path 6 initializes each occupied site with both spins and moves them together
to an empty site. Both samplers evaluate
the combined projection change. Measurements apply the complete operator
before checking whether the final occupation remains all pairs and holes.
Both additional paths support real and complex normal orbitals without local spins.
They reserve `Nsite² + 6` (path 5) or `Nsite² + 4` (path 6) words per move.

The complex sampler scores exchanges and paired moves with full Pfaffians
and rebuilds the inverse after acceptance. It shares the packet decoder
[`Proposer::projected`](../../gpu/mvmc-gpu-cuda/device/src/interval/proposal.rs) with the real sampler.
Proposal selection and [operator checks](../../gpu/mvmc-gpu-cuda/device/src/opt/moves.rs) run on the
tenferro stream without host decisions.

On `witch` (Linux x86_64, RTX 3060 device 0, CUDA 12.9.1, rustc 1.99.1),
`resident_projected_complex_matches_c` ran 64 walkers on four sites.
The second run for each case gave the following timings in milliseconds.
Each 20-window interval had zero transfers and one synchronization.
Each two-step Opt run included initialization, four downloads and 12 synchronizations.

| Path | Electrons | 20 windows | PhysCal total | Two Opt steps | Opt uploads (calls / bytes) | Opt download bytes |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 11.60 | 13.17 | 3.73 | 28 / 36604 | 440 |
| 5 | 2 | 17.00 | 18.53 | 4.69 | 28 / 36604 | 440 |
| 5 | 4 | 24.72 | 26.35 | 6.02 | 28 / 37116 | 440 |
| 6 | 4 | 5.61 | 6.90 | 2.41 | 27 / 7964 | 280 |

### General orbitals on paths 4 and 5

Both resident runners also support these t-J paths for real and complex
general orbitals (FSZ). Each slot stores a site plus its spin offset.
Initialization assigns distinct sites across both spins. Fixed `2Sz`
preserves each slot’s spin, and free `2Sz=-1` draws a new destination spin
on each attempt. Path 6 requires normal orbitals as in C 1.5.0.

Each FSZ packet reserves a slot word, `Nsite² + 2` destination attempts
and an acceptance word, plus a leading selector on path 5. Every attempt
uses one site word and, for free spin, a second word whose high bit sets
the spin. The acceptance word immediately follows the successful attempt.
The final attempt always rejects. On the exchange branch, word 2 ranks
the partner among opposite-spin slots, replacing C’s unbounded retries
with a fixed packet. Word 3 is the acceptance word. An aligned ensemble
member has no exchange partner and rejects the move.

`resident_projected_fsz_matches_c` uses 64 walkers on the same four-site
system with two electrons. The table records the second run in milliseconds
on the same host and device during concurrent verification. These timings
include contention. Each 20-window run had zero transfers and one synchronization.
Two Opt updates used 27 uploads, four downloads and 12 synchronizations,
with 8404 bytes sent and 248 received for real orbitals, or 9524 bytes
sent and 472 received for complex orbitals.

| Path | Orbitals | 2Sz | 20 windows | PhysCal total | Two Opt steps |
|---|---|---:|---:|---:|---:|
| 4 | Real | -1 | 6.75 | 33.53 | 19.11 |
| 5 | Real | -1 | 5.98 | 30.18 | 23.58 |
| 4 | Real | 0 | 2.27 | 4.61 | 2.31 |
| 5 | Real | 0 | 2.56 | 4.70 | 2.32 |
| 4 | Complex | -1 | 7.79 | 26.10 | 18.96 |
| 5 | Complex | -1 | 8.61 | 26.15 | 19.05 |
| 4 | Complex | 0 | 7.75 | 26.08 | 18.85 |
| 5 | Complex | 0 | 8.24 | 27.57 | 19.31 |

## Explicit path-2 update weights

For [stabilized canonical Lanczos on one or two GPUs](gpu-resident-physcal.md#two-device-stabilized-canonical-lanczos-1296), path 2 permits [exchange-only weights](../../tests/fixtures/stabilized_809/multichain/README.md).
The stabilized sampler uses its SplitMix64 proposal stream for both orders.
The weight declaration consumes no extra draws.

Resident Opt and ordinary PhysCal accept C 1.5.0 `InUpdateWeight` for path 2.
[`Proposer::ordinary`](../../gpu/mvmc-gpu-cuda/device/src/interval/proposal.rs) uses the normalized
Exchange, LocalSpinFlip and PairSpinFlip cumulative thresholds in that
order. Every proposed step reserves five
XORWOW words, including the selector in word 3 and the acceptance uniform
in word 4 (zero-based), even when one weight is nonzero. Exchange uses the
existing resident exchange proposal. A weighted local flip ranks word 0
among occupied local slots. A pair flip uses word 0 for its first slot
and ranks word 2 among the remaining slots, rejecting opposite-spin pairs.
These fixed-width packets implement the C move selection with resident
XORWOW streams.

Local flips require real or complex spin-free general orbitals with local spins. Pair
flips further require exactly one local spin and one electron per site,
with no conduction electrons. Both spins flip at their own sites. Charge
projection is unchanged and the spin Jastrow ratio sees both flips.
Both scalar types use the same device proposal and five-word packet (#1027).
