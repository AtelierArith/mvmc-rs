# 11. Compatibility and differences

[Contents](README.md) · Previous: [10. Tutorial](10-tutorial.md) · Next: [12. Accelerated and GPU backends](12-accelerated-backends.md)

## 11.1 Authority and function correspondence

The Rust port follows the **Julia design** (public API, runner structure, lifecycle, tests) and the **C numerical contract**
(parameter layout, RNG initialization and draw order, arithmetic order, signs, file formats); when C and Julia disagree, Rust keeps the Julia architecture and adopts the C
behaviour ([AGENTS.md](../../AGENTS.md)). The implementations correspond as follows (C names from `extern/mVMC-1.4.0/src/mVMC`, Julia names from
`extern/Julia-mVMC/docs/src/en/compatibility.md`, Rust paths under `crates/mvmc-core/src`):

| C function | Julia | Rust |
|------------|-------|------|
| `VMCParaOpt` | `vmc_para_opt!` | `run::vmc_para_opt` |
| `VMCPhysCal` | `vmc_phys_cal!` | `run::vmc_phys_cal_in_place_timed` |
| `VMCMainCal`, `VMCMainCal_fsz` | `vmc_main_cal!`, `vmc_main_cal_fsz!` | `run::accumulate_observables_local` |
| `VMCMakeSample`, `_real`, `_fsz` | `vmc_make_sample!` | `sampling::driver::vmc_make_sample*` |
| `InitParameter`, `SyncModifiedParameter` | `init_parameter!`, `sync_modified_parameter!` | `parameter_init::init_parameter` / `sync_modified_parameter` |
| `ReadInitParameter` | `read_initial_def!` | `initial_params::read_initial_def` |
| `ReadInputParameters` | `read_input_parameters!` | `mvmc-expert-parsers` |
| `CalculateGreenFunc` | `calculate_green_func!` | `observables::ordinary_green_values` |
| `StochasticOpt`, `StochasticOptCG` | `stochastic_opt!`, CG | `sr::stochastic_opt_*`, `sr::cg::stochastic_opt_cg_with_reducer` |
| `CalculateMAll_*` | `calculate_m_all.jl` | `pfaffian::calc_m_all_*` |

Chapters 2-6 give the line-level map for every equation.

## 11.2 What Rust takes from Julia, and where Julia-only behaviour is not copied

| Topic | Julia-mVMC | `mvmc-rs` |
|-------|-----------|-----------|
| Optional inner threading | `JULIA_MVMC_INNER_THREADS=1`, `JULIA_NUM_THREADS` | `MVMC_RS_INNER_THREADS` (count) and `MVMC_RS_INNER_THRESHOLD` ([8.5](08-running.md#85-environment-variables)) |
| MPI detection | `JULIA_MVMC_MPI=1` and launcher variables | launcher variables only (`LaunchContext::from_env`); `JULIA_MVMC_MPI` appears only in a test helper |
| Debug dumps | `MVMC_DEBUG_*` | not implemented |
| Timer output | `MVMC_C_TIMER=1` | same variable, same file `zvo_CalcTimer.dat`, plus `MVMC_*_DIAG` families |
| Unsupported or conditional inputs | Julia and C have different input contracts | CPU supports SpinJastrow for normal and general orbitals. Grand-canonical runs require `NSPGaussLeg=1`. Resident CUDA supports SpinJastrow at fixed particle number. Grouped CG is undefined in C and rejected. See [7.5](07-input-files.md#75-supported-and-rejected-inputs) |
| High-level runner | `run_para_opt_from_namelist(...; nsteps, mode, nsmp, output_dir, seed, initial_def)` | `run::run_para_opt_from_namelist` with `RunConfig` (same arguments); CLI wraps it |
| `1e-14` Slater amplitude cutoff | applied in the historical Julia table build | **not** applied (C reads the declared value, `slater_update.rs:46`) |
| Output names during optimization | `zvo_out.dat`, `zvo_var.dat` | `zvo_out_NNN.dat`, `zvo_var_NNN.dat` |
| Julia complex division | used by Julia kernels | ported (`julia_complex`) where Julia order is kept; C-style variants (`c_complex`, `*_c_compat`) where C order is required. Real `exp`, `log`, `hypot`, `sin/cos` use the platform libm as C does |

## 11.3 Known differences from the C reference

Reproduced exactly: the SFMT-19937 generator and its seeding (`RndSeed + group`), the conversion functions (`genrand_real2`), the number and order of draws on every
control path including rejected moves, the file formats of [chapter 9](09-output-files.md) (byte-level for the formats that are written), the parameter layout, and the algorithm
structure of [chapters 2-6](02-theory-vmc-hamiltonian.md).

Differences that a user can observe:

| # | Area | C | Rust |
|---|------|---|------|
| 1 | Driver options | `-b -h -m -o -F -e -s -v` | `-b -h -m -o -F -e -s -v` and the positional `initpara` are implemented (`-m` rejects `N <= 0`, where C divides by `N`, [MultiDef mode](08-running.md#multidef-mode--m)); extra Rust long options ([8.1](08-running.md#81-the-mvmc-command)) |
| 2 | Standard mode / StdFace | built in (`-s`) | `mvmc -s` / `--dry-run` for the lattices in [7.6](07-input-files.md#76-standard-mode-stdface); the others are not yet ported; clear C lattice defects are corrected, not reproduced ([7.6](07-input-files.md#76-standard-mode-stdface)) |
| 3 | `zvo_out`/`zvo_var` during optimization | `zvo_out_NNN.dat`, `zvo_var_NNN.dat` | `zvo_out_NNN.dat`, `zvo_var_NNN.dat` |
| 4 | `zvo_SRinfo.dat` | written for the direct and CG solvers | direct and CG |
| 5 | `zvo_time_NNN.dat`, `zvo_varbin_NNN.dat` | written (binary with `-b`) | both written (`-b`: C header, complete `2*NPara` blocks instead of C's truncated ones, [8.1](08-running.md#binary-output--b)) |
| 6 | Timer file prefix | `CDataFileHead` | always `zvo` |
| 7 | Parser defaults of `modpara.def` | `SetDefaultValuesModPara` | `ModParaParameters::default` ([7.2](07-input-files.md#72-modparadef)) |
| 8 | `NMPTrans = 0` | not rejected by the reader (the default 0 gives `NQPFix = 0`, `readdef.c:1016`) | rejected |
| 9 | `NSROptItrSmp > NSROptItrStep` | leaves rows unwritten | rejected |
| 10 | Lanczos | any of the supported orbital/term sets of C (incl. `InterAll`) | FSZ supports first-step energy with diagonal and Transfer terms; spin-conserving `InterAll` is supported; `NSplitSize>1` is supported as in C; a failed $\alpha$ writes `NaN` |
| 11 | `TwoBodyGEx` in optimization | read and ignored by the optimizer | read and ignored (accepted by `validate_para_opt`, as by PhysCal) |
| 12 | [BackFlow](../BACKFLOW.md) (`BF`, `BFRange`) | disabled in C 1.4.0, available in 1.5.0 | CPU optimization and PhysCal for normal and general orbitals. PhysCal supports `NLanczosMode=1` for diagonal terms and spin-conserving `Trans` without N-body terms. |
| 13 | `NSRCG`, `useDiagScale`, `RescaleSmat`, `NSRCGFallback`, `NSRCGAbortOnFail` | 1.4.0: `NSRCG 2` is DiagScale CG with `NSRCG 1`; other nonzero values are plain CG, with storage undefined for `NStore=0` unless `NSRCG=1`; `RescaleSmat` needs `NSRCG 1` | same normalization, remarks and errors ([5.4](05-theory-sr.md#54-conjugate-gradient-solver-nsrcg--1)); 1.5.0 rejects values outside 0, 1, 2 and split CG; the resident GPU runs all of them for real Opt (complex and FSZ resident Opt use direct SR) |
| 14 | `exp`, `cosh`, `hypot`, `sin/cos` | libm / C99 complex | Julia-compatible ports (last-bit differences possible) |
| 15 | OpenMP reduction order in the local energy and `NProj` sums | thread-dependent | fixed sequential order |
| 16 | Variance column when $\lvert\langle H\rangle\rvert\le10^{-14}$ | $\pm\infty$/NaN | `0.0` (optimization output only) |
| 17 | Real-mode LTL/inverse operation order | C PFAPACK (`DSKR2` add-then-subtract) | the optimizer uses Julia's order (`dsktf2`, `utu2inv_real`, `crates/mvmc-core/src/pfaffian.rs:693,706`); C-order variants `dsktf2_c_compat` and `utu2inv_real_c_compat` exist in `crates/pfapack` (PR #334) but are not selected by the runner |
| 18 | Hund / Exchange / CoulombInter rows | one term per row | same; `PairHop` rows expanded to both orders in both |
| 19 | MPI Green-function reduction | `MPI_Reduce` to rank 0 | all-reduce, root writes |
| 20 | Negative `DSROptStepDt` | sets `SRFlag` and negates the value | parser performs the same transformation |
| 21 | Electron count key in `modpara.def` | `Nelectron`, `Ne` | accepts the same keys |
| 22 | SR stages on tenferro | BLAS/LAPACK | production SR runs on tenferro ([chapter 12](12-accelerated-backends.md), #775): same RNG draws and Metropolis protocol; the SR Gram, solve and CG product agree with the C references within derived bounds, not byte-identical; the C-order SR is a test reference only |
| 23 | SR-CG failure (1.4.0) | breakdown or limit returns `-(iter+1)`; `NSRCGAbortOnFail 1` (default) calls `MPI_Abort`; `NSRCGFallback` retries the other variant | same messages and `zvo_SRinfo.dat` status; abort is an error before the row is written; the resident GPU ports the abort/continue policy but not the fallback |
| 24 | SR-CG with no active parameter ($n_S=0$) | 1.4.0 reports `-(0+1)`, aborts by default and reads `r[0]` out of bounds | the step is an exact no-op (#682) |
| 25 | SR-CG with a negative `DSROptStepDt` | 1.4.0 aborts | rejected before any output |
| 26 | `reweight 1` | C 1.5.0 uses the ratio of recomputed to sampled probabilities | CPU and CUDA support ordinary Opt and PhysCal. See [input restrictions](07-input-files.md) for Lanczos and BackFlow. |
| 27 | Jastrow reader | 1.4.0 requires every directed pair once and the same class for $(i,j)$ and $(j,i)$, then symmetrises | same checks; the stored table is symmetric |
| 28 | `zvo_CalcTimer.dat` (PhysCal) | 1.4.0 adds `addPhysTwist [54]` | same line (always 0; twist operators are not ported) |
| 29 | Finite restart amplitudes (#1392) | 1.5.0 can erase Slater coefficients or produce NaN OptTrans weights when the magnitude or multiplier overflows ([reproducer](https://github.com/tmisawa/Julia-mVMC/issues/146)) | CPU and CUDA rescale the affected block before normalization. Grand-canonical Slater coefficients are left unchanged. |

## 11.4 Numerical comparison policy

The detailed policy is [docs/NUMERICAL_COMPARISONS.md](../NUMERICAL_COMPARISONS.md) (issues #186/#190); the rules a reader needs are:

- **Never compare computed floating-point results bitwise**, including Rust against C. A comparison of `actual` and `expected` passes when
  $|{\rm actual}-{\rm expected}|\le{\rm abs}+{\rm rel}\cdot\max(|{\rm actual}|,|{\rm expected}|)$ with bounds that the test justifies by the operation, the problem scale, the
  conditioning and the solver residual; complex values are compared componentwise. NaN matches only NaN, infinities must match with sign.
- **Exact** (not toleranced): seed resolution, RNG initialization and state, 624-word blocks, draw order and draw count on a fixed control path, indices, flags,
  dimensions and discrete input contracts.
- Small floating-point differences can flip a Metropolis decision; the subsequent trajectory, saved configurations, solver termination and the final RNG state may then
  differ between implementations or platforms. This is allowed *after* the first numerical divergence has been located; it never allows a different RNG algorithm or a missing draw on
  an identical control path. Do not reseed or average runs to hide a defect.
- Long (20-step) runs are checked for **repeatability** (same implementation, same seed), short prefixes against independent reference checkpoints.
- Reference environment: Linux x86_64 (Dev Container on other hosts); macOS is a portability check. Julia references use Julia 1.13.1 with
  `extern/Julia-mVMC/Manifest-v1.13.toml`; record Julia/BLAS versions with generated fixtures. C-derived expected values are generated separately and checked in under
  `tests/fixtures/` with provenance; ordinary Rust tests never invoke C or Julia and never read `c_toolbox/`.

## 11.5 Open observations

C 1.5.0 added real-valued RBM support and corrected the OptTrans SR layout. Items 8 and 13–15 below describe the 1.4.0 fixtures. C 1.5.0 rejects FSZ + RBM because the FSZ kernels omit the RBM weight. Rust retains FSZ + RBM under #403 and verifies proposals against a full recomputation in `issue403_fsz_rbm_sampler.rs`.

Items noticed while writing this manual, to be handled by separate issues. "Observed" means reproduced with a release build of `mvmc`; "code reading" means seen in the sources but not exercised.

1. **Two-electron update `rsbOld`.** mVMC 1.3.0 defined `rsbOld = raOld + t*Nsite`, the *old site of electron a*, for the second index of the old matrix element $M^{\rm old}_{ab}$. mVMC 1.4.0 (upstream #100) uses `rbOld + t*Nsite` in all four two-electron update functions (`pfupdate_two_fcmp.c:230`, `pfupdate_two_real.c:230`,
   `pfupdate_two_fsz.c:235`, `pfupdate_two_fsz_real.c:221`). The element enters only through `vecS[msb]` and cancels in the ratio and the inverse update, so both choices agree to roundoff (`crates/mvmc-core/tests/two_electron_rsbold.rs`). Rust follows 1.4.0 on every path since #682; the real and real-FSZ updates used the 1.3.0 `raOld` before.
2. **PhysCal namelist admission.** The former validation gap was fixed in #366; optimization and PhysCal now share the check that rejects unsupported sections.
3. **`TwoBodyGEx` in optimization** is accepted and ignored, as in C (it was rejected with a stale "issue #30" message until #349).
4. **`--help` text** claims the default output directory is "namelist parent dir"; the code uses `<namelist parent>/output` (observed).
5. **`--mode`** is only a validated label; a mismatching label (for example `--mode fsz` on a real model) is silently accepted (observed).
6. **Timer file name** ignores `CDataFileHead` ([9.5](09-output-files.md#95-timers)).
7. Direct SR writes zvo_SRinfo.dat without the CG iteration column.
8. **(C 1.4.0) OptTrans derivative layout in real mode** (decision recorded in #370). C `calculateOptTransDiff` (`vmccal.c:652`) is called with a `double complex *` pointer offset (`vmccal.c:475`), so derivative *i* lands at complex slot `offset + i`, not at parameter slot *i*. In a real-mode run with `NQPOptTrans = 3` the native step-1 operands (`tests/fixtures/c_order_sr_operands/opt_real-cg-store0.txt`, observed) show derivative 1 missing, derivative 2 stored in the slot of derivative 1 and the last slot zero. Rust `opt_trans_diff` (`observables.rs:957`) keeps the mathematically correct layout, pinned by `real_mode_opttrans_derivatives_use_their_own_slots` (`sum_i w_i O_i = 1`). The defect is reported as tmisawa/Julia-mVMC#55; the two affected trailing entries of every operand array are excluded from the C comparison ([NUMERICAL_COMPARISONS](../NUMERICAL_COMPARISONS.md)). Complex mode was not examined.
9. **Lanczos failure output** differs ([6.2](06-theory-observables-lanczos.md#62-the-single-step-lanczos-wave-function)).
10. **Rust `modpara.def` defaults** differ from C ([7.2](07-input-files.md#72-modparadef)); results of a run that omits keys are therefore not interchangeable between the two programs.
11. **Negative `DSROptStepDt`** is negated and sets `SRFlag`, as in C.
12. **`Nelectron`/`Ne`** are accepted by the ModPara parser.
13. **(C 1.4.0) C ignores RBM parameters in real mode** (#379, reported as tmisawa/Julia-mVMC#59). With a real model (`ComplexType 0` orbitals) that declares RBM sections, C accepts `FlagRBM=1` silently, but the real sampler `vmcmake_real.c` contains no RBM code (0 occurrences of `RBM`; the complex `vmcmake.c` has 27), so the RBM weight is never applied. Observed on `tests/fixtures/c_orbital_inputs/namelist_rbm_real.def` (seed 1, step 1): C reports NPara = 55 (NProj 7, NRBM 36, NSlater 12) and a step-1 energy of 5.984544891656925, unchanged when the RBM overlay is changed from 0.125/-0.25 to all zeros and bit-identical to Rust with all RBM values zero. Rust keeps the correct RBM math in real mode (#669): the real sampler adds C's complex-path `UpdateRBMCnt`/`LogRBMRatio` to every proposal and the local energy applies the RBM ratio in every operator, including the real InterAll kernel, so a real-coefficient RBM run with real orbitals matches the same run with `Orbital ComplexType 1` (energy 6.224968242401510; before #669 the Rust real sampler also omitted the factor while its measurement applied it, giving 6.228711216019723). `rbm_real` therefore has no native C operand reference; `crates/mvmc-core/tests/issue669_real_rbm_*.rs` compare the real path with the complex path.
14. **(C 1.4.0) C ignores RBM parameters in FSZ/general-orbital runs** (#397/#403, added to tmisawa/Julia-mVMC#59). None of `vmcmake_fsz.c`, `calham_fsz.c`, `locgrn_fsz.c`, `calgrn_fsz.c`, `vmccal_fsz.c`, `slater_fsz.c` contains RBM code (0 occurrences; the complex `vmcmake.c` has 27), although `FlagRBM` is set and the RBM parameters are read and counted. Native C therefore samples and measures FSZ + RBM inputs with the RBM weight dropped (observed on the `fsz_rbm_physcal` native-C scenarios: with the `In*RBM*` overlays zeroed Rust agrees to 1.4e-14, with nonzero values the energies differ by O(1)). Rust applies the RBM factor in the FSZ sampler (acceptance ratio, rebuilt RBM counters after each spin-changing move), the FSZ Hamiltonian and the FSZ Green functions consistently; before #403 the Rust FSZ sampler mirrored the C defect while its measurement did not. Rust keeps the correct math, so FSZ + RBM with nonzero RBM values has no native-C numerical reference; the zeroed-overlay scenarios keep the native-C comparison, and `crates/mvmc-core/tests/issue403_fsz_rbm_sampler.rs` replays every sampled move against a full recomputation of Pfaffian x projection x RBM.
15. **(C 1.4.0) C never optimizes the OptTrans weights** (#676, reported as [tmisawa/Julia-mVMC#94](https://github.com/tmisawa/Julia-mVMC/issues/94)). C `GetInfoOptTrans` (1.3.0 and 1.4.0) (`readdef.c:1327-1328, 2799-2816`) writes `OptFlag[NProj + NOrbitalIdx + i] = 1`: the index is not doubled and the offset lacks the RBM term, so with `-o` the OptTrans weights stay at their input values while unrelated projection/Slater components are flagged (observed in `tests/fixtures/physcal_181/hubbard_chain_dh_opttrans/optimization-flags.txt`: components 35-37 set, the OptTrans tail 70-75 zero). Rust keeps the correct mathematics, as Julia and the resident GPU runners do: `-o` optimizes the real component of every weight, keeps its imaginary component fixed and changes no other flag (`set_opt_trans_opt_flags`). Rust formerly emulated the C writes (#100); that path was removed. C comparisons exclude the affected flag cells, SR rows/columns and derivative slot layout, with the reasons listed in [NUMERICAL_COMPARISONS](../NUMERICAL_COMPARISONS.md#opttrans-optimization-flags-676); multi-step `-o` trajectories are not compared with C.
16. **`NExUpdatePath` outside 0-6** (#681, #809). C returns `NONE` on an undefined path and repeats the initial configuration. Rust rejects such inputs before output. CPU runners support the t-J paths 4/5 and doublon-only path 6. Resident GPU runners accept 0-2 (0-3 with general orbitals). [Julia-mVMC#133](https://github.com/tmisawa/Julia-mVMC/issues/133)
17. **ComplexUHF record counts** (#680). C 1.3.0 `ReadDefFileError` printed `Error: <file> (Broken file or Not exist)` but returned 0, so a definition file with fewer records than declared ran with zero-filled terms. Upstream fixed this in 1.4.0 (#81; `extern/mVMC-1.4.0/src/ComplexUHF/readdef.c:70-74` returns 1), and Rust follows the fix: it prints the same line and then fails before any output. Extra records are dropped with a warning, and trailing blank lines are not records ([COMPLEX_UHF](../COMPLEX_UHF.md)).

18. **Nonsingular block matrices and full-factor INFO** (#731, [Julia-mVMC#98](https://github.com/tmisawa/Julia-mVMC/issues/98)). Full `DSKTRF("U","N")` flags every zero tridiagonal off-diagonal, including even-index separators that do not imply singularity. C `matrix.c:264-265` treats all such INFO values as failed planes. Two independent skew 2x2 blocks with upper entry 2 have Pfaffian 4 and a finite inverse, yet C returns INFO=2. The experimental, non-default faer rebuild accepts the nonsingular case under the existing clear-C-defect policy; true singular inputs still fail. The default CPU path is unchanged. This structural exception and the independent analytic regression are documented in [NUMERICAL_COMPARISONS](../NUMERICAL_COMPARISONS.md#nonsingular-block-matrices-and-full-factor-info-731); no numerical tolerance is relaxed.

19. **Complex RBM and first-step Lanczos** (#1039). C 1.5.0 `calHCACA1` uses the original hidden fields in the Hamiltonian after a two-electron move. Rust uses the moved fields and checks the affected terms against full endpoint sums. [Julia-mVMC#132](https://github.com/tmisawa/Julia-mVMC/issues/132)

20. **Charge RBM with no hidden bias** (#1045). C 1.5.0 may crash during optimization when only the couplings are defined. Rust computes only the coupling derivatives on CPU and GPU. [Julia-mVMC#134](https://github.com/tmisawa/Julia-mVMC/issues/134)

21. **Exact cancellation in independent Lanczos** (#1167). C 1.5.0 can report a nonfinite value after adding N↑ − N↓ in a balanced sector. CPU and CUDA accept a zero physical row when every applicable term reaches the same configuration and the coefficients sum exactly to zero with no rounding at any addition. Unresolved near cancellations still fail. [Julia-mVMC#140](https://github.com/tmisawa/Julia-mVMC/issues/140)

22. **Complex Pfaffians near the floating-point limit** (#1381). C 1.5.0 can reject a successful factorization when the sum of the real and imaginary parts overflows. Rust checks each component separately in both normal and FSZ rebuilds. A NaN or infinity in either component still causes failure. [Julia-mVMC#145](https://github.com/tmisawa/Julia-mVMC/issues/145)

23. **Overflowing pivot reciprocals** (#1438). A C 1.5.0 three-move update can return NaN for a finite Pfaffian. Rust's upper-triangle PfaPack path divides the pivot column directly when the reciprocal overflows. An unrepresentable inverse still causes failure when requested. [Julia-mVMC#147](https://github.com/tmisawa/Julia-mVMC/issues/147)

24. **Subnormal complex reciprocals** (#1458). C 1.5.0 can report success with NaNs in the inverse even when both components of a complex pivot's reciprocal fit. The CPU solver retains the rounding error of the scaled squared norm to distinguish the largest finite reciprocal from overflow. [Julia-mVMC#153](https://github.com/tmisawa/Julia-mVMC/issues/153)

## 11.6 What this manual did not verify

MPI execution (no launcher was available), macOS behaviour, the example programs under `crates/mvmc-cli/examples`, OptTrans (`-o`) runs,
FSZ/general-orbital runs, RBM runs, complex-mode runs, and numerical parity of any of the above with C or Julia. See [the appendix](appendix-checks.md).
