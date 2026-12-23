# 7. Input files

[Contents](README.md) · Previous: [6. Observables and Lanczos](06-theory-observables-lanczos.md) · Next: [8. Running](08-running.md)

`mvmc` reads **Expert-mode** input exactly as the C program does: one list file
(`namelist.def`) names a set of definition files, each introduced by a fixed
keyword. The authoritative description of every file format is the C manual,
[`extern/mVMC-1.4.0/doc/en/source/expert.rst`](../../extern/mVMC-1.4.0/doc/en/source/expert.rst)
(Japanese: `doc/ja`). This chapter summarizes the structure, records where the
Rust implementation differs, and gives the supported/rejected matrix, which is
taken directly from `crates/mvmc-core/src/validation.rs`.

The Standard-mode front end of the C package (`vmcdry`/StdFace, the `-s` option)
is available as `mvmc -s` / `mvmc --dry-run` for the lattices listed in [7.6](#76-standard-mode-stdface);
otherwise generate Expert-mode files with the C tools, or use the committed examples under
`benchmark/hubbard_chain/inputs/` and `tests/fixtures/` (see the [tutorial](10-tutorial.md)).

## 7.1 `namelist.def`

Each non-comment line is `Keyword filename`; keywords may appear in any order, lines starting
with `#` are skipped, and keyword matching is ASCII case-insensitive (`CheckWords`).
Rust extends the C 1.4.0 keyword list `cKWListOfFileNameList` (`extern/mVMC-1.4.0/src/mVMC/include/readdef.h:33`) with `InUpdateWeight`, `NBodyG` and `NBodyInterAll` from 1.5.0.

```text
ModPara LocSpin Trans CoulombIntra CoulombInter Hund PairHop Exchange Gutzwiller Jastrow SpinJastrow DH2 DH4
{Charge,Spin,General}RBM_{HiddenLayer,PhysLayer,PhysHidden}   (9 keywords)
Orbital OrbitalAntiParallel OrbitalParallel OrbitalGeneral TransSym
InGutzwiller InJastrow InSpinJastrow InDH2 InDH4  In{Charge,Spin,General}RBM_{HiddenLayer,PhysLayer,PhysHidden}
InOrbital InOrbitalAntiParallel InOrbitalParallel InOrbitalGeneral
OneBodyG TwoBodyG TwoBodyGEx NBodyG InterAll NBodyInterAll OptTrans InOptTrans BF BFRange InUpdateWeight
```

The Rust parser (`C_NAMELIST_KEYWORDS`, `crates/mvmc-expert-parsers/src/lib.rs:320`) uses the same
table and order. It additionally accepts the aliases `DoublonHolon2Site`, `DoublonHolon4Site`
(for `DH2`, `DH4`) and `QPTrans` (for `TransSym`); these are Rust/Julia extensions, not C spellings.

An example (`benchmark/hubbard_chain/inputs/hubbard_chain_L16/namelist.def`):

```text
ModPara  modpara.def
LocSpin  locspn.def
Trans    trans.def
CoulombIntra  coulombintra.def
OneBodyG greenone.def
TwoBodyG greentwo.def
Gutzwiller gutzwilleridx.def
Jastrow  jastrowidx.def
Orbital  orbitalidx.def
TransSym qptransidx.def
```

## 7.2 `modpara.def`

Lines are `Key value` (an optional `Key = value` is also accepted by the Rust parser; lines starting
with `-` are decoration). The parser is `parse_modpara_content`
(`crates/mvmc-expert-parsers/src/parsers/modpara.rs:20`) with the key table in `apply_param`
(`modpara.rs:45`); the C reader is `GetInfoFromModPara` (`readdef.c:2145`).

**Defaults.** Keys that are absent take the values below. The C values come from
`SetDefaultValuesModPara` (`readdef.c:2064`) and **differ from the C manual text** for several keys
(manual: `NSPGaussLeg` 8, `NVMCSample` 1000; code: 1 and 10); the code is authoritative. The Rust values are
`impl Default for ModParaParameters` (`crates/mvmc-expert-parsers/src/types.rs:233`), which follow the Julia
parser and **differ from C**. Always specify every key that matters explicitly.

| Key | Meaning | C default | Rust default |
|-----|---------|-----------|--------------|
| `CDataFileHead`, `CParaFileHead` | prefix of data (`zvo`) / parameter (`zqp`) output files | – (required line) | `zvo`, `zqp` |
| `OutputDir` | Output path relative to the namelist or absolute, without whitespace. Each combined prefix (directory, slash and file head) must fit in 191 bytes. `--out-dir` takes precedence. | `output` | `output` |
| `NVMCCalMode` | 0: optimize, 1: physical quantities (the CLI requires it to agree with `--physcal`, [8.1](08-running.md#selecting-the-calculation)) | 0 | 0 |
| `NLanczosMode` | 0 none, 1 energy, 2 energy + Green functions (PhysCal only) | 0 | 0 |
| `NLanczosStep` | 1 for one step, 2 for the electronic or pure-spin second step (PhysCal mode 1 only) | 1 | 1 |
| `NLanczosEstimatorMode` | 0 ordinary, 1 stabilized energy and variance in PhysCal mode 1 | 0 | 0 |
| `DLanczosGuideEps` | Positive for the near-zero guide, restricted to real normal orbitals in first-step mode 1 | 0 | 0 |
| `NDataIdxStart`, `NDataQtySmp` | numbering of output files; number of PhysCal samples | 0, 1 | 0, 1 |
| `Nsite` | sites | 16 | 16 |
| `Nelectron` or `Ne` | number of electron pairs, at least 1 | 8 | 8 |
| `Ncond` | conduction electrons, at most `2*(Nsite-NLocalSpin)`. When set, `NLocalSpin + Ncond` must be even and half the sum determines `Ne`. | -1 | -1 |
| `2Sz` | $2S_z$; -1 means "not fixed" (requires general orbitals) | -1 | -1 |
| `NSPGaussLeg`, `NSPStot` | spin projection mesh and $S$ | 1, 0 | 1, 0 |
| `NMPTrans` | $\lvert N_{\rm MP}\rvert$ translations; negative = anti-periodic; **must be nonzero** (1 = none) | 0 | 0 |
| `NSROptItrStep`, `NSROptItrSmp` | SR steps and final averaging window | 1000, step/10 | 1000, 1000 |
| `DSROptRedCut`, `DSROptStaDel`, `DSROptStepDt` | SR cutoff, diagonal shift, time step | 0.001, 0.02, 0.02 | 1e-6, 0.0, 0.01 |
| `NSRCG`, `DSROptCGTol`, `NSROptCGMaxIter` | CG switch, tolerance, max. iterations | 0, 1e-10, 0 | 0, 1e-10, 0 |
| `NStore` | store per-sample $O$ (0/1) | 1 | 1 |
| `NVMCWarmUp`, `NVMCInterval`, `NVMCSample` | burn-in, interval, samples. Interval and sample count must be positive integers | 10, 1, 10 | 1000, 1, 10000 |
| `NExUpdatePath` | 0 hop, 1 hop+exchange, 2 exchange (spin), 3 Kondo, 4/5 t-J, 6 doublon only | 0 | 1 |
| `RndSeed` | SFMT seed; the seed of rank/group $g$ is `RndSeed + g`; negative = clock | 11272 | 11272 |
| `NSplitSize` | MPI group width ([8.4](08-running.md#84-mpi-and-grouped-execution)) | 1 | 1 |
| `Nneuron`, `NneuronCharge`, `NneuronSpin`, `NneuronGeneral`, `NBlockSize_RBMRatio` | RBM hidden neurons and block size | 0, 0, 0, 0, 200 | 0, 0, 0, 0, 200 |
| `useDiagScale`, `RescaleSmat`, `NSRCGFallback`, `NSRCGAbortOnFail` | mVMC 1.4.0 SR-CG switches ([5.4](05-theory-sr.md#54-conjugate-gradient-solver-nsrcg--1)) | 0, 0, 0, 1 | same; `NSRCG 2` means DiagScale CG |
| `reweight` | sample reweighting | 0 | `1` uses the measured-to-sampled probability ratio |

`NOrbitalIdx` is not a `modpara.def` key; the number of orbital parameters is derived from the orbital file.
`NSROptFixSmp`, `NFileFlushInterval`, `ComplexType` and `NOneBodyG` are not ModPara keys and are rejected if supplied.

## 7.3 Definition files

Most definitions start with a 5-line header whose second line carries the count
(`NTransfer 64`), optionally a type line (`ComplexType 0`), then a table of rows. In the C manual
the formats are:

| Keyword | Row format | C manual |
|---------|-----------|----------|
| `LocSpin` | `site flag` (flag 1 = localized spin, 0 = itinerant) | `expert.rst:637` |
| `Trans` | `i σ_i j σ_j Re(t) Im(t)` ($-t\,c^\dagger_{i\sigma_i}c_{j\sigma_j}$) | `expert.rst:721` |
| `InterAll` | `i σ_i j σ_j k σ_k l σ_l Re(I) Im(I)` | `expert.rst:837` |
| `CoulombIntra` | `i U_i` | `expert.rst:960` |
| `CoulombInter`, `Hund`, `Exchange` | `i j value` | `expert.rst:1039`, `1118`, `1278` |
| `PairHop` | `i j value` (expanded to $(i,j)$ and $(j,i)$) | `expert.rst:1197` |
| `Gutzwiller` | $N_s$ rows `site idx`, then $N_G$ rows `idx optflag` | `expert.rst:1360` |
| `Jastrow` | rows `i j idx` for site pairs, then `idx optflag` | `expert.rst:1486` |
| `SpinJastrow` | same site-pair mapping and flag format as Jastrow, with `NSpinJastrowIdx` and `ComplexType 0` | C 1.5.0 |
| `DH2`, `DH4` | partner-site tables and `idx optflag` | `expert.rst:1608`, `1744` |
| `*RBM_*` | index tables and `idx optflag` | `expert.rst:1885-2285` |
| `Orbital`/`OrbitalAntiParallel` | $N_s^2$ rows `i j idx` (sign convention in the manual), then `idx optflag` | `expert.rst:2285` |
| `OrbitalParallel`, `OrbitalGeneral` | spin-resolved variants. With `NMPTrans < 0`, `OrbitalGeneral` requires one `i spin_i j spin_j idx sign` row per upper-triangle pair (sign ±1), then one `idx optflag` row per index (flag 0 or 1) | `expert.rst:2420`, `2557` |
| `TransSym` | `NQPTrans` lines `idx Re(weight) Im(weight)`, then `idx site mapped_site sign` rows | `expert.rst:2705` |
| `OneBodyG` | `i σ j σ'` | `expert.rst:2921` |
| `TwoBodyG` | `i σ j σ' k τ l τ'` | `expert.rst:3019` |
| `TwoBodyGEx` | rows identifying pairs of one-body entries (C: `GetInfoTwoBodyGEx`) | not described in the C manual |
| `OptTrans`, `InOptTrans` | optimized-translation weights and initial values | not described in the C manual |

Notes:

- Spin indices are 0 (up) and 1 (down). Site indices start at 0. Parameter indices in the `idx optflag` tables
  start at 0 and must cover $0\ldots N-1$.
- C 1.5.0 requires six fields per `Trans` row and ten per `InterAll` row. Supply both real and imaginary
  parts of the coefficient, writing `0` for the imaginary part of a real coefficient. The number of data rows
  must equal the header count, including when it is zero. Blank and comment-only rows are invalid.
- `Trans`, `Hund`, `Exchange`, `CoulombInter`, `CoulombIntra` and `PairHop` are parsed by the typed loaders in
  `crates/mvmc-expert-parsers/src/parsers/` (`coulomb.rs`, `hund.rs`, `exchange.rs`, `pairhop.rs`, `trans.rs`); the C
  readers are `GetTransferInfo` (`readdef.c:2304`), `ReadPairHopValue` (`readdef.c:2369`), `ReadPairDValue`
  (`readdef.c:2394`) and `GetInfoInterAll` (`readdef.c:2834`). The `load_hamiltonian_definition` API
  (`crates/mvmc-expert-parsers/src/definition.rs`) loads one of these families into an `ExpertModeData`.
- The `ComplexType` line of an index file selects real (0) or complex (1) parameters of that block and
  therefore the real/complex execution mode ([3.3](03-theory-wavefunction.md#33-real-and-complex-modes)).
- The optimization flag of a parameter (`optflag`) is 1 to optimize, 0 to keep fixed. A fixed parameter whose
  initial value is not supplied is set to 0 and consumes no random number ([3.7](03-theory-wavefunction.md#37-initial-values-and-synchronization)).

### Variable-order correlations and interactions (C 1.5.0)

`NBodyG` and `NBodyInterAll` support normal and general orbitals on CPU. Put `NNBodyG` or `NNBodyInterAll` followed by the term count on line 2 of a five-line header. Write one term per line. Empty lines and whole-line `#` comments are ignored.

Start each term with a positive order `N`, followed by `N` creation and annihilation pairs `i s j s` in product order. General orbitals allow different spins in a pair. Normal orbitals require equal spins. For example, `3 0 0 0 0 1 1 1 1 2 0 2 0` measures a product of three site densities. For `NBodyInterAll`, append the real and imaginary parts of the coefficient in that order. `NBodyInterAll` and BackFlow `NBodyG` require complex variational parameters and `NLanczosMode=0`.

### t-J and doublon-only updates (CPU)

`NExUpdatePath=4` forbids double occupancy and moves electrons to empty sites. Use `0 < Ncond < Nsite`. Path 5 adds exchange and allows `Ncond=Nsite`. Both paths also propose conduction spin flips for general orbitals with `2Sz=-1`. Path 6 moves up and down electrons together. Use normal orbitals with `0 < Ne < Nsite` electron pairs.

All three paths require `NLocalSpin=0` and exclude RBM and BackFlow. Normal orbitals also support first-step Lanczos. Exchange and pair hopping are projected after both electrons have moved.

### Local-spin update weights (C 1.5.0)

For `NExUpdatePath=2`, add `InUpdateWeight updateweight.def` to the namelist.
Put `NUpdateWeight 3` on line 2 of a five-line header, then add these rows.

```text
Exchange 2
LocalSpinFlip 1
PairSpinFlip 1
```

This selects the three kernels with probabilities 1/2, 1/4 and 1/4.
Omitted rows have zero weight. Adjust the row count accordingly.
Spin flips require `OrbitalGeneral` with `2Sz=-1`. Pair flips also require
one local spin per site, `Nsite>=2` and `Ncond=0`. Opposite-spin pairs
are rejected. The time log adds `acc_psf` and `n_psf` for explicit weights.

CPU and CUDA require at least one site with `LocSpin=1` for a positive
`LocalSpinFlip` weight. With general orbitals and no explicit weights, this
also applies to path 3 and to path 2 with `2Sz=-1`. For exchange alone on
path 2, set `NUpdateWeight 1` and supply only `Exchange 1`.

### BackFlow inputs (C 1.5.0)

For real or complex normal and general orbitals on CPU, add both lines to `namelist.def`.

```text
BF bf.def
BFRange rangebf.def
```

Use `NLocalSpin=0`, `NSPGaussLeg=1` and `NExUpdatePath=0` or `1`. Disable RBM. Normal orbitals also exclude OptTrans. In `BFRange`, each site must list itself and all bonds must be mutual. Antiperiodic boundaries (`NMPTrans < 0`) require a fourth column for the seam phase (+1 or −1).

General orbitals require `NExUpdatePath=0` and `reweight=0`. PhysCal accepts first-step Lanczos with diagonal and Transfer terms. One OptTrans component is allowed with `NLanczosMode=0`. Use `2Sz=-1` for spin-changing operators.

For normal orbitals, use `NLanczosMode=0` for optimization and ordinary PhysCal. PhysCal (`NVMCCalMode=1`) also supports `NLanczosMode=1` with diagonal terms and spin-conserving `Trans` only. Omit `PairHop`, `Exchange`, `InterAll`, `NBodyInterAll` and `NBodyG` in this mode.

Both definitions have two consecutive five-line headers. The `BF` file takes `NBackFlowIdx 1` and either `BFCompact 1` or the explicit table of bond pairs. The first coefficient η starts at 1 and the others at zero, consuming no random draws. The imaginary component of η is always fixed. See [BackFlow](../BACKFLOW.md) for examples and limitations.

## 7.4 Initial parameter values

Initial values come from three sources, applied in this order (C: `InitParameter`, `ReadInitParameter`, `ReadInputParameters`;
Rust: the "init → initial.def → In\*.def → sync" order stated at `crates/mvmc-core/src/run.rs:1684`):

1. **Random initialization** of the optimized RBM and Slater parameters ([3.7](03-theory-wavefunction.md#37-initial-values-and-synchronization)).
2. An **initial parameter file** in the format of `zqp_opt.dat` (a header of 6 floats and 3 floats per parameter; the last
   complete record wins). C passes it as the second positional argument of the driver
   (`vmcmain.c`, `ReadInitParameter`, `parameter.c:95`); Rust reads it with `read_initial_def`
   (`crates/mvmc-core/src/initial_params.rs:78`) and the CLI option `--initial-def auto|none|PATH`
   (`auto` loads a neighbouring `initial.def` if present). The number of floats per record must match
   $6+3\,(N_{\rm proj}+N_{\rm RBM}+N_{\rm BF}+N_{\rm Slater}+N_{\rm OptTrans})$ (`load_para_triples`).
3. The **`In*` files** (`InGutzwiller`, `InJastrow`, `InSpinJastrow`, `InDH2`, `InDH4`, `In*RBM_*`, `InOrbital*`, `InOptTrans`): a header
   and rows `idx Re Im` — the same format as the per-block files `zqp_*_opt.dat` written by a run
   ([9.3](09-output-files.md#93-optimized-parameters)), so a run's output can be fed back directly.

Records may wrap across lines. Start each new record on a fresh line.
Every parameter in every record must have finite real and imaginary parts.
Use `ComplexType 0` for `Gutzwiller`, `Jastrow` and `SpinJastrow` and set the imaginary parts of their initial values to zero.
Each `In*` header count must match its definition. Supply each index once in `InGutzwiller`, `InJastrow` and `InSpinJastrow`.

For a fixed-parameter PhysCal run the parameter file given to `--physcal` is read with `read_opt_para_file`
(`crates/mvmc-core/src/initial_params.rs:102`).

## 7.5 Supported and rejected inputs

The checks below are in `crates/mvmc-core/src/validation.rs`. They run before any
initialization or output; a rejected input exits with `error: ...` and non-zero status.

### Namelist keywords (`validate_namelist_sections`, `crates/mvmc-core/src/validation.rs`)

| Keywords | Parameter optimization | PhysCal |
|----------|-----------------------|---------|
| `ModPara`, `LocSpin`, `Trans`, `CoulombIntra`, `CoulombInter`, `Hund`, `Exchange`, `Gutzwiller`, `Jastrow`, `Orbital`, `OrbitalAntiParallel`, `OrbitalParallel`, `OrbitalGeneral`, `OneBodyG`, `TwoBodyG`, `TransSym` (alias `QPTrans`) | accepted | accepted |
| `PairHop`, `InterAll`, `DH2` (`DoublonHolon2Site`), `DH4` (`DoublonHolon4Site`), `OptTrans`, `InOptTrans`, all `{Charge,Spin,General}RBM_*`, `In{Gutzwiller,Jastrow,Orbital,OrbitalAntiParallel,OrbitalParallel,OrbitalGeneral,DH2,DH4}` (and aliases `InDoublonHolon*`), `In{Charge,Spin,General}RBM_*` | accepted | accepted |
| `TwoBodyGEx` | ignored after validation | measured with `NLanczosEstimatorMode=0` |
| [`SpinJastrow`, `InSpinJastrow`](#spinjastrow) | CPU and resident CUDA, fixed number or grand-canonical dense SR | CPU and resident CUDA, fixed number or grand canonical |
| any other `In…` keyword | rejected ("unsupported namelist section") | rejected |
| `NBodyG` | parsed without measurement | measured for normal and general orbitals |
| `NBodyInterAll` | contributes to energy for normal and general orbitals | same |
| `BF` and `BFRange` | supply both for normal and general orbitals on CPU | same |
| unknown keywords | rejected | rejected |

Optimization and PhysCal share the namelist admission check. See `crates/mvmc-cli/tests/issue366_physcal_admission.rs` for PhysCal rejection tests.

With `NLanczosEstimatorMode=1`, both optimization and PhysCal reject a nonempty
`TwoBodyGEx` definition even when `NLanczosMode=0`. The check uses the number
of rows, so an empty definition is allowed. To measure factored Green functions,
set `NLanczosEstimatorMode=0` or omit that key. This follows C mVMC 1.5.0
`readdef.c` lines 1456–1462 and applies on both CPU and CUDA (#1175).

### SpinJastrow

The [C 1.5.0 examples](../../tests/fixtures/spinjastrow_820/README.md) use
$\exp(\sum_{i<j} v^s_{ij} m_i m_j)$ with $m_i=n_{i\uparrow}-n_{i\downarrow}$
(`projection.c` lines 94–106).
In the [definition file](../../tests/fixtures/spinjastrow_820/spinjastrow.def),
set `NSpinJastrowIdx` to the number of coefficients and give both directions
of each distinct site pair the same index. The exponent
counts each pair once. Use real coefficients (`ComplexType 0`) even for
complex orbitals. In the restart record, place the block after Jastrow and
before DH2/DH4. Set the imaginary parts to zero there and in `InSpinJastrow`.

- **Fixed particle number.** CPU and resident CUDA support optimization and
  PhysCal for real and complex normal and general orbitals. The separate
  low-level [`projection_tables`](../../crates/mvmc-core/src/sampling/projection.rs) helper for interval sampling accepts only
  Gutzwiller and Jastrow.
- **[Grand-canonical sampling](#grand-canonical-sampling-150).** CPU and
  resident CUDA include the factor in sampling, dense SR derivatives
  (`NSRCG=0`) and PhysCal measurements. Use `NSPGaussLeg=1` for both
  general and anti-parallel pairing. Total-spin projection rejects a
  SpinJastrow block even if all its coefficients are zero (C 1.5.0
  `readdef.c` lines 1337–1356). The same restriction applies to
  [first-step stabilized PhysCal](#stabilized-lanczos).

### ModPara values (`validate_supported_modpara`, `validate_sr_controls`; both entry points)

| Condition | Result |
|-----------|--------|
| `NMPTrans == 0` | rejected (use 1 for "no translation projection", the C contract) |
| `NSplitSize < 1` | rejected |
| `NLanczosMode` not in 0..2 | rejected |
| `NSRCG` outside 0, 1, 2 | rejected for any `NStore` by C 1.5.0 and Rust |
| `RescaleSmat 1` without `NSRCG 1` | rejected with the C 1.4.0 error |
| SR-CG with a negative `DSROptStepDt` | rejected with the C 1.4.0 error (no diagonalization mode for CG) |
| `reweight 1` | CPU and CUDA support normal orbitals, general orbitals and GC. BackFlow requires normal orbitals |

### Parameter optimization (`validate_para_opt`, `crates/mvmc-core/src/validation.rs`)

| Condition | Result |
|-----------|--------|
| `NLanczosMode=1` or `2`, classical first step | For supported normal orbitals C 1.5.0, CPU and resident CUDA run ordinary SR and write no Lanczos measurements. See [the C regression](../../tests/fixtures/opt_lanczos_1228/README.md). |
| Positive `NLanczosMode` with general orbitals, a stabilized estimator, guide sampling or second step | Requires PhysCal. The same applies to independent `LsTrans` or `LsInterAll` operators. Existing model restrictions on RBM, BackFlow and N-body operators still apply. |
| `NVMCCalMode != 0` | rejected for the optimization entry point ("cannot run parameter optimization; use fixed-parameter PhysCal"); `NVMCCalMode 1` selects PhysCal with an optional parameter file ([8.1](08-running.md#selecting-the-calculation)) |
| normal (not general) orbitals with `2Sz != 0`, including the -1 default of a ModPara without `2Sz`; general orbitals with an odd `2Sz` other than -1 (C `readdef.c:691-699`) | rejected (also in PhysCal) |
| `InterAll` site outside $0\ldots N_s-1$, spin not in {0,1}, or (normal orbitals or fixed `2Sz`) with a spin-changing pair ($\sigma_1\ne\sigma_2$ or $\sigma_3\ne\sigma_4$) | rejected |
| `NSite`, `NElec`, `NVMCWarmUp`, `NSROptItrStep` negative; `NVMCSample` or `NVMCInterval` $\le0$ | rejected |
| incomplete Expert input (`input_errors` non-empty) | rejected (also in PhysCal) |

### Physical quantities (`validate_phys_cal`, `crates/mvmc-core/src/validation.rs:244-291`)

| Condition | Result |
|-----------|--------|
| `NLanczosMode > 0` with general (FSZ) orbitals | mode 1, step 1 only, path 0 with diagonal and Transfer terms, no OptTrans, RBM or reweighting |
| `NLanczosMode > 0` with a spin-changing `Trans` row | requires general orbitals |
| `NLanczosMode = 2` without `TwoBodyGEx` and with duplicate `OneBodyG` entries | rejected |

### Grouped execution (`validate_sr_controls`, `crates/mvmc-core/src/validation.rs:9-22`; applies when `NSplitSize > 1`)

| Condition | Result |
|-----------|--------|
| Optimization or PhysCal with `NSRCG != 0` | rejected by C 1.5.0 and Rust |
| PhysCal / optimization with general (FSZ) orbitals, any `NQPFull` | accepted (C defines it; checked against native C at 2 and 4 ranks, #349) |
| `NLanczosMode > 0` PhysCal | accepted (C defines it) |
| `NQPOptTrans > 1` / `OptTrans` | accepted (C defines it) |
| `NSplitSize > 1` but the reducer is not a group communicator (`validate_reducer_rank`, `crates/mvmc-core/src/validation.rs:47-66`) | rejected ("requires an MPI group communicator") |

### Command-line level (`crates/mvmc-core/src/run.rs`, `crates/mvmc-cli/src/lib.rs`)

| Condition | Result |
|-----------|--------|
| `--physcal` with `NVMCCalMode = 0`, or `NVMCCalMode` other than 0/1 | rejected by `select_calculation` (`crates/mvmc-cli/src/lib.rs:1094`) right after parsing, before any initialization or output |
| `--nsteps <= 0` and not PhysCal (also `NSROptItrStep = 0`) | rejected ("nothing to run") |
| window `nsmp > nsteps` | rejected (`validate_optimization_window`, `run.rs:1638`) |
| `--physcal-trace` without a serial `--physcal` run | rejected |

### Behaviour of the C program that Rust does not provide

BackFlow with `NLanczosMode=2` is unsupported. Resident CUDA supports
ordinary BackFlow optimization and PhysCal under the
[CPU and CUDA coverage limits](../BACKFLOW.md#cpu-and-resident-cuda-coverage).

Complex general orbitals (FSZ) with RBM are a Rust extension. C mVMC 1.5.0 rejects this combination. The CPU CLI warns once per run and includes the RBM weight even in FSZ mode.

The [CPU restriction audit](../reference/c-to-julia/verification/issue-577-cpu-restrictions.md) records the older input contract.

## 7.6 Standard mode (StdFace)

`mvmc -s <stan.in>` ports the C `-s` option: the Standard-mode keyword file is read by the pure-Rust
`mvmc-stdface` crate (a port of `extern/mVMC-1.4.0/src/StdFace/src`, mVMC solver branches only), the Expert
files (`modpara.def`, `namelist.def`, `locspn.def`, `trans.def`, interaction files, `gutzwilleridx.def`,
`jastrowidx.def`, `orbitalidx*.def`, `qptransidx.def`, `greenone.def`, `greentwo.def`, `geometry.dat`,
`lattice.gp`) are written into `--out-dir` (default: the current directory, as in C), and the generated
`namelist.def` is then run. `mvmc --dry-run <stan.in>` only generates the files (C `vmcdry.out`). The C text
that goes to standard output is reproduced, and an error such as an unknown keyword exits with status 255 like
C (`StdFace_exit(-1)`).

The generated files and the console output are byte-identical to the C program for the checked-in fixtures (except for the corrected C defects listed below)
(`tests/fixtures/stdface/`, provenance in `tests/fixtures/stdface/PROVENANCE.md`), including the sign of
zero in `-0.000000000000000`. Keyword parsing follows C (`fgets` chunks of 255 bytes, `TrimSpaceQuote`,
`strtok` on `=`, `sscanf` for numbers, duplicate detection), so for example `2S`, `method` and
`CDataFileHead` are rejected because the mVMC build of StdFace does not know them.

| Lattice (`lattice =`) | Status |
|-----------------------|--------|
| `chain` | supported |
| `ladder` | supported (see the C defect below) |
| `tetragonal`/`square`, `triangular`, `honeycomb`, `kagome` | supported |
| orthorhombic/cubic, face-centered orthorhombic/cubic (fcc), pyrochlore | supported, corrected C defects ([7.6.1](#761-three-dimensional-lattices)) |
| `wannier90` | supported (Hubbard and spin models; data files, see below) |

Wannier90 lattice: `zvo_geom.dat` (required), `zvo_hr.dat`, `zvo_ur.dat`, `zvo_jr.dat` and, for
`doublecounting = hartree|hartree_u|full`, the density matrix `zvo_dr.dat` are read from the **current
directory** (as C does; the mVMC build of StdFace has no `CDataFileHead` keyword, so the prefix is always
`zvo`). Besides the usual files StdFace writes `lattice.xsf`, `wan2site.dat` and, with double counting,
the UHF initial guess `initial.def`; `mvmc -s` does not feed that `initial.def` to the optimizer as an
initial-parameter file unless `--initial-def` is given. The Kondo model is not available for Wannier90
(C: "wannier + Kondo is not available !"). Corrected C behaviour (reads of uninitialised memory):
a missing `zvo_hr.dat`/`zvo_ur.dat`/`zvo_jr.dat` is skipped with the C message and yields no terms (C then
crashes when it frees the unset arrays); the UHF initial guess starts from zero; a spin model whose
`zvo_ur.dat` lacks the on-site U of an orbital stops with an error (C divides by an uninitialised value).
Unchanged C behaviour worth knowing: the `cutoff_tR`, `cutoff_UR`, `cutoff_JR` keywords are printed but
have no effect, because the box-based `cutoff_*Vec` test is always selected (C compares the `double`
`cutoff_*Vec[0][0]` with the integer marker `2147483647`).

Differences from the C program (corrected defects, issue #404). The C StdFace has clear defects in its
lattice routines that the port does **not** reproduce; the C output is kept as the historical fixture
(`tests/fixtures/stdface/<case>/expected/`) and the corrected output is checked separately
(`expected_fixed/`, produced by a patched C build, see `tests/fixtures/stdface/README.md`):

- Ladder: C rejects the isotropic `t`, `V`, `J` (`NotUsed` checks that precede the reads), so a ladder needed
  `t0, t1, t2, t1', t2'` and the Kondo coupling `J` could not be set. They are accepted for the Hubbard and
  Kondo models and rejected for the spin model; `t'`, `V'`, `J'` are rejected everywhere.
- Ladder: C replaces the printed `Wx` by the number of legs (ignoring `a`, `Wx`, `Wy`); the cell vector is now
  the number of legs times the printed `Wx`/`Wy`. All nine `a0W..a2H` entries are rejected, and the spin and
  Hubbard branches use the same `J1'`/`J2'` names in messages.
- Chain, triangular, honeycomb: `J''` messages say `J0''`, `J1''`, `J2''` instead of `J0'`, `J1'`, `J2'`.
- Triangular: `t''` is checked for a spin model (C tested `t'`); `J'`, `J''` are rejected for Hubbard/Kondo.
- Honeycomb: `t''`, `t0''..t2''`, `V''`, `V0''..V2''` are rejected for a spin model, and the complete `J` family
  is rejected for Hubbard/Kondo.
- Kagome: the duplicated `t0` check is removed, and `t''`, `V''`, `J''` (and their bond-specific forms), which
  the kagome Hamiltonian does not use, are rejected instead of being silently ignored.
- Square and honeycomb: the second `V'` console line is not printed.
- All lattices: C reserves four on-site transfer terms per site but writes six when `Gamma` and `Gamma_y` are both
  non-zero (heap overflow, a crash for some inputs); the port has no such limit.

### 7.6.1 Three-dimensional lattices

`lattice = orthorhombic` (aliases `simpleorthorhombic`, `cubic`, `simplecubic`), `lattice = fcorthorhombic`
(`face-centeredorthorhombic`, `fco`, `face-centeredcubic`, `fccubic`, `fcc`) and `lattice = pyrochlore` (four sites
per cell) port `Orthorhombic.c`, `FCOrtho.c` and `Pyrochlore.c`. The size is `L`, `W`, `Height` (a cuboid of cells) or the
super-cell matrix `a0W` ... `a2H` (not both), the cell edges are `a`, `Wlength`, `Llength`, `Hlength` or the vectors
`Wx` ... `Hz`, and `phase0`, `phase1`, `phase2` are the boundary phases in degrees. Output additionally contains
`lattice.xsf` (XCrySDen; the file is empty if an input check stops the run, as in C).

| Lattice | Bonds | Hubbard/Kondo parameters | Spin parameters |
|---------|-------|--------------------------|-----------------|
| orthorhombic | `t0`, `t1`, `t2` along W, L, H; `t0'`, `t1'`, `t2'` face diagonals (L-H, H-W, W-L); `t''` body diagonals | `t`, `t'` set the defaults of the three components, `t''` and `V''` are single values | `J0`..`J2`, `J0'`..`J2'`, `J''` (and the isotropic `J`, `J'`) |
| fcc / fco | `t0`, `t1`, `t2` (two bonds each, the six nearest neighbours), `t0'`, `t1'`, `t2'` (along W, L, H: second neighbours) | `t`, `t'` as above | `J0`..`J2`, `J0'`..`J2'` |
| pyrochlore | `t0`, `t1`, `t2` and `t0'`, `t1'`, `t2'` are the six bond directions of the tetrahedra (nearest neighbours only) | `t`, `V` only (`t0'` etc. default to `t`) | `J0`..`J2`, `J0'`..`J2'` (default to `J`) |

**C defects that are not reproduced.** The 3D C sources contain clear errors; the Rust port implements the
correct behaviour, keeps the unmodified C output as `c_historical/` in the fixtures and takes the expectation from a
copy of the C source with `c_toolbox/stdface/3d_defects.patch` applied (`tests/fixtures/stdface/README_3d_defects.md`):

* pyrochlore Kondo lattice: C couples every localized spin of a cell to conduction site 3 (`isite + 3`) and leaves
  the conduction sites 0-2 without Kondo coupling; each conduction site now couples to its own localized spin;
* face-centered orthorhombic Kondo lattice: the localized spin ignored `h`, `Gamma`, `Gamma_y` (the other lattices
  apply them); they are applied now;
* unused parameters were accepted silently and are rejected now with the usual `... is not used` error: `V2`, `V0'`,
  `V1'`, `V2'`, `V''` in the spin model; `J'`, `J''` in the Hubbard/Kondo model of the orthorhombic and pyrochlore
  lattices; `t''`, `V''`, `J0''`..`J2''` (and in the spin model `J''`, `J0''`..`J2''`, which C read and dropped) on
  the face-centered lattice; `t'`, `t''`, `V'`, `V''`, `J'` (and in the spin model `J'`, `J''`) on the pyrochlore lattice;
* `ntransMax` omits the `Gamma_y` terms of the itinerant-electron local term (six per site, four counted):
  C overflows the heap (pyrochlore with `Gamma` and `Gamma_y` exits with SIGSEGV); the port needs no fixed bound.

## Grand-canonical sampling (1.5.0)

Set `NGrandCanonical=1` to sample even particle sectors. `NGCInitNelec` selects the initial count and defaults to -1. Use complex variational mode, `NLocalSpin=0`, `NExUpdatePath=0`, `NSRCG=0` and `NLanczosMode=0` for ordinary sampling. General pairing requires `2Sz=-1` and `NSPGaussLeg=1`. Anti-parallel pairing requires `2Sz=0` and a Hamiltonian that conserves $S_z$. With [SpinJastrow](#spinjastrow), it also requires `NSPGaussLeg=1`. BackFlow, RBM, OptTrans and InUpdateWeight are excluded.

Ordinary GC supports `reweight 1` on CPU and [resident CUDA](../design/gpu-grand-canonical.md). For ordinary CUDA optimization and PhysCal, use `NSplitSize=1` or `2`. Two GPUs must have the same compute capability.

Each `AnomalousG` row has the form `type i s j t`. Type 1 creates a pair in the specified order and type 0 annihilates it. Append the real and imaginary coupling components for `AnomalousTerm`. See the [anti-parallel example](../../tests/fixtures/gc_811/ap/namelist.def).

### Stabilized Lanczos

Set `NVMCCalMode=1`, `NLanczosMode=1`, `NLanczosEstimatorMode=1` and use
a multiple of 16 samples per chain. At least 8 samples are required with
4 to 16 equal blocks of at least two samples. The output is `zvo_pl_out_001.dat`.
For both canonical steps 1 and 2, set `NExUpdatePath=0` for mobile electrons
or `NExUpdatePath=2` for pure spins. For a real
first-step run with path 0, supply `LsTrans` or `LsInterAll` in the same format
as `Trans` and `InterAll` to generate the basis using a separate operator.
Both operators must be nonempty, Hermitian, real and spin conserving.
Omit native couplings and Green functions.

For [grand-canonical stabilized PhysCal](../design/gpu-gc-stabilized.md),
use only the first step (`NLanczosStep=1`) and `reweight 0`. Use diagonal
terms and Hermitian spin-conserving transfers. Omit Green functions,
anomalous terms, `Twist` and independent operators.
Number statistics are in `zvo_gc_pl_number_001.dat`. Build with
`--features gc-refinement` to refine ambiguous final proposals.
