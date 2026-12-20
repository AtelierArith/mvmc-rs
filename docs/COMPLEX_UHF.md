# ComplexUHF initial-orbital tool (`mvmc uhf`)

Issue #350, related to #185. Pure-Rust port of the C tool in
`extern/mVMC-1.4.0/src/ComplexUHF/` (documented in
`extern/mVMC-1.4.0/doc/en/source/appendix.rst`). The C source is the
authority for input contract, operation order, SFMT draw order and output
format. The implementation is the crate `crates/mvmc-uhf`; the command line is

```text
mvmc uhf namelist.def [OptParaFile]
```

Like the C `UHF namelist.def` executable, definition files and outputs are
resolved against the current directory, and the optional second argument is
accepted but unused (C `UHFmain.c` never reads `argv[2]`). Exit status is 0
after convergence, 255 when `IterationMax` is exhausted (the files are still
written, C `return -1`) and 1 for input errors.

## Algorithm (C operation order preserved)

1. `initial.c`: with `NInitial == 0`, `G[a][b] = 0.01*(genrand_real2()-0.5)`
   for all `(2*Nsite)^2` entries in row-major order from
   `init_gen_rand(RndSeed)`; otherwise `G` is zero except the `Initial`
   records (no draws).
2. Loop `step = 0 .. IterationMax-1`: `makeham` (Transfer, CoulombIntra,
   CoulombInter, Hund, Exchange, PairHop, InterAll Hartree-Fock decoupling),
   `diag` (tenferro Hermitian eigendecomposition of the upper triangle), `green`
   (a serial tenferro contraction of `conj(U) Uᵀ` on the occupied columns), `cal_energy`
   (energy from the un-mixed new `G`, residual
   `sqrt(sum|G_old-G|^2)/(2 Nsite^2)`, particle number, then linear mixing with
   `Mix`). Stop when `rest < 0.1^EPS` (`EPS` successive multiplications by
   `0.1`).
3. `output.c`: `_result`, `_eigen`, `_gap`, `_UHF_cisajs` and, when an orbital
   definition is present, `{CParaFileHead}_AP_Fij.dat`/`_P_Fij.dat`/
   `_General_Fij.dat` and `*Orbital_opt.dat` (AP-only mode re-diagonalises the
   up and down blocks of the last `Ham`). Every optimizer parameter gets
   `+ genrand_real2() * 10^-EpsSlater` on its real part, drawn in index order
   after the iteration (AP first, then P in mode `Orbital`+`OrbitalParallel`).

The `*_opt.dat` files are read by the Rust optimizer through the
`InOrbital` namelist key, as in `samples/tutorial_1.3/run_uhf.sh`.

Each run reuses its tenferro engine and both Green buffers. The Rust state
stores one column-major basis in `HfState::occupied`. C's `R_SLT` and
`L_SLT` correspond to its conjugate and transpose. The contraction applies
the conjugation on the left. `hf::cal_energy` takes the same CPU engine
and returns a `Result`. After the ordered trace and residual, it mixes
the real and imaginary lanes together in a single real AXPBY operation.
The contraction may
sum over occupied orbitals in a different order from C's `zgemm`. The complex
Green function, per-step energy and residual, and convergence step are checked
against the existing independent C fixtures.

C obtains ascending eigenpairs with LAPACK `zheev('V','U')`. Rust uses the same
authoritative triangle and ascending eigenvalue order, with the raw eigenvector
phases returned by the tenferro CPU backend. The occupied-space Green function
and the orbital projector comparisons account for phase and basis freedom within
a wholly occupied degenerate eigenspace. Solver errors are returned with their provider source.

On a Linux x86_64 Xeon E5-2699 v3 with Rust 1.99.1 and OpenBLAS, a single-CPU
run of 20 Hartree–Fock iterations took 0.48 s with LAPACK and 0.34 s with
tenferro at 64 sites. At 128 sites it took 3.26 s and 1.65 s respectively.
These are median process CPU times from three interleaved runs of each
`test-fast` binary after warmup, using half-filled periodic Hubbard rings with
directed hoppings `1 ± 0.125i`, on-site coupling 4, mixing 0.5 and seed 1.
Both builds produced the same final energy and particle number at output
precision for these inputs.

### Orbital export contractions

The anti-parallel export diagonalizes strided spin blocks of the Hamiltonian
and contracts their occupied columns with a plain transpose. General and
anti-parallel-plus-parallel output uses strided views of the even and odd
columns of `U = conj(R_SLT)` and subtracts the product's transpose. C subtracts
each adjacent orbital pair's contributions before accumulating. The contraction
changes that grouping and can round differently. The existing orbital projector
and SFMT noise comparisons pass for all ten C fixtures. An unmodified C 1.5.0
UHF build reproduced the eight stored orbital files of the anti-parallel,
anti-parallel-plus-parallel and general sample inputs byte for byte.

The following measurements predate the borrowed views in #1404. They isolate
orbital matrix assembly, including operand packing and output allocation.
They exclude diagonalization and file output.
The test used complex synthetic inputs with half filling, Rust 1.99.1
`test-fast`, one CPU pinned on a Linux x86_64 Xeon E5-2699 v3, and a serial
tenferro engine. Each result is the median of seven interleaved warmed samples.

| Sites | AP scalar (µs) | AP tenferro (µs) | General scalar (µs) | General tenferro (µs) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2.14 | 8.24 | 15.29 | 13.44 |
| 64 | 966.83 | 82.90 | 4887.96 | 249.55 |
| 128 | 4979.17 | 332.56 | 104197.10 | 3597.05 |

## Large normal Slater matrices and initialization retries (#526)

Normal sampling validates each initial electron placement using the complex
Slater factorization, including for a real-valued run. `Nsize = 2 * Ne` is
the matrix dimension; it need not equal `Nsite`. Positive factorization INFO
causes another placement. After **101 completed calls**, initialization fails,
even if call 101 returns a nonpositive INFO. This matches
`src/mVMC/vmcmake.c::makeInitialSample` in the C reference: increment `loop`,
abort if `loop > 100`, then test whether the reduced INFO is positive.
Rust returns a typed error with `Nsize` and the local/comm1 INFO instead of
calling `MPI_Abort`. Increasing the retry limit changes the C contract.

The investigation recorded in [issue #526](https://github.com/AtelierArith/mvmc-rs/issues/526)
found that the default random Slater initialization failed at half-filled
Hubbard-chain sizes 464, 500 and 512, while sizes 448 through 460 and
`Nsite=512, Nsize=256` started. These are observations for that input and
reference environment, **not a universal dimension limit**. The issue reports
the same failure in the C executable. A positive INFO alone does not establish
the cause of singularity or justify changing the factorization.

An external starting orbital can be supplied without changing the default
initialization algorithm:

1. Run `mvmc uhf namelist.def` with matching sites, particle number and orbital
   index definitions, using the UHF input contract below.
2. Check convergence and the generated `zqp_APOrbital_opt.dat` (or the matching
   parallel/general orbital output).
3. Add `InOrbital zqp_APOrbital_opt.dat` to the optimizer's Expert-mode
   namelist and run `mvmc namelist.def`. The filename prefix follows
   `CParaFileHead`; copy the file or use the appropriate input path.

This is an input workflow, not a demonstrated L=512 workaround. The #526
investigation did not obtain a converged L=512 UHF orbital within ten minutes
and did not establish that such an orbital starts the sampler. An arbitrary
scalar rescaling of `initial.def` is insufficient: parameter synchronization
normalizes the Slater block to `D_AMP_MAX=4.0`. Replacing the random default
would require an independently validated orbital with the same parameter map,
followed by a C/Rust initialization comparison. Neither an unconverged UHF
output nor a differently indexed orbital supplies that evidence.

The checked-in C-derived normal-initialization fixtures exercised by
`sampling::normal_initial::tests` and `native274_boundaries` pin the retry,
INFO reduction and RNG behavior independently of this size observation.
Ordinary Rust tests do not invoke the C executable or UHF.

## Reader contract (`readdef.c`) and why it is a separate reader

The UHF reader is not the Expert-mode reader used for `vmc.out`: it has its
own ModPara keys (`Mix`, `EPS`, `Print`, `IterationMax`, `EpsSlater`,
`Ncond`, `2Sz`, `Nelectron`/`Ne`; mVMC-only keys are skipped with a warning),
positional `CDataFileHead`/`CParaFileHead` on lines 6 and 7, its own orbital
mode judgement (`Orbital` only = AP, `Orbital`+`OrbitalParallel` = AP+P,
`OrbitalGeneral` alone = General), `sscanf`/`fscanf` prefix semantics and an
`Initial` Green-function file. `mvmc-expert-parsers` enforces different
contracts (strict diagnostics, different `Ne`/`Ncond` rules), so reusing it
would change what the C tool accepts. The crate therefore has a dedicated
reader (`crates/mvmc-uhf/src/definition.rs`) that mirrors `readdef.c`.

Notable C input rules that are kept:

* In [v1.5.0](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/ComplexUHF/readdef.c#L421-L447),
  `Ncond` sets `Nsize = NLocalSpin + Ncond`. If absent or set to -1, the reader
  uses `Nsize = 2*Ne`. Pair orbitals require even `Nsize` and use `Ne = Nsize/2`.
  In all cases `NLocalSpin <= Nsize` and `0 < Nsize < 2*Nsite`.
  Each `LocSpin` record must supply a unique site and a binary flag.
  The number of flags equal to one must match the header.
* `2Sz` defaults to the sentinel `-1`; with an orbital file and no General
  orbital, C requires an explicit `2Sz 0`.
* `PairHop` records are stored twice (`(i,j)` and `(j,i)`); orbital maps are
  `OrbitalIdx[2N][2N]` with antisymmetric signs; parallel indices are
  `NOrbitalAP + 2*idx + spin`.
* Each AP, parallel or General orbital index in a definition row is
  zero-based and must fall within that file's declared coefficient
  count, before the parallel spin and block offsets are applied
  (#831). With C 1.5.0 `UHF`, the `ring_ap_parallel` fixture accepts
  AP indices 0–5 and parallel indices 0–4, and the
  `ring_general_mixed` fixture accepts General indices 0–32. Changing
  the index on the first map row in any of these files to `-1` or to
  the corresponding count makes C exit 1. Unlisted entries in a
  partial map remain absent.
  [C 1.5.0 orbital reader](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/ComplexUHF/readdef.c#L782-L882)
* All fixed-keyword definition files named in the namelist must exist and
  have at least five header lines, even when UHF does not use them.

## C defects and deliberate deviations

Clear C bugs are not reproduced. The Rust behaviour is listed here and was
reported with the PR for issue #350.

| C source | C behaviour | Rust behaviour |
| --- | --- | --- |
| `readdef.c:186-188`, `:438-440` | `fclose(NULL)` after a failed `fopen` of a definition file: segmentation fault | error naming the file, exit 1, no partial outputs |
| `readdef.c:979` (`GetFileName`) | an unknown namelist keyword leaves `itmpKWidx` at `-1` (or stale) and then writes `cFileNameList[itmpKWidx]`: heap underflow / overwritten previous keyword | warning, keyword ignored |
| 1.3.0 `ReadDefFileError` (fixed in 1.4.0, `readdef.c:70-74`) | returned 0, so every `info = ReadDefFileError(...)` record-count mismatch is only printed and never fails; a short file runs with zero-filled terms. Upstream issp-center-dev/mVMC#81 (v1.4.0) returns 1 and aborts | see the record-count contract below (#680) |
| `readdef.c:608` and the index uses in `readdef.c`, `initial.c`, `makeham.c` | the AP-only `Orbital` reader writes `OrbitalIdx` before `CheckPairSite`; `LocSpn[x0]`, `Initial`, Transfer, InterAll and orbital indices are never range checked | range errors for sites, spins and orbital indices |
| 1.4.0 `readdef.c:356-366`, `output.c` gap (fixed in 1.5.0) | `Ncond` not set (`Ne` only, as documented), or `Nsize = 2*Nsite`, gives `Nsize = 0` or no gap index: `EigenValues[-1]`/`[2*Nsite]` is read | error requiring `0 < Nsize < 2*Nsite` |
| `matrixlapack.c:235-275` `ZHEEVall` | a non-zero LAPACK `info` returns 0 and the caller keeps stale arrays | error |
| orbital readers | a short line reuses stale `i`, `j` and index variables | error |

### Record-count contract (#680 and #828)

mVMC 1.3.0 only prints `Error: <file> (Broken file or Not exist)` on a
record-count mismatch. Upstream mVMC#81 (v1.4.0) makes `ReadDefFileError`
return 1 for short files. C 1.5.0 checks the count before writing each
record of a bounded definition. [Upstream mVMC#191](https://github.com/issp-center-dev/mVMC/pull/191)
also preserves the `Initial` prefix rule. C counts every `fgets` line, so a
trailing blank line is fatal in `Trans`, `CoulombIntra`, `CoulombInter` and
`LocSpin` in C 1.5.0, and harmless after the `Initial` prefix. Rust trims
trailing whitespace-only lines before checking counts.

* Record declarations must supply non-negative integers.
* Trailing whitespace-only lines are not records. Every other line after the
  five header lines is one record. An interior blank line or missing
  required coefficient is malformed. The imaginary coefficient in
  `Trans`, `Initial` and `InterAll` is optional.
* Fewer records than declared (`NTransfer`, `NCoulombIntra`,
  `NCoulombInter`, `NHund`, `NExchange`, the file's `NPairHop`,
  `NInterAll`, `NCisAjs` for `OneBodyG`, `NInitial`, `Nsite` for
  `LocSpin`, `Nsite^2` for the AP `Orbital` and
  `Nsite*(2*Nsite-1)` for `OrbitalGeneral`) is an error. Rust prints the C
  `Error: ... (Broken file or Not exist)` line, returns
  `UhfError::Definition` naming the file and both counts, and writes no output.
* Excess records in count-checked files are rejected before output. As
  in C 1.5.0, `Initial` reads only its first `NInitial` records and
  orbital maps stop at the expected map size, leaving any optimization
  flags unread. Interaction and `OneBodyG` declarations of zero leave the
  body unread.

To reproduce the excess-record check with C 1.5.0, build the `UHF`
target at revision `fbe4d1daeb152874e498d52a53259f3c6c0b290c`.
The source SHA-256 of `src/ComplexUHF/readdef.c` is
`a8c04c95f005889531d42eeebd7653382491382f3bd6e572191223aa1560307e`.
The reproduction used GCC 13.3.0 in a serial Release build on Linux
x86_64 with OpenBLAS 0.3.26 and one thread. Copy
`tests/fixtures/complex_uhf/hubbard_chain_real/input` to a scratch
directory and duplicate the last row in `trans.def`. Run
`UHF namelist.def` there. C exits 1 and names `trans.def` and the
declared count of 24. With a fresh copy and the last row of
`greenone.def` duplicated, it exits 1 and names the count of 12.
Duplicating the last `initial.def` row in a fresh copy continues to
succeed. In the `uhf_interall_exchange` fixture, removing the imaginary
column from all `InterAll` rows also succeeds. The listed coefficients
are real and the omitted values are all zero. Replacing the count in
`greenone.def` with `-1` or a nonnumeric value in the original Hubbard
chain makes C exit 1 before calculation.

## Verification

* `scripts/check_complex_uhf_c_parity.py --write` builds the unmodified C
  executable and stores inputs, C outputs and provenance (source SHA-256,
  compiler options, OpenBLAS version) under `tests/fixtures/complex_uhf/`.
  Ten cases cover Hubbard chain/square/triangular, InterAll, `Initial`, all
  two-body families, AP, AP+P, General, no orbital file and a non-converged
  run.
* `crates/mvmc-uhf/tests/c_parity.rs` compares iteration counts, residuals,
  energies, particle numbers, eigenvalues, gaps and Green functions with the
  bounds recorded at the top of that file (print-quantum and conditioning
  based, `docs/NUMERICAL_COMPARISONS.md`). Orbital files are compared through
  the gauge-invariant `F F^dagger` and, where `EpsSlater` is small, the SFMT
  noise of each parameter; eigenvector phases are never compared.
* `crates/mvmc-cli/tests/issue350_complex_uhf.rs` runs the command, checks the
  exit codes and feeds `zqp_APOrbital_opt.dat` to the optimizer.

Platform of the stored C results: Linux x86_64, gcc 13.3, OpenBLAS 0.3.26
(Haswell, pthread). On this platform the Rust output files of all ten cases were
byte-identical to C's; the tests nevertheless use the explicit
bounds above so that other BLAS providers (macOS) are covered.
