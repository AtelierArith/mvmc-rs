# BackFlow and the C mVMC 1.5.0 changes

The [upstream release](https://github.com/issp-center-dev/mVMC/releases/tag/v1.5.0)
and [source comparison](https://github.com/issp-center-dev/mVMC/compare/v1.4.0...v1.5.0)
cover 1,111 files, including 221 under `src/`. The comparison uses `e83aa6cb`
and `fbe4d1da`. The StdFace pin moved from `6fa4ef1f` to `b6ce424a`.
The blis and pfapack pins stayed unchanged.

| Change since 1.4.0 | Rust coverage |
| --- | --- |
| BackFlow enabled for Expert runs | CPU normal and general orbitals, real and complex, optimization and PhysCal (#805, #809) |
| N-body measurements and interactions | CPU normal and general orbitals, including complex BackFlow (#806) |
| Power-Lanczos | First step for normal and general BackFlow with diagonal and Transfer terms (#807). Normal orbitals support the second step and real first-step near-zero guide in separate modes (#809). The stabilized estimator supports both orders and a separate first-step operator. |
| Grand-canonical VMC and anomalous terms | CPU even-particle sampling, complex general and anti-parallel orbitals, anomalous Green functions and dense SR (#811) |
| SpinJastrow | Normal and general orbitals on CPU and fixed-number resident CUDA. CPU also supports GC without total-spin projection. The restart block follows Jastrow and precedes DH2/DH4 (#820). |
| Restart and input changes | Every window writes restart triples. Explicit empty restarts fail. Trans and InterAll require imaginary columns. Expert runs accept OutputDir. |
| Boundary phases in greenr2k | Twisted boundaries, relabelled origins, OutputDir and FullDiag checks follow C 1.5.0. |
| Weighted local-spin updates | CPU `InUpdateWeight` includes `PairSpinFlip` with exact C sampling and RNG comparisons for real and complex four-site models. |
| Real-valued RBM | CPU Charge, Spin and General correlators on normal orbitals. Mixed RBM headers select global complex dispatch, and real RBM excludes Lanczos and update path 2 (#818). |
| Standard input and conversion | [StdFace b6ce424a checks](../tests/fixtures/stdface_813/README.md), Wannier90 matrix validation and the Rust `respack2wan90` converter (#813) |
| Projected updates | t-J paths 4 and 5 and doublon-only path 6 including first-step Lanczos (#809) |

## Run a four-site example

From the repository root, use a fresh output directory for each run.

```sh
input=tests/fixtures/backflow_805/inputs
work=$(mktemp -d)
cargo run -p mvmc-cli -- -e "$input/namelist_opt_complex.def" "$input/complex.dat" --out-dir "$work/opt"
cargo run -p mvmc-cli -- -e "$input/namelist_complex.def" "$work/opt/zqp_opt.dat" --out-dir "$work/phys"
```

The first command optimizes ten BackFlow parameters and sixteen orbital
coefficients. The second uses the resulting complex coefficients to measure
the energy and Green functions. The [reference inputs](../tests/fixtures/backflow_805/inputs)
also include antiperiodic translation, N-body and Lanczos examples.

## Input and numerical contract

Add both lines to the Expert namelist.

```text
BFRange rangebf.def
BF bf.def
```

Each file has two consecutive five-line headers. In the example, `Nrange 3 2`
means one self entry and two neighbors per site. A negative `NMPTrans` requires
a fourth column giving the seam phase of each directed bond. Translations must
preserve the bond shells and transform the phases consistently. The compact
`BFCompact 1` and explicit bond-pair tables describe the same single group.

The initial η is one. All other BackFlow parameters start at zero. Their
initialization consumes no SFMT draws. The coefficients follow the ordinary
projection block and precede the orbitals. A single-step BackFlow restart
retains the real and imaginary parts and writes zero uncertainty.

A hop or exchange can change the pairing between two unmoved particles.
Rust rebuilds the occupied pairing block for each proposal and virtual
operator move. The sampler retains each local sector's unfactored block
through trial evaluation, inverse preparation and recovery. Every sector
must admit an inverse before a move is committed.
A single positive identity transformation uses LU for the normal trial
overlap. Other transformations and numerical recovery use the complex
upper-triangle partial skew factorization from C's `ZSKPFA`. An accepted
trial must also pass the test with its prepared LU value. Both tests and
any recovery reuse one SFMT draw. A failed inverse preparation triggers
one skew reevaluation and, if still accepted, one more inverse attempt.
An unresolved failure stops the run before committing the move.

The normal log test rounds the high and low parts of each addition to the
64 significant bits of x86 Linux C `long double`. It evaluates close logarithms
in extra precision. Differences in platform logarithms and BLAS operations
can still affect cases arbitrarily close to a threshold. General orbitals
use the C FSZ exponential test. Ranks in each sampling group share a chain,
evaluate disjoint projection sectors and reduce factorization status and
overlap in a single collective. Any sector failure takes precedence over
the sum. Measurements still use every sector for each owned sample. See
the [near-node probe](../tests/fixtures/backflow_nodes_809/README.md) and
the [stage profile and MPI benchmark](../c_toolbox/backflow_816/README.md).

Use `NLocalSpin=0`, `NSPGaussLeg=1` and `NExUpdatePath=0` or `1`.
Normal BackFlow excludes RBM and active OptTrans. Both the CPU and resident CUDA support
`reweight=1`. The first Lanczos step requires PhysCal and excludes N-body
operators and off-diagonal two-body terms.

Both CPU and resident CUDA check the first-step Lanczos vector before adding
the sample to any observable. A bin with no checked samples or more than 1%
numerical rejections fails before output. CPU ranks pool counts and accepted
weights before normalization. Normal BackFlow rebuilds moved configurations
for canonical projections, including forced canonical mode. The legacy
identity path uses direct endpoint products near a node (#1016).

Normal CPU BackFlow PhysCal with `NSplitSize=1` records measurement drift
in `sampler_drift_rNNNN.dat` beside the output directory. The first Lanczos
step enables this by default. Set `MVMC_SAMPLER_DRIFT_LOG=0` to disable it
or `1` to enable it for ordinary PhysCal. Component repair remains unavailable.
The B row counts failed candidate rebuilds and nonfinite local vectors
separately and survives a bin-level rejection stop. Resident CUDA writes
[Q and B summaries](design/gpu-hubbard-lanczos.md#backflow-measurement-drift-1020)
to `sampler_drift_gpu.dat` inside the output directory.

For `OrbitalGeneral`, set `NExUpdatePath=0` and `reweight=0`. PhysCal also supports the first Lanczos step with diagonal and Transfer terms.
Specify `2Sz=-1` for a fluctuating spin sector. Fixed sectors require
spin-conserving terms. The occupied matrix now includes same-spin pairs.
The CPU evaluates its skew Pfaffian and uses tenferro for the inverse.
The [general-orbital cases](../tests/fixtures/backflow_fsz_809/README.md)
cover both spin choices, both scalar types and a full SR update.
General BackFlow allows a single active OptTrans component outside Lanczos on
the CPU and resident CUDA. RBM remains unsupported.

See the [input manual](manual/07-input-files.md), [output manual](manual/09-output-files.md)
and [C reference generation instructions](../tests/fixtures/backflow_805/README.md).

## CPU and resident CUDA coverage

| C 1.5.0 feature | CPU and MPI | Resident CUDA |
| --- | --- | --- |
| BackFlow optimization and PhysCal | Real and complex, normal and general orbitals | Real and complex, both orbital families, `NSPGaussLeg=1`, Gutzwiller, Jastrow and DH2/DH4, periodic and antiperiodic translations. [Two-device indexed PhysCal](design/gpu-resident-physcal.md#backflow-on-two-devices-1275) supports both families, as does [two-device direct SR](design/gpu-resident-opt.md#backflow-on-two-devices-1277). Single-device direct SR and [SR-CG](design/gpu-resident-opt.md#backflow-sr-cg-1113) for Opt. |
| BackFlow with active OptTrans, DH2/DH4 or `reweight=1` | See the orbital and reweight restrictions above | Normal-orbital reweighting is supported. General orbitals support a single active OptTrans sector. [DH2 and DH4](../tests/fixtures/backflow_dh_1117) work with both orbital families. |
| N-body interactions and Green functions | Normal and general orbitals | Normal and general orbitals, including complex BackFlow. Interactions and BackFlow measurements require complex parameters. |
| Grand-canonical sampling and anomalous terms | Even-particle paths, including complex general and anti-parallel orbitals | [Resident GC support](design/gpu-grand-canonical.md) |
| Projected paths 4–6 and `InUpdateWeight` | Supported under the corresponding C input restrictions | Paths 4–6 support real normal orbitals, with holes required on path 4. See [#823](https://github.com/AtelierArith/mvmc-rs/issues/823) and [#887](https://github.com/AtelierArith/mvmc-rs/issues/887). |
| First-step Lanczos, stabilized Power-Lanczos and separate operators | See the supported PhysCal paths below | [BackFlow mode 1](design/gpu-hubbard-lanczos.md#backflow-1015) supports diagonal and Transfer terms for both orbital families. [Stabilized CUDA](design/c-1.5-audit.md) has separate model restrictions. |

Resident CUDA evaluates ordered `NBodyG` products from right to left. The final slot order fixes the sign of the moved Pfaffian. The same evaluator supplies `NBodyInterAll` energies for optimization and PhysCal. `green_n_body.dat` contains real and imaginary columns in input order. With `--green-windows`, `green_n_body_windows.dat` also gives the window and operator indices.


A BackFlow move can change the pairing of particles that stay in place.
Resident CUDA assembles a full occupied block for each proposal and virtual
move. It uses the existing complex factors, refactors accepted configurations
on device and keeps imaginary optimization slots fixed for real inputs.
Sampling reuses the resident five-word XORWOW tape and its log-space
acceptance test. Tests compare its physics with the C-order CPU implementation
using supplied tapes and the C 1.5.0 BackFlow cases.
The antiperiodic BackFlow fixture covers the signed bond and translation
maps together for four translated sectors. The wider resident translation
sign audit is tracked in [#730](https://github.com/AtelierArith/mvmc-rs/issues/730).

A [two-sector test](../tests/support/backflow_weak_trial.rs) isolates
the effect of pivot order on one acceptance decision. With SFMT seed
252758, words 20 through 23 select the electron, spin, destination and
draw. The resident test replays them in a five-word packet with the
unused fourth word set to zero. Write `h = ulp(3) = 2⁻⁵¹`. The starting
overlap is `−6h + 4h = −2h`. On the CPU the upper skew trial gives
`−2h(3+h) + 6h = −2h²`. Its squared ratio `h²` rejects the hop at
the supplied draw of about 0.69244. The resident lower-first trial
gives `−3h + 6h = 3h`. Its squared ratio is 9/4 and the hop is
accepted. Using the prepared LU value for the first CPU test would
also accept the hop. Preserve both trial orders and check the first
decision before comparing any later configurations.

Run the device tests on a CUDA host with

```sh
cargo nextest run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --locked \
  --lib --run-ignored all --test-threads 1 --success-output final \
  -E 'test(resident_backflow_)'
```

On `witch` (GeForce RTX 3060, CUDA 12.9.1, driver 580.196.07),
the four-site inputs used 64 walkers, 32 warm-up proposals and 16
proposals per update or window. Timings are from one first and one
same-process repeat per workload.

| Workload | First | Repeat | H2D calls / bytes | D2H calls / bytes | Explicit synchronizations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complex normal Opt, 20 updates | 1.171 s | 64 ms | 21 / 6,976 | 4 / 584 | 12 |
| Complex antiperiodic PhysCal, 20 windows | 380 ms | 193 ms | 22 / 9,032 | 3 / 4,536 | 12 |
| Resident PhysCal measurement loop alone | — | 191 ms | 0 / 0 | 0 / 0 | 1 |

The PhysCal run's principal buffers total 345,868 bytes on the device,
including the walker configurations, occupancies, Pfaffians, inverses, tape,
factorization scratch, BackFlow metadata and operator/reduction buffers.
The driver reported no additional reserved memory for the measurement run
after a prior run on the same device. The transfer counters track the
explicit `RawExec` operations.

## Additional 1.5.0 inputs

The [general-orbital Lanczos checks](../tests/fixtures/fsz_lanczos_809/README.md)
include complex spin-changing transfers without BackFlow. The
[OptTrans case](../tests/fixtures/backflow_opttrans_809/README.md)
checks a single active sector with BackFlow under antiperiodic boundaries.
The [grand-canonical fixtures](../tests/fixtures/gc_811/README.md)
exercise number fluctuations, ordered pair operators and spin projection.

The [projected paths](../tests/fixtures/projected_update_809/README.md)
cover t-J hopping (4), t-J hopping and exchange (5), and paired motion (6).
These include first-step Lanczos. The [stabilized estimator](../tests/fixtures/stabilized_809/README.md)
uses separate coefficient and measurement chains with SplitMix64 streams.
For fixed particle number it supports both steps and, at step one, a separate
operator supplied by LsTrans or LsInterAll. The grand-canonical first step
supports optional exact rational refinement with the gc-refinement feature.
The stabilized estimator keeps an exponent alongside the complex amplitude
through the Pfaffian product, projection, Hamiltonian applications and guide.
Local energies and normalized matrix samples still use binary64. The
[range checks](../tests/fixtures/stabilized_range_817/README.md) cover
canonical and grand-canonical sampling at both projection exponent extremes.
The occupied-block factorization, its pivots and the scaled mantissas still
have binary64 precision. The text output of fitted GC coefficients uses the
binary64 values, including zero for a coefficient below the output range.
Each inner group contributes one chain. Stabilized estimation currently
repeats the full projection on each member of a group.

### CPU proposal diagnostics

Set `MVMC_BF_FORCE_CANONICAL_NONFSZ=1` in the CPU CLI to evaluate normal-orbital
BackFlow proposals through the canonical skew matrix even for a single positive
identity transformation. An unset variable, an empty value or `0` selects the
automatic path. Other values fail for BackFlow inputs. The group root selects
and reports the path under MPI. FSZ calculations retain their own kernel.
Library callers can use `ExpertInput::configure_backflow_path`.
