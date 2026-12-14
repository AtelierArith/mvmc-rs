# First-step Hubbard Lanczos on resident CUDA

The standalone `mvmc-cuda resident-physcal NAMELIST PARAMS NEW_OUTPUT_DIR`
runner accepts `NLanczosMode=1` for real normal orbitals with Transfer and
CoulombIntra, Gutzwiller and Jastrow factors, including spin and momentum
projection. The measurement requires `NLanczosStep=1`,
`NLanczosEstimatorMode=0`, `DLanczosGuideEps=0`, one split and the same
Hamiltonian on both sides. Path 1 enables sampler repair
by default. On path 0, requesting repair or drift logging is an error.
The runner also rejects local
spins, general orbitals, complex parameters, RBM, DH, BackFlow, OptTrans
and Lanczos-corrected Green functions.

A measurement window contains one sample per walker. A call combines
all windows into one bin at `NDataIdxStart`. The output directory contains
the ordinary resident measurements plus three files.

- `zvo_ls_support_NNN.dat` records the C support audit, including when
  strict mode stops before solving for alpha.
- `zvo_ls_qqqq_NNN.dat` contains the 16 normalized moments in C order.
- `zvo_ls_out_NNN.dat` contains energy, normalized variance and alpha.

Strict mode (0, the default) requires a passing support audit. Fewer than
32 samples are inconclusive. Experimental mode (1) warns and continues.
Both modes stop on the C negative-discriminant and small-norm errors and
leave empty estimate and moment files. A passing audit is a necessary
condition only.

## Sampling

Path 1 resolves `MVMC_SAMPLER_REPAIR` and `MVMC_SAMPLER_DRIFT_LOG` with
the CPU parser. Either switch takes 0 or 1. Logging follows repair by
default. For a completed bin, `sampler_drift_gpu.dat` aggregates the
warmup and measurement counts over all walkers. Its eight fields count
accepts with refresh, refreshed components, the three triggers (which
can overlap), zero or nonfinite proposed amplitudes, direct recoveries
and rollbacks. This GPU summary omits C's individual event records.

Repair uses one uniform word and the C half-log comparison. Each walker
stores four doubles per projection component on the tenferro stream.
After a rank update, compare the normalized Pfaffian magnitude with
1,000 times its reference, and the proposed magnitude with 1,000 times
its old value and its running minimum. A nonpositive reference also
selects the component. The block refactors only selected planes, keeping
the pre-repair reference and resetting the minimum to the new value.
Full factorization resets both. On a nonfinite repaired log overlap the
block directly refactors the proposal. Only a successful factorization
with zero total overlap rolls back both the configuration and tables.
A failed factorization stops the run even for finite total overlap.

For the first Lanczos step, the initial candidate check also tests the
rounding bound for each diagonal dot product of A and its inverse.
With u = 2⁻⁵³, a bound n u / (1 − n u) times the sum of absolute products
of at least one cannot resolve the unit diagonal. Use the existing
initialization retry in this case. This can consume additional initial
RNG packets compared with the ordinary resident path. In the four-site
fixture at seed 79, walker 4 otherwise starts at [1, 0, 0, 1], where a
direct expansion cancels to zero but elimination gives log magnitude
−33.964. The corrupted rank update first changes the decision at move 4.

## Measurement

Each window refactors the occupied planes on the device. Write H = D + T
with D the on-site interaction and T a sum of transfers. H² has a D times
local-energy term, a D evaluated after each transfer times its Green ratio,
and all ordered pairs of transfers. The implementation evaluates the final
two-hop configuration directly, including when the intermediate amplitude
vanishes. It uses the existing CUDA Green-function evaluator and its
invalid-plane fallback. This can reassociate sums relative to the CPU
rank-update path.

The pair table is tiled to at most 65,536 operators and 1,048,576 FP64
values (or one column when there are more walkers). Two powers per walker
remain on the device. The CUDA kernel reduces moments and block sums in
window-major, walker-minor order. The final download adds 48 doubles
(384 bytes) per run. The shared CPU support analysis and Lanczos solver
operate on these summaries. The tenferro CUDA stream owns the allocations
and orders the launches. The ordered reduction includes block selection
and uses no additional host synchronization.

## Checks

Run from the repository root with CUDA available.

```sh
cargo nextest run --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --locked \
  --run-ignored all -E 'test(lanczos)' --no-capture
```

The supplied-tape checks compare walker powers and all moments to a CPU
Laplace expansion over the final electron labels for a four-site chain
and a six-site antiperiodic chain with eight spin planes. The two cases
exercise diagonal transfers, Pauli zeros, multiple tiles and projection.
The four-site, 32-walker, 20-window test took 6.6 ms on a warm RTX 3060
in a local development build, including result transfer. Setup through
result used 27 uploads (5,068 bytes), four downloads (884 bytes) and
13 synchronizations including one initial retry. The measurement itself had no explicit transfers.
The A100 and C MPI benchmark comparison
remains open in [#747](https://github.com/AtelierArith/mvmc-rs/issues/747).
