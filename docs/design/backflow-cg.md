# BackFlow SR-CG on CPU (#1113)

Two one-step plain CG solves changed outcome between C mVMC 1.5.0 and
mvmc-rs. Replaying the sampled operators isolated the changes to rounding
in the factorization and matrix-vector products. The measurements below
used tenferro 0.14.0. The [0.15 migration](tenferro-015.md) retains the
tenferro LU solves and sampled products with the original C stopping rules.

## Reproduce the runs

Linux x86_64, Xeon E5-2699 v3, GCC 13.3.0, OpenBLAS 0.3.26, Rust 1.99.1,
mvmc-rs b3ff93ed. Build the serial C release at fbe4d1da with
`-O3 -fno-fast-math -ffp-contract=off` as in the
[reference build](../../c_toolbox/physcal_native/build150.sh).
Run `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` and build Rust with
`cargo build --locked -p mvmc-cli --profile test-fast`.

Copy each directory under `tests/fixtures/` to a separate scratch directory
and create `output/` there. Set `NVMCCalMode 0`, `NStore 0`, `NSRCG 1` and
`NSROptCGMaxIter 500` in the indicated file. Append `reweight 1` only for
complex normal orbitals. Keep seed 2468 and the original sample counts.

| Case | Directory | ModPara | Namelist and initial parameters |
|---|---|---|---|
| Real fixed-spin FSZ | backflow_fsz_809 | modpara_fixed_opt.def | namelist_real_fixed_opt.def initial_real.dat |
| Complex normal | backflow_805/inputs | modpara_ap.def | namelist_ap_complex.def complex.dat |

From each copy run `vmc.out -e NAME INIT` and
`mvmc -e --out-dir out NAME INIT` with the two filenames above.
Check stderr and the last column of `zvo_SRinfo.dat`. The default abort
can leave only a header. For recovery repeat with `NSRCGFallback 1`
and iteration caps 500 and 80 in fresh copies.

## First divergence

At the measurement boundary all saved electron labels, FSZ spins, weights,
six counters and 624 SFMT state words agreed. The real and complex cases
used 1124 and 439 draws with cursors 500 and 439. All weights were one.
C and Rust retained the same 38 of 38 and 51 of 52 components respectively.

At sample zero, replaying C's occupied blocks captured at ZGETRF through
tenferro LU and triangular solves reproduced Rust's inverses. C uses
ZGETRF/ZGETRI in `matrix.c` and `backflow_stable.c`. Maximum inverse
component differences were 2.78e−17 and 2.22e−16. The first differing
derivative was active index 3 for FSZ and 5 for complex normal (zero-based).
The projected overlaps first differed at sample one. Over the full runs,
maximum absolute differences were 1.78e−15 in stored derivative components,
2.23e−16 in means, 8.89e−16 in variances and 2.51e−18 in gradients.

## Controlled replay

Record `VecCG` after `fn_StochasticOptCG_Init` in `stcopt_cg_impl.c` and
the corresponding `CgObserver::prepared` arrays in
[the Rust solver](../../crates/mvmc-core/src/sr/cg.rs). Replay the gradient,
diagonal, mean and column-major real and imaginary sample blocks with
`SampledSrOperator::solve_with_product`, inverse weight 1/64 or 1/16 and
shift 0.01. A diagnostic provider applied OpenBLAS DGEMV in C order
(transpose per block, then normal with beta zero for real and one for
imaginary). All raw and corrected products matched the C solver for each
fixed input. Production tenferro contracts the joined sample blocks with
two dot products. On the same C inputs the first raw product differed by
at most 1.12e−16 for FSZ and 2.78e−17 for complex normal.

| Case | Prepared by | C-order OpenBLAS status | tenferro status |
|---|---|---:|---:|
| Real FSZ | C | 151 | 155 |
| Real FSZ | Rust | 151 | −144 |
| Complex normal | C | −110 | 118 |
| Complex normal | Rust | 119 | 120 |

The regularized covariance condition numbers from DSYEV were 1.04e7
and 3.07e5. Plain CG stops when `abs(delta) < 1e-10 * 1e-10 * nSmat * nSmat` and
reports `-(iter+1)` on breakdown. In the FSZ tenferro failure, iteration
143 had delta 6.98e−17 above 1.444e−17 and d·q 1.42e−21 below 1e−20.
The complex C failure at iteration 109 had delta 5.60e−17 above 2.601e−17
and d·q 2.90e−21 below 1e−20. Recomputing ‖g − Sx‖ in long double gave
8.36e−9 and 7.49e−9, both above the respective targets 3.8e−9 and 5.1e−9.

With fallback enabled, DiagScale recovered both failed runs. At cap 80
both implementations recorded first status −81 and recovered for both
inputs. Rust took 11 and 23 DiagScale iterations. The largest differences
in `zqp_opt.dat` were 8.89e−16 and 9.22e−12 respectively.
