# Serial RBM ratio trace (#1121)

These are one-step CPU observations for the five [#1119 inputs](neuron-counts.md)
at the original step size. The baseline is e3579540. The revised calculation
uses C-style complex division, sums the folded field shifts locally per
block and multiplies groups of eight when the block length including
neutral slots is divisible by eight. The measurements cover these changes
together. They give no new test tolerances.

For each phase, the table gives the first call with an observed difference
in the first hidden field (new or old), the first difference in the log
ratio before and after the change, and the maximum absolute component
difference in that log ratio. Calls start at one in each phase. A dash
means no difference observed at the precision of the probe. The field
traces were unchanged by the patch.

| Input | Phase | Calls | Field | First before | First after | Max before | Max after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| charge-normal | Proposal | 440 | 15 | 5 | 15 | 2.22e-16 | 1.08e-19 |
| spin-normal | Proposal | 440 | 120 | 1 | 120 | 2.22e-16 | 1.08e-19 |
| general-exchange | Proposal | 436 | 17 | 11 | 19 | 2.24e-16 | 1.73e-18 |
| general-mixed | Proposal | 440 | 21 | 1 | 30 | 2.22e-16 | 2.22e-16 |
| wide | Proposal | 440 | — | 1 | — | 7.28e-13 | 0 |
| charge-normal | Measurement | 432 | 1 | 1 | 1 | 2.22e-16 | 2.17e-19 |
| spin-normal | Measurement | 432 | 26 | 1 | 26 | 1.11e-16 | 2.17e-19 |
| general-exchange | Measurement | 406 | 1 | 2 | 3 | 2.23e-16 | 1.95e-18 |
| general-mixed | Measurement | 464 | 1 | 1 | 1 | 2.24e-16 | 2.22e-16 |
| wide | Measurement | 432 | 92 | 1 | 92 | 7.28e-13 | 7.79e-19 |

The first wide proposal has tied new and old fields of
−8.402165536293089e-7 and −7.262325873571225e-7. With those inputs the
baseline log ratio was −6.181712007482884e-7. C and revised Rust gave
−6.181716829289087e-7. For measurement 92 the new field already differs
by 2.12e-22 before the ratio calculation. C's `GreenFunc1_real` in
`locgrn_real.c` calls `UpdateRBMCnt` on the saved field, subtracting the
source coupling and adding the destination coupling. Rust's
`observables::with_rbm_ratio` rebuilds both fields from occupations.
This difference in addition order remains observable with 4097 tied units.

## One-step output

All five initialized RBM vectors agreed with C within 1e-16 absolute.
Both runs matched C on the saved electron labels, six counters, consumed
SFMT words and next 624 words. Maximum absolute differences across the
numeric files follow. The restart includes the dense SR update, so
improving the log ratios need not reduce every restart difference.

| Input | Words | Energy before | Energy after | Restart before | Restart after |
| --- | ---: | ---: | ---: | ---: | ---: |
| charge-normal | 2240 | 0 | 0 | 1.91e-9 | 1.92e-9 |
| spin-normal | 2240 | 3.55e-15 | 0 | 5.59e-9 | 6.90e-10 |
| general-exchange | 3293 | 0 | 0 | 2.89e-12 | 2.89e-12 |
| general-mixed | 2265 | 4.44e-16 | 6.11e-16 | 2.10e-13 | 2.10e-13 |
| wide | 2240 | 6.61e-11 | 1.39e-17 | 9.17e-10 | 9.65e-12 |

## Reproduction

Use the [serial C 1.5.0 build](README.md) and [input generation and
state checks](neuron-counts.md#reproduction) in scratch copies. This run
used Linux x86_64, GCC 13.3.0 with `-O3 -fopenmp -fno-fast-math -ffp-contract=off`,
OpenBLAS 0.3.26, Rust 1.99.1 and tenferro 0.14.0. Export
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. Keep the original energy and
restart files for comparison.

In `src/mVMC/rbm.c`, insert this probe immediately before the final
`return z;` of `LogRBMRatio`. Repeat before `return cexp(z);` of
`RBMRatio` with `V` in place of `L`. Rebuild and run
`vmc.out -e namelist.def` in each case.

```c
int k = NRBM_PhysLayerIdx;
fprintf(stderr, "Z L %.17g %.17g %.17g %.17g %.17g %.17g\n",
        creal(z), cimag(z), creal(rbmCntNew[k]), cimag(rbmCntNew[k]),
        creal(rbmCntOld[k]), cimag(rbmCntOld[k]));
```

For each Rust revision insert the following immediately before the
final `z` in `sampling/rbm.rs::log_rbm_ratio`. Run the observed runner
from #1119 once per input under `--profile test-fast`.

```rust
let a = rbm_cnt_new[n_phys_eff];
let b = rbm_cnt_old[n_phys_eff];
eprintln!("Z R {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e}",
          z.re, z.im, a.re, a.im, b.re, b.im);
```

Filter each stderr stream with `grep '^Z '` and pair the rows in call
order. All C proposal rows (`L`) precede all measurement rows (`V`) in
these single-step runs. Check equal row counts and use the C phase for
both streams. Parse each decimal as a double and take absolute differences
column by column. Columns 3–4 give the log ratio and 5–8 give the fields.
Record the first nonzero difference per group and the maximum over the
phase for diagnosis only.

[Follow-up #1122](https://github.com/AtelierArith/mvmc-rs/issues/1122) tracks the remaining saved-field differences during measurement.

The [saved-field replay](measurement-fields.md) isolates both periodic refreshes and observation updates.
