# Saved RBM measurement fields (#1122)

Repeat the [#1121 serial replay](product-order.md#reproduction) at
`4c64f1b0` and with the saved-field change. Use the same C v1.5.0
build, one thread, Linux x86_64, OpenBLAS 0.3.26, GCC 13.3.0, Rust 1.99.1,
tenferro 0.14.0 and the five inputs with seven neutral slots. The
numbers below describe trace differences at the recorded precision,
not test tolerances.

## Source of the fields

In `vmcmake_real.c` and `vmcmake.c` the accepted move updates
`TmpRBMCnt`. A periodic full Pfaffian rebuild after more than `Nsite`
acceptances leaves those counters intact. At the end of each measured
interval, `saveRBMCnt` stores them alongside the electron configuration.
`vmccal.c` selects `RBMCnt + sample*nSizeRBM`. In `locgrn_real.c` and
`locgrn.c`, a single off-diagonal move applies `UpdateRBMCnt(j,i,s)`.
A general two-hop move applies `(l,k,t)` then `(j,i,s)` in place. Each
hop removes the source coupling before adding the destination coupling.
The real branch takes the real part of `RBMRatio`, the complex branch
keeps both components.

For the wide case, recomputing both operands from occupations first
changes the new field at measurement 92. C gives −9.5420051990149524e-7
and baseline Rust gives −9.5420051990149546e-7 with the same old field
of −8.402165536293089e-7. The first old-field difference occurs at
measurement 403.

## Isolating the two changes

First leave the baseline measurements unchanged and disable only
`RbmCounters::rebuild` in `sampling/engine.rs` and the call to
`make_rbm_cnt` under `n_accept_window > n_site` in the complex normal
sampler in `sampling/driver.rs`. This removes all observed differences
in the first hidden field and log ratio for the 2,196 proposal calls
across the five inputs. It leaves the measurement differences unchanged.

Next use the full patch. For all 2,166 single-hop measurement calls
the first old and new hidden fields and both log components now agree
at trace precision. The initialized RBM parameters, saved electron
labels, six counters, SFMT consumption and next 624 words pass the
same checks as [#1119](neuron-counts.md). The table gives maximum
absolute component differences from C. Neither the energy row nor the
restart is expected to be determined solely by the RBM ratios. The
restart includes the dense SR solve tracked in [#1125](https://github.com/AtelierArith/mvmc-rs/issues/1125).

| Input | Measurements | Max log difference before | Energy after | Restart before | Restart after |
| --- | ---: | ---: | ---: | ---: | ---: |
| charge-normal | 432 | 2.17e-19 | 0 | 1.92e-9 | 1.65e-9 |
| spin-normal | 432 | 2.17e-19 | 0 | 6.90e-10 | 3.65e-10 |
| general-exchange | 406 | 1.95e-18 | 0 | 2.89e-12 | 4.27e-13 |
| general-mixed | 464 | 2.22e-16 | 6.11e-16 | 2.10e-13 | 2.04e-13 |
| wide | 432 | 7.79e-19 | 1.39e-17 | 9.65e-12 | 9.65e-12 |

## Two-hop controls

The original inputs use hopping and on-site interactions. To also
exercise paired measurements, repeat the two General cases in scratch
copies after adding the following nearest-neighbor exchange Hamiltonian
to each.

```bash
echo 'Exchange exchange.def' >> namelist.def
awk 'BEGIN {
  print "======================\nNExchange 10\n======================\nExchange\n======================"
  for (i=0;i<10;i++) print i,(i+1)%10,0.25
}' >exchange.def
```

To label the corresponding ratio calls, in the C scratch build add
`fprintf(stderr, "PAIRED\n");` just before the first
`UpdateRBMCnt(rl, rk, t, ...)` in both `locgrn_real.c` and `locgrn.c`.
Mark the next ratio row after each marker in the single-thread trace.
Compare against the Rust row at the same call index. In addition to
the original single hops there were 49 real and 61 complex paired
calls. Their maximum log differences fell from 1.73e-18 and 9.02e-17
respectively to zero at trace precision. The paired first fields also
agreed. The extra Hamiltonian terms did not change the sampled labels
or RNG checks in these one-step runs. The real energy and restart still
differed by up to 1.39e-17 and 7.75e-13, respectively, and the complex
energy and restart by up to 4.55e-13 each.

## Timing smoke check

Build the observed runner without the trace prints under `test-fast`.
Time one invocation covering the original five inputs in table order
including file I/O and output checks, with one OpenMP and one OpenBLAS
thread. Alternate baseline and revised builds, discard the first pair
and measure six further pairs. On this Linux host the elapsed times in
milliseconds were 1035, 944, 906, 881, 890, 884 before and 781, 744,
738, 694, 702, 726 after. This is a local end-to-end check with other
work on the host, unsuitable for isolated kernel speedup estimates.
