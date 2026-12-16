# Additional and tied RBM neurons (#1119)

See the [#1121 replay](product-order.md) for the comparison after matching
the C block products. The figures below record the earlier #1119 baseline.

C v1.5.0 adds `Nneuron` to the three named widths in `readdef.c`.
`InitParameter` divides the real random coefficients by this total.
The complex branch uses an unscaled random radius and phase.
`MakeRBMCnt` zeroes the entire buffer but writes only named families.
Each extra field therefore contributes log(cosh(0)) = 0 and has no
parameter derivative. The additional slots can still affect the grouping
of the C block products.

These serial probes add `Nneuron 7` to each [original input](README.md).
The fifth case ties 4097 hidden biases to index zero and uses the same
two site-parity couplings for every hidden unit. Its total width is 4104.
Linux x86_64, GCC 13.3.0, OpenBLAS 0.3.26, Rust 1.99.1, tenferro 0.14.0,
one thread. The first initialized real Charge coefficient was
3.075599012663588e-4 at width 8 and 5.995319712794518e-7 at width 4104.

| Input | SFMT words | Max absolute difference in energy row | Max absolute difference in restart |
| --- | ---: | ---: | ---: |
| charge-normal | 2240 | 0 | 1.91e-9 |
| spin-normal | 2240 | 3.56e-15 | 5.60e-9 |
| general-exchange | 3293 | 0 | 2.90e-12 |
| general-mixed | 2265 | 4.45e-16 | 2.11e-13 |
| wide | 2240 | 6.61e-11 | 9.17e-10 |

All initialized RBM components agreed to within 1e-16. All saved
electron labels, six counters, draw counts and the next 624 words agreed
exactly. The table gives measurements, not new tolerances. In the wide
case the mean energy differed by 1.04e-12 and the largest difference was
in the second moment. As a diagnostic, changing both eight-factor
product branches in the scratch C `rbm.c` to the scalar branch moved the
second moment by 1.69e-11. This identifies sensitivity to reduction order
but does not explain the entire difference. The largest restart
differences for Charge and Spin were in the updated parameters after
the dense solve.

The serial measurements avoid the separate C OpenMP defect in
[Julia-mVMC#138](https://github.com/tmisawa/Julia-mVMC/issues/138).
With Clang 18.1.3, LLVM libomp, three threads and a static greedy
partition, a 26-field example drops the last hidden ratio factor.
The issue includes a standalone reproducer and single-thread control.

## Reproduction

Use the same C build and probes as in [the original instructions](README.md).
Before rebuilding the probe, add this line immediately after the
`InitParameter();` call in the scratch `src/mVMC/vmcmain.c`.

```c
for (int a=0;a<NRBM;a++) fprintf(stderr,"InitRBM %.17e %.17e\n",creal(RBM[a]),cimag(RBM[a]));
```

After copying the inputs into `$scratch`, run the following in Bash.

```bash
(
  cd "$scratch"
  cp -R charge-normal wide
  for c in charge-normal spin-normal general-exchange general-mixed wide; do
    echo 'Nneuron 7' >> "$c/modpara.def"
  done
  cd wide
  sed -i '/NneuronCharge/cNneuronCharge 4097' modpara.def
  sed -i -s '6,$d' charge_rbm_hidden.def charge_rbm_coupling.def
  awk 'BEGIN{for(i=0;i<4097;i++)print i,0;print 0,1}' >>charge_rbm_hidden.def
  awk 'BEGIN{for(i=0;i<10;i++)for(h=0;h<4097;h++)print i,h,i%2;print 0,1;print 1,1}' >>charge_rbm_coupling.def
)
```

Include `wide` in the original case loop and capture the probe's stderr
in `probe.log`. Use the observed Rust runner and the state checks in
[`issue818_rbm_c150.rs`](../../../crates/mvmc-core/tests/issue818_rbm_c150.rs)
with the scratch input root and `("wide", "real")` added to the cases.
Record maximum absolute differences for the numerical files. For the
initialization check, parse the same namelist independently with
`mvmc_expert_parsers::parse_expert_mode_files`, call
`utils::parameter_init::init_parameter` with a fresh
`Sfmt19937Rng::new(39157)` and compare `data.rbm_parameters()` in order
against the `InitRBM` rows.

## Resident CUDA

The GPU uses the shared initialization before compacting the field table.
Only families with hidden biases or physical-hidden couplings occupy device
fields. Removing an entirely empty family can change the association of
parallel floating-point sums. C takes a logarithm per block of products.
The device sums individual log ratios. The fixed-tape tests therefore
check decisions separately from bounds on energies and derivatives.

Run in `gpu/mvmc-gpu-cuda` on an RTX 3060 with CUDA and cuTENSOR.

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 --success-output immediate \
  -E 'test(rbm_wide) | test(resident_rbm_generic) | test(resident_rbm_validates_counts) | test(memory_accounts_for_rbm)'
```

The six-site CUDA tests use a distinct final bias to detect truncation.
With eight walkers and 48 proposals each, the RBM changed 30 decisions in
Opt. The smallest distance to a decision boundary was 3.59e-3. GPU and
CPU decisions agreed, including per-walker counts. The largest initial
energy difference was 3.27e-11 and the SR backward error was 2.65e-19
(upper bounds rounded up). The PhysCal test also checks Green functions.

For 20-step runs use the five ten-site inputs above with

```sh
target/debug/mvmc-cuda resident-opt "$scratch/$case/namelist.def" "$dest" \
  --walkers 40 --steps 20 --seed 39157 --warmup 40 --interval 10
```

The four original families with seven additional slots completed two
runs each. The wide input has a separate numerical limit. At the original
`DSROptStepDt 0.003` both C and CUDA stop at the second measurement with
nonfinite local energy (set `NSROptItrStep 20` for C). The first GPU update
gives hidden bias −0.762025 and even/odd couplings −0.124053 and 0.124051.
Moving one charge from an odd site to an even site from balanced sublattices
adds approximately 4097 × (log cosh(1.010129) − log cosh(0.762025)) = 719.3
to the RBM log amplitude. The corresponding ratio exceeds finite FP64.
The C update gives a log change of about 895 for the same move.

For a separate finite stress run set `DSROptStepDt 0.00003` in the wide
input. Both C and CUDA completed 20 steps. Two CLI runs on the RTX 3060
took 1.51 and 1.41 seconds including setup and output with cached modules.
Across all five finite cases, repeated energies and real and imaginary
parameters agreed within 1e-12 absolute plus 1e-12 relative tolerance.
