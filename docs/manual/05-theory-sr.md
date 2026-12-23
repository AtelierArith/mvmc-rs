# 5. Theory IV: stochastic reconfiguration

[Contents](README.md) · Previous: [4. Markov-chain sampling](04-theory-sampling.md) · Next: [6. Physical quantities and Lanczos](06-theory-observables-lanczos.md)

Parameter optimization (`NVMCCalMode = 0`) minimizes $E(\alpha)=\langle\psi_\alpha|H|\psi_\alpha\rangle/\langle\psi_\alpha|\psi_\alpha\rangle$
with the **stochastic reconfiguration** (SR) method: an imaginary-time step
$e^{-\Delta t H}|\psi_\alpha\rangle$ is projected onto the tangent space of the variational
manifold, which yields a linear system with the quantum-geometric metric $S$.
mVMC uses the formulation of [Tahara and Imada, J. Phys. Soc. Jpn. 77, 114701 (2008)].

## 5.1 Log-derivatives $O_k$

For every real component $x_a$ of the parameters ($\operatorname{Re}\alpha_k$ and $\operatorname{Im}\alpha_k$) the code needs
$O_a(x)=\partial\ln\psi(x)/\partial x_a$. Because the amplitude is holomorphic in $\alpha_k$,
$\partial_{\operatorname{Im}\alpha_k}\ln\psi=i\,\partial_{\operatorname{Re}\alpha_k}\ln\psi$, so each parameter contributes a pair
$(O_k,\ iO_k)$ and the vector of the SR step has the layout of
[3.1](03-theory-wavefunction.md#parameter-layout): $O=[\,1\ (\text{energy slot}),\ \text{proj},\ \text{RBM},\ \text{Slater},\ \text{OptTrans}\,]$
with two entries per parameter. The pieces are:

| Block | $O_k(x)$ |
|-------|----------|
| Gutzwiller, Jastrow, DH2, DH4 | the integer counter $c_k(x)$ (pair $(c_k,0)$, since only $\operatorname{Re}\alpha_k$ enters $\ln P$) |
| RBM, visible bias $a_p$ | $m_p(x)$ |
| RBM, hidden bias $b_h$ | $\tanh\theta_h(x)$ |
| RBM, coupling $W_{ph}$ | $m_p(x)\tanh\theta_h(x)$ |
| Slater $f_k$ | $\displaystyle\frac{1}{\mathrm{IP}(x)}\sum_qw_q\,\mathrm{Pf}X_q\;\tfrac12\,\mathrm{Tr}\!\Big[X_q^{-1}\frac{\partial X_q}{\partial f_k}\Big]$ |
| OptTrans $p^{\rm opt}_o$ | $\displaystyle\frac{1}{\mathrm{IP}(x)}\sum_{K,s}p_K\tfrac12\sin\beta_s\omega_sP_S\,\mathrm{Pf}X_{o,K,s}$ |

For the Slater block the code evaluates the trace analytically from the stored
inverse: every pair $(m,n)$ of electrons whose spin-orbitals map to orbital
index $k$ adds the entry $\texttt{InvM}[m][n]$ times the sector's spin-rotation factor
($cs$, $-cc$, $ss$, $-cs$ for the up–up, up–down, down–up, down–down blocks of
[3.4](03-theory-wavefunction.md#34-quantum-number-projection)) times the translation sign; the
$\mathrm{Pf}X_q$-weighted, $w_q$-weighted sum over sectors is then divided by
$\mathrm{IP}$. At $\beta=0$ this reduces to $O_k=-\sum_{i\uparrow,j\downarrow}(X^{-1})_{ij}\,\sigma^{(k)}_{ij}$.

> **Implementation**
> - C: `VMCMainCal` (assembles `SROptO`) — `extern/mVMC-1.4.0/src/mVMC/vmccal.c:82`
> - C: `SlaterElmDiff_fcmp` — `extern/mVMC-1.4.0/src/mVMC/slater.c:100`
> - C: `SlaterElmDiff_fsz` — `extern/mVMC-1.4.0/src/mVMC/slater_fsz.c:119`
> - C: `RBMDiff` — `extern/mVMC-1.4.0/src/mVMC/rbm.c:323`
> - C: `calculateOptTransDiff` — `extern/mVMC-1.4.0/src/mVMC/vmccal.c:652`
> - Rust: `set_projection_diff` — `crates/mvmc-core/src/observables.rs:201`
> - Rust: `set_rbm_diff` — `crates/mvmc-core/src/sampling/rbm.rs:691`
> - Rust: `slater_elm_diff_with_scratch_timed` — `crates/mvmc-core/src/slater_derivative.rs:289`
> - Rust: `slater_elm_diff_fsz_with_scratch` — `crates/mvmc-core/src/slater_derivative.rs:567`
> - Rust: `opt_trans_diff` — `crates/mvmc-core/src/observables.rs:893`
> - Parity: in C the per-sector buffer is accumulated with `buf[orbidx] += invM_i[msj]*cs*tOrbSgn_i[msj]` etc., summed over sectors with `QPFullWeight`, and finally multiplied by $1/\mathrm{IP}$ (`slater.c:194-238`). The Rust accumulation preserves this order (a tensor contraction helper is used for the sector sum, `qp_weighted_orbital_sum_einsum`, `observables.rs:537`; test `qp_weighted_orbital_sum_einsum_matches_manual_complex_reference`) and multiplies by `julia_complex::reciprocal(ip)` rather than dividing; results are compared with tolerances. The OptTrans layout differs between C and Rust, see [3.4](03-theory-wavefunction.md#34-quantum-number-projection).

## 5.2 The SR equations

Let $\langle\cdot\rangle$ be the Monte Carlo average over the saved samples (weight 1).
The code accumulates, per SR step,

$$
\mathrm{OO}_{ab}=\big\langle O_b\,\overline{O_a}\big\rangle\ (a\ge\text{first parameter}),\qquad
\mathrm{OO}_{0b}=\langle O_b\rangle,\qquad
\mathrm{HO}_b=\langle E_{\rm loc}\,O_b\rangle,\ \ \mathrm{HO}_0=\langle E_{\rm loc}\rangle .
$$

The metric and force use only real parts, treating real and imaginary parts of the
parameters as independent real variables:

$$
\boxed{\;S_{ab}=\operatorname{Re}\mathrm{OO}_{ab}-\operatorname{Re}\mathrm{OO}_{0a}\,\operatorname{Re}\mathrm{OO}_{0b},\qquad
g_a=-2\,\Delta t\,\big(\operatorname{Re}\mathrm{HO}_a-\operatorname{Re}\mathrm{HO}_0\operatorname{Re}\mathrm{OO}_{0a}\big)\;}
$$

with $\Delta t=\texttt{DSROptStepDt}$. $g_a$ is $-\Delta t$ times the energy gradient
$\partial E/\partial x_a=2\operatorname{Re}\big(\langle E_{\rm loc}O_a\rangle-\langle E_{\rm loc}\rangle\langle O_a\rangle\big)$.
Two stabilizations are applied before solving:

1. **Redundant directions are cut.** Let $S_{\max}=\max_aS_{aa}$. Components with $S_{aa}<S_{\max}\cdot\texttt{DSROptRedCut}$ are
   removed from the solve and not updated ($\texttt{diagCut}$ in `zvo_SRinfo.dat`). Components with optimization flag $\ne1$ are fixed
   ($\texttt{optCut}$). The remaining $n_S$ components, listed by `smatToParaIdx`, form the system.
2. **Diagonal shift.** $S_{aa}\leftarrow S_{aa}\,(1+\texttt{DSROptStaDel})$ (a multiplicative shift, the $\varepsilon$ of Tahara–Imada).

The parameter change solves

$$
\sum_b S'_{ab}\,\delta x_b=g_a,\qquad
x_a\leftarrow x_a+\delta x_a,
$$

where the component $a=2k$ updates $\operatorname{Re}\alpha_k$ and $a=2k+1$ updates $\operatorname{Im}\alpha_k$
(complex mode), or $a=k$ in real mode. If any $\delta x_a$ is not finite, or the factorization/solver reports an error,
no parameter is updated and the run stops with an error. Afterwards the parameters
are synchronized ([3.7](03-theory-wavefunction.md#37-initial-values-and-synchronization)).

> **Implementation**
> - C: `StochasticOpt` (cut, diag shift via `stcOptInit`, solve, update) — `extern/mVMC-1.4.0/src/mVMC/stcopt.c:33`
> - C: `stcOptInit` (builds $S$ and $g$) — `extern/mVMC-1.4.0/src/mVMC/stcopt_dposv.c:53`
> - C: `stcOptMain` (LAPACK `dposv`) — `extern/mVMC-1.4.0/src/mVMC/stcopt_dposv.c:33`
> - Rust: `stochastic_opt_real_timed` — `crates/mvmc-core/src/sr.rs:43`
> - Rust: `stochastic_opt_complex_timed` — `crates/mvmc-core/src/sr.rs:72`
> - Rust: `direct_step` — `crates/mvmc-core/src/sr.rs:143`
> - Rust: `component_is_optimized` — `crates/mvmc-core/src/sr.rs:26`
> - Rust: `assemble_s_g` — `crates/mvmc-core/src/sr/tenferro.rs:118`
> - Rust: `cholesky_solve` — `crates/mvmc-core/src/sr/tenferro.rs:504`
> - Like C's `DPOSV('U')`, the solver reads the upper triangle of $S'$. After the observer records both triangles, `cholesky_solve` preserves the upper triangle and uses the strict lower triangle as workspace. A failed solve leaves the right-hand side unchanged.
> - Rust: `select_components` — `crates/mvmc-core/src/sr.rs:150`
> - Rust: `record_solution` — `crates/mvmc-core/src/sr.rs:297`
> - Rust: `update_parameter_value` — `crates/mvmc-core/src/sr.rs:314`
> - Parity: Both layouts select active components in `direct_step` and assemble $S'$ and $g$ in `assemble_s_g`. The constant occupies one slot in real mode and two in complex mode. The real-mode maximum variance includes the implicit zeros that C supplies for imaginary components. Rust uses tenferro to factor $S'=LL^T$ and perform two triangular solves. A factorization failure leaves parameters unchanged and reports the first failing pivot to the observer. A successful solve produces a direct `zvo_SRinfo.dat` row ([9.4](09-output-files.md#94-solver-information-zvo_srinfodat)).

## 5.3 Accumulating $\mathrm{OO}$ and $\mathrm{HO}$; the `NStore` option

Direct SR (`NSRCG = 0`) either adds $wO O^\dagger$ per sample (`NStore = 0`) or stores
$\sqrt{w_s}O_s$ and forms a Gram matrix with tenferro once per step (`NStore = 1`).
Both paths add $wE_{\rm loc}O$ to $\mathrm{HO}$.

CG (`NSRCG = 1` or `2`) always stores samples for its matrix–vector products, regardless of `NStore`.
Let $d=N_{\rm para}+1$ for real parameters and $d=2(N_{\rm para}+1)$ for complex parameters.
Each rank keeps two columns of $\mathrm{OO}$, containing $\sum_s w_s O_{is}$ and $\sum_s w_s|O_{is}|^2$.
MPI sums these columns and $\mathrm{HO}$, a total of $3d$ real or complex values, before normalization
by the global weight $W$. The sample store takes a separate $O(dN_{\rm smp})$ allocation.

When switching from CG to direct SR, remeasure the samples to obtain the
cross moments. The Rust functions `stochastic_opt_real` and
`stochastic_opt_complex` require $d^2$ entries in $\mathrm{OO}$ and $d$
in $\mathrm{HO}$. They return `1` without updating parameters if either
buffer is too short. The two spare columns are optional.

> **Implementation**
> - C: `calculateOO` — `extern/mVMC-1.4.0/src/mVMC/vmccal.c:814`
> - C: `calculateOO_real` — `extern/mVMC-1.4.0/src/mVMC/vmccal.c:841`
> - C: `calculateOO_Store` — `extern/mVMC-1.4.0/src/mVMC/vmccal.c:721`
> - C: `calculateOO_Store_real` — `extern/mVMC-1.4.0/src/mVMC/vmccal.c:669`
> - C: `WeightAverageSROpt` — `extern/mVMC-1.4.0/src/mVMC/average.c:78`
> - C: `WeightAverageSROpt_real` — `extern/mVMC-1.4.0/src/mVMC/average.c:115`
> - Rust: `calculate_oo` — `crates/mvmc-core/src/observables.rs:272`
> - Rust: `calculate_oo_real` — `crates/mvmc-core/src/observables.rs:249`
> - Rust: `calculate_oo_store` — `crates/mvmc-core/src/observables.rs:388`
> - Rust: `calculate_oo_store_real` — `crates/mvmc-core/src/observables.rs:315`
> - Rust: `finalize_oo_store` — `crates/mvmc-core/src/observables.rs:414`
> - Rust: `finalize_oo_store_real` — `crates/mvmc-core/src/observables.rs:340`
> - Rust: `gram_real` — `crates/mvmc-core/src/sr/tenferro.rs:444`
> - Rust: `gram_complex` — `crates/mvmc-core/src/sr/tenferro.rs:470`
> - Rust: `with_storage` — `crates/mvmc-core/src/state.rs:478`
> - Rust: `weight_average_sr_opt` — `crates/mvmc-core/src/average.rs:46`
> - Rust: `weight_average_sr_opt_real` — `crates/mvmc-core/src/average.rs:63`
> - Rust: `reduce_accumulators` — `crates/mvmc-core/src/run.rs:2279`
> - Parity: CG allocates linear moment storage following C 1.5.0 `setmemory.c` and `average.c`. For reweighting, the first moment uses the extra factor $\sqrt{w_s}$ from the stored constant component. Skipped samples retain zero columns.

## 5.4 Conjugate-gradient solver (`NSRCG = 1`)

Instead of forming and factorizing $S'$, the CG solver applies it to a vector using the stored
samples:

$$
S'x=\frac1W\sum_s O^{(s)}\big(O^{(s)T}x\big)\;-\;\langle O\rangle\,\big(\langle O\rangle\!\cdot\!x\big)\;+\;\texttt{DSROptStaDel}\;\mathrm{diag}(S)\,x ,
$$

In complex mode the sample product is applied separately to the real and imaginary parts. Before the cut the vector has $2N_{\rm para}$ real entries.
It solves $S'x=g$ with the standard CG recurrence

$$
r_0=d_0=g,\ \ \delta_0=r_0\!\cdot\!r_0;\qquad
\alpha_i=\frac{\delta_i}{d_i\!\cdot\!S'd_i},\ \ x_{i+1}=x_i+\alpha_id_i,\ \ r_{i+1}=r_i-\alpha_iS'd_i,\ \
\beta_i=\frac{r_{i+1}\!\cdot\!r_{i+1}}{\delta_i},\ \ \delta_{i+1}=\beta_i\delta_i,\ \ d_{i+1}=r_{i+1}+\beta_id_i ,
$$

with three rules that matter for reproducing C:

- stop when $|\delta|<\texttt{DSROptCGTol}^2\,n_S^2$ (checked at the *start* of an iteration),
- run at most `NSROptCGMaxIter` iterations (`n_S` if it is $\le 0$),
- **every 20th iteration** the residual is recomputed exactly, $r=g-S'x$, instead of by the recurrence.

mVMC 1.4.0 also reports failure. The solve returns $-(i+1)$ when iteration $i$ breaks down
(a non-finite $\delta$, $d\cdot S'd$, $\alpha$ or $\beta$, or $|d\cdot S'd|$ or the old $|\delta|$ below
$10^{-20}$), and $-(\texttt{max\_iter}+1)$ when the limit is reached with $|\delta|$ still above the
threshold. What happens next depends on two ModPara switches:

- `NSRCGAbortOnFail` (default 1): abort the run (`error: SR-CG fallback is disabled. Abort.`).
  With 0, continue with the approximate solution and print the negative status in `zvo_SRinfo.dat`.
- `NSRCGFallback` (default 0): first retry the step with the other CG variant (plain or DiagScale),
  starting again from $x=0$. The SRinfo status is then $-(i+1)$ of the first solve; if the retry also fails,
  `NSRCGAbortOnFail` decides.

A non-finite increment aborts with `NSRCGAbortOnFail`, and otherwise skips the update and stops
the optimization (C `info = 1`).

**DiagScale (`NSRCG = 2` or `useDiagScale 1` with `NSRCG 1`).** Jacobi-preconditioned CG with
$M=(1+\texttt{DSROptStaDel})\,\mathrm{diag}(S)$, each entry clamped to $\pm10^{-12}$ when it is smaller or
not finite:
$r_0=g-S'x_0$, $d_0=M^{-1}r_0$, $\delta=r\cdot M^{-1}r$, $d_{i+1}=M^{-1}r_{i+1}+\beta_id_i$ and
$\delta_{i+1}=\delta_{\rm new}$ (not $\beta\delta$). The parser stores `NSRCG 2` as `NSRCG 1` with
DiagScale; `useDiagScale` with any `NSRCG` other than 1 is dropped with C's remark.

**RescaleSmat 1** (requires `NSRCG 1`). Before the solve, the Slater block of the averaged
$\langle O\rangle$, $\langle OO\rangle$-diagonal, $\langle HO\rangle$ and stored samples is rescaled so that
its largest diagonal $S$ entry matches the projection block's: the factor is
$\rho=\max_{\rm proj}|S_{kk}|/\max(\max_{\rm Slater}|S_{kk}|,10^{-10})$, with $O$ and $HO$ scaled by
$\sqrt\rho$, $OO$ by $\rho$, and the Slater parameters divided by $\sqrt\rho$ (a normalization change).
Nothing is rescaled when the projection maximum is below $10^{-10}$ or there are no projection or Slater
parameters.

The cut and the force are identical to the direct solver ([5.2](#52-the-sr-equations)); the diagonal elements used for the
cut are $\mathrm{OO}_{aa}-\mathrm{OO}_{0a}^2$. The CG status (the iteration count, or the negative failure code) is printed as the last column of `zvo_SRinfo.dat`.
As in C 1.5.0, CG requires `NSplitSize = 1` and a nonnegative `DSROptStepDt`. If the active set is empty ($n_S=0$), all ranks skip the solve and update. The runner warns once and writes a maximum increment of 0, index −1 and status 0 to `zvo_SRinfo.dat`.

> **Implementation**
> - C: `StochasticOptCG` (wrapper selecting real/complex) — `extern/mVMC-1.4.0/src/mVMC/stcopt_cg.c:56`
> - C: `fn_StochasticOptCG` — `extern/mVMC-1.4.0/src/mVMC/stcopt_cg_impl.c:81`
> - C: `fn_StochasticOptPreconCG_DiagScale_Main` — `extern/mVMC-1.4.0/src/mVMC/stcopt_cg_impl.c:352`
> - C: `fn_StochasticOptCG_Main` — `extern/mVMC-1.4.0/src/mVMC/stcopt_cg_impl.c:484`
> - C: `fn_operate_by_S` — `extern/mVMC-1.4.0/src/mVMC/stcopt_cg_impl.c:598`
> - C: `fn_StochasticOptCG_Init` — `extern/mVMC-1.4.0/src/mVMC/stcopt_cg_impl.c:670`
> - C: `fn_Rescale4SRCG` — `extern/mVMC-1.4.0/src/mVMC/stcopt_cg_impl.c:772`
> - Rust: `stochastic_opt_cg_with_reducer` — `crates/mvmc-core/src/sr/cg.rs:199`
> - Rust: `solve_variant_with_reducer` — `crates/mvmc-core/src/sr/cg.rs:631`
> - Rust: `apply_with_reducer` — `crates/mvmc-core/src/sr/cg.rs:819`
> - Rust: `sequential_dot` — `crates/mvmc-core/src/sr/cg.rs:497`
> - Rust: `SampledSrOperator` — `crates/mvmc-core/src/sr/cg.rs:545`
> - Rust: `cg_local_product` — `crates/mvmc-core/src/sr/tenferro.rs:546`
> - Rust: `cg_axpby` — `crates/mvmc-core/src/sr/tenferro.rs:273`
> - Rust: `cg_divide` — `crates/mvmc-core/src/sr/tenferro.rs:290`
> - Parity: `sequential_dot` sums the inner products in order. Plain CG rounds $\beta$ before multiplying by the previous $\delta$. DiagScale uses the new inner product. Both refresh the residual every 20 iterations. Each rank computes the sample product with two tenferro contractions per part. MPI sums these products before applying the weight, mean and diagonal shift. For vectors of at least 128 components the updates and diagonal preconditioning use tenferro’s `axpby_read_into_accum` and `div_read_into`. Shorter vectors use scalar operations.
> - Parity: the diagonal shift appears as `z += sdiag[si]*DSROptStaDel*x[si]` (`stcopt_cg_impl.c:662`) rather than a modified matrix; $\langle O\rangle\cdot x$ uses `xdot`. The MPI reduction of the sampled product is performed before the global weight, mean and shift corrections (`apply_with_reducer` docs).

## 5.5 The optimization loop and the final averaging window

`VMCParaOpt` repeats, for $t=0\ldots\texttt{NSROptItrStep}-1$:

1. `UpdateSlaterElm` (rebuild the Slater tables from the current parameters), `UpdateQPWeight`.
2. Sample (`VMCMakeSample`, [chapter 4](04-theory-sampling.md)), measure (`VMCMainCal`): $E_{\rm loc}$, $O$, $\mathrm{OO}$, $\mathrm{HO}$.
3. Weighted averages over ranks (`WeightAverageWE`, `WeightAverageSROpt`).
4. **Write** the step's energy and parameters (`zvo_out`, `zvo_var`) — the parameters are those *before* this step's update.
5. SR update (direct or CG), then `SyncModifiedParameter`.
6. If $t\ge\texttt{NSROptItrStep}-\texttt{NSROptItrSmp}$, store $(\langle H\rangle,\langle H^2\rangle,\text{all parameters})$ for the final window (`StoreOptData`).

After the last step `OutputOptData` writes `zqp_opt.dat`: for each of $\langle H\rangle$, $\langle H^2\rangle$ and every parameter the window
mean (real, imaginary) and the sample standard deviation $\sqrt{\sum|x_s-\bar x|^2/(n-1)}$ (three numbers per quantity); then one file per parameter block with the window means
only. If `NSROptItrSmp = 1` only the last values are written, as (real, imaginary, 0) triples, and no per-block files. The optimized parameters in `zqp_opt.dat` are
the input of a later PhysCal run ([chapter 6](06-theory-observables-lanczos.md), [8.2](08-running.md#82-physical-quantities-with-fixed-parameters)).

> **Implementation**
> - C: `VMCParaOpt` — `extern/mVMC-1.4.0/src/mVMC/vmcmain.c:333`
> - C: `StoreOptData` — `extern/mVMC-1.4.0/src/mVMC/avevar.c:82`
> - C: `OutputOptData` — `extern/mVMC-1.4.0/src/mVMC/avevar.c:94`
> - Rust: `vmc_para_opt_timed` — `crates/mvmc-core/src/run.rs:1571`
> - Rust: `vmc_para_opt` — `crates/mvmc-core/src/run.rs:1550`
> - Rust: `run_para_opt_from_namelist` — `crates/mvmc-core/src/run.rs:1955`
> - Rust: `store_opt_data` — `crates/mvmc-core/src/io.rs:21`
> - Rust: `output_opt_data` — `crates/mvmc-core/src/io.rs:616`
> - Parity: the window is `step >= NSROptItrStep - NSROptItrSmp`; Rust rejects `NSROptItrSmp > NSROptItrStep` up front ("nsteps must be >= nsmp", `validate_optimization_window`, `run.rs:1638`). The standard-deviation formula is `sqrt(var/(n-1))` of `creal(data*conj(data))` in both. The `--nsteps`/`--nsmp` command-line overrides change `NSROptItrStep`/`NSROptItrSmp` for the window.
