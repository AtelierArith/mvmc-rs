# 5. 理論IV: 確率的再構成法

[目次](README.md) · 前へ: [4. 理論III: マルコフ連鎖サンプリング](04-theory-sampling.md) · 次へ: [6. 理論V: 物理量とLanczos法による補正](06-theory-observables-lanczos.md)

パラメータ最適化(`NVMCCalMode = 0`)は、$E(\alpha)=\langle\psi_\alpha|H|\psi_\alpha\rangle/\langle\psi_\alpha|\psi_\alpha\rangle$ を
**確率的再構成法**(SR法)で最小化します。虚時間ステップ
$e^{-\Delta t H}|\psi_\alpha\rangle$ を変分多様体の接空間へ射影し、量子幾何計量 $S$ を持つ線形方程式系を得ます。
mVMC は [Tahara and Imada, J. Phys. Soc. Jpn. 77, 114701 (2008)] の定式化を用います。

## 5.1 対数微分 $O_k$

パラメータの各実成分 $x_a$($\operatorname{Re}\alpha_k$ と $\operatorname{Im}\alpha_k$)について、コードは
$O_a(x)=\partial\ln\psi(x)/\partial x_a$ を必要とします。振幅は $\alpha_k$ について正則なので、
$\partial_{\operatorname{Im}\alpha_k}\ln\psi=i\,\partial_{\operatorname{Re}\alpha_k}\ln\psi$ が成り立ち、各パラメータは組
$(O_k,\ iO_k)$ を与えます。SR ステップのベクトルは
[3.1](03-theory-wavefunction.md#パラメータのレイアウト) の配置になります。$O=[\,1\ (\text{energy slot}),\ \text{proj},\ \text{RBM},\ \text{Slater},\ \text{OptTrans}\,]$
で、各パラメータにつき2つの要素を持ちます。各ブロックは次のとおりです。

| ブロック | $O_k(x)$ |
|----------|----------|
| Gutzwiller, Jastrow, DH2, DH4 | 整数カウンタ $c_k(x)$(組 $(c_k,0)$。$\ln P$ には $\operatorname{Re}\alpha_k$ だけが入るため) |
| RBM, 可視バイアス $a_p$ | $m_p(x)$ |
| RBM, 隠れバイアス $b_h$ | $\tanh\theta_h(x)$ |
| RBM, 結合 $W_{ph}$ | $m_p(x)\tanh\theta_h(x)$ |
| Slater $f_k$ | $\displaystyle\frac{1}{\mathrm{IP}(x)}\sum_qw_q\,\mathrm{Pf}X_q\;\tfrac12\,\mathrm{Tr}\!\Big[X_q^{-1}\frac{\partial X_q}{\partial f_k}\Big]$ |
| OptTrans $p^{\rm opt}_o$ | $\displaystyle\frac{1}{\mathrm{IP}(x)}\sum_{K,s}p_K\tfrac12\sin\beta_s\omega_sP_S\,\mathrm{Pf}X_{o,K,s}$ |

Slater ブロックでは、コードは保存されている逆行列からトレースを解析的に評価します。
スピン軌道が軌道インデックス $k$ に対応する電子の各ペア $(m,n)$ は、
$\texttt{InvM}[m][n]$ にセクターのスピン回転因子
($cs$, $-cc$, $ss$, $-cs$。それぞれ up–up, up–down, down–up, down–down ブロックに対応し、
[3.4](03-theory-wavefunction.md#34-量子数射影) を参照)と並進の符号を掛けた項を加えます。
その後、セクターにわたる $\mathrm{Pf}X_q$ 重み付き・$w_q$ 重み付きの和を
$\mathrm{IP}$ で割ります。$\beta=0$ ではこれは $O_k=-\sum_{i\uparrow,j\downarrow}(X^{-1})_{ij}\,\sigma^{(k)}_{ij}$ に帰着します。

> **実装**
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
> - 整合性: C ではセクターごとのバッファを `buf[orbidx] += invM_i[msj]*cs*tOrbSgn_i[msj]` などで累積し、`QPFullWeight` でセクターについて和をとり、最後に $1/\mathrm{IP}$ を掛けます(`slater.c:194-238`)。Rust の累積はこの順序を保ちます(セクター和にはテンソル縮約ヘルパー `qp_weighted_orbital_sum_einsum`、`observables.rs:537` を使用。テスト `qp_weighted_orbital_sum_einsum_matches_manual_complex_reference`)。また除算ではなく `julia_complex::reciprocal(ip)` を掛けます。結果は許容誤差付きで比較されます。OptTrans の配置は C と Rust で異なります。[3.4](03-theory-wavefunction.md#34-量子数射影) を参照してください。

## 5.2 SR方程式

$\langle\cdot\rangle$ を保存されたサンプル(重み1)にわたるモンテカルロ平均とします。
コードは SR の1ステップごとに次を累積します。

$$
\mathrm{OO}_{ab}=\big\langle O_b\,\overline{O_a}\big\rangle\ (a\ge\text{first parameter}),\qquad
\mathrm{OO}_{0b}=\langle O_b\rangle,\qquad
\mathrm{HO}_b=\langle E_{\rm loc}\,O_b\rangle,\ \ \mathrm{HO}_0=\langle E_{\rm loc}\rangle .
$$

計量と力は実部のみを使い、パラメータの実部と虚部を独立な実変数として扱います。

$$
\boxed{\;S_{ab}=\operatorname{Re}\mathrm{OO}_{ab}-\operatorname{Re}\mathrm{OO}_{0a}\,\operatorname{Re}\mathrm{OO}_{0b},\qquad
g_a=-2\,\Delta t\,\big(\operatorname{Re}\mathrm{HO}_a-\operatorname{Re}\mathrm{HO}_0\operatorname{Re}\mathrm{OO}_{0a}\big)\;}
$$

ここで $\Delta t=\texttt{DSROptStepDt}$ です。$g_a$ は、エネルギー勾配
$\partial E/\partial x_a=2\operatorname{Re}\big(\langle E_{\rm loc}O_a\rangle-\langle E_{\rm loc}\rangle\langle O_a\rangle\big)$ の $-\Delta t$ 倍です。
解く前に2つの安定化を行います。

1. **冗長な方向をカットします。** $S_{\max}=\max_aS_{aa}$ とします。$S_{aa}<S_{\max}\cdot\texttt{DSROptRedCut}$ を満たす成分は
   解から除かれ、更新されません(`zvo_SRinfo.dat` の $\texttt{diagCut}$)。最適化フラグが $\ne1$ の成分は固定されます
   ($\texttt{optCut}$)。残りの $n_S$ 個の成分は `smatToParaIdx` に列挙され、系を構成します。
2. **対角シフト。** $S_{aa}\leftarrow S_{aa}\,(1+\texttt{DSROptStaDel})$(乗法的シフトで、Tahara–Imada の $\varepsilon$ に相当します)。

パラメータの変化量は次を解いて得ます。

$$
\sum_b S'_{ab}\,\delta x_b=g_a,\qquad
x_a\leftarrow x_a+\delta x_a,
$$

ここで成分 $a=2k$ は $\operatorname{Re}\alpha_k$ を、$a=2k+1$ は $\operatorname{Im}\alpha_k$ を更新します
(複素モード。実モードでは $a=k$)。いずれかの $\delta x_a$ が有限でない場合、または分解・ソルバがエラーを報告した場合は、
パラメータは更新されず、実行はエラーで停止します。その後、パラメータは
同期されます([3.7](03-theory-wavefunction.md#37-初期値と同期))。

> **実装**
> - C: `StochasticOpt` (cut, diag shift via `stcOptInit`, solve, update) — `extern/mVMC-1.4.0/src/mVMC/stcopt.c:33`
> - C: `stcOptInit` (builds $S$ and $g$) — `extern/mVMC-1.4.0/src/mVMC/stcopt_dposv.c:53`
> - C: `stcOptMain` (LAPACK `dposv`) — `extern/mVMC-1.4.0/src/mVMC/stcopt_dposv.c:33`
> - Rust: `stochastic_opt_real_timed` — `crates/mvmc-core/src/sr.rs:43`
> - Rust: `stochastic_opt_complex_timed` — `crates/mvmc-core/src/sr.rs:72`
> - Rust: `direct_step` — `crates/mvmc-core/src/sr.rs:143`
> - Rust: `component_is_optimized` — `crates/mvmc-core/src/sr.rs:26`
> - Rust: `assemble_s_g` — `crates/mvmc-core/src/sr/tenferro.rs:118`
> - Rust: `cholesky_solve` — `crates/mvmc-core/src/sr/tenferro.rs:504`
> - C の `DPOSV('U')` と同じく、求解には $S'$ の上三角を使います。オブザーバーが両三角を記録した後、`cholesky_solve` は対角を含む上三角を保持し、対角より下の部分を作業領域に使います。求解に失敗した場合、右辺は変わりません。
> - Rust: `select_components` — `crates/mvmc-core/src/sr.rs:150`
> - Rust: `record_solution` — `crates/mvmc-core/src/sr.rs:297`
> - Rust: `update_parameter_value` — `crates/mvmc-core/src/sr.rs:314`
> - 整合性: 実数と複素数で共通の `direct_step` が最適化対象を選び、`assemble_s_g` が $S'$ と $g$ を組み立てます。先頭の定数成分を実数では1個、複素数では2個飛ばします。実数モードの最大分散には、C が虚部に埋めるゼロも含めます。tenferro で $S'=LL^T$ と分解し、2回の三角求解を行います。分解が失敗すると、オブザーバーに最初の失敗位置を記録し、パラメータを維持します。求解に成功すると、直接法の行を `zvo_SRinfo.dat` に出力します（[9.4](09-output-files.md#94-ソルバー情報-zvo_srinfodat)）。

## 5.3 $\mathrm{OO}$ と $\mathrm{HO}$ の累積と `NStore` オプション

直接法（`NSRCG = 0`）では、`NStore = 0` のとき、各サンプルで $wO O^\dagger$ を加算します。
`NStore = 1` のときは $\sqrt{w_s}O_s$ を保存し、ステップごとに一度だけ tenferro でグラム行列を作ります。
どちらも $\mathrm{HO}$ に $wE_{\rm loc}O$ を加算します。

CG（`NSRCG = 1` または `2`）では `NStore` にかかわらず、反復中の行列ベクトル積のためにサンプルを保存します。
成分数を実数モードで $d=N_{\rm para}+1$、複素モードで $d=2(N_{\rm para}+1)$ とします。
各ランクが $\mathrm{OO}$ に保持するのは、$\sum_s w_s O_{is}$ と $\sum_s w_s|O_{is}|^2$ の2列です。
MPI ではこの2列と $\mathrm{HO}$ の合計 $3d$ 個の値を実数または複素数として合算し、全体の重み $W$ で割ります。
サンプルの保存には別途 $O(dN_{\rm smp})$ のメモリを使います。

CG から直接法に切り替えるときは、サンプルを再測定して成分間の積を求めます。
Rust の `stochastic_opt_real` と `stochastic_opt_complex` は
$\mathrm{OO}$ に $d^2$ 個、$\mathrm{HO}$ に $d$ 個の要素を必要とします。
どちらかが不足すると、パラメータを変更せずに `1` を返します。予備の2列は不要です。

> **実装**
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
> - 整合性: C 1.5.0 の `setmemory.c` と `average.c` に合わせ、CG の累積配列を線形サイズで確保します。再重み付け時、第一モーメントには定数成分に保存した $\sqrt{w_s}$ をもう一度掛けます。無効なサンプルの列はゼロのままです。

## 5.4 共役勾配法ソルバー(`NSRCG = 1`)

$S'$ を形成して分解する代わりに、CG ソルバーは保存されたサンプルを使ってベクトルにそれを作用させます。

$$
S'x=\frac1W\sum_s O^{(s)}\big(O^{(s)T}x\big)\;-\;\langle O\rangle\,\big(\langle O\rangle\!\cdot\!x\big)\;+\;\texttt{DSROptStaDel}\;\mathrm{diag}(S)\,x ,
$$

複素モードでは、サンプル行列の実部と虚部にこの積を個別に適用します。カット前のベクトルは実数 $2N_{\rm para}$ 成分です。
標準的な CG 漸化式で $S'x=g$ を解きます。

$$
r_0=d_0=g,\ \ \delta_0=r_0\!\cdot\!r_0;\qquad
\alpha_i=\frac{\delta_i}{d_i\!\cdot\!S'd_i},\ \ x_{i+1}=x_i+\alpha_id_i,\ \ r_{i+1}=r_i-\alpha_iS'd_i,\ \
\beta_i=\frac{r_{i+1}\!\cdot\!r_{i+1}}{\delta_i},\ \ \delta_{i+1}=\beta_i\delta_i,\ \ d_{i+1}=r_{i+1}+\beta_id_i ,
$$

C を再現する上で重要な3つの規則があります。

- $|\delta|<\texttt{DSROptCGTol}^2\,n_S^2$ で停止します(反復の*開始時*に確認)。
- 最大 `NSROptCGMaxIter` 回反復します($\le 0$ の場合は `n_S`)。
- **20回目の反復ごと**に、残差を漸化式ではなく $r=g-S'x$ で厳密に再計算します。

mVMC 1.4.0 は失敗も報告します。反復 $i$ が破綻すると($\delta$、$d\cdot S'd$、$\alpha$、$\beta$ が有限でない、
または $|d\cdot S'd|$ や古い $|\delta|$ が $10^{-20}$ 未満)解法は $-(i+1)$ を返し、$|\delta|$ がしきい値以上のまま
上限に達すると $-(\texttt{max\_iter}+1)$ を返します。その後の動作は ModPara の2つのスイッチで決まります。

- `NSRCGAbortOnFail`(既定値 1): 実行を中断します(`error: SR-CG fallback is disabled. Abort.`)。
  0 なら近似解のまま続行し、負の状態値を `zvo_SRinfo.dat` に出力します。
- `NSRCGFallback`(既定値 0): まずもう一方の CG(通常または DiagScale)で $x=0$ からステップを解き直します。
  SRinfo の状態値は最初の解法の $-(i+1)$ になり、解き直しも失敗した場合は `NSRCGAbortOnFail` に従います。

増分が有限でない場合は `NSRCGAbortOnFail` なら中断し、そうでなければ更新を飛ばして最適化を停止します(C の `info = 1`)。

**DiagScale(`NSRCG = 2`、または `NSRCG 1` と `useDiagScale 1`)。** $M=(1+\texttt{DSROptStaDel})\,\mathrm{diag}(S)$
による Jacobi 前処理付き CG です。各要素は、より小さいか有限でないとき $\pm10^{-12}$ に置き換えます。
$r_0=g-S'x_0$、$d_0=M^{-1}r_0$、$\delta=r\cdot M^{-1}r$、$d_{i+1}=M^{-1}r_{i+1}+\beta_id_i$、
$\delta_{i+1}=\delta_{\rm new}$($\beta\delta$ ではありません)。パーサは `NSRCG 2` を DiagScale 付きの `NSRCG 1`
として保存し、`NSRCG` が 1 以外のときの `useDiagScale` は C と同じ remark を出して無効にします。

**RescaleSmat 1**(`NSRCG 1` が必要)。解く前に、平均した $\langle O\rangle$、$\langle OO\rangle$ の対角、$\langle HO\rangle$
と保存サンプルの Slater ブロックを、その対角 $S$ 要素の最大値が射影ブロックの最大値に一致するように
スケールします。係数は $\rho=\max_{\rm proj}|S_{kk}|/\max(\max_{\rm Slater}|S_{kk}|,10^{-10})$ で、$O$ と $HO$ は
$\sqrt\rho$ 倍、$OO$ は $\rho$ 倍し、Slater パラメータは $\sqrt\rho$ で割ります(規格化の変更です)。射影の最大値が
$10^{-10}$ 未満のとき、または射影パラメータや Slater パラメータがないときは何もしません。

カットと力は直接ソルバーと同一です([5.2](#52-sr方程式))。カットに使う対角要素は
$\mathrm{OO}_{aa}-\mathrm{OO}_{0a}^2$ です。CG の状態値(反復回数、または負の失敗コード)は `zvo_SRinfo.dat` の最終列に出力されます。
C 1.5.0 と同様、CG には `NSplitSize = 1` と非負の `DSROptStepDt` が必要です。活性集合が空 ($n_S=0$) の場合、全ランクで求解と更新を省略します。警告は1度だけ表示し、`zvo_SRinfo.dat` に最大増分 0、添字 −1、状態値 0 を出力します。

> **実装**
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
> - 整合性: 内積は `sequential_dot` で順に加算します。通常の CG は $\beta$ の丸め後に $\delta$ を掛け、DiagScale は新しい内積を使います。20反復ごとに残差を再計算します。各ランクで tenferro の2段の縮約によりサンプル積を求め、MPI で合算した後、重み、平均、対角シフトを反映します。ベクトル更新と対角前処理は128成分以上で tenferro の `axpby_read_into_accum` と `div_read_into` を使います。短いベクトルにはスカラー演算を使います。
> - 整合性: 対角シフトは、行列を修正するのではなく `z += sdiag[si]*DSROptStaDel*x[si]`(`stcopt_cg_impl.c:662`)として現れます。$\langle O\rangle\cdot x$ には `xdot` を使います。サンプル積の MPI 縮約は、大域的な重み、平均、シフトの補正より前に行われます(`apply_with_reducer` のドキュメント)。

## 5.5 最適化ループと最終平均ウィンドウ

`VMCParaOpt` は $t=0\ldots\texttt{NSROptItrStep}-1$ について次を繰り返します。

1. `UpdateSlaterElm`(現在のパラメータから Slater テーブルを再構築)、`UpdateQPWeight`。
2. サンプリング(`VMCMakeSample`、[第4章](04-theory-sampling.md))と測定(`VMCMainCal`): $E_{\rm loc}$, $O$, $\mathrm{OO}$, $\mathrm{HO}$。
3. ランクにわたる重み付き平均(`WeightAverageWE`, `WeightAverageSROpt`)。
4. そのステップのエネルギーとパラメータを**書き出し**(`zvo_out`, `zvo_var`)ます。パラメータはこのステップの更新の*前*のものです。
5. SR 更新(直接法または CG)、続いて `SyncModifiedParameter`。
6. $t\ge\texttt{NSROptItrStep}-\texttt{NSROptItrSmp}$ なら、最終ウィンドウのために $(\langle H\rangle,\langle H^2\rangle,\text{all parameters})$ を保存します(`StoreOptData`)。

最後のステップの後、`OutputOptData` が `zqp_opt.dat` を書き出します。$\langle H\rangle$、$\langle H^2\rangle$ および各パラメータについて、ウィンドウの
平均(実部、虚部)と標本標準偏差 $\sqrt{\sum|x_s-\bar x|^2/(n-1)}$(1量あたり3つの数)を書き、続いてパラメータブロックごとに、ウィンドウ平均のみを含む1ファイルを書きます。
`NSROptItrSmp = 1` の場合は最後の値だけが(実部, 虚部, 0)の3つ組として書かれ、ブロックごとのファイルは書かれません。`zqp_opt.dat` の最適化されたパラメータは、
後の PhysCal 実行の入力になります([第6章](06-theory-observables-lanczos.md)、[8.2](08-running.md#82-固定パラメータでの物理量計算))。

> **実装**
> - C: `VMCParaOpt` — `extern/mVMC-1.4.0/src/mVMC/vmcmain.c:333`
> - C: `StoreOptData` — `extern/mVMC-1.4.0/src/mVMC/avevar.c:82`
> - C: `OutputOptData` — `extern/mVMC-1.4.0/src/mVMC/avevar.c:94`
> - Rust: `vmc_para_opt_timed` — `crates/mvmc-core/src/run.rs:1571`
> - Rust: `vmc_para_opt` — `crates/mvmc-core/src/run.rs:1550`
> - Rust: `run_para_opt_from_namelist` — `crates/mvmc-core/src/run.rs:1955`
> - Rust: `store_opt_data` — `crates/mvmc-core/src/io.rs:21`
> - Rust: `output_opt_data` — `crates/mvmc-core/src/io.rs:616`
> - 整合性: ウィンドウは `step >= NSROptItrStep - NSROptItrSmp` です。Rust は `NSROptItrSmp > NSROptItrStep` を事前に拒否します("nsteps must be >= nsmp"、`validate_optimization_window`、`run.rs:1638`)。標準偏差の式は、どちらも `creal(data*conj(data))` の `sqrt(var/(n-1))` です。コマンドラインの `--nsteps`/`--nsmp` による上書きは、ウィンドウについて `NSROptItrStep`/`NSROptItrSmp` を変更します。
