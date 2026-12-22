# 11. 互換性と相違点

[目次](README.md) · 前へ: [10. チュートリアル: 16サイトのHubbard鎖](10-tutorial.md) · 次へ: [12. アクセラレータ(GPU)バックエンド](12-accelerated-backends.md)

## 11.1 基準実装と関数の対応

Rustへの移植は、**Juliaの設計**(公開API、ランナーの構造、ライフサイクル、テスト)と**Cの数値規約**
(パラメータのレイアウト、乱数の初期化と抽出順序、演算順序、符号、ファイル形式)に従っています。CとJuliaが食い違う場合、RustはJuliaのアーキテクチャを保ちつつ、Cの
挙動を採用します([AGENTS.md](../../../AGENTS.md))。各実装は次のように対応します(Cの名前は `extern/mVMC-1.4.0/src/mVMC` から、Juliaの名前は
`extern/Julia-mVMC/docs/src/en/compatibility.md` から、Rustのパスは `crates/mvmc-core/src` 配下です)。

| C関数 | Julia | Rust |
|------------|-------|------|
| `VMCParaOpt` | `vmc_para_opt!` | `run::vmc_para_opt` |
| `VMCPhysCal` | `vmc_phys_cal!` | `run::vmc_phys_cal_in_place_timed` |
| `VMCMainCal`, `VMCMainCal_fsz` | `vmc_main_cal!`, `vmc_main_cal_fsz!` | `run::accumulate_observables_local` |
| `VMCMakeSample`, `_real`, `_fsz` | `vmc_make_sample!` | `sampling::driver::vmc_make_sample*` |
| `InitParameter`, `SyncModifiedParameter` | `init_parameter!`, `sync_modified_parameter!` | `parameter_init::init_parameter` / `sync_modified_parameter` |
| `ReadInitParameter` | `read_initial_def!` | `initial_params::read_initial_def` |
| `ReadInputParameters` | `read_input_parameters!` | `mvmc-expert-parsers` |
| `CalculateGreenFunc` | `calculate_green_func!` | `observables::ordinary_green_values` |
| `StochasticOpt`, `StochasticOptCG` | `stochastic_opt!`, CG | `sr::stochastic_opt_*`, `sr::cg::stochastic_opt_cg_with_reducer` |
| `CalculateMAll_*` | `calculate_m_all.jl` | `pfaffian::calc_m_all_*` |

第2章から第6章に、すべての式について行単位の対応表があります。

## 11.2 RustがJuliaから取り入れる点と、Julia固有の挙動をコピーしない点

| 項目 | Julia-mVMC | `mvmc-rs` |
|-------|-----------|-----------|
| オプションの内部スレッド化 | `JULIA_MVMC_INNER_THREADS=1`, `JULIA_NUM_THREADS` | `MVMC_RS_INNER_THREADS`(スレッド数)と `MVMC_RS_INNER_THRESHOLD`([8.5](08-running.md#85-環境変数)) |
| MPIの検出 | `JULIA_MVMC_MPI=1` とランチャーの変数 | ランチャーの変数のみ(`LaunchContext::from_env`)。`JULIA_MVMC_MPI` はテストのヘルパーにのみ現れます |
| デバッグダンプ | `MVMC_DEBUG_*` | 未実装 |
| タイマー出力 | `MVMC_C_TIMER=1` | 同じ変数、同じファイル `zvo_CalcTimer.dat`、加えて `MVMC_*_DIAG` 系列 |
| 対応外・条件付き入力 | Julia と C の入力規約は異なります | CPU の通常軌道と一般軌道で SpinJastrow を利用可能。大正準集団では `NSPGaussLeg=1` が必要。常駐 CUDA 版では粒子数固定の場合に SpinJastrow を利用可能。C で未定義のグループ化 CG は拒否。詳細は [7.5](07-input-files.md#75-サポートされる入力と拒否される入力) |
| 高水準ランナー | `run_para_opt_from_namelist(...; nsteps, mode, nsmp, output_dir, seed, initial_def)` | `RunConfig` を伴う `run::run_para_opt_from_namelist`(同じ引数)。CLIはこれをラップします |
| `1e-14` のスレーター振幅カットオフ | 従来のJuliaのテーブル構築で適用 | 適用**しません**(Cは宣言された値を読み込みます、`slater_update.rs:46`) |
| 最適化中の出力名 | `zvo_out.dat`, `zvo_var.dat` | `zvo_out_NNN.dat`, `zvo_var_NNN.dat` |
| Juliaの複素数の除算 | Juliaのカーネルで使用 | Juliaの演算順序が保たれる箇所では移植されています(`julia_complex`)。Cの演算順序が必要な箇所ではC方式の変種(`c_complex`、`*_c_compat`)。実数の `exp`、`log`、`hypot`、`sin/cos` は C と同じくプラットフォームの libm を使います |

## 11.3 Cリファレンスとの既知の相違

厳密に再現されるもの: SFMT-19937生成器とそのシード設定(`RndSeed + group`)、変換関数(`genrand_real2`)、棄却された更新を含むすべての
制御経路における乱数の抽出回数と順序、[第9章](09-output-files.md)のファイル形式(書き出される形式についてはバイト単位)、パラメータのレイアウト、および[第2章から第6章](02-theory-vmc-hamiltonian.md)のアルゴリズムの
構造。

ユーザーが観測しうる相違:

| # | 領域 | C | Rust |
|---|------|---|------|
| 1 | ドライバーのオプション | `-b -h -m -o -F -e -s -v` | `-b -h -m -o -F -e -s -v` と位置引数 `initpara` は実装済み(`-m` は、C が `N` で割る `N <= 0` を拒否、[MultiDef モード](08-running.md#multidef-モード-m))、Rust 独自の長いオプションあり([8.1](08-running.md#81-mvmcコマンド)) |
| 2 | Standardモード / StdFace | 組み込み(`-s`) | [7.6](07-input-files.md#76-standard-モードstdface)の格子について `mvmc -s` / `--dry-run`。他は未移植。C の格子ルーチンの明らかな不具合は再現せず修正([7.6](07-input-files.md#76-standard-モードstdface)) |
| 3 | 最適化中の `zvo_out`/`zvo_var` | `zvo_out_NNN.dat`, `zvo_var_NNN.dat` | `zvo_out_NNN.dat`, `zvo_var_NNN.dat` |
| 4 | `zvo_SRinfo.dat` | 直接法とCGの両方のソルバーで書き出し | 直接法と CG |
| 5 | `zvo_time_NNN.dat`, `zvo_varbin_NNN.dat` | 書き出し(`-b` でバイナリ) | どちらも書き出し(`-b` は C のヘッダーで、C の切り詰められたブロックの代わりに完全な `2*NPara` ブロック。[8.1](08-running.md#バイナリ出力-b)) |
| 6 | タイマーファイルの接頭辞 | `CDataFileHead` | 常に `zvo` |
| 7 | `modpara.def` のパーサーの既定値 | `SetDefaultValuesModPara` | `ModParaParameters::default`([7.2](07-input-files.md#72-modparadef)) |
| 8 | `NMPTrans = 0` | リーダーでは拒否されない(既定値0で `NQPFix = 0` となる、`readdef.c:1016`) | 拒否 |
| 9 | `NSROptItrSmp > NSROptItrStep` | 行が書き出されないまま残る | 拒否 |
| 10 | Lanczos法 | Cがサポートする任意の軌道/項の組(`InterAll` を含む) | FSZ は対角項と移動項での第 1 段のエネルギーに対応。スピン保存 `InterAll` はサポート。`NSplitSize>1` はCと同様にサポート。$\alpha$ が失敗すると `NaN` を書き出す |
| 11 | 最適化における `TwoBodyGEx` | 読み込まれ、オプティマイザでは無視される | 読み込まれ無視される(`validate_para_opt` は PhysCal と同様に受理) |
| 12 | [BackFlow](../../BACKFLOW.md) (`BF`, `BFRange`) | C 1.4.0 では無効、1.5.0 で利用可能 | 通常軌道と一般軌道で CPU 版の最適化と PhysCal に対応。PhysCal の `NLanczosMode=1` は対角項とスピン保存の `Trans` に限定し、N 体項は使えません。 |
| 13 | `NSRCG`、`useDiagScale`、`RescaleSmat`、`NSRCGFallback`、`NSRCGAbortOnFail` | 1.4.0: `NSRCG 2` は `NSRCG 1` の DiagScale CG。その他の非ゼロ値は通常の CG で、`NSRCG=1` 以外では `NStore=0` のストレージが未定義。`RescaleSmat` には `NSRCG 1` が必要 | 同じ正規化、remark、エラー([5.4](05-theory-sr.md#54-共役勾配法ソルバーnsrcg--1))。1.5.0 に合わせて 0、1、2 以外の値と分割 CG は拒否。常駐GPUは実数 Opt でこれらすべてに対応(複素数と FSZ の常駐 Opt は直接法 SR のみ) |
| 14 | `exp`, `cosh`, `hypot`, `sin/cos` | libm / C99の複素数 | Julia互換の移植(最下位ビットの差が生じうる) |
| 15 | ローカルエネルギーと `NProj` の和におけるOpenMPのリダクション順序 | スレッド依存 | 固定された逐次順序 |
| 16 | $\lvert\langle H\rangle\rvert\le10^{-14}$ のときの分散の列 | $\pm\infty$/NaN | `0.0`(最適化の出力のみ) |
| 17 | 実数モードのLTL/逆行列の演算順序 | C PFAPACK(`DSKR2` の加算してから減算) | オプティマイザはJuliaの順序を用いる(`dsktf2`, `utu2inv_real`, `crates/mvmc-core/src/pfaffian.rs:693,706`)。C順序の変種 `dsktf2_c_compat` と `utu2inv_real_c_compat` は `crates/pfapack` に存在する(PR #334)が、ランナーでは選択されない |
| 18 | Hund / Exchange / CoulombInter の行 | 1行につき1項 | 同じ。`PairHop` の行は両方で両方の順序に展開 |
| 19 | MPIのグリーン関数のリダクション | ランク0への `MPI_Reduce` | all-reduce、ルートが書き出し |
| 20 | 負の `DSROptStepDt` | `SRFlag` を設定し正の値に変換 | パーサーは同じ処理を行う |
| 21 | `modpara.def` の電子数キー | `Nelectron`, `Ne` | 同じキーを受理 |
| 22 | tenferro での SR ステージ | BLAS/LAPACK | 本番の SR は tenferro で実行([第 12 章](12-accelerated-backends.md)、#775): RNG の消費と Metropolis のプロトコルは同じ。SR の Gram、求解、CG 積は導出された境界内で C の参照と一致し、バイト単位では一致しない。C 順序の SR はテスト用の参照実装のみ |
| 23 | SR-CG の失敗(1.4.0) | 破綻または上限到達で `-(iter+1)` を返す。`NSRCGAbortOnFail 1`(既定)なら `MPI_Abort`。`NSRCGFallback` はもう一方の解法で再試行 | 同じメッセージと `zvo_SRinfo.dat` の状態値。中断は行を書く前のエラー。常駐GPUは中断/続行の規則を移植済みで、フォールバックは未対応 |
| 24 | 活性パラメータのない SR-CG($n_S=0$) | 1.4.0 は `-(0+1)` を報告し、既定では中断し、`r[0]` を範囲外で読む | 厳密な何もしないステップ(#682) |
| 25 | 負の `DSROptStepDt` での SR-CG | 1.4.0 は中断 | 出力の前に拒否 |
| 26 | `reweight 1` | C 1.5.0 は測定時とサンプリング時の確率の比で重み付け | CPU・CUDA の通常の Opt と PhysCal で対応。Lanczos と BackFlow は[入力の制約](07-input-files.md)を参照。 |
| 27 | Jastrow のリーダー | 1.4.0 はすべての有向ペアがちょうど1回、$(i,j)$ と $(j,i)$ が同じクラスであることを要求し、対称化する | 同じ検査。保存する表は対称 |
| 28 | `zvo_CalcTimer.dat`(PhysCal) | 1.4.0 は `addPhysTwist [54]` を追加 | 同じ行(ツイスト演算子は未移植のため常に 0) |
| 29 | 有限の再開パラメータ (#1392) | 1.5.0 では絶対値や正規化係数がオーバーフローすると Slater 係数が全てゼロになったり OptTrans の重みが NaN になったりする（[再現例](https://github.com/tmisawa/Julia-mVMC/issues/146)） | CPU・CUDA とも対象の係数群を事前にスケーリングしてから正規化する。大正準の Slater 係数は変更しない。 |

## 11.4 数値比較ポリシー

詳細なポリシーは [docs/NUMERICAL_COMPARISONS.md](../../NUMERICAL_COMPARISONS.md)(issue #186/#190)にあります。読者が知っておくべき規則は次のとおりです。

- **計算された浮動小数点の結果をビット単位で比較してはなりません**。RustとCの比較も同様です。`actual` と `expected` の比較は、
  $|{\rm actual}-{\rm expected}|\le{\rm abs}+{\rm rel}\cdot\max(|{\rm actual}|,|{\rm expected}|)$ のときに合格します。この上限は、演算、問題の規模、
  条件数、ソルバーの残差に基づいてテストが正当化するものです。複素数の値は成分ごとに比較します。NaNはNaNとのみ一致し、無限大は符号まで一致しなければなりません。
- **厳密**(許容誤差なし): シードの解決、乱数の初期化と状態、624ワードのブロック、固定された制御経路における乱数の抽出順序と抽出回数、添字、フラグ、
  次元、および離散的な入力の規約。
- 浮動小数点のわずかな差がメトロポリスの判定を反転させることがあります。その後の軌道、保存された配置、ソルバーの終了、最終的な乱数の状態は、
  実装間やプラットフォーム間で異なりうります。これは最初の数値的な乖離を特定した*後*に限って許容されます。異なる乱数アルゴリズムや、同一の制御経路における乱数の抽出漏れが許されることは決してありません。
  欠陥を隠すために、シードを変えたり実行を平均したりしてはなりません。
- 長い(20ステップの)実行は**再現性**(同じ実装、同じシード)で検査し、短い先頭部分は独立したリファレンスのチェックポイントに対して検査します。
- リファレンス環境: Linux x86_64(他のホストではDev Container)。macOSは移植性の確認です。JuliaのリファレンスにはJulia 1.13.1と
  `extern/Julia-mVMC/Manifest-v1.13.toml` を使用します。生成したフィクスチャとともにJulia/BLASのバージョンを記録してください。C由来の期待値は別途生成して
  `tests/fixtures/` に出所情報とともに登録します。通常のRustのテストはCやJuliaを呼び出さず、`c_toolbox/` も読み込みません。

## 11.5 未解決の観測事項

C 1.5.0 では実数 RBM に対応し、OptTrans の SR レイアウトを修正しました。以下の 8、13～15 項は 1.4.0 の比較データに関する説明です。C 1.5.0 は FSZ カーネルが RBM の重みを計算しないため、FSZ と RBM の併用を拒否します。Rust では #403 に従い併用をサポートし、`issue403_fsz_rbm_sampler.rs` で各提案を全再計算と照合しています。

本マニュアルの執筆中に気づいた項目で、別々のissueで扱う予定のものです。「観測」とは `mvmc` のリリースビルドで再現したことを、「コード読解」とはソースで確認したが実行はしていないことを意味します。

1. **2電子更新の `rsbOld`。** mVMC 1.3.0 は `rsbOld = raOld + t*Nsite`、すなわち古い行列要素 $M^{\rm old}_{ab}$ の第2添字に*電子 a の古いサイト*を用いていました。mVMC 1.4.0(上流 #100)は4つのすべての2電子更新関数で `rbOld + t*Nsite` を用います(`pfupdate_two_fcmp.c:230`、`pfupdate_two_real.c:230`、
   `pfupdate_two_fsz.c:235`、`pfupdate_two_fsz_real.c:221`)。この要素は `vecS[msb]` を通してのみ入り、比と逆行列の更新で打ち消し合うため、どちらの選択も丸め誤差の範囲で一致します(`crates/mvmc-core/tests/two_electron_rsbold.rs`)。Rust は #682 以降すべての経路で 1.4.0 に従います。それまで実数版と実数FSZ版の更新は 1.3.0 の `raOld` を用いていました。
2. **PhysCal のネームリスト検証。** 以前の検証漏れは #366 で修正され、最適化と PhysCal は共通の検査で未対応セクションを拒否します。
3. **最適化における `TwoBodyGEx`** は C と同様に受理され無視されます(#349 までは古い「issue #30」メッセージで拒否されていました)。
4. **`--help` のテキスト**は、既定の出力ディレクトリが「namelist parent dir」であると述べていますが、コードは `<namelist parent>/output` を使います(観測)。
5. **`--mode`** は検証されるだけのラベルであり、一致しないラベル(たとえば実数モデルでの `--mode fsz`)も黙って受け付けられます(観測)。
6. **タイマーのファイル名**は `CDataFileHead` を無視します([9.5](09-output-files.md#95-タイマー))。
7. 直接法の zvo_SRinfo.dat は反復回数を含む CG の info 列を省きます。
8. **(C 1.4.0) 実数モードでのOptTransの微分のレイアウト**(決定は #370 に記録)。C の `calculateOptTransDiff`(`vmccal.c:652`)は `double complex *` のポインタオフセット付きで呼ばれる(`vmccal.c:475`)ため、微分 *i* はパラメータスロット *i* ではなく複素スロット `offset + i` に書かれます。`NQPOptTrans = 3` の実数モード実行では、ネイティブCのステップ1オペランド(`tests/fixtures/c_order_sr_operands/opt_real-cg-store0.txt`、観測)で、微分1が欠落し、微分2が微分1のスロットに入り、最後のスロットは0になります。Rust の `opt_trans_diff`(`observables.rs:957`)は数学的に正しいレイアウトを保ち、`real_mode_opttrans_derivatives_use_their_own_slots`(`sum_i w_i O_i = 1`)で固定されています。この欠陥は tmisawa/Julia-mVMC#55 として報告済みで、各オペランド配列の影響を受ける末尾2要素はC比較から除外しています([NUMERICAL_COMPARISONS](../../NUMERICAL_COMPARISONS.md))。複素モードは調べていません。
9. **Lanczos法の失敗時の出力**が異なります([6.2](06-theory-observables-lanczos.md#62-1ステップ-lanczos-波動関数))。
10. **Rustの `modpara.def` の既定値**はCと異なります([7.2](07-input-files.md#72-modparadef))。したがって、キーを省略した実行の結果は、2つのプログラム間で互換ではありません。
11. **負の `DSROptStepDt`** は C と同様に正に変換され、`SRFlag` が設定されます。
12. **`Nelectron`／`Ne`** は ModPara パーサーで受理されます。
13. **(C 1.4.0) Cは実数モードでRBMパラメータを無視します**(#379、tmisawa/Julia-mVMC#59 として報告済み)。実数モデル(軌道が `ComplexType 0`)がRBMセクションを宣言しても、Cは `FlagRBM=1` を黙って受理しますが、実数用サンプラー `vmcmake_real.c` にはRBMのコードがなく(`RBM` の出現は0回。複素用の `vmcmake.c` には27回)、RBMの重みは一度も適用されません。`tests/fixtures/c_orbital_inputs/namelist_rbm_real.def`(シード1、ステップ1)での観測:Cは NPara = 55(NProj 7、NRBM 36、NSlater 12)、ステップ1のエネルギー 5.984544891656925 を報告し、RBMの初期値を 0.125/-0.25 から全て0に変えても変化せず、RBM値を全て0にしたRustとビット単位で一致します。Rustは実数モードでもRBMの正しい数学を維持します(#669)。実数サンプラーは全ての提案にCの複素経路の `UpdateRBMCnt`/`LogRBMRatio` を加え、局所エネルギーは実数InterAllカーネルを含む全ての演算子でRBM比を適用します。そのため、実数軌道で実係数RBMを使う実行は `Orbital ComplexType 1` の同じ実行と一致します(エネルギー 6.224968242401510。#669以前はRustの実数サンプラーもRBM因子を省き、測定側だけが適用していたため 6.228711216019723 でした)。そのため `rbm_real` にはネイティブCのオペランド参照がなく、`crates/mvmc-core/tests/issue669_real_rbm_*.rs` が実数経路を複素経路と比較します。
14. **(C 1.4.0) CはFSZ/一般軌道の実行でもRBMパラメータを無視します**(#397/#403、tmisawa/Julia-mVMC#59 に追記済み)。`vmcmake_fsz.c`、`calham_fsz.c`、`locgrn_fsz.c`、`calgrn_fsz.c`、`vmccal_fsz.c`、`slater_fsz.c` のいずれにもRBMのコードはなく(出現は0回。複素用の `vmcmake.c` には27回)、それでも `FlagRBM` は設定され、RBMパラメータは読み込まれ数えられます。そのためネイティブCはFSZ + RBM入力をRBMの重みなしでサンプリング・測定します(ネイティブCの `fsz_rbm_physcal` シナリオでの観測:`In*RBM*` オーバーレイを0にするとRustは 1.4e-14 で一致し、0でない値ではエネルギーがO(1)で異なります)。Rustは、FSZサンプラー(採択比、スピンを変える手の後に再構築するRBMカウンタ)、FSZハミルトニアン、FSZグリーン関数のすべてでRBM因子を一貫して適用します。#403以前は、RustのFSZサンプラーがCの欠陥をそのまま踏襲し、測定側は踏襲していませんでした。Rustは正しい数学を維持するため、0でないRBM値のFSZ + RBMにはネイティブCの数値参照がありません。値を0にしたオーバーレイのシナリオはネイティブCとの比較を保ち、`crates/mvmc-core/tests/issue403_fsz_rbm_sampler.rs` はサンプリングされた全ての手を、Pfaffian × 射影 × RBM の完全再計算と照合します。
15. **(C 1.4.0) C は OptTrans の重みを最適化しない**(#676、[tmisawa/Julia-mVMC#94](https://github.com/tmisawa/Julia-mVMC/issues/94) として報告済み)。C(1.3.0 と 1.4.0)の `GetInfoOptTrans`(`readdef.c:1327-1328, 2799-2816`)は `OptFlag[NProj + NOrbitalIdx + i] = 1` と書きます。インデックスが二重化されておらず、オフセットに RBM 項もないため、`-o` を指定しても OptTrans の重みは入力値のまま固定され、代わりに無関係な射影/Slater 成分にフラグが立ちます(`tests/fixtures/physcal_181/hubbard_chain_dh_opttrans/optimization-flags.txt` で観測: 成分 35-37 が立ち、OptTrans の末尾 70-75 は0)。Rust は Julia や常駐 GPU ランナーと同じく数学的に正しい挙動を保ちます。`-o` で各重みの実部成分を最適化し、虚部成分は固定し、他のフラグは変更しません(`set_opt_trans_opt_flags`)。以前の Rust は C の書き込みを再現していました(#100)が、その経路は削除しました。C との比較では、影響を受けるフラグのセル、SR の行/列、微分スロットのレイアウトを除外しており、その理由は [NUMERICAL_COMPARISONS](../../NUMERICAL_COMPARISONS.md#opttrans-optimization-flags-676) にあります。`-o` の複数ステップの軌道は C と比較しません。
16. **0-6 以外の `NExUpdatePath`** (#681, #809)。C は未定義の値で更新せず初期配置を繰り返すため、Rust は出力前に拒否します。CPU 版は 4/5 の t-J と 6 のダブロンのみの更新を実装しています。常駐 GPU 版では 0-2（一般軌道では 0-3）を使います。 [Julia-mVMC#133](https://github.com/tmisawa/Julia-mVMC/issues/133)
17. **ComplexUHF のレコード数**(#680)。C 1.3.0 の `ReadDefFileError` は `Error: <file> (Broken file or Not exist)` を表示しても 0 を返していたため、宣言より少ないレコードの定義ファイルでも、0で埋めた項のまま実行が続きました。上流は 1.4.0 で修正しました(#81。`extern/mVMC-1.4.0/src/ComplexUHF/readdef.c:70-74` は 1 を返します)。Rustはこの修正に従い、同じ行を表示してから、出力の前にエラーで停止します。宣言より多いレコードは警告付きで捨て、末尾の空行はレコードとして数えません([COMPLEX_UHF](../../COMPLEX_UHF.md))。

18. **非特異なブロック行列と全因子分解の INFO**（#731、[Julia-mVMC#98](https://github.com/tmisawa/Julia-mVMC/issues/98)）。全 `DSKTRF("U","N")` は三重対角の副対角要素が0なら INFO を返しますが、偶数位置の区切りが0でも行列が特異とは限りません。C の `matrix.c:264-265` はこれらを全て失敗した平面として扱います。上三角要素が2の独立した2×2反対称ブロックを2個並べた行列は Pfaffian が4で逆行列も有限ですが、C は INFO=2 を返します。既存の「明白なCの欠陥は再現しない」方針に従い、実験的な faer 再構築経路はこの非特異なケースを受理し、真に特異な入力は引き続き拒否します。CPU の既定経路はまだ変更していません。構造上の例外と独立した解析的回帰テストは [NUMERICAL_COMPARISONS](../../NUMERICAL_COMPARISONS.md#nonsingular-block-matrices-and-full-factor-info-731) に記録しており、数値許容誤差は緩めていません。

19. **複素数 RBM と第 1 段 Lanczos**（#1039）。C 1.5.0 の `calHCACA1` は 2 電子の移動後のハミルトニアンに移動前の隠れ層の値を渡します。Rust は移動後の値を用い、該当項を各配置の波動関数から直接計算した結果と比較します。 [Julia-mVMC#132](https://github.com/tmisawa/Julia-mVMC/issues/132)

20. **隠れ層バイアスを省略した電荷 RBM**（#1045）。結合だけを定義すると C 1.5.0 は最適化中に異常終了することがあります。Rust は CPU と GPU の両方で結合の微分だけを計算します。[Julia-mVMC#134](https://github.com/tmisawa/Julia-mVMC/issues/134)

21. **独立 Lanczos の厳密な相殺**（#1167）。上向きと下向きの電子数が等しいとき、N↑ − N↓ を加えると C 1.5.0 が非有限値のエラーで停止することがあります。CPU と CUDA では、適用できる全項の移動先が同じで、各加算に丸め誤差がなく、係数の和が厳密にゼロになる場合は物理ハミルトニアンの行をゼロとして扱います。誤差の範囲内でゼロと区別できない場合は引き続き停止します。[Julia-mVMC#140](https://github.com/tmisawa/Julia-mVMC/issues/140)

22. **浮動小数点数の上限に近い複素 Pfaffian**（#1381）。C 1.5.0 では因子分解に成功しても、実部と虚部の和がオーバーフローすると失敗扱いになります。Rust は通常モードと FSZ の両方で、実部と虚部がそれぞれ有限かどうかを判定します。どちらかが NaN または無限大なら引き続き失敗とします。[Julia-mVMC#145](https://github.com/tmisawa/Julia-mVMC/issues/145)

23. **ピボットの逆数のオーバーフロー**（#1438）。C 1.5.0 では3電子の移動後に、有限の Pfaffian に対して NaN が返ることがあります。Rust の PfaPack 上三角経路では、逆数がオーバーフローしたときにピボット列の各要素をピボットで直接割ります。逆行列も必要な場合は、その成分が表現範囲を超えると失敗を返します。[Julia-mVMC#147](https://github.com/tmisawa/Julia-mVMC/issues/147)

24. **非正規化数を含む複素ピボットの逆数**（#1458）。C 1.5.0 は、逆数の実部と虚部がともに表現できる場合でも、逆行列に NaN を残したまま成功を返すことがあります。CPU 版では、拡大した複素数の絶対値の二乗を求める際の丸め誤差を保持し、表現可能な最大値とオーバーフローを区別します。[Julia-mVMC#153](https://github.com/tmisawa/Julia-mVMC/issues/153)

## 11.6 本マニュアルで検証しなかったこと

MPIでの実行(ランチャーが利用できませんでした)、macOSでの挙動、`crates/mvmc-cli/examples` 配下のサンプルプログラム、OptTrans(`-o`)の実行、
FSZ/一般軌道の実行、RBMの実行、複素数モードの実行、および上記のいずれについてもCやJuliaとの数値的な整合性。[付録](appendix-checks.md)を参照してください。
