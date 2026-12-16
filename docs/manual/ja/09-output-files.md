# 9. 出力ファイル

[目次](README.md) · 前へ: [8. 実行](08-running.md) · 次へ: [10. チュートリアル: 16サイトのHubbard鎖](10-tutorial.md)

すべてのファイルは、**world rank 0 のみ**が出力ディレクトリ(`--out-dir`)に書き出します
([8.4](08-running.md#84-mpiとグループ実行))。以下のファイル名で、`zvo` は `modpara.def` の `CDataFileHead`、
`zqp` は `CParaFileHead` です(デフォルトは `zvo`、`zqp`)。`NNN` は
`NDataIdxStart + k` を `%03d` で出力したものです(負のインデックスは `-01` のように出力されます)。

数値は C の書式 `"% .18e"` で書き出されます(`+` の代わりに先頭スペース、18桁、
指数部は2桁以上。`format_c_double`、`crates/mvmc-core/src/io.rs:50`)。各書式の C 側のリファレンスは
[`extern/mVMC-1.4.0/doc/en/source/output.rst`](../../../extern/mVMC-1.4.0/doc/en/source/output.rst) と `initfile.c`、`vmcmain.c:outputData`、`avevar.c` です。

出力されるファイルの一覧です("opt" = パラメータ最適化、"phys" = PhysCal)。

| ファイル | opt | phys | 条件 |
|------|-----|------|-----------|
| `zvo_out.dat` | yes | – | 常に |
| `zvo_var.dat` | yes | – | 常に |
| `zqp_opt.dat` | yes | – | 常に(最後に) |
| `zqp_<block>_opt.dat` | yes | – | `NSROptItrSmp > 1` かつブロックが空でない |
| `zvo_SRinfo.dat` | CG のみ | – | `NSRCG != 0` |
| `zvo_out_NNN.dat`, `zvo_var_NNN.dat` | – | yes | `NLanczosMode=0` または `NLanczosEstimatorMode=0` |
| `zvo_pl_out_NNN.dat` | – | yes | `NLanczosMode=1, NLanczosEstimatorMode=1` |
| `zvo_gc_pl_number_NNN.dat` | – | yes | `NLanczosMode=1, NLanczosEstimatorMode=1, NGrandCanonical=1` |
| `zvo_cisajs_NNN.dat` | – | yes | `OneBodyG` にエントリがある |
| `zvo_cisajscktalt_NNN.dat` | – | yes | `TwoBodyG` にエントリがある |
| `zvo_cisajscktaltex_NNN.dat` | – | yes | `TwoBodyGEx` にエントリがあり、`NLanczosEstimatorMode=0` |
| `zvo_NBodyG_NNN.dat` | – | yes | `NBodyG` にエントリがある |
| `zvo_ls_out_NNN.dat`, `zvo_ls_qqqq_NNN.dat` | – | yes | `NLanczosMode > 0, NLanczosStep=1, NLanczosEstimatorMode=0` |
| `zvo_ls_cisajs_NNN.dat`, `zvo_ls_cisajscktalt_NNN.dat`, `zvo_ls_cisajscktaltex_NNN.dat` | – | yes | `NLanczosMode = 2` |
| `zvo_CalcTimer.dat`, `zvo_CalcTimerDiag.dat` | yes | yes | タイマー用環境変数 ([8.5](08-running.md#85-環境変数)) |

## 9.1 ステップごとのエネルギー: `zvo_out.dat` (opt) と `zvo_out_NNN.dat` (phys)

SR ステップごとに1行(opt。ファイルはステップ0で切り詰められ、以降は追記されます)、または1行のみ(phys)です。6列からなります。

| # | 物理量 |
|---|----------|
| 1 | $\operatorname{Re}\langle H\rangle$ |
| 2 | $\operatorname{Im}\langle H\rangle$ |
| 3 | $\operatorname{Re}\langle H^2\rangle_{\rm est}=\langle\lvert E_{\rm loc}\rvert^2\rangle$ |
| 4 | 相対分散 $\operatorname{Re}[(\langle H^2\rangle-\langle H\rangle^2)/\langle H\rangle^2]$ |
| 5 | $\langle S_z\rangle$ |
| 6 | $\langle S_z^2\rangle$ |

C の書式は `"% .18e % .18e  % .18e % .18e %.18e %.18e\n"` で、3列目の前にスペースが2つあり、5列目と6列目の前には先頭スペースがありません
(`vmcmain.c:642`)。Rust はこれをバイト単位で再現します。例(チュートリアル実行の最初の行):

```text
 1.719867648718613040e+01  0.000000000000000000e+00   3.255315646316159359e+02  1.005329525872698249e-01 0.000000000000000000e+00 0.000000000000000000e+00
```

> **実装**
> - C: `outputData` — `extern/mVMC-1.4.0/src/mVMC/vmcmain.c:642`
> - C: `InitFile` — `extern/mVMC-1.4.0/src/mVMC/initfile.c:33`
> - Rust: `output_data` — `crates/mvmc-core/src/io.rs:142`
> - Rust: `output_phys_data` — `crates/mvmc-core/src/io.rs:259`
> - 整合性: (**命名の違い**) 最適化では、C はデータインデックス付きでファイルを書き出します(`zvo_out_001.dat` と `zvo_var_001.dat`、`initfile.c:60,64`、`NDataIdxStart`)。Rust は**インデックスなしの `zvo_out.dat` と `zvo_var.dat`** を書き出します(Julia の規約、`io.rs:113,128`)。PhysCal のファイルは両者ともインデックス付きです。最適化出力の分散列は、$\lvert\langle H\rangle\rvert\le10^{-14}$ のとき `0.0` になります(`io.rs:103`)。

## 9.2 ステップごとのパラメータ: `zvo_var.dat` と `zvo_var_NNN.dat`

1ステップにつき1行です。行は $\operatorname{Re}\langle H\rangle,\ \operatorname{Im}\langle H\rangle,\ 0.0,\ \operatorname{Re}\langle H^2\rangle,\ \operatorname{Im}\langle H^2\rangle,\ 0.0$ で始まり、続いて
[3.1](03-theory-wavefunction.md#パラメータのレイアウト)のレイアウト(射影、RBM、BackFlow、Slater、OptTrans。未割り当てスロットと予約スロットも書き出されます)に従うパラメータベクトルの**すべての**エントリについて、3つ組
`Re Im 0.0` が並びます。したがって1行は
$6+3N_{\rm para}$ 個の数値からなります(パラメータ100個のチュートリアルモデルでは306個)。行 $t$ のパラメータは、ステップ $t$ のサンプルに*使用された*もの、すなわち SR 更新の前の値です。
行の書式は `"% .18e % .18e 0.0 ..."` です(`vmcmain.c:657-659`)。

## 9.3 最適化されたパラメータ

**`zqp_opt.dat`** は最適化の最後に1度だけ書き出され(`OutputOptData`)、PhysCal の入力となります。3つ組が並ぶ1行です。$\texttt{NSROptItrSmp}>1$ の場合、$\langle H\rangle$、$\langle H^2\rangle$ および各パラメータ(パラメータベクトルの順)について、
ウィンドウ平均(実部、虚部)とウィンドウ標準偏差(実部)が並びます。`NSROptItrSmp = 1` では (実部、虚部、`0.0`) の3つ組を出力し、ブロックごとのファイルは書き出しません。

**ブロックごとのファイル** `zqp_gutzwiller_opt.dat`、`zqp_jastrow_opt.dat`、`zqp_spinjastrow_opt.dat`、`zqp_doublonHolon2site_opt.dat`、`zqp_doublonHolon4site_opt.dat`、
`zqp_{charge,spin,general}RBM_{physlayer,hiddenlayer,physhidden}_opt.dat`、`zqp_bf_opt.dat`(BackFlow)、`zqp_orbital_opt.dat`(通常の軌道)、
`zqp_orbitalAntiParallel_opt.dat` + `zqp_orbitalParallel_opt.dat`、または `zqp_orbital_general_opt.dat`(FSZ)、そして `zqp_trans_opt.dat`(OptTrans)は、次のレイアウトを持ちます。

```text
======================
NGutzwillerIdx  4
======================
======================
======================
0 -1.556663106607272473e+00  0.000000000000000000e+00 
1 -1.337680080798275606e+00  0.000000000000000000e+00 
...
```

すなわち、5行のヘッダー(2行目にブロック名と宣言された個数が入ります)と、`index mean_re mean_im` の行からなります。これは
`In*` 初期値ファイル([7.4](07-input-files.md#74-初期パラメータ値))とまったく同じ書式なので、ブロックファイルを初期値ファイルとして再利用できます。DH ブロックのヘッダーに宣言された個数
はパターン数であり、行数はその個数の $6\times$(DH2)または $10\times$(DH4)です。

> **実装**
> - C: `StoreOptData` — `extern/mVMC-1.4.0/src/mVMC/avevar.c:82`
> - C: `OutputOptData` — `extern/mVMC-1.4.0/src/mVMC/avevar.c:94`
> - Rust: `store_opt_data` — `crates/mvmc-core/src/io.rs:21`
> - Rust: `output_opt_data` — `crates/mvmc-core/src/io.rs:561`
> - Rust: `output_parameter_block` — `crates/mvmc-core/src/io.rs:700`
> - 整合性: ブロックの順序、ファイル名(`RBM_OUTPUT_BLOCKS`)、ヘッダーのテキスト、および  `NSROptItrSmp = 1` に対する「3つ組で補助ファイルなし」の規則は、C 1.5.0 の `OutputOptData` をそのまま踏襲しています。ウィンドウ統計量は両者とも $\sqrt{\sum|x-\bar x|^2/(n-1)}$ です。

## 9.4 ソルバー情報: `zvo_SRinfo.dat`

**CG** ソルバー(`NSRCG != 0`)のみが書き出します。1行のヘッダーに続いて、SR ステップごとに1行です。

```text
#Npara Msize optCut diagCut sDiagMax  sDiagMin    absRmax       imax info
  100   100     0     0  1.22546e+00  1.14682e-02 -6.31767e-02    76 100
```

列は次のとおりです。パラメータ数 `Npara`(複素数としての個数)、解く系のサイズ `Msize`($n_S$)、最適化フラグにより固定されるパラメータ数 `optCut`、
`DSROptRedCut` により除去されるパラメータ数 `diagCut`、$S$ の対角要素の最大値と最小値、絶対値が最大の解成分 `absRmax`、その
パラメータインデックス `imax`、そして CG の状態値 `info` です。状態値は反復回数、または解法が破綻したか上限に達し `NSRCGAbortOnFail 0` で続行したとき(フォールバック後も)の `-(iter+1)` です。書式は mVMC 1.4.0 以降 `"%5d %5d %5d %5d % .5e % .5e % .5e %5d %d"` で、ヘッダに ` info` が付きます。1.3.0 は `"%5d, %d"` で、この見出しはありませんでした。
C のマニュアルによれば、実数モードのパラメータの虚部成分は `optCut` に数えられます。

> **実装**
> - C: `fn_StochasticOptCG` (writes the CG row) — `extern/mVMC-1.4.0/src/mVMC/stcopt_cg_impl.c:81`
> - C: `StochasticOpt` (writes the direct-solver row) — `extern/mVMC-1.4.0/src/mVMC/stcopt.c:33`
> - C: `InitFile` (header, opened for every optimization) — `extern/mVMC-1.4.0/src/mVMC/initfile.c:33`
> - Rust: `stochastic_opt_cg_with_reducer` — `crates/mvmc-core/src/sr/cg.rs:101`
> - 整合性: (**相違**) C は*直接法*ソルバーでも `zvo_SRinfo.dat` を書き出します(`stcopt.c:157`、反復回数の列なし)。Rust は CG の経路でのみ書き出します(`crates/mvmc-core/src/sr/cg.rs:208-241`、接頭辞は `CDataFileHead`)。直接法ソルバーの実行では `zvo_SRinfo.dat` は生成されません **(観測)**。Rust では、ヘッダー行はファイルが新規または空の場合にのみ書き出されます。

## 9.5 タイマー

`zvo_CalcTimer.dat` は、計測対象のセクションごとに1行からなります。C のタイマー ID を括弧で含むラベルと、累積秒数
(`"%12.5f"`)です。例:

```text
All                         [0]      4.02645
Initialization              [1]      0.00102
  read options             [10]      0.00000
  ReadDefFile              [11]      0.00094
  SetMemory                [12]      0.00000
  InitParameter            [13]      0.00005
VMCParaOpt                  [2]      4.02351
  VMCMakeSample             [3]      1.46436
    makeInitialSample      [30]      0.00858
    make candidate         [31]      0.03867
    hopping update         [32]      0.95590
      UpdateProjCnt        [60]      0.05897
```

(最適化実行では51行、[0] から SR のサブタイマーまで **(観測)**。PhysCal では `VMCPhysCal [2]` を使います)。`zvo_CalcTimerDiag.dat` は、さらに診断用の
スロット(ID は 966 まで。計測されないスロットは 0)を列挙します。Rust ではファイル名は**常に `zvo_...`** です。タイマーの書き出し関数はリテラルの接頭辞
`"zvo"` で呼び出されます(`run.rs`、`crates/mvmc-cli/src/lib.rs`)。一方 C は `CDataFileHead` を使います(`vmcclock.c:79`)。タイマーは包含的です。親セクションは、子セクションが計測されている間も動き続けます。

> **実装**
> - C: `OutputTimerParaOpt` — `extern/mVMC-1.4.0/src/mVMC/vmcclock.c:79`
> - C: `OutputTimerPhysCal` — `extern/mVMC-1.4.0/src/mVMC/vmcclock.c:140`
> - Rust: `TimerEnv::from_lookup` — `crates/mvmc-core/src/c_timer.rs:174`

## 9.6 グリーン関数: `zvo_cisajs_NNN.dat`, `zvo_cisajscktalt_NNN.dat`, `zvo_cisajscktaltex_NNN.dat`

PhysCal のサンプルごとに1度書き出され、ファイルはインデックスごとに再作成されます(`"w"`)。

- **`zvo_cisajs_NNN.dat`** — `OneBodyG` のエントリごとに1行: `i s j s' Re Im`。C の書式は `"%d %d %d %d % .18e  % .18e \n"` で、最後に空行が1行続きます。
  値は $\langle c^\dagger_{is}c_{js'}\rangle$ です。
- **`zvo_cisajscktalt_NNN.dat`** — `TwoBodyG` のエントリごとに1行: `i s j s' k t l t' Re Im`(`"%d ... % .18e % .18e\n"`)で、最後に空行が続きます。
  値は $\langle c^\dagger_{is}c_{js'}c^\dagger_{kt}c_{lt'}\rangle$ です。
- **`zvo_cisajscktaltex_NNN.dat`** — 各 `TwoBodyGEx` エントリについて順に `Re  Im ` を並べた**1行**(因数分解された積、[6.1](06-theory-observables-lanczos.md#61-グリーン関数))で、改行1つで終わります。

- **`zvo_NBodyG_NNN.dat`** は `NBodyG` の各項の次数と全演算子対を入力順に書き、その後に期待値の実部と虚部を出力します。`NBodyInterAll` の寄与は通常のエネルギー出力に含まれます。

例(チュートリアル実行、`NVMCSample = 3000`):

```text
0 0 0 0  4.156666666666666288e-01   0.000000000000000000e+00 
0 0 1 0  3.677613437662305418e-01   0.000000000000000000e+00 
0 0 0 0 0 0 0 0  4.156666666666666288e-01  0.000000000000000000e+00
0 0 0 0 0 1 0 1  1.019999999999999934e-01  0.000000000000000000e+00
```

個数がゼロの場合、そのファイルは作成されません(チュートリアルには `TwoBodyGEx` がないため、`zvo_cisajscktaltex_001.dat` もありません)。

> **実装**
> - C: `outputData` — `extern/mVMC-1.4.0/src/mVMC/vmcmain.c:642`
> - C: `InitFilePhysCal` — `extern/mVMC-1.4.0/src/mVMC/initfile.c:77`
> - Rust: `output_phys_data` — `crates/mvmc-core/src/io.rs:259`
> - 整合性: 行のテキスト、および `ex` ファイルの末尾の空行/1行レイアウトが再現されています(`io.rs:244-301`、コメント "C vmcmain.c:673-677 emits pairs in term order, newline after the loop")。

## 9.7 Lanczos ファイル

`NLanczosMode > 0, NLanczosStep=1, NLanczosEstimatorMode=0` の場合([6.2](06-theory-observables-lanczos.md#62-1ステップ-lanczos-波動関数)):

- **`zvo_ls_out_NNN.dat`** — 3つの数値 $E_{\rm LS},\ \sigma^2_{\rm LS}/E^2_{\rm LS},\ \alpha$。それぞれ書式 `"% .18e  "` で、**末尾の改行なし**です(C と同じ)。例: `-8.893351117533208949e+00   6.611265253057749952e-03   3.885060397405710741e-01`。
- **`zvo_ls_qqqq_NNN.dat`** — `QQQQ` の16個の実部(それぞれ `"% .18e  "`)と改行。
- `NLanczosMode = 2` では、**`zvo_ls_cisajs_NNN.dat`**(行 `i s j s' Re Im` の後に空行。実数モードでは虚部を `0.0` として書き出します)、**`zvo_ls_cisajscktalt_NNN.dat`**(8個のインデックス、`Re Im`、その後に空行)、
  **`zvo_ls_cisajscktaltex_NNN.dat`**(`Re Im` のペアの1行)が追加されます。`ex` ファイルは `TwoBodyGEx` が空でも作成されます(その場合は改行1つだけを含みます)。

> **実装**
> - C: `PhysCalLanczos_fcmp` — `extern/mVMC-1.4.0/src/mVMC/physcal_lanczos.c:149`
> - Rust: `output_phys_data` — `crates/mvmc-core/src/io.rs:259`
> - Rust: `lanczos_energy` — `crates/mvmc-core/src/lanczos.rs:75`
> - 整合性: デバッグ専用の C ファイル `zvo_ls_qcisajsq_NNN.dat` と `zvo_ls_qcisajscktaltq_NNN.dat`(`#ifdef _DEBUG`)は生成されません。$\alpha$ の決定に失敗した場合、C は何も書き出しませんが、Rust は `NaN` を書き出します([6.2](06-theory-observables-lanczos.md#62-1ステップ-lanczos-波動関数))。

## 9.8 Rust が書き出さない C のファイル

| C のファイル | 内容 | Rust |
|--------|---------|------|
| `zvo_time_NNN.dat` | ステップごとのサンプリング進捗、採択率、タイムスタンプ(`OutputTime`) | 書き出さない |
| `zvo_varbin_NNN.dat` | `zvo_var` のバイナリ版(`-b`) | `-b` で書き出す([8.1](08-running.md#バイナリ出力-b)) |
| 直接法ソルバーの `zvo_SRinfo.dat` | [9.4](#94-ソルバー情報-zvo_srinfodat) を参照 | 書き出さない |
| `zvo_ls_qcisajsq_*`, `zvo_ls_qcisajscktaltq_*` | `_DEBUG` ビルドのみ | 書き出さない |
| 最適化中の `zvo_out_NNN.dat`/`zvo_var_NNN.dat` | インデックス接尾辞 | `zvo_out.dat`/`zvo_var.dat` として書き出す |

## 9.9 後処理: `greenr2k` (グリーン関数のフーリエ変換)

C には Fortran ユーティリティ `tool/greenr2k.F90`(`bin/greenr2k` としてインストール)が付属します。このワークスペースには、同じコマンドライン・入力ファイル・出力ファイルを持つ純 Rust 版として、クレート `mvmc-greenr2k` のバイナリ `greenr2k` があります。

```bash
cargo run --release -p mvmc-greenr2k -- namelist.def geometry.dat   # または: greenr2k namelist.def geometry.dat
```

NameList のあるディレクトリで実行してください。すべての相対パスはカレントディレクトリを基準に解決します。相関関数を読み込み、結果を書き出すディレクトリは ModPara の `OutputDir` で指定します。以下では既定値の `output/` を使用します。`kpath.gp` は常にカレントディレクトリに出力します。引数が足りない場合は使い方を表示し、終了ステータス 2 で終了します。

入力:

- **NameList** — キーワード `OneBodyG`、`TwoBodyG`、`ModPara`、`CalcMod`(大文字小文字は区別しません。他のキーワードは読み飛ばします)。`CalcMod` がなければ mVMC のデータ(`calctype = 4`)として扱い、`CalcMod` ファイルがあればその `CalcType`(0 Lanczos、1 TPQ、2 FullDiag、3 LOBCG)で HPhi のモードを選びます。
- **ModPara** — `NSite`、`CDataFileHead`、`NDataIdxStart`、`NDataQtySmp`(mVMC)、`NumAve`、`Lanczos_max`、`ExpecInterval`、`Exct`(HPhi)。mVMC のデータファイルは `NNN = NDataIdxStart .. NDataIdxStart+NDataQtySmp-1` に対する `output/<CDataFileHead>_cisajs_NNN.dat` と `..._cisajscktalt_NNN.dat` で、[9.6](#96-グリーン関数-zvo_cisajs_nnndat-zvo_cisajscktalt_nnndat-zvo_cisajscktaltex_nnndat) のファイルそのものです(ファイル名、`%03d` のインデックス、行の形式は C と同一です)。
- **Geometry** — C の StdFace が出力する `geometry.dat`(格子ベクトル、度単位の境界位相、スーパーセル、サイトごとの `R orbital` 行)に、ユーザーが追記する k パス(`nnode nk_line`、続いて各ノードの `label k1 k2 k3`)と k グリッド `nk1 nk2 nk3` が続きます(`echo "..." >> geometry.dat`、[`format.rst`](../../../extern/mVMC-1.4.0/doc/ja/source/fourier/format.rst))。**Rust は `geometry.dat` を書き出しません**。Standard モードの入力展開は Rust CLI にはないため、C の StdFace(`mvmc_dry.out`/`vmc.out`)が作ったファイルを使うか、手で書いてください。

出力(Fortran の書式を、gfortran のリスト指向出力の空白も含めて正確に再現します):

| ファイル | 内容 |
|------|---------|
| `output/<head>_corr.dat`(mVMC、Lanczos)、`_corr_stepN.dat`(TPQ)、`_corr_eigenN.dat`(FullDiag/LOBCG) | 軌道対ごとに4行のヘッダー、続いて k 点ごとに `k-length` と、mVMC/TPQ では `NDataQtySmp`(TPQ では `NumAve`)個のサンプルについての up-up、down-down、密度、$S^zS^z$、$S^+S^-$、$\mathbf S\cdot\mathbf S$ 相関の実部・虚部の平均と標準誤差(`E15.5`)。HPhi のモードでは誤差なしの値 |
| `output/<head>_corr<tail>.frmsf` | `nk1 x nk2 x nk3` グリッド上の運動量分布の FermiSurfer ファイル(リスト指向の数値) |
| `kpath.gp` | k ノードの gnuplot `xtics` ラベル |
| 標準出力 | Fortran 版と同じ進行メッセージ |

各変位 $\mathbf R$ について、等価な最近接像の平均を取ります。1体の相関には、境界位相 $\phi$ を含む $e^{-i\mathbf k\cdot\mathbf R+i\phi}$ を使います。密度相関とスピン相関では各局所演算子の中で位相が打ち消し合うため、$e^{-i\mathbf k\cdot\mathbf R}$ を使い、変位に関する和を $N_R$ で割ります。mVMC の横スピン相関では、サイトの並び順にかかわらず $\mathbf R=0$ にオンサイト補正を加えます。

mVMC 1.5.0 では、ファイル名はキーワードと同じ行に記述します。パスには `/` を使えます。空白を含む名前は引用符で囲み、同じ引用符を名前に含める場合は2個続けて書きます。ファイル名の上限は引用符の処理後に256バイトです。必要なファイルやグリーン関数のインデックスが欠けていると、終了ステータスは非ゼロになります。FullDiag では `<OutputDir>/CHECK_Memory.dat` の先頭行に `MAX DIMENSION idim_max=N` と書き、$N$ に正の整数を指定してください。

RESPACK の計算ディレクトリで `respack2wan90 [seed]` を実行します。
ビルドには `cargo build -p mvmc-greenr2k --bin respack2wan90` を使います。
`seed` を省略すると `zvo` になります。`dir-wan/dat.h_mat_r`、
`dir-intW/dat.Wmat`、`dir-intJ/dat.Jmat` の行列を読み込み、Wannier90 の
順序で `<seed>_hr.dat`、`<seed>_ur.dat`、`<seed>_jr.dat` に出力します。
[mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/tool/respack2wan90.py)
と同様、並進ごとのブロックを空行で区切り、末尾に改行がなくても最後の
ブロックを読み込みます。各ブロックには全軌道対を一度ずつ含む正方行列が
必要です。また、`dir-wfn/dat.lattice` と `dir-wan/dat.wan-center` から
格子ベクトル（Å）と中心の分率座標を求め、`<seed>_geom.dat` に出力します。

次の二つのシェルスクリプトは `extern/mVMC-1.4.0/tool/` にあります。

| ツール | 判断 |
|------|----------|
| `wout2geom.sh` | Wannier90 の `.wout` ファイルから `geometry.dat` の格子部分への変換を行うシェル/`bc` スクリプト(Wannier90 モード)。移植しない: mVMC の出力を読まず、結果は C StdFace と `greenr2k` の入力になります。`wout2geom.sh seed.wout > geometry.dat` のように使います。 |
| `gen_frmsf.sh` | 運動量分布の表から FermiSurfer ファイルを切り出す `awk` スクリプト。移植しない: テキストの列を処理するだけで(現在の `greenr2k` の出力とは列の並びが異なる前提です)、`greenr2k` 自身がすでに `.frmsf` を出力します。 |

> - [mVMC 1.5.0, `greenr2k.F90`](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/tool/greenr2k.F90#L211-L955)
> - Rust: `run` — `crates/mvmc-greenr2k/src/lib.rs:1335`
> - Rust: `fourier_cor` — `crates/mvmc-greenr2k/src/lib.rs:992`
> - Rust: `list_real` — `crates/mvmc-greenr2k/src/fortran_fmt.rs:142`
> - 整合性: コンパイルした Fortran ツールから作成したフィクスチャ(`tests/fixtures/greenr2k/PROVENANCE.md`)。テキストのレイアウトは完全一致、数値は出力桁の1単位と `1e-13` の下限の範囲内です([NUMERICAL_COMPARISONS.md](../../NUMERICAL_COMPARISONS.md))。

## 9.10 高速化バックエンド用ツールのファイル

SR は tenferro で実行し([第 12 章](12-accelerated-backends.md)、#775)、C と**同じファイル集合を同じ形式で**書き出します。SR に依存する値の下位の桁だけが異なりえます([12.4](12-accelerated-backends.md#124-バックエンドの選択))。GPU のゲートとベンチマークは独自のレポートを書き、`mvmc` がそれらを読み戻すことはありません(削除された従来の GPU 経路の日付付き `benchmark/*/results/` ディレクトリは履歴の記録です)。

| ファイル | 書き出すもの | 内容 |
|------|-----------|---------|
| `gpu/mvmc-gpu-cuda/results/cuda-gate.log` | `scripts/run_cuda_gate.sh`(パスは `MVMC_RS_CUDA_GATE_OUT` で変更可能)。このディレクトリはバージョン管理の対象外 | 常駐 GPU Opt/PhysCal とインターバルのテストのログ |
| 指定した出力ディレクトリの `report.md`、`timings.json` とメタデータ | `scripts/benchmark_gpu.sh` | 常駐 Rust Opt/PhysCal と Julia GPU の時間([12.3](12-accelerated-backends.md#エンドツーエンドの-gpu-ベンチマーク)) |

## 1.5.0 の Lanczos 診断

`NLanczosStep=2, NLanczosEstimatorMode=0` では `zvo_ls2_moment_NNN.dat` にモーメント、`zvo_ls2_out_NNN.dat` に一般化固有値問題の結果を書きます。電子系では `NExUpdatePath=0` とスピンを保存する移動項、純スピン系では `NExUpdatePath=2` と単一の射影成分での交換項に対応します。BackFlow、一般軌道、RBM、再重み付け、PairHop、InterAll、多体項との併用はできません。

`DLanczosGuideEps>0` の場合は `zvo_nzguide_NNN.dat` に下限の適用回数と重みの統計を記録します。BackFlow、RBM、再重み付けとの併用はできません。

## 大正準集団

出力先の `zvo_gc.dat` に粒子数の平均、二乗平均、分散を順に出力します。PhysCal の `zvo_anomalousg_NNN.dat` は指定した 5 個の整数と相関の実部・虚部を記録します。

### 安定化推定の出力

安定化 Lanczos では通常のエネルギー、パラメータ、グリーン関数の各ファイルを出力しません。
`zvo_pl_out_NNN.dat` の先頭 2 行に系列数・標本数・ブロック数と列名を記録します。
続く 1 行にエネルギーと標準誤差、分散と標準誤差、エネルギーと分散の虚部、
積分自己相関時間、有効標本数、採用したランク、条件数、一般化固有値問題の相対残差を出力します。
独立演算子を指定すると、物理ハミルトニアンの適用項数が末尾に加わります。
粒子数可変では `zvo_gc_pl_number_NNN.dat` に係数、粒子数の統計量、ブロック別集計、ヒストグラムも出力します。
