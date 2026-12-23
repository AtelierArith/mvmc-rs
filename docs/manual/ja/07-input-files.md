# 7. 入力ファイル

[目次](README.md) · 前へ: [6. 理論V: 物理量とLanczos法による補正](06-theory-observables-lanczos.md) · 次へ: [8. 実行](08-running.md)

`mvmc` は、C プログラムとまったく同じように **Expert モード**の入力を読み込みます。1 つのリストファイル(`namelist.def`)が定義ファイルの集合を指名し、各ファイルは固定のキーワードで導入されます。各ファイル形式の基準となる記述は C マニュアル
[`extern/mVMC-1.4.0/doc/en/source/expert.rst`](../../../extern/mVMC-1.4.0/doc/en/source/expert.rst)
(日本語版: `doc/ja`)です。この章では構造を要約し、Rust 実装が異なる点を記録し、サポート/拒否の一覧を示します。この一覧は `crates/mvmc-core/src/validation.rs` から直接取ったものです。

C パッケージの Standard モードのフロントエンド(`vmcdry`/StdFace、`-s` オプション)は、[7.6](#76-standard-モードstdface)に挙げた格子について `mvmc -s` / `mvmc --dry-run` として利用できます。それ以外では Expert モードのファイルは C のツールで生成するか、`benchmark/hubbard_chain/inputs/` および `tests/fixtures/` にコミットされている例を使ってください([チュートリアル](10-tutorial.md)を参照)。

## 7.1 `namelist.def`

コメントでない各行は `Keyword filename` の形式です。キーワードは任意の順序で現れてよく、`#` で始まる行はスキップされ、キーワードの照合は ASCII の大文字小文字を区別しません(`CheckWords`)。
Rust は C 1.4.0 のキーワード一覧 `cKWListOfFileNameList` (`extern/mVMC-1.4.0/src/mVMC/include/readdef.h:33`) に 1.5.0 の `InUpdateWeight`、`NBodyG` と `NBodyInterAll` を加えています。

```text
ModPara LocSpin Trans CoulombIntra CoulombInter Hund PairHop Exchange Gutzwiller Jastrow SpinJastrow DH2 DH4
{Charge,Spin,General}RBM_{HiddenLayer,PhysLayer,PhysHidden}   (9 keywords)
Orbital OrbitalAntiParallel OrbitalParallel OrbitalGeneral TransSym
InGutzwiller InJastrow InSpinJastrow InDH2 InDH4  In{Charge,Spin,General}RBM_{HiddenLayer,PhysLayer,PhysHidden}
InOrbital InOrbitalAntiParallel InOrbitalParallel InOrbitalGeneral
OneBodyG TwoBodyG TwoBodyGEx NBodyG InterAll NBodyInterAll OptTrans InOptTrans BF BFRange InUpdateWeight
```

Rust のパーサ(`C_NAMELIST_KEYWORDS`, `crates/mvmc-expert-parsers/src/lib.rs:320`)は同じテーブルを同じ順序で使います。さらに、エイリアス `DoublonHolon2Site`, `DoublonHolon4Site`(`DH2`, `DH4` に対応)および `QPTrans`(`TransSym` に対応)を受け付けます。これらは Rust/Julia の拡張であり、C の綴りではありません。

例(`benchmark/hubbard_chain/inputs/hubbard_chain_L16/namelist.def`):

```text
ModPara  modpara.def
LocSpin  locspn.def
Trans    trans.def
CoulombIntra  coulombintra.def
OneBodyG greenone.def
TwoBodyG greentwo.def
Gutzwiller gutzwilleridx.def
Jastrow  jastrowidx.def
Orbital  orbitalidx.def
TransSym qptransidx.def
```

## 7.2 `modpara.def`

各行は `Key value` の形式です(Rust パーサではオプションとして `Key = value` も受け付けます。`-` で始まる行は装飾です)。パーサは `parse_modpara_content`
(`crates/mvmc-expert-parsers/src/parsers/modpara.rs:20`)で、キーのテーブルは `apply_param`
(`modpara.rs:45`)にあります。C のリーダは `GetInfoFromModPara` (`readdef.c:2145`)です。

**デフォルト値。** 指定されていないキーは以下の値を取ります。C の値は
`SetDefaultValuesModPara` (`readdef.c:2064`)に由来し、いくつかのキーで **C マニュアルの記述と異なります**
(マニュアル: `NSPGaussLeg` 8、`NVMCSample` 1000。コード: 1 と 10)。基準となるのはコードです。Rust の値は
`impl Default for ModParaParameters` (`crates/mvmc-expert-parsers/src/types.rs:233`)であり、Julia のパーサに従っているため **C とは異なります**。重要なキーはすべて明示的に指定してください。

| キー | 意味 | C のデフォルト | Rust のデフォルト |
|-----|---------|-----------|--------------|
| `CDataFileHead`, `CParaFileHead` | データ(`zvo`)/パラメータ(`zqp`)出力ファイルの接頭辞 | –(必須の行) | `zvo`, `zqp` |
| `OutputDir` | namelist を基準とする出力先。絶対パスも可。空白は不可。各ファイル接頭辞と区切りの `/` を含めて 191 バイト以内。`--out-dir` を優先 | `output` | `output` |
| `NVMCCalMode` | 0: 最適化、1: 物理量(CLI では `--physcal` と一致している必要があります。[8.1](08-running.md#計算の選択)) | 0 | 0 |
| `NLanczosMode` | 0 なし、1 エネルギー、2 エネルギー + グリーン関数(PhysCal のみ) | 0 | 0 |
| `NLanczosStep` | 1 は従来の 1 段、2 は電子系または純スピン系の 2 段法。2 は PhysCal の `NLanczosMode=1` 専用 | 1 | 1 |
| `NLanczosEstimatorMode` | 0 通常、1 安定化推定（PhysCal モード 1 のエネルギーと分散） | 0 | 0 |
| `DLanczosGuideEps` | 正の値で節近傍のガイド分布を指定。実数の通常軌道、1 段、モード 1 のみ | 0 | 0 |
| `NDataIdxStart`, `NDataQtySmp` | 出力ファイルの番号付け。PhysCal のサンプル数 | 0, 1 | 0, 1 |
| `Nsite` | サイト数 | 16 | 16 |
| `Nelectron` または `Ne` | 電子対の数。1 以上が必要です。 | 8 | 8 |
| `Ncond` | 伝導電子数。指定時は `NLocalSpin + Ncond` が偶数で、その半分が `Ne` になります。上限は `2*(Nsite-NLocalSpin)` です。 | -1 | -1 |
| `2Sz` | $2S_z$。-1 は「固定しない」を意味します(一般軌道が必要) | -1 | -1 |
| `NSPGaussLeg`, `NSPStot` | スピン射影のメッシュと $S$ | 1, 0 | 1, 0 |
| `NMPTrans` | $\lvert N_{\rm MP}\rvert$ 個の並進。負の値 = 反周期的。**ゼロ以外でなければなりません**(1 = なし) | 0 | 0 |
| `NSROptItrStep`, `NSROptItrSmp` | SR のステップ数と最終平均化ウィンドウ | 1000, step/10 | 1000, 1000 |
| `DSROptRedCut`, `DSROptStaDel`, `DSROptStepDt` | SR のカットオフ、対角シフト、時間ステップ | 0.001, 0.02, 0.02 | 1e-6, 0.0, 0.01 |
| `NSRCG`, `DSROptCGTol`, `NSROptCGMaxIter` | CG の切り替え、許容誤差、最大反復回数 | 0, 1e-10, 0 | 0, 1e-10, 0 |
| `NStore` | サンプルごとの $O$ を保存する(0/1) | 1 | 1 |
| `NVMCWarmUp`, `NVMCInterval`, `NVMCSample` | バーンイン、間隔、サンプル数 | 10, 1, 10 | 1000, 1, 10000 |
| `NExUpdatePath` | 0 ホッピング、1 ホッピング+交換、2 交換(スピン)、3 近藤、4/5 t-J、6 ダブロンのみ | 0 | 1 |
| `RndSeed` | SFMT のシード。ランク/グループ $g$ のシードは `RndSeed + g`。負の値 = 時計 | 11272 | 11272 |
| `NSplitSize` | MPI グループの幅([8.4](08-running.md#84-mpiとグループ実行)) | 1 | 1 |
| `Nneuron`, `NneuronCharge`, `NneuronSpin`, `NneuronGeneral`, `NBlockSize_RBMRatio` | RBM の隠れニューロンとブロックサイズ | 0, 0, 0, 0, 200 | 0, 0, 0, 0, 200 |
| `useDiagScale`、`RescaleSmat`、`NSRCGFallback`、`NSRCGAbortOnFail` | mVMC 1.4.0 の SR-CG スイッチ([5.4](05-theory-sr.md#54-共役勾配法ソルバーnsrcg--1)) | 0, 0, 0, 1 | 同じ。`NSRCG 2` は DiagScale CG |
| `reweight` | サンプルの再重み付け | 0 | `1` は測定時とサンプリング時の確率の比を使用 |

`NOrbitalIdx` は `modpara.def` のキーではありません。軌道パラメータの個数は軌道ファイルから導出されます。
`NSROptFixSmp`、`NFileFlushInterval`、`ComplexType`、`NOneBodyG` などは ModPara のキーではなく、指定すると拒否されます。

## 7.3 定義ファイル

大半の定義ファイルは同じ骨格を持ちます。2 行目に個数(`NTransfer 64`)を持つ 5 行のヘッダ、オプションの型の行(`ComplexType 0`)、そして行のテーブルです。C マニュアルでの形式は次のとおりです。

| キーワード | 行の形式 | Cマニュアル |
|---------|-----------|----------|
| `LocSpin` | `site flag`(flag 1 = 局在スピン、0 = 遍歴) | `expert.rst:637` |
| `Trans` | `i σ_i j σ_j Re(t) Im(t)` ($-t\,c^\dagger_{i\sigma_i}c_{j\sigma_j}$) | `expert.rst:721` |
| `InterAll` | `i σ_i j σ_j k σ_k l σ_l Re(I) Im(I)` | `expert.rst:837` |
| `CoulombIntra` | `i U_i` | `expert.rst:960` |
| `CoulombInter`, `Hund`, `Exchange` | `i j value` | `expert.rst:1039`, `1118`, `1278` |
| `PairHop` | `i j value`($(i,j)$ と $(j,i)$ に展開されます) | `expert.rst:1197` |
| `Gutzwiller` | $N_s$ 行の `site idx`、続いて $N_G$ 行の `idx optflag` | `expert.rst:1360` |
| `Jastrow` | サイト対の行 `i j idx`、続いて `idx optflag` | `expert.rst:1486` |
| `SpinJastrow` | Jastrow と同じサイト対・フラグ形式。`NSpinJastrowIdx` と `ComplexType 0` を指定 | C 1.5.0 |
| `DH2`, `DH4` | パートナーサイトのテーブルと `idx optflag` | `expert.rst:1608`, `1744` |
| `*RBM_*` | インデックステーブルと `idx optflag` | `expert.rst:1885-2285` |
| `Orbital`/`OrbitalAntiParallel` | $N_s^2$ 行の `i j idx`(符号の規約はマニュアルを参照)、続いて `idx optflag` | `expert.rst:2285` |
| `OrbitalParallel`, `OrbitalGeneral` | スピン分解版。`NMPTrans < 0` での `OrbitalGeneral` は上三角の全ペアに `i spin_i j spin_j idx sign` (符号は ±1) を 1 行ずつ指定し、その後に各添字について `idx optflag` (0 または 1) を 1 行ずつ指定 | `expert.rst:2420`, `2557` |
| `TransSym` | `NQPTrans` 行の `idx Re(weight) Im(weight)`、続いて `idx site mapped_site sign` の行 | `expert.rst:2705` |
| `OneBodyG` | `i σ j σ'` | `expert.rst:2921` |
| `TwoBodyG` | `i σ j σ' k τ l τ'` | `expert.rst:3019` |
| `TwoBodyGEx` | 1 体エントリの対を特定する行(C: `GetInfoTwoBodyGEx`) | Cマニュアルには記述なし |
| `OptTrans`, `InOptTrans` | 最適化される並進の重みと初期値 | Cマニュアルには記述なし |

注記:

- スピンインデックスは 0(アップ)と 1(ダウン)です。サイトインデックスは 0 から始まります。`idx optflag` テーブルのパラメータインデックスは 0 から始まり、$0\ldots N-1$ をカバーしていなければなりません。
- C 1.5.0 では `Trans` の各行に 6 項目、`InterAll` の各行に 10 項目が必要です。係数は実部と虚部の両方を指定し、実数の場合も虚部に `0` と書きます。
  ヘッダーの件数が 0 の場合も含め、データ行数は宣言した件数と一致させてください。空行やコメントだけの行はエラーになります。
- `Trans`, `Hund`, `Exchange`, `CoulombInter`, `CoulombIntra`, `PairHop` は、`crates/mvmc-expert-parsers/src/parsers/`(`coulomb.rs`, `hund.rs`, `exchange.rs`, `pairhop.rs`, `trans.rs`)の型付きローダでパースされます。C のリーダは `GetTransferInfo` (`readdef.c:2304`)、`ReadPairHopValue` (`readdef.c:2369`)、`ReadPairDValue`
  (`readdef.c:2394`)、`GetInfoInterAll` (`readdef.c:2834`)です。`load_hamiltonian_definition` API
  (`crates/mvmc-expert-parsers/src/definition.rs`)は、これらの族のひとつを `ExpertModeData` に読み込みます。
- インデックスファイルの `ComplexType` 行は、そのブロックのパラメータが実数(0)か複素数(1)かを選択し、それにより実数/複素数の実行モードも決まります([3.3](03-theory-wavefunction.md#33-実数モードと複素数モード))。
- パラメータの最適化フラグ(`optflag`)は、1 で最適化、0 で固定です。初期値が与えられていない固定パラメータは 0 に設定され、乱数を消費しません([3.7](03-theory-wavefunction.md#37-初期値と同期))。

### 可変次数の相関関数と相互作用（C 1.5.0）

`NBodyG` と `NBodyInterAll` は CPU 版の通常軌道と一般軌道で使えます。5 行のヘッダの 2 行目に `NNBodyG` または `NNBodyInterAll` と項数を記します。空行と `#` で始まるコメント行を除き、1 行に 1 項を書きます。

各項は正の次数 `N` に続けて、生成・消滅演算子の対 `i s j s` を積の順に `N` 組書きます。一般軌道では各対のスピンを別々に指定できます。通常軌道では各対でスピンを保存します。例えば `3 0 0 0 0 1 1 1 1 2 0 2 0` は 3 サイトの密度の積です。`NBodyInterAll` ではさらに係数の実部と虚部をこの順に付けます。`NBodyInterAll` と BackFlow 使用時の `NBodyG` には複素変分パラメータと `NLanczosMode=0` が必要です。

### t-J とダブロンのみの更新（CPU）

`NExUpdatePath=4` では二重占有を禁止し、空きサイトへ電子を移します（`0 < Ncond < Nsite`）。`5` は交換も許すため、`Ncond=Nsite` でも使えます。一般軌道で `2Sz=-1` の場合は伝導電子のスピン反転も提案します。`6` では上下の電子が対で移動します。通常軌道を使い、電子対数は `0 < Ne < Nsite` に設定してください。

いずれも `NLocalSpin=0` とし、RBM と BackFlow は無効にします。通常軌道では 1 段 Lanczos も使えます。交換やペアホッピングでは、2 回の移動が完了した時点で占有条件を判定します。

### 局在スピンの更新比率（C 1.5.0）

`NExUpdatePath=2` では namelist に `InUpdateWeight updateweight.def` を指定できます。
5 行のヘッダーの 2 行目に `NUpdateWeight 3`、6 行目以降に次のように記します。

```text
Exchange 2
LocalSpinFlip 1
PairSpinFlip 1
```

この例の選択確率は順に 1/2、1/4、1/4 です。省略した行は重み 0 となり、行数の指定も減らします。
反転には `OrbitalGeneral` と `2Sz=-1` が必要です。2 スピン同時反転にはさらに
全サイトが局在スピンで `Nsite>=2`、`Ncond=0` が必要です。異なる向きの対は棄却します。
指定時は時間ログに `acc_psf` と `n_psf` が加わります。

CPU・CUDA ともに、`LocalSpinFlip` の重みを正にする場合は `LocSpin=1` のサイトが少なくとも 1 つ必要です。一般軌道で更新比率を省略する場合も、パス 3 と `2Sz=-1` のパス 2 には同じ条件が適用されます。パス 2 で交換のみを行う場合は `NUpdateWeight 1` とし、`Exchange 1` のみを指定してください。

### BackFlow の指定（C 1.5.0）

通常軌道と一般軌道の実数・複素数 CPU 計算で、`namelist.def` に次の 2 行を追加します。

```text
BF bf.def
BFRange rangebf.def
```

`NLocalSpin=0`、`NSPGaussLeg=1`、`NExUpdatePath=0` または `1` を使います。RBM を無効にしてください。通常軌道では OptTrans も無効にします。`BFRange` では各サイトに自分自身と相互に結ばれた近傍を指定します。反周期境界（`NMPTrans < 0`）では第 4 列に境界位相（+1 または −1）が必要です。

一般軌道では `NExUpdatePath=0` と `reweight=0` が必要です。対角項と移動項のみの PhysCal で第 1 段 Lanczos が使えます。`NLanczosMode=0` なら OptTrans を 1 成分指定できます。スピンを変える演算子には `2Sz=-1` を指定します。

通常軌道の最適化と通常の PhysCal では `NLanczosMode=0` を使います。PhysCal（`NVMCCalMode=1`）では、ハミルトニアンが対角項とスピンを保存する `Trans` のみで構成される場合に `NLanczosMode=1` も選べます。この場合は `PairHop`、`Exchange`、`InterAll`、`NBodyInterAll`、`NBodyG` を指定しないでください。

両ファイルとも冒頭に 5 行のヘッダを 2 回並べます。`BF` は `NBackFlowIdx 1` で、`BFCompact 1` と全結合対を列挙する形式の両方を受け付けます。初期値は先頭の η が 1、残りは 0 で、乱数は消費しません。η の虚部は常に固定です。定義例と制限は [BackFlow](../../BACKFLOW.md) を参照してください。

## 7.4 初期パラメータ値

初期値は 3 つの供給源から、この順序で適用されます(C: `InitParameter`, `ReadInitParameter`, `ReadInputParameters`。
Rust: `crates/mvmc-core/src/run.rs:2089` に記された "init → initial.def → In\*.def → sync" の順序)。

1. 最適化される RBM および Slater パラメータの**ランダム初期化**([3.7](03-theory-wavefunction.md#37-初期値と同期))。
2. `zqp_opt.dat` の形式の**初期パラメータファイル**(6 個の浮動小数点数のヘッダと、パラメータあたり 3 個の浮動小数点数。最後の完全なレコードが優先されます)。C はこれをドライバの 2 番目の位置引数として渡します
   (`vmcmain.c`, `ReadInitParameter`, `parameter.c:95`)。Rust は `read_initial_def`
   (`crates/mvmc-core/src/initial_params.rs:78`)と CLI オプション `--initial-def auto|none|PATH`
   で読み込みます(`auto` は隣接する `initial.def` があれば読み込みます)。各レコードの浮動小数点数の個数は
   $6+3\,(N_{\rm proj}+N_{\rm RBM}+N_{\rm BF}+N_{\rm Slater}+N_{\rm OptTrans})$ と一致しなければなりません(`load_para_triples`)。
3. **`In*` ファイル**(`InGutzwiller`, `InJastrow`, `InSpinJastrow`, `InDH2`, `InDH4`, `In*RBM_*`, `InOrbital*`, `InOptTrans`): ヘッダと
   行 `idx Re Im` — 実行によって書き出されるブロックごとのファイル `zqp_*_opt.dat`
   ([9.3](09-output-files.md#93-最適化されたパラメータ))と同じ形式なので、実行の出力をそのまま入力に戻すことができます。

レコードの途中で改行できます。次のレコードは新しい行から始めます。
全レコードのパラメータの実部と虚部には有限値を指定してください。
`Gutzwiller`、`Jastrow`、`SpinJastrow` には `ComplexType 0` を指定し、初期値の虚部はゼロにします。
`In*` のヘッダの個数は対応する定義と一致させます。`InGutzwiller`、`InJastrow`、`InSpinJastrow` は各添字を 1 回ずつ指定します。

固定パラメータの PhysCal 実行では、`--physcal` に与えられたパラメータファイルが `read_opt_para_file`
(`crates/mvmc-core/src/initial_params.rs:102`)で読み込まれます。

## 7.5 サポートされる入力と拒否される入力

以下のチェックは `crates/mvmc-core/src/validation.rs`にあります。これらは初期化や出力より前に実行され、拒否された入力は `error: ...` とゼロ以外の終了ステータスで終了します。

### ネームリストのキーワード(`validate_namelist_sections`, `crates/mvmc-core/src/validation.rs`)

| キーワード | パラメータ最適化 | PhysCal |
|----------|-----------------------|---------|
| `ModPara`, `LocSpin`, `Trans`, `CoulombIntra`, `CoulombInter`, `Hund`, `Exchange`, `Gutzwiller`, `Jastrow`, `Orbital`, `OrbitalAntiParallel`, `OrbitalParallel`, `OrbitalGeneral`, `OneBodyG`, `TwoBodyG`, `TransSym` (alias `QPTrans`) | 受理 | 受理 |
| `PairHop`, `InterAll`, `DH2` (`DoublonHolon2Site`), `DH4` (`DoublonHolon4Site`), `OptTrans`, `InOptTrans`, all `{Charge,Spin,General}RBM_*`, `In{Gutzwiller,Jastrow,Orbital,OrbitalAntiParallel,OrbitalParallel,OrbitalGeneral,DH2,DH4}` (and aliases `InDoublonHolon*`), `In{Charge,Spin,General}RBM_*` | 受理 | 受理 |
| `TwoBodyGEx` | 検証後は使用しない | `NLanczosEstimatorMode=0` のときに測定 |
| [`SpinJastrow`, `InSpinJastrow`](#spinjastrow) | CPU と常駐 CUDA で粒子数固定の最適化と大正準集団の直接 SR に対応 | CPU と常駐 CUDA で粒子数固定・大正準集団の両方に対応 |
| その他の `In…` キーワード | 拒否("unsupported namelist section") | 拒否 |
| `NBodyG` | 受理、測定なし | 通常・一般軌道で測定 |
| `NBodyInterAll` | 通常・一般軌道でエネルギーに加算 | 同左 |
| `BF` と `BFRange` | CPU 版の通常軌道と一般軌道で両方指定 | 同左 |
| 未知のキーワード | 拒否 | 拒否 |

最適化と PhysCal は共通のネームリスト検証を使います。PhysCal の拒否テストは `crates/mvmc-cli/tests/issue366_physcal_admission.rs` を参照してください。

`NLanczosEstimatorMode=1` の場合、最適化と PhysCal はどちらも、`NLanczosMode=0` でも
`TwoBodyGEx` のデータが 1 行以上ある入力を拒否します。データが 0 行の定義は受理します。
因数分解したグリーン関数を測定するには、`NLanczosEstimatorMode=0` を指定するか、このキーを省略してください。
CPU 版と CUDA 版はともに C mVMC 1.5.0 の `readdef.c` 1456–1462 行目の判定に従います（#1175）。

### SpinJastrow

[C 1.5.0 の入力例](../../../tests/fixtures/spinjastrow_820/README.md)では、
サイト磁化 $m_i=n_{i\uparrow}-n_{i\downarrow}$ を使い、
$\exp(\sum_{i<j} v^s_{ij} m_i m_j)$ を波動関数に掛けます（`projection.c` 94–106 行目）。
[定義ファイル](../../../tests/fixtures/spinjastrow_820/spinjastrow.def)では `NSpinJastrowIdx` に係数の個数を指定し、
異なるサイトの各対を両方向とも同じ添字で記入します。指数の和では各対を 1 回だけ数えます。
軌道が複素数でも係数は実数（`ComplexType 0`）です。再開ファイルでは
Jastrow の直後、DH2・DH4 の前に置きます。再開ファイルと `InSpinJastrow` のどちらでも虚部はゼロにします。

- **粒子数固定**の場合、CPU と常駐 CUDA は、実数・複素数の通常軌道と一般軌道で最適化と PhysCal に対応します。
  ただし、区間サンプリング用の低水準関数 [`projection_tables`](../../../crates/mvmc-core/src/sampling/projection.rs) が扱うのは Gutzwiller と Jastrow だけです。
- **[大正準集団の計算](#大正準集団の計算-150)** では、CPU と常駐 CUDA のどちらも、
  サンプリング、直接 SR（`NSRCG=0`）の微分、PhysCal の測定にこの因子を含めます。
  一般軌道でも反平行軌道でも `NSPGaussLeg=1` を指定してください。
  全スピン射影を有効にすると、係数がすべてゼロでも SpinJastrow の定義は拒否されます
  （C 1.5.0 の `readdef.c` 1337–1356 行目）。[安定化 Lanczos](#安定化-lanczos) の第 1 段を使う PhysCal にも同じ制約があります。

### ModPara の値(`validate_supported_modpara`, `validate_sr_controls`。両方のエントリポイント)

| 条件 | 結果 |
|-----------|--------|
| `NMPTrans == 0` | 拒否(「並進射影なし」には 1 を使います。C の規約) |
| `NSplitSize < 1` | 拒否 |
| `NLanczosMode` が 0..2 にない | 拒否 |
| `NSRCG` が 0、1、2 以外 | C 1.5.0 と Rust は `NStore` の値を問わず拒否 |
| `NSRCG 1` なしの `RescaleSmat 1` | C 1.4.0 のエラーで拒否 |
| 負の `DSROptStepDt` での SR-CG | C 1.4.0 のエラーで拒否(CG に対角化モードはない) |
| `reweight 1` | CPU・CUDA の通常軌道、一般軌道、GC で対応。BackFlow は通常軌道に限定 |

### パラメータ最適化(`validate_para_opt`, `crates/mvmc-core/src/validation.rs:108-241`)

| 条件 | 結果 |
|-----------|--------|
| `NLanczosMode > 0` | 拒否("use PhysCal") |
| `NVMCCalMode != 0` | 最適化のエントリポイントでは拒否("cannot run parameter optimization; use fixed-parameter PhysCal")。`NVMCCalMode 1` で PhysCal を選択します。パラメータファイルは省略できます([8.1](08-running.md#計算の選択)) |
| 通常軌道(一般軌道でない)で `2Sz != 0`(ModPara に `2Sz` がないときの既定値 -1 を含む)、または一般軌道で -1 以外の奇数の `2Sz`(C `readdef.c:691-699`) | 拒否(PhysCal でも) |
| `InterAll` のサイトが $0\ldots N_s-1$ の範囲外、スピンが {0,1} にない、または(通常軌道または固定 `2Sz`)でスピンを変えるペア($\sigma_1\ne\sigma_2$ または $\sigma_3\ne\sigma_4$)がある | 拒否 |
| `NSite`, `NElec`, `NVMCWarmUp`, `NSROptItrStep` が負。`NVMCSample` または `NVMCInterval` が $\le0$ | 拒否 |
| 不完全な Expert 入力(`input_errors` が空でない) | 拒否(PhysCal でも) |

### 物理量(`validate_phys_cal`, `crates/mvmc-core/src/validation.rs:244-291`)

| 条件 | 結果 |
|-----------|--------|
| 一般(FSZ)軌道での `NLanczosMode > 0` | モード 1 の第 1 段のみ。更新経路 0、対角項・移動項のみ。OptTrans、RBM、再重み付け不可 |
| スピンを変える `Trans` 行がある場合の `NLanczosMode > 0` | 一般軌道が必要 |
| `TwoBodyGEx` がなく `OneBodyG` のエントリが重複している場合の `NLanczosMode = 2` | 拒否 |

### グループ実行(`validate_sr_controls`, `crates/mvmc-core/src/validation.rs:9-22`。`NSplitSize > 1` のとき適用)

| 条件 | 結果 |
|-----------|--------|
| `NSRCG != 0` の最適化または PhysCal | C 1.5.0 と Rust は拒否 |
| 一般(FSZ)軌道での PhysCal/最適化(任意の `NQPFull`) | 受理(C が定義。#349 でネイティブ C の 2/4 ランクと照合) |
| `NLanczosMode > 0` の PhysCal | 受理(C が定義) |
| `NQPOptTrans > 1` / `OptTrans` | 受理(C が定義) |
| `NSplitSize > 1` だがリデューサがグループ通信子でない(`validate_reducer_rank`, `crates/mvmc-core/src/validation.rs:47-66`) | 拒否("requires an MPI group communicator") |

### コマンドラインレベル(`crates/mvmc-core/src/run.rs`, `crates/mvmc-cli/src/lib.rs`)

| 条件 | 結果 |
|-----------|--------|
| `NVMCCalMode = 0` での `--physcal`、または 0/1 以外の `NVMCCalMode` | パース直後、初期化や出力より前に `select_calculation` (`crates/mvmc-cli/src/lib.rs:1094`)で拒否 |
| `--nsteps <= 0` で PhysCal でない(`NSROptItrStep = 0` も含む) | 拒否("nothing to run") |
| ウィンドウ `nsmp > nsteps` | 拒否(`validate_optimization_window`, `run.rs:1638`) |
| シリアルの `--physcal` 実行でない `--physcal-trace` | 拒否 |

### C プログラムの動作のうち Rust が提供しないもの

BackFlow と `NLanczosMode=2` の組み合わせには未対応です。常駐 CUDA は
[CPU と CUDA の対応表](../../BACKFLOW.md#cpu-and-resident-cuda-coverage)
に示す条件で、通常の BackFlow 最適化と PhysCal に対応します。

複素一般軌道 (FSZ) と RBM の併用は Rust 独自の拡張です。C mVMC 1.5.0 ではこの組み合わせを拒否します。CPU 版 CLI は実行ごとに一度警告を出し、FSZ でも RBM の重みを計算に含めます。

[CPU 制限の調査](../../reference/c-to-julia/verification/issue-577-cpu-restrictions.md)には旧契約を記録しています。

## 7.6 Standard モード(StdFace)

`mvmc -s <stan.in>` は C の `-s` オプションの移植です。Standard モードのキーワードファイルを純 Rust の
`mvmc-stdface` クレート(`extern/mVMC-1.4.0/src/StdFace/src` の mVMC ソルバー分岐のみの移植)が読み、Expert
ファイル(`modpara.def`、`namelist.def`、`locspn.def`、`trans.def`、相互作用ファイル、`gutzwilleridx.def`、
`jastrowidx.def`、`orbitalidx*.def`、`qptransidx.def`、`greenone.def`、`greentwo.def`、`geometry.dat`、
`lattice.gp`)を `--out-dir`(既定は C と同じくカレントディレクトリ)に書き出し、生成された `namelist.def`
を実行します。`mvmc --dry-run <stan.in>` はファイル生成のみを行います(C の `vmcdry.out`)。C が標準出力に出す
テキストを再現し、未知のキーワードなどのエラーは C と同様にステータス 255(`StdFace_exit(-1)`)で終了します。

生成ファイルとコンソール出力は、チェックイン済みフィクスチャ(`tests/fixtures/stdface/`、来歴は
`tests/fixtures/stdface/PROVENANCE.md`)に対して C プログラムとバイト単位で一致します(下記の修正した C の不具合を除く)(`-0.000000000000000`
のような負のゼロの符号も含みます)。キーワードの解釈は C に従う(255 バイト単位の `fgets`、`TrimSpaceQuote`、
`=` での `strtok`、数値の `sscanf`、重複検出)ため、たとえば `2S`、`method`、`CDataFileHead` は StdFace の
mVMC ビルドが知らないキーワードとして拒否されます。

| 格子(`lattice =`) | 状態 |
|---------------------|------|
| `chain` | 対応 |
| `ladder` | 対応(下記の C の不具合を参照) |
| `tetragonal`/`square`、`triangular`、`honeycomb`、`kagome` | 対応 |
| orthorhombic/cubic、face-centered orthorhombic/cubic(fcc)、pyrochlore | 対応、C の不具合を修正([7.6.1](#761-3-次元格子)) |
| `wannier90` | 対応(Hubbard 模型とスピン模型。データファイルは下記) |

Wannier90 格子: `zvo_geom.dat`(必須)、`zvo_hr.dat`、`zvo_ur.dat`、`zvo_jr.dat`、および
`doublecounting = hartree|hartree_u|full` のときは密度行列 `zvo_dr.dat` を、**カレントディレクトリ**から読み込みます
(C と同じ。StdFace の mVMC ビルドには `CDataFileHead` キーワードがないため、接頭辞は常に `zvo` です)。通常のファイルに加えて
`lattice.xsf`、`wan2site.dat`、二重計数ありのときは UHF の初期推定 `initial.def` を書き出します。`mvmc -s` は、
`--initial-def` を指定しない限り、この `initial.def` を初期パラメータファイルとして最適化に渡しません。Wannier90 では近藤模型は
使えません(C: "wannier + Kondo is not available !")。修正した C の挙動(初期化されていないメモリの読み出し): `zvo_hr.dat`/`zvo_ur.dat`/`zvo_jr.dat`
が無い場合は C のメッセージを出して項なしとして扱います(C は未設定の配列を解放してクラッシュします)。UHF の初期推定は 0 から始め、
`zvo_ur.dat` にある軌道のオンサイト U が無いスピン模型はエラーで停止します(C は初期化されていない値で割ります)。
そのままの C の挙動: `cutoff_tR`、`cutoff_UR`、`cutoff_JR` は表示されるだけで効果がありません。箱型の `cutoff_*Vec` 判定が常に選ばれる
ためです(C は `double` の `cutoff_*Vec[0][0]` を整数の標識 `2147483647` と比較します)。

C プログラムとの相違(修正した不具合、issue #404)。C の StdFace の格子ルーチンには明らかな不具合があり、
移植版はそれを再現**しません**。C の出力は履歴としてのフィクスチャ(`tests/fixtures/stdface/<case>/expected/`)に
残し、修正後の出力は別に検査します(`expected_fixed/`、パッチ済み C ビルドで生成。
`tests/fixtures/stdface/README.md` を参照):

- ラダー: C は等方的な `t`、`V`、`J` を拒否していた(読み取りの前に `NotUsed` 検査があるため)ので、ラダーでは
  `t0, t1, t2, t1', t2'` が必要で、近藤結合 `J` は設定できませんでした。Hubbard と Kondo では受理し、スピン模型では
  拒否します。`t'`、`V'`、`J'` は常に拒否します。
- ラダー: C は表示した `Wx` をレッグ数で置き換えていました(`a`、`Wx`、`Wy` を無視)。セルベクトルはレッグ数と表示された
  `Wx`/`Wy` の積になります。`a0W..a2H` の 9 個すべてを拒否し、スピン分岐と Hubbard 分岐でメッセージの
  `J1'`/`J2'` の名前を揃えます。
- チェーン・三角格子・ハニカム格子: `J''` のメッセージは `J0'`、`J1'`、`J2'` ではなく `J0''`、`J1''`、`J2''` と表示します。
- 三角格子: スピン模型で `t''` を検査します(C は `t'` を検査していました)。Hubbard/Kondo では `J'`、`J''` を拒否します。
- ハニカム格子: スピン模型で `t''`、`t0''..t2''`、`V''`、`V0''..V2''` を拒否し、Hubbard/Kondo では `J` 系の全項を拒否します。
- カゴメ格子: 重複していた `t0` の検査を除き、カゴメのハミルトニアンが使わない `t''`、`V''`、`J''`(およびボンド別の形)を
  黙って無視せず拒否します。
- 正方格子・ハニカム格子: 2 回目の `V'` のコンソール行は表示しません。
- 全格子: C はサイトあたりのオンサイト遷移項を 4 個しか確保しませんが、`Gamma` と `Gamma_y` がともに非零のとき 6 個書き込みます
  (ヒープオーバーフロー。入力によってはクラッシュします)。移植版にはこの制限はありません。

### 7.6.1 3 次元格子

`lattice = orthorhombic`(別名 `simpleorthorhombic`、`cubic`、`simplecubic`)、`lattice = fcorthorhombic`
(`face-centeredorthorhombic`、`fco`、`face-centeredcubic`、`fccubic`、`fcc`)、`lattice = pyrochlore`(1 セル 4 サイト)は
`Orthorhombic.c`、`FCOrtho.c`、`Pyrochlore.c` の移植です。サイズは `L`、`W`、`Height`(直方体状のセル数)または
スーパーセル行列 `a0W` ... `a2H`(両方は不可)、セルの辺は `a`、`Wlength`、`Llength`、`Hlength` またはベクトル
`Wx` ... `Hz`、`phase0`、`phase1`、`phase2` は境界位相(度)です。出力には `lattice.xsf`(XCrySDen)が加わります
(入力検査で停止した場合、C と同様に空ファイルになります)。

| 格子 | ボンド | Hubbard/Kondo のパラメータ | スピンのパラメータ |
|------|--------|------------------------------|--------------------|
| orthorhombic | W、L、H 方向の `t0`、`t1`、`t2`、面対角(L-H、H-W、W-L)の `t0'`、`t1'`、`t2'`、体対角の `t''` | `t`、`t'` は 3 成分の既定値、`t''`、`V''` は単一値 | `J0`..`J2`、`J0'`..`J2'`、`J''`(および等方の `J`、`J'`) |
| fcc / fco | `t0`、`t1`、`t2`(各 2 ボンド、最近接 6 本)、`t0'`、`t1'`、`t2'`(W、L、H 方向の第 2 近接) | `t`、`t'` は上と同じ | `J0`..`J2`、`J0'`..`J2'` |
| pyrochlore | `t0`、`t1`、`t2` と `t0'`、`t1'`、`t2'` が四面体の 6 つのボンド方向(最近接のみ) | `t`、`V` のみ(`t0'` などは `t` が既定) | `J0`..`J2`、`J0'`..`J2'`(`J` が既定) |

**再現しない C の不具合。** 3 次元格子の C ソースには明らかな誤りがあります。Rust 版は正しい動作を実装し、未修正 C の出力を
フィクスチャの `c_historical/` に残し、期待値は `c_toolbox/stdface/3d_defects.patch` を当てた C ソースのコピーから取っています
(`tests/fixtures/stdface/README_3d_defects.md`)。

* パイロクロア近藤格子: C はセルの局在スピン 4 つすべてを伝導サイト 3(`isite + 3`)に結合し、伝導サイト 0-2 には近藤結合がありません。
  今は各伝導サイトが自身の局在スピンに結合します。
* 面心直方近藤格子: 局在スピンが `h`、`Gamma`、`Gamma_y` を受けていませんでした(他の格子は適用します)。適用するようにしました。
* 使われないパラメータが黙って受理されていましたが、通常の `... is not used` エラーで拒否します: スピン模型の `V2`、`V0'`、`V1'`、`V2'`、
  `V''`、orthorhombic と pyrochlore の Hubbard/Kondo の `J'`、`J''`、面心格子の `t''`、`V''`、`J0''`..`J2''`(スピン模型では C が読んで捨てていた
  `J''`、`J0''`..`J2''`)、pyrochlore の `t'`、`t''`、`V'`、`V''`、`J'`(スピン模型では `J'`、`J''`)。
* `ntransMax` が遍歴電子の局所項の `Gamma_y` 項を数えていません(1 サイト 6 項に対し 4 項)。C はヒープをあふれさせます(`Gamma` と `Gamma_y` を
  指定した pyrochlore は SIGSEGV で終了)。Rust 版は固定の上限を必要としません。

## 大正準集団の計算 (1.5.0)

`NGrandCanonical=1` で偶数粒子セクターの間を移動します。`NGCInitNelec` は初期粒子数の指定で、既定値は -1 です。複素数モードを使い、通常のサンプリングでは `NLocalSpin=0`、`NExUpdatePath=0`、`NSRCG=0`、`NLanczosMode=0` を指定してください。一般軌道では `2Sz=-1` と `NSPGaussLeg=1` が必要です。反平行軌道では `2Sz=0` とし、$S_z$ を保存するハミルトニアンを使います。[SpinJastrow](#spinjastrow) を併用する場合は反平行軌道でも `NSPGaussLeg=1` が必要です。BackFlow、RBM、OptTrans、InUpdateWeight は併用できません。

通常の GC は CPU と [常駐 CUDA](../../design/gpu-grand-canonical.md) の両方で `reweight 1` に対応します。CUDA で通常の GC 最適化と PhysCal を行う場合は `NSplitSize=1` または `2` を指定します。GPU を 2 台使う場合は計算能力（Compute Capability）をそろえてください。

`AnomalousG` の行は `type i s j t` です。1 は指定順の対生成、0 は対消滅です。`AnomalousTerm` には係数の実部と虚部を続けます。入力例は [反平行軌道](../../../tests/fixtures/gc_811/ap/namelist.def) を参照してください。

### 安定化 Lanczos

`NVMCCalMode=1`、`NLanczosMode=1`、`NLanczosEstimatorMode=1` を指定します。
各系列の標本数は 8 以上で、各 2 標本以上の 4～16 等分が必要です。
16 の倍数を推奨します。結果は `zvo_pl_out_001.dat` に出力します。
粒子数固定の第 1・2 段では、通常の電子系には `NExUpdatePath=0`、
純スピン系には `NExUpdatePath=2` を指定します。
実数・更新経路 0 の第 1 段では、`Trans`、`InterAll` と同じ形式の
`LsTrans` または `LsInterAll` で基底を生成する演算子を別に指定できます。
両演算子は空でない実エルミート演算子とし、スピンを保存してください。
他の相互作用ファイルとグリーン関数は指定できません。

[大正準集団の安定化 PhysCal](../../design/gpu-gc-stabilized.md) は第 1 段（`NLanczosStep=1`）だけに対応し、
`reweight 0` が必要です。ハミルトニアンは対角項とスピンを保存するエルミートな移動項だけにします。
グリーン関数、異常項、`Twist`、独立演算子は指定できません。
粒子数統計は `zvo_gc_pl_number_001.dat` に出力します。
最終系列で数値的に曖昧な遷移を高精度で判定するには
`--features gc-refinement` を付けてビルドします。
