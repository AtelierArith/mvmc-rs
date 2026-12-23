# 12. アクセラレータ(GPU)バックエンド

[目次](README.md) · 前へ: [11. 互換性と相違点](11-compatibility.md) · 次へ: [付録: 引用のチェック方法](appendix-checks.md)

この章では、`mvmc-rs` の高速化実装、すなわち通常の `mvmc` 実行が常に使う tenferro の CPU ステージと、単体ワークスペース `gpu/mvmc-gpu-cuda` のデバイス常駐 GPU Opt/PhysCal ランナーについて、ビルドと選択の方法、何がどの許容誤差で検証されているか、既知の制限を説明します。設計記録は [docs/design/gpu-readiness.md](../../design/gpu-readiness.md)(tenferro ステージ、issue #417)、[docs/design/gpu-resident-opt.md](../../design/gpu-resident-opt.md) と [docs/design/gpu-resident-physcal.md](../../design/gpu-resident-physcal.md)(常駐 GPU ランナー)、検証方針は [docs/NUMERICAL_COMPARISONS.md](../../NUMERICAL_COMPARISONS.md) の「Accelerated-backend validation (#424)」節にあります。

従来の C 順序/SFMT の GPU 経路(`MVMC_RS_SR_BACKEND`/`MVMC_RS_MEASURE_PF_BACKEND`/`MVMC_RS_MEASURE_BACKEND=cuda[:N]`、`MVMC_RS_SAMPLER_BACKEND`、`gpu-cuda` feature、CUDA プロバイダー、CPU ドライバのラッパーとしての `mvmc-cuda`)は #643 で削除しました。その測定結果は、日付付きの `benchmark/*/results/` ディレクトリに履歴として残っています。

## 12.1 方針

- **CPU での実行。** SR と測定では、対応する密行列演算に tenferro の逐次エンジンを使います。サンプリングの採否判定、不規則な添字を使う Green 関数の比、歪対称分解には専用カーネルを使います。通常のビルドとテストに GPU は不要です。
- **デバイスの暗黙のフォールバックなし。** GPU ランナーは、未対応の入力をデバイス上の作業の前に拒否します。
- **2 つの数値契約。** tenferro の CPU ステージは C 順序の乱数の消費順序と回数を保ち、浮動小数点の加算順序だけが明示的な許容誤差の範囲で異なります([12.5](#125-数値的保証と検証内容))。常駐 GPU ランナーは Julia の GPU 契約(`AGENTS.md` で認められた cuRAND XORWOW のウォーカー集団)に従い、C/SFMT の軌道ではなく Julia GPU のフィクスチャに対して検証されます。

## 12.2 何があるか

| 構成要素 | 場所 | 内容 | 通常の `mvmc` 実行で使われるか |
|-----------|-------|--------------|---------------------------------|
| tenferro による SR | [`TenferroSr`](../../../crates/mvmc-core/src/sr/tenferro.rs) (#421) | `tenferro_cpu::CpuEngine::serial()` で作成した [CPU エンジン](../../../crates/mvmc-core/src/tenferro_engine.rs)で `dot_general`、`cholesky`、三角求解を逐次実行 | はい (#775) |
| 測定ステージ B | `tenferro_measurement.rs` の `TenferroMeasurement` と `slater_derivative.rs` | 実数・非 FSZ の transfer エネルギーと、条件を満たす実数・複素・FSZ・RBM の Slater 縮約 | はい。入力に応じてカーネルを選択 |
| バッチ Pfaffian と逆行列 | `crates/mvmc-gpu`(#423) | `[n,n,NQP,B]` 平面の Pfaffian/逆行列の `CpuPfapack`(CUDA カーネルの基準)と `TenferroNative`(#779) | いいえ: ライブラリ |
| 測定のバッチ Pfaffian | `crates/mvmc-core/src/batched_pfaffian.rs`(#613、#753) | サンプルのチャンクの全平面に対する PfaPack 計算列 | はい: 実数・非 FSZ の測定(#785) |
| サンプルバッチ測定 | `crates/mvmc-core/src/measurement_batch.rs`(#422) | 独立なサンプルごとの作業の CPU 上での並べ替え。`MVMC_RS_MEASURE_BATCH` | はい、常時(出力はバッチサイズに依存しない) |
| 常駐 GPU Opt | `gpu/mvmc-gpu-cuda/src/opt.rs`、`opt/model.rs`(#560、#574) | `run_gpu_para_opt_from_namelist`: ウォーカー集団、サンプリング、観測量、SR をデバイス上に常駐。ファミリーごとの対応表: [`docs/design/gpu-resident-model-support.md`](../../design/gpu-resident-model-support.md)(#572) | いいえ: 単体ワークスペース |
| 常駐 GPU PhysCal | `gpu/mvmc-gpu-cuda/src/opt/physcal.rs`(#636) | `run_gpu_phys_cal_from_namelist`。`mvmc-cuda resident-physcal` | いいえ: 単体ワークスペース |

## 12.3 ビルドと実行

### デフォルトビルド(CPU のみ)

何も変わりません: `cargo build --release -p mvmc-cli`。GPU を必要としない高速化コード(`mvmc-gpu` クレート、CPU 上の tenferro ステージ)は通常のワークスペースの一部で、そのテストは通常の CI で実行されます。

```bash
cargo nextest run -p mvmc-gpu --cargo-profile test-fast          # バッチ Pfaffian の CPU 版
cargo nextest run -p mvmc-core --cargo-profile test-fast \
  -E 'binary(sr_tenferro_421) | binary(measurement_tenferro_518) | binary(multiwalker_sr_435)'
```

tenferro の CPU ステージは、逐次エンジンで実行し、SR 用のエンジンをプロセスごとに 1 つ共有します(#775)。C 順序の SR は BLAS を 1 スレッドで実行しており、内部の CPU 並列は mVMC の Rayon プール(`MVMC_RS_INNER_THREADS`)に統一しています。以前の tenferro スレッドチームの設定(`MVMC_RS_TENFERRO_THREADS`、`MVMC_RS_TENFERRO_WORKER_BUDGET`、`MVMC_RS_TENFERRO_SPIN_POLLS`、`MVMC_RS_TENFERRO_TEAM_LIFETIME`、`MVMC_EXPERIMENT_SHARED_CPU_TEAM`)は削除し、もう読みません。

### 実験的な Linux MPI CPU 割当

CLI の単一ランクでは、driver を含む内部参加数を数えます。tenferro の Engine は逐次でワーカーを追加しません。collective のため全 optimizer 呼び出しスレッドを実行可能に保ってください。ランタイム補助スレッド・外部プール・物理コアの割当・quota は別途考慮します。

`MVMC_RS_MPI_CPUS_PER_RANK=N` は、各ランクの初期 affinity の範囲内で、同一ノードのランク間で重複しない `N` 個の論理 CPU を割り当てます。Linux の MPI ビルドを複数ランクで起動してください。内部並列の参加数が `N` 以下である必要があります。

```bash
cargo build --release -p mvmc-cli --features mpi
MVMC_RS_MPI_CPUS_PER_RANK=2 MVMC_RS_INNER_THREADS=1 \
mpirun -n 4 target/release/mvmc namelist.def
```

割当設定は全ランクで揃えてください。割当不能や設定の不一致は入出力前に全ランクでエラーになります。MPI 呼び出しスレッドと既存の mvmc 内部 Rayon ワーカーの affinity を変更し、その後の生成スレッドに継承させます。既存の MPI スレッドには適用しません。cgroup の CPU quota、SMT の物理コア共有、外部生成スレッドの上限は扱いません。ライブラリの guard は破棄時に呼び出しスレッドと内部ワーカーを元の affinity に戻し、明示的な `restore()` では復元エラーを確認できます。この設定だけで高速化を保証するものではありません。

### 単体 GPU ワークスペース

CUDA の依存ツリー(`cuda` 付きの `tenferro-gpu`、cudarc、取り込んだ raw 実行ヘルパ `gpu/tenferro-ext`)は単体ワークスペース `gpu/mvmc-gpu-cuda`(独自の `[workspace]` と `Cargo.lock` を持ち、ルートのワークスペースから除外)にあります。ルートのロックファイルに入れないのは意図的です。オプション依存として `tenferro-gpu` を追加すると、ロックファイルと、すべてのデフォルトビルドの監査対象が約 2000 行増えました。CPU 版と CUDA 版は、入力定義と初期パラメータファイルの読み込みに `mvmc-core` の `ExpertInput` と `InitialDef` を使います。

CPU と CUDA の直接法 SR は Gram 積の配置 (`SrProduct::gram`) を共有します。CPU は tenferro の `dot_general` を使い、複素数では右辺の共役を取ります。CUDA は実部と虚部をサンプル列として並べます。起動時に tenferro の `dot_general_read_into` を試し、利用できれば Gram 積とエネルギー積に使います (#882)。検証環境では cuTENSOR を導入するとこの経路が有効になり、CUDA Toolkit のみでは同じストリーム上の cuBLAS を使いました。どちらも入力と結果を GPU 上に保持します。上三角行列を使う求解には cuSOLVER を、GPU の CG にはデバイス上の停止フラグを参照する専用カーネルを使います。

リポジトリのルートで次のコマンドを実行します。ホスト側は stable Rust でビルドします。
[GPU 側のビルド](../../../gpu/mvmc-gpu-cuda/README.md)では、指定の nightly コンパイラと
`rust-src` を使って `core` と Rust カーネルを NVPTX 向けにコンパイルします。
デバイスコードの検査用に Clippy も導入します。ビルドに GPU や CUDA Toolkit は不要です。

```bash
toolchain=$(cat gpu/rust-device-toolchain)
rustup toolchain install "$toolchain" --profile minimal \
  --component rust-src,clippy --target nvptx64-nvidia-cuda
cargo build --release --locked --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --bin mvmc-cuda
```

既定の出力先は `gpu/mvmc-gpu-cuda/target/release/mvmc-cuda` です。
生成した PTX を実行ファイルに埋め込むため、実行先に Rust は不要です。
一部の GPU テストでは検査用の Rust コードを実行時にコンパイルするため、
上記のツールチェインが必要です。

常駐ランナーの実行時には、NVIDIA ドライバ（Linux では `libcuda`）と
cuBLAS、cuSOLVER、cuRAND の共有ライブラリを読み込めるようにしてください。
ドライバが初回実行時に埋め込み PTX をコンパイルします。
tenferro が独自のカーネルをコンパイルする演算には NVRTC も必要です。
cuTENSOR は任意です。通常の検索パスにない場合は `TENFERRO_CUTENSOR_PATH` に
ライブラリファイルのパスを指定します。

- **`mvmc-cuda resident-opt NAMELIST NEW_OUTPUT_DIR [INITPARA] [OPTIONS]`** は常駐最適化を行い、最終パラメータ（`zqp_opt.dat`）、ステップごとのエネルギー（`zvo_out.dat`）、CG 情報（`zvo_SRinfo.dat`）、実行設定（`sampling.txt`）を新しいディレクトリに出力します。[常駐最適化の CLI](../../design/gpu-resident-opt.md#command-line-optimization) も参照してください。
- **`mvmc-cuda resident-physcal NAMELIST PARAMS NEW_OUTPUT_DIR [--green-windows]`** は通常の物理量計算で全体平均、`energy_windows.dat`、エネルギーの二次モーメント、`sampling.txt` を書き出します。出力には新しいディレクトリを指定します。CPU ランナーは `mvmc` です。
- **カノニカル・グランドカノニカルの安定化 Power-Lanczos**（`NLanczosMode=1`、`NLanczosEstimatorMode=1`）では、既定で 1 枚の GPU 上で各段階に 1 本のチェーンを使います。チェーン数を変更する場合は、次のいずれか一方を指定します。
  - `mvmc-cuda resident-physcal NAMELIST PARAMS NEW_OUTPUT_DIR --chains 2` はチェーン数を直接 2 本に設定します。
  - `--mpi-ranks N` は MPI を起動せず、1 枚の GPU 上で `N / NSplitSize` を切り上げた本数のチェーンを使います。両方の値に 32 ビット符号付き整数の範囲内で正の値を指定します。`NSplitSize=2` で `--mpi-ranks 3` を指定すると、最後の 1 ランクも 1 グループに数えるため、チェーンは 2 本になります。
  - 安定化計算では `--seed N` で `RndSeed` を上書きできます。上書きせずに `RndSeed` に負の値を指定すると、開始時に一度だけ時計からシードを決めます。表示された値を `--seed N` に渡すと全ビンを再現できます。

  各チェーンはビンごとに係数決定と最終評価の各段階で `NVMCSample` 個ずつサンプルを採取します。どちらの例でも計 `2 × NVMCSample` 個から共通の係数を求め、さらに同数のサンプルで最終評価を行います。ビンごとに `HEAD_pl_out_NNN.dat` を 1 ファイル出力します。グランドカノニカルでは粒子数の統計量も `HEAD_gc_pl_number_NNN.dat` に出力します。`--walkers`、`--green-windows`、`--gc-c-replay` は併用できません。
- 常駐最適化はライブラリ呼び出し `mvmc_gpu_cuda::opt::run_gpu_para_opt_from_namelist` です。ベンチマークでは `examples/resident_opt_worker.rs` と `examples/resident_physcal_worker.rs` が 2 つのランナーを駆動します([gpu-resident-opt.md](../../design/gpu-resident-opt.md)、[gpu-resident-physcal.md](../../design/gpu-resident-physcal.md))。

### CUDA ゲート(native または docker)

`scripts/run_cuda_gate.sh [native|docker] [追加の cargo-test 引数]` は単体ワークスペースをビルドし、その CUDA テストを `--include-ignored` で実行します。対象は常駐 Opt/PhysCal のライブラリテスト(Julia フィクスチャ、20 ステップの再現性、転送と同期の契約)、常駐インターバルサンプラのテスト(`resident_interval`)、インターバルカーネルのゲート(`interval_gate`、`interval_parity`)です。2 デバイスのコンテキストテストとスループットのベンチマークはゲートに含みません。

```bash
scripts/run_cuda_gate.sh native                          # ドライバと CUDA ライブラリが LD_LIBRARY_PATH にあること
scripts/run_cuda_gate.sh docker                          # NVIDIA CUDA ツールキットイメージ、--gpus all
MVMC_RS_CUDA_IMAGE=my/cuda:tag scripts/run_cuda_gate.sh docker
```

- `docker` が存在すれば `docker` がデフォルトです。デフォルトのイメージは `tenferro-benchmark-cuda:full-verify-20260822` で、`MVMC_RS_CUDA_IMAGE` で変更できます。ホストの `~/.rustup` と `~/.cargo` をマウントするのでイメージに Rust ツールチェインは不要です。ホストのユーザー ID とグループ ID でコンテナを実行するので、`target/` のファイルはホストの所有権のままです。Cargo のターゲットは `gpu/mvmc-gpu-cuda/target` に置かれます。
- **フェイルクローズド。** テストの前に `nvidia-smi -L` がデバイスを列挙できなければなりません。デバイスがなければハードな失敗で、合格にはなりません。
- **ログ。** テストログは `gpu/mvmc-gpu-cuda/results/cuda-gate.log` に書かれます(`MVMC_RS_CUDA_GATE_OUT` で変更可能。このディレクトリは git の無視対象です)。
- **CI。** optional-gates ワークフローの入力 `cuda_gate` が、セルフホストランナー(`self-hosted, linux, x64, gpu`。ラベルは仮置き)上でジョブ `cuda-gate` を起動し、`scripts/run_cuda_gate.sh native` を呼びます。ホステッドランナーには GPU がないため、デフォルトの CI では実行されません([OPTIONAL_GATES_DISPATCH.md](../../OPTIONAL_GATES_DISPATCH.md))。

### エンドツーエンドの GPU ベンチマーク

`scripts/benchmark_gpu.sh`(`scripts/benchmark/run.py gpu`)は、共通の L128 入力について、1 枚の NVIDIA GPU 上で常駐 Rust Opt/PhysCal ワーカーと Julia GPU の時間を測ります。`--smoke` は短い構成で実行し、`--dry-run` は計画を表示します。`scripts/benchmark/README.md` を参照してください。

## 12.4 バックエンドの選択

**SR にセレクタはありません。** 本番の SR は常に tenferro の CPU Engine 上の `TenferroSr` で実行します(#775)。対象は Gram 積(`observables.rs` の `finalize_oo_store_real` と複素版ファイナライザ)、C 順序の有効添字による S/g の組み立てに続く tenferro の Cholesky 求解(`sr.rs`)、CG 積(`sr/cg.rs`)です。以前の C 順序実装(BLAS `dgemm`/`dgemv`、LAPACK `dpotrf`/`dpotrs`、複素 Gram の逐次和)はテスト用の参照実装としてのみ残っています(`crates/mvmc-core/tests/support/c_order_sr.rs`)。`MVMC_RS_SR_BACKEND` はもう読みません。分解に失敗したときは C の DPOSV と同じく前進・後退代入を行わず、LAPACK の INFO(正定値でない最初の首座小行列の次数)を SR の記録に残します。サンプラは常に C 順序のカーネルを使います。

**測定ステージ B** はカーネルを自動で選びます。実数・非 FSZ の `CalH1` 高速経路では transfer エネルギーを縮約します。Slater 微分は独立に経路を選び、条件を満たす複素・FSZ・RBM 入力でも射影セクターの和に tenferro を使います (#878、#879)。軌道ごとの加算は C の順序を保ちます。不規則な二体項には専用カーネルを使います。`MVMC_RS_MEASURE_BACKEND` は参照しません。

**測定ステージ A にはセレクタがありません。** #785 以降、BackFlow を使わない実数・非 FSZ のサンプルは、Pfaffian ステージ(`batched_pfaffian`、#613、#753)をチャンクごとに 1 回呼び出して Pfaffian／逆行列テーブルを作ります。#1048 以降はサンプラーと共通の CPU 実装を使います。既定のビルドでは、行列の次数が 128 以上の場合に colmat が 1 回の分解で Pfaffian と逆行列を求めます。次数が 128 未満の場合や colmat がエラーを返した場合は C と同じ演算順序の PfaPack を使います。BackFlow を使わない複素・FSZ の場合はサンプルごとに Pfaffian を計算します。BackFlow の場合はサンプルごとに配置に依存したペアリングを構築して分解します。`MVMC_RS_MEASURE_PF_BACKEND` は削除し、この変数は読みません。L32 Hubbard 鎖(PhysCal、リリースビルド)では、1 / 4 / 8 スレッドでバッチ版が 3.66〜3.69 / 2.16〜2.19 / 2.00〜2.01 秒、サンプルごとの版が 3.70〜3.73 / 2.15〜2.16 / 2.05〜2.06 秒でした(issue #785)。

規則:

- **tenferro の SR Engine はプロセスごとに 1 回だけ構築され**共有されます(tenferro の Engine は高価です)。定数の CG オペランドは明示的なバージョンカウンタのもとでキャッシュされます。Engine は逐次です。
- **(観測、2026-12-10、Ryzen 9 9955HX、32 ハードウェアスレッド)** Opt 全体の時間(リリースビルド、`benchmark/hubbard_chain/inputs`、300 ステップ、2 回の平均)を、C 順序の SR(セレクタがあった最後のビルド)/ 幅 32(以前の既定、全 CPU)の tenferro SR / 幅 1(#775 以降の既定)の tenferro SR の順に示します。L32 直接法 8.38 / 8.80 / 8.38 秒、L32 CG(`NSRCG 1`)8.84 / 9.08 / 8.95 秒、L64 直接法 38.11 / 38.94 / 38.46 秒、L64 CG 39.26 / 39.42 / 40.07 秒。幅 32 では、保持される tenferro のチームがサンプリング区間を遅くします(L32 で 0.3 秒)。`MVMC_RS_TENFERRO_SPIN_POLLS=0` では L32 直接法が 8.58 秒です。幅 1 と幅 32 の出力はバイト単位で同一です。幅 1 が幅 32 より遅いのは L64 CG(1.6%)だけで、2 つ目のスレッドプールも作らないため、Engine は常に逐次とし、幅の設定は削除しました(#775)。
- **C とはバイト単位で一致しません。** SR の行列と解は、`docs/NUMERICAL_COMPARISONS.md` で導出した許容誤差の範囲で C 1.4.0 のフィクスチャと一致します。**(観測)** L64 で C 順序の SR と比べると(同じシード)、直接法では 300 ステップ全体でエネルギーの相対差が 6e-12 以内です(最大はエネルギーが 0 をまたぐステップ 94)。`NSRCG 1` ではすべての求解が反復の上限で止まって収束しません。ステップ 1 のエネルギーの差は 7e-10、ステップ 50 では 6e-9 で、その後まだ下降中の軌道が離れていきます(ステップ 300 で 4%)。同じ入力とシードの 2 回の実行はバイト単位で同一です。
- **バックエンドの選択はありません。** バックエンドを指定する `mvmc` のコマンドラインオプションや環境変数はありません。

## 12.5 数値的保証と検証内容

### 契約(tenferro の CPU ステージ)

1. C 1.4.0 のフィクスチャが基準であり、本番のステージを通して検証します。
2. tenferro のステージは、演算・問題の規模・条件数から正当化された**明示的な絶対/相対許容誤差**で C 順序のカーネル(`crates/mvmc-core/tests/support/c_order_sr.rs`、`observables::calculate_local_energy`、`observables::slater_elm_diff`)とも比較されます([11.4](11-compatibility.md#114-数値比較ポリシー))。計算された浮動小数点値をビット単位で比較することはなく、許容誤差は最初に測定された乖離から導出し、上方に調整することはしません。
3. バックエンドに**依存せず厳密**なもの: RNG の初期化と状態、乱数の消費順序と回数、更新種別と候補の乱数、添字、フラグ、離散的な判定プロトコル。
4. Metropolis の判定が変わりうるのは、*特定された*数値的反転を通してのみです。判定マージン `|w - u|` は、示された重みの誤差より小さくなければなりません。それより大きなマージンの反転や、同一の制御経路での乱数消費回数の違いは**欠陥**です。正当な反転の後は軌道が乖離してもよく、比較は同一実装での再現性に戻ります。
5. 同じバックエンド・入力・シードでは、記載の許容誤差内で再現可能です(ビット単位の一致は検証された場合のみ)。
6. 統計的チェックはこれらを補うものであり、代わりにはなりません。

常駐 GPU ランナーはこれに代えて Julia の GPU 契約に従います。Julia GPU 実装の初期化・提案・判定・更新の順序と cuRAND XORWOW ストリームを使い、明示的な許容誤差のもとで独立な Julia フィクスチャ(`gpu/mvmc-gpu-cuda/tests/fixtures/opt_julia.md`、`physcal_julia.md`)に対して検証し、さらに同一実装での 20 ステップの再現性と、転送・同期のカウンタを確認します。

### 許容誤差と観測された一致

| ステージ | 許容誤差(導出、調整なし) | 観測 | 場所 |
|-------|----------------------------|----------|-------|
| バッチ Pfaffian、CPU 版(通常の CI) | pfapack と同一、または `n = 16` の tensor-native で `1e-12`(Pfaffian)と `1e-11`(逆行列) | tensor-native の逆行列の相対誤差は 7e-18〜1.4e-15(実数) | 設計 11.3、11.6 |
| tenferro SR と C 順序(Gram、CG 積) | 要素ごとに `2 gamma_k sum abs(terms)`、`gamma_k = k eps/(1-k eps)`(`k` はサンプル数、複素では `+3`、CG では `n + samples`) | 相対 1e-15〜1.5e-13 | `NUMERICAL_COMPARISONS.md` の行「tenferro SR vs C order」、設計 12.3 |
| Cholesky 求解 | `2 * 8 n eps kappa(S)` と残差 `8 n eps norm(S) norm(x)` | 境界内 | 同上 |
| 直接法 SR の短い実行 | `abs 1e-10 / rel 1e-8` | 境界内 | 同上 |
| tenferro 測定ステージ B と C 順序カーネル | サンプルごとに `abs 1e-13 / rel 1e-13`、エンドツーエンドで `abs 1e-11 / rel 1e-8` | 相対 6.8e-16(局所エネルギー)、絶対 8.9e-16(Slater 微分) | 設計 14.5、`measurement_tenferro_518.rs` |

CG はステップごとには**比較しません**。サンプリングされた `S` は悪条件で(#358)、残差の二乗は 1e-16 まで桁落ちし、`max_iterations = n` では 1 ulp の変化で C 順序の解が 1e-4〜7e-4 動くため、方針は再現性です。複素 Gram は純粋な結合順変更の境界で検証されます(設計 12.2 節「Complex Gram sample order」)。

## 12.6 測定が示すこと

- **CPU での時間の内訳**(Hubbard 鎖 L=16/32/64、1 スレッド、直接法 SR): バッチ Pfaffian/逆行列が実時間の 58〜61 %、サンプラのランク 1 更新が 16〜30 %、局所エネルギーと Slater 微分が 6〜10 %、SR 行列はわずか 0.2〜0.3 %(O ストアと Gram を含めて 0.6〜1.5 %)。SR が支配的になるのは `NPara` が数千に達した場合だけです(設計 3)。
- **tenferro の CPU ステージ**は、SR の演算単位では 1 スレッドの OpenBLAS/LAPACK より 1.1〜4 倍遅く測定されました(設計 12.3)。全体の時間は [12.4](#124-バックエンドの選択) を参照してください。
- **常駐 GPU ランナー**: RTX 3060 上での Julia GPU に対する L128 の最適化と PhysCal の時間は、[gpu-resident-opt.md](../../design/gpu-resident-opt.md)、[gpu-resident-physcal.md](../../design/gpu-resident-physcal.md)、`scripts/benchmark_gpu.sh` のレポートに記録しています。

## 12.7 既知の制限

- **CPU の線形代数。** 通常軌道の BackFlow は tenferro の LU 分解と三角求解を使います。グランドカノニカル法では逆行列が不安定な場合に余因子計算へ切り替えます。UHF と安定化 Lanczos は tenferro のエルミート固有値ソルバーを使います。Pfaffian 計算で使う歪対称分解は [12.4 節](#124-バックエンドの選択)で説明します。
- **[通常の Lanczos の第 2 段](../../../crates/mvmc-core/src/lanczos/second.rs)** では、実数・複素数ともに colmat の `self_adjoint_generalized_eigen` で 3 次の一般化固有値問題を解きます。重なり行列が正定値でない場合は、`llt` で失敗したピボットの位置を調べます。1 から数えたピボット番号を `k` とすると、C と同じエラーコード `INFO = 3 + k` を返します。この処理に外部の LAPACK ライブラリは不要です。
- **常駐 GPU ランナー** は実数・複素数の通常軌道と一般軌道に対応し、併用できる設定には制約があります。[Opt の制約](../../design/gpu-resident-opt.md)、[PhysCal の制約](../../design/gpu-resident-physcal.md)、[グランドカノニカル版の安定化 PhysCal](../../design/gpu-gc-stabilized.md) を確認してください。安定化 Power-Lanczos は SplitMix64 を使います。
- **RTX 3060 の FP64。** 記録された GPU の測定値は、FP64 が FP32 の 1/64 のカードによるものです。データセンター向け GPU では比率が変わると見込まれます。
- **CI に GPU なし。** CUDA ゲートはセルフホストランナー上のオプションです。設計文書の GPU の数値はローカル実行によるものです。

## 12.8 数値の再現

```bash
cargo nextest run -p mvmc-gpu --cargo-profile test-fast         # バッチ Pfaffian の CPU 版
scripts/run_cuda_gate.sh docker                                 # 常駐 GPU Opt/PhysCal とインターバルのテスト
bash scripts/benchmark_gpu.sh --smoke                           # 常駐 Rust と Julia GPU、短い実行
```

結果には必ずメタデータ(デバイスモデル、ドライバ、CUDA ライブラリのバージョン、tenferro のバージョン、ホスト CPU と負荷、スレッド設定、git リビジョン)を記録してください。これのない GPU の結果は比較できません。数値比較の基準環境は引き続き Linux x86_64 です([11.4](11-compatibility.md#114-数値比較ポリシー))。
