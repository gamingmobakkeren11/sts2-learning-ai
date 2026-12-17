# sts2-learning-ai

Slay the Spire 2（Windows Steam 版）を AI が自動プレイし、プレイごとに学習するアプリです。

- 実ゲームの操作: [STS2MCP](https://github.com/Gennadiyev/STS2MCP)（MIT）の Mod が出すローカル HTTP API（`localhost:15526`）を使います。
- 高速学習: [sts2-cli](https://github.com/wuhao21/sts2-cli)（MIT）のヘッドレス実行（画面なしで本物のゲームエンジンを動かす）を使います。
- ゲームの DLL は自分の Steam インストールから読み込むだけで、このリポジトリには含めません。
- シングルプレイ専用です。マルチプレイでは使わないでください。

## 構成

| パス | 役割 |
| --- | --- |
| `sts2ai/core.py` | 共通の状態（`Observation`）と行動（`Action`）の形 |
| `sts2ai/bridges/live.py` | 実ゲーム（STS2MCP Mod）への接続と合法手の列挙 |
| `sts2ai/bridges/headless.py` | ヘッドレス実行（sts2-cli）への接続と合法手の列挙 |
| `sts2ai/features.py` | 状態と行動を数値ベクトルに変換 |
| `sts2ai/agents/rule_based.py` | ルールベース AI（比較用）とランダム AI |
| `sts2ai/agents/linear_pg.py` | 学習 AI v1（線形方策＋REINFORCE、ラン終了ごとに更新） |
| `sts2ai/agents/ppo.py` | PPO で学習した AI（合法手ごとにスコアを出すニューラルネット。v1・v2 のモデルを読める） |
| `sts2ai/agents/ppo_v2.py` | v2 のネット（敵・レリック・デッキ・手札を集合として注意機構でまとめる） |
| `sts2ai/features_v2.py` | v2 の特徴量（ヘッドレスと実ゲームで同じ入力になる） |
| `sts2ai/rewards.py` | ステップごとの報酬（戦闘勝利・被ダメージ・エリート/ボス撃破・死亡） |
| `sts2ai/ppo_train.py` | エンジン並列実行、ルール AI のまね学習、PPO |
| `sts2ai/runner.py` | 1 ラン実行と JSONL ログ |
| `scripts/` | 接続確認・実ゲーム自動プレイ・ヘッドレス学習 |

## セットアップ（Windows）

1. Python 3.11 以上と .NET 9 SDK を入れる。
   ```powershell
   winget install Python.Python.3.12
   winget install Microsoft.DotNet.SDK.9
   ```
2. このリポジトリで依存を入れる。
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install torch --index-url https://download.pytorch.org/whl/cpu   # PyTorch（CPU 版）
   pip install -r requirements.txt
   ```
3. STS2MCP の Mod を入れる。ゲーム v0.114.0 以降（ベータ）では配布版 0.4.0 が読み込めない（`LobbyPlayer` 型が無いというエラー）ため、元リポジトリのソースにパッチを当ててビルドします。ゲームの版に合わせてパッチを選びます（どちらも元の main に直接当てる累積パッチです）。
   - v0.115.0: `mod_patches\sts2mcp-0.115.0.patch`（0.114 の修正、エンチャント画面の決定、統計 API の変更に対応）
   - v0.114.0: `mod_patches\sts2mcp-0.114.0.patch`
   ```powershell
   # 元リポジトリ（Gennadiyev/STS2MCP、MIT）を取得
   git clone https://github.com/Gennadiyev/STS2MCP C:\work\STS2MCP
   cd C:\work\STS2MCP
   # ゲームの版に合わせた修正を当てる（このリポジトリの場所に合わせてパスを変える）
   git apply C:\path\to\sts2-learning-ai\mod_patches\sts2mcp-0.115.0.patch
   # ゲームの DLL を参照してビルド（ゲームのフォルダは自分の環境に合わせる）
   dotnet build STS2_MCP.csproj -c Release -o out\STS2_MCP -p:STS2GameDir="C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2"
   ```
   できた `out\STS2_MCP\STS2_MCP.dll` と、`mod_manifest.json` を `STS2_MCP.json` という名前で、ゲームの `mods\` フォルダにコピーします。ゲームの起動中は DLL を上書きできないので、ゲームを閉じてから入れ替えてください。起動後に設定で Mod を有効にします。

   パッチの内容（2026-07-29 の main、v0.107 対応版に対して）:
   - ショップの在庫取得と購入を `RunManager.Instance.MerchantSynchronizer` 経由に変更
   - ロビー情報の `MaxPlayers` / `ConnectedPlayerIds` が無くなったので、`_maxPlayers` フィールドと `PlayerIds` で代用

   ゲームの DLL やビルド済みの Mod DLL はこのリポジトリに含めません。

## 使い方

```powershell
# 1. Mod と通信できるか確認（ゲームを起動した状態で）
python scripts\check_live.py

# 2. 実ゲームで自動プレイ（ゲーム内でランを開始すると AI が操作を始める）
python scripts\play_live.py --agent rule --runs 1
python scripts\play_live.py --agent linear_pg --runs 5   # ランごとに models\linear_pg.json を更新

# 3. ヘッドレスで高速学習（sts2-cli を別途セットアップ。下の「ヘッドレス実行のセットアップ」参照）
python scripts\train_headless.py --cli-dir C:\path\to\sts2-cli --agent linear_pg --runs 200   # models\linear_pg_headless.json を更新

# 4. ニューラルネット（PPO）をエンジン 8 並列で学習（ルール AI のまね → PPO を 30 分）
python scripts\train_ppo.py --cli-dir C:\path\to\sts2-cli --workers 8 --minutes 30   # models\ppo_headless.pt
python scripts\train_ppo.py --cli-dir C:\path\to\sts2-cli --minutes 60 --resume     # 続きから学習
# 別名のモデルから始めて新しい名前で保存。ルール AI から移った「カードを出し切ってからポーション」の癖もほぐす
python scripts\train_ppo.py --cli-dir C:\path\to\sts2-cli --minutes 180 --init models\ppo_headless_v2.pt --open-potion-runs 300 --model models\ppo_v3.pt

# 5. 学習したネットで実ゲームを自動プレイ（実ゲームでは学習しない）
python scripts\play_live.py --agent ppo --runs 1
```

`train_ppo.py` は、まずルール AI で `--bc-runs` ラン遊んで速度（ラン/分）を測り、その選択をまねるようにネットを初期化します。続いて PPO で `--minutes` 分学習し、最後に確率でなく最もスコアの高い手だけで `--eval-runs` ラン評価します。1 ランごとの結果は `logs\ppo_headless\curve-*.csv`（`total_floor` は幕をまたいだ通算の階）、まとめは `logs\ppo_headless\last_report.json` に残ります。並列数は CPU のコア数までにしてください（1 エンジン ≒ 1 コア）。

ログは `logs\`、学習済みモデルは `models\` に保存されます（どちらも git 管理外）。実ゲーム用（`linear_pg.json`）とヘッドレス用（`linear_pg_headless.json`）は別のファイルです。

## ヘッドレス実行のセットアップ（Windows、ゲーム v0.115.0）

[sts2-cli](https://github.com/wuhao21/sts2-cli)（MIT）は v0.111.0 向けなので、v0.115.0 では `headless_patches\sts2-cli-0.115.0.patch` を当ててからビルドします（commit fec723a に対して作成）。

```bash
# Git Bash で実行（setup.sh は bash スクリプト。python3 と dotnet が PATH にあること）
git clone https://github.com/wuhao21/sts2-cli C:/work/sts2-cli
cd C:/work/sts2-cli
git apply C:/path/to/sts2-learning-ai/headless_patches/sts2-cli-0.115.0.patch
# ゲームの DLL を lib/ にコピー → IL パッチ → ビルド（ゲームのフォルダは自分の環境に合わせる）
./setup.sh "C:/Program Files (x86)/Steam/steamapps/common/Slay the Spire 2/data_sts2_windows_x86_64"
# 動作確認: Ironclad で 3 ラン（Completed: 3/3 になれば OK）
python python/play_full_run.py 3 Ironclad
```

Windows では `python3` が Microsoft Store の案内になっていることがあります。その場合は本物の Python を指す `python3` を PATH に置いてから `setup.sh` を実行してください。ゲームの DLL（`lib\`）はどのリポジトリにも含めません。

パッチの内容:
- ショップの在庫取得・購入を `RunManager.MerchantSynchronizer` 経由に変更（`OnTryPurchaseWrapper` 廃止への対応）
- `CardSelectCmd.UseSelector` → `CardSelectorStack.SetTestSelector`（スコープを保持し、次のランの前に解放）
- `ProceedFromTerminalRewardsScreen` の非同期版への切り替え、宝箱の `RelicsAwarded` イベントの引数追加への対応
- ゲームの初期化で呼ばれる `Godot.Variant.AsString()` などをスタブに追加
- 1 つのエンジンプロセスで何ランも続けられるよう、ラン開始前に前のランの状態を片付ける
- 使い終わったカード削除サービスをショップに出さない（無限ループ防止）
- 行動せずに今の状態を読み直す `get_state` コマンドを追加（拒否された操作の後の立て直し用）
- 敵・バフ・レリック・ポーション・ショップのカードに ID を出力（言語に依存しない）、全カードの基本値を返す `list_cards` コマンドを追加（v2 の学習に必須）
- 戦闘中に使われる Godot の代用メンバー（`GodotObject.Connect`、`Callable.From(Func)` など）を追加し、画面専用の死亡演出をスキップ。不足していると例外でターンの進行が止まり（約 2〜4% のラン）、転がる大岩・テストサブジェクト・クラッシャー／ロケットの戦闘が途中で打ち切られていた

## 現状と今後

- v1 の学習 AI は手作り特徴量の線形モデルです。「ラン終了ごとに学習する」流れの確認用で、強さは期待できません。
- `train_ppo.py` はルール AI のまね学習＋PPO です。貪欲評価（400 ラン、階は通算）の結果:

  | モデル | 学習 | 平均到達階 | 2 幕到達 | 3 幕到達 | 17 階（1 幕ボス）で終了 | 勝利 |
  | --- | --- | --- | --- | --- | --- | --- |
  | ルール AI（800 ラン） | なし | 10.6 | 2% | 0% | 13% | 0 |
  | v1（手作り特徴量の MLP） | 約 10,400 ラン | 19.7 | 35% | 5% | 38% | 0 |
  | v2（敵・バフ・レリック・デッキ・ボスを入力） | 約 4,500 ラン（4 並列で 60 分） | 22.4 | 53% | 8% | 31% | 1 |
  | v2（同じモデルを修正後のエンジンで再評価） | 同上 | 22.1 | 53% | 3% | 28% | 1 |
  | v3（v2 から継続、ポーションを先に使う手も探索） | ＋約 13,400 ラン（4 並列で約 3 時間） | 34.1 | 86% | 36% | 9% | 14（3.5%） |
  | v4（v3 から継続） | ＋約 29,800 ラン（6 並列で約 6 時間） | 37.6 | 90% | 52% | 8% | 17（4.3%） |

- ボス重視の学習（`--rewards boss --gamma 0.995 --boss-runs 256 --refit-runs 300`）を、従来の方法と v4 から 1 時間ずつ学習して比べました（同じシードの 400 ランと、v4 が残した 3 幕ボス直前の状態 218 個）:

  | モデル | 平均到達階 | ランの勝利 | 3 幕ボス戦の勝率 | HP 半分未満で避けられるエリートを選んだ割合 |
  | --- | --- | --- | --- | --- |
  | v4 | 37.4 | 20 | 17% | 45%（29/64） |
  | 従来の方法で＋1 時間 | 38.7 | 25 | 22% | 40%（31/77） |
  | ボス重視で＋1 時間 | 37.3 | 27 | 22% | 13%（9/67） |

  無理なエリート戦は減りましたが、勝利数やボス戦の勝率の差は誤差の範囲です。
- デッキを絞れば勝てるのかを、v4 に簡単なルールを足して確かめました（同じシードの 400 ラン）。どのルールでも勝利は増えませんでした:

  | ルール | 平均到達階 | ランの勝利 | 3 幕ボス時点のデッキ（強化済み） |
  | --- | --- | --- | --- |
  | なし（v4） | 37.4 | 20 | 32.3 枚（9.6） |
  | 25 枚以上ならカードを取らない | 37.0 | 12 | 25.1 枚（6.9） |
  | 20 枚以上ならカードを取らない | 35.6 | 7 | 20.4 枚（6.2） |
  | HP 6 割以上なら休憩所で強化 | 35.8 | 20 | 31.8 枚（13.3） |
  | 25 枚＋強化＋カード削除優先 | 35.5 | 12 | 25.1 枚（10.4） |
  | 20 枚＋強化＋カード削除優先 | 34.2 | 7 | 20.5 枚（9.4） |

- ボス戦の先読み（`sts2ai/search.py`）: ターンごとに何通りかの手を最後まで試し、平均で一番良い手を選びます。試すたびに山札の順番などを引き直すので、これから引くカードを知った上での選択にはなりません（ただし下の 1 つ目の版は、同じターンの中で引くカードが見えていたので、成績が少し良く出ています。今の版では直してあります）。6 時間追加学習したモデル（v5）で、同じシードの 400 ランを比べました:

  | | 平均到達階 | ランの勝利 | 2 幕ボス戦 | 3 幕ボス戦 |
  | --- | --- | --- | --- | --- |
  | v5 | 40.1 | 26 | 76% | 16% |
  | v5＋2・3 幕ボスで先読み（最初の版。同じターンに引くカードが見える） | 41.0 | 49 | 85% | 29% |
  | v5＋2・3 幕ボスで先読み（今の版。知らないカードは使わない） | 40.5 | 39 | 81% | 23% |

  先読みの手を真似させる学習（639 戦）と、負けたボス戦でも与えたダメージを評価する学習（`--rewards damage --entropy 0.003`、25 分）では、勝利は増えませんでした（21 勝、15 勝）。
- 先読みは実ゲームでも使えます（`sts2ai/lookahead.py`）。ゲームが部屋に入るときに書く途中セーブを **コピーして** ヘッドレスに読み込み、同じ戦いを 1 手ずつ並べて進めます。毎回、実ゲームと見比べ、ずれたらその戦いは通常の AI に戻ります。元のセーブは読むだけです。
  こちらの先読みは、同じターンの中で引くカードも使いません（カードを引くたびに考え直す）。
  `--lookahead-every-fight` を付けると、ボス戦だけでなくすべての戦闘で先読みします。ヘッドレスで同じシードの 118 ランを比べると、v5 は 10 勝・平均 40.3 階、ボス戦だけの先読みは 10 勝・40.9 階、すべての戦闘での先読みは 21 勝・43.4 階でした（1 コアで 1 ラン約 10 分）。

  ```powershell
  .venv\Scripts\python.exe scripts\play_live.py --agent ppo --model models\ppo_v5.pt --lookahead A:\StS2_AI\sts2-cli
  ```

  `--lookahead-strong` を付けると、試す手を 8→12 通り、確かめる未来を 10→16 通りに増やします（1 手あたりの時間は約 1.35 倍、実ゲームで 1 手 1 秒前後）。v5 の 3 幕ボス直前の状態 108 個で比べると、先読みなし 23 勝、通常の先読み 34 勝、強い先読み 42 勝でした（通常から見て、勝ちに変わった戦い 10、負けに変わった戦い 2）。
  `--rest-before-boss` を付けると、3 幕ボス直前の休憩所で HP が 8 割未満なら休みます（同じシードの 400 ランで 26 勝→29 勝）。
- 戦闘の外の判断（カード報酬 190 場面、道選び 102 場面、休憩所 57 場面）を、選択肢ごとに 6 通りの未来で次の幕の終わりまで試しました。v5 の選択より明らかに良い選択肢があったのは 2〜8% の場面だけで、「試してから選ぶ」と、カード報酬ではかえって悪く、道選びと休憩所ではほぼ変わりませんでした。
- 先読み（すべての戦闘＋休む決まり）で戦った 158 ラン（3.7 万手）から、v5 に先読みの手を真似させたモデル（`models/ppo_v5d.pt`、リポジトリには含めません）を作りました。同じシードの 400 ランでは v5 26 勝・v5d 32 勝（勝ちに変わったラン 17、負けに変わったラン 11）で、差は偶然の範囲です。強い先読みと組み合わせた 3 幕ボス 108 戦では、v5 42 勝に対して v5d 38 勝でした。先読みの手のうち、ネットが真似できたのは約半分でした。

- 3 幕ボスを重点的に調べました。v5 の 3 幕ボス直前の状態 218 個で、先読みなしの勝率は永劫の砂時計 26%、クイーン 16%、実験体 8%（3 形態で HP が 100→200→300 と増えるボス）。ボス戦の前に HP が 8 割未満だと、ほとんど勝てていません。
  - 先読みをさらに大きくする（16 通りの手、24 通りの未来）: 58 戦で 19 勝。強い先読みの 20 勝と変わりませんでした。
  - 休憩所で休む基準（同じシードの 400 ラン）: 8 割未満で 29 勝、9 割未満で 30 勝、いつも休むと 29 勝で、差は誤差の範囲です。
  - 3 幕ボス戦だけを 50 分練習させたモデル（`--boss-acts 3`、`models/ppo_v5_a3.pt`）: 先読みなしの 3 幕ボス 218 戦では v5 38 勝→47 勝（実験体 5→10 勝）。ただし、ラン全体では平均 39.4 階→34.8 階に下がり、強い先読みと組み合わせた 71 戦では v5 の 26 勝に対して 18 勝でした。実ゲームの設定には使いません。
- 3 幕ボス戦の局面の評価（`sts2ai/boss_value.py`）: v5 の見立てに、実験体の残り形態などの数字を足して、そこから勝てる見込みを当てる小さなネットを、3 幕ボス戦約 6,000 戦（429 場面）で学ばせました。別の 218 場面では、平均で当てるより約 3 割よく当たります。これを強い先読みの点数に混ぜて、同じ 108 場面で比べました（混ぜない場合 42 勝）: 半分混ぜると 29 戦で 13 勝→9 勝（打ち切り）、2 割で 41 勝、ポーションを見ない版を 3 割で 39 勝。良くならなかったので、実ゲームの設定には使いません（`play_fight(value=...)` を渡さない限り何も変わりません）。
- 先読みの中で戦う AI を、道中を崩さずに強くする（`train_ppo.py --anchor`）: v5 から始めて、通常のラン 48 本にボス直前からの練習 16 戦を混ぜ、通常のランでは v5 の手から離れすぎないようにして（KL）約 150 回更新しました（2・3 幕ボス練習・強さ 1.0 と、3 幕ボスだけ・強さ 3.0 の 2 通り）。道中は崩れず（400 ランの平均 39.0〜39.3 階、v5 は 39.4）、3 幕ボスを単体で戦わせると 218 場面で最大 42 勝（v5 は 38）。ただし強い先読みの中で使うと 108 場面で 39 勝・36 勝（v5 は 42）と、良くなりませんでした。実ゲームの設定は v5 のままです。
- 水晶玉（Crystal Sphere）のミニゲームはヘッドレスでは遊べないため、一度選んだらイベントを離れます。
- 実ゲームの Mod はデッキを出力しないので、戦闘開始時の山札などから推定します。
- 実ゲームの結果（各 3 ラン）: v2 は平均 16.3 階（17・25・7）、v3 は平均 26.7 階（33・30・17）、v4 は平均 38.0 階（33・48・33）。ボス重視で 1 時間学習したモデルは平均 43.0 階（33・48・48）で、3 ラン中 2 勝（3 幕ボスを倒してクリア）でした。
- クラッシャーとロケット（2 幕ボス）は、背後からの攻撃が 1.5 倍になり、最後に狙った相手のほうを向きます。`--facing` を付けて学習すると、背後にいる敵を AI が見分けられます（それまでのモデルは、約半分のターンを損な向きで終えていました）。
- ゲーム v0.114.0（公開ベータ）では、パッチを当てた Mod で実ゲームの自動プレイを確認済みです（ルール AI で 1 ラン完走）。v0.115.0 でも実ゲームの自動プレイ（学習 AI で 3 ラン）とヘッドレス実行（1 ラン約 1 秒）を確認済みです。

## テスト

```powershell
python -m pytest -q
```
