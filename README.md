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

# 3. ヘッドレスで高速学習（sts2-cli を別途セットアップ）
python scripts\train_headless.py --cli-dir C:\path\to\sts2-cli --runs 200
```

ログは `logs\`、学習済みモデルは `models\` に保存されます（どちらも git 管理外）。

## 現状と今後

- v1 の学習 AI は手作り特徴量の線形モデルです。「ラン終了ごとに学習する」流れの確認用で、強さは期待できません。
- 次の段階でエンティティのトークン列＋Transformer＋PPO に置き換えます。
- ゲーム v0.114.0（公開ベータ）では、パッチを当てた Mod で実ゲームの自動プレイを確認済みです（ルール AI で 1 ラン完走）。v0.115.0 向けパッチはビルドまで確認済みです。ヘッドレス実行は未確認です。

## テスト

```powershell
python -m pytest -q
```
