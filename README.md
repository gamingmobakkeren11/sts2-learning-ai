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
3. STS2MCP の Mod を入れる。リリースの `STS2_MCP.dll` と `STS2_MCP.json` をゲームの `mods\` フォルダにコピーし、ゲームの設定で Mod を有効にする。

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
- ゲーム v0.114.0（公開ベータ）での Mod・ヘッドレス実行の動作は未確認です。

## テスト

```powershell
python -m pytest -q
```
