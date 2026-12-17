"""Train the neural-network agent on the headless engine with several engines in parallel.

1) the rule AI plays --bc-runs runs (also measures runs/minute),
2) the network learns to imitate it (behaviour cloning),
3) PPO with per-step rewards for --minutes minutes,
4) greedy evaluation. The model is saved to --model after every PPO iteration.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sts2ai.ppo_train import GAMMA, train  # noqa: E402
from sts2ai.rewards import SCHEMES  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli-dir", required=True, help="sts2-cli のフォルダ（setup 済み）")
    ap.add_argument("--character", default="Ironclad")
    ap.add_argument("--workers", type=int, default=8, help="並列エンジン数（CPU コア数まで）")
    ap.add_argument("--minutes", type=float, default=30.0, help="PPO を回す時間（分）")
    ap.add_argument("--bc-runs", type=int, default=400, help="まね学習用のルール AI のラン数")
    ap.add_argument("--runs-per-iter", type=int, default=64)
    ap.add_argument("--eval-runs", type=int, default=200)
    ap.add_argument("--model", default="models/ppo_headless.pt")
    ap.add_argument("--resume", action="store_true", help="--model から PPO を続ける（まね学習は省略）")
    ap.add_argument("--init", help="別のモデルから PPO を始める（--model に保存し、元は変えない）")
    ap.add_argument("--open-potion-runs", type=int, default=0,
                    help="PPO の前に、ポーションを先に使う手も試すように調整するためのラン数")
    ap.add_argument("--rewards", choices=sorted(SCHEMES), default="standard",
                    help="報酬の付け方（boss: エリートを控えめに、ボスとランの勝利を大きく。"
                         "damage: さらに、負けてもボスに与えたダメージを評価する）")
    ap.add_argument("--gamma", type=float, default=GAMMA,
                    help="先の報酬をどれだけ重く見るか（1 に近いほど先まで見る）")
    ap.add_argument("--boss-runs", type=int, default=0,
                    help="1 回の更新ごとに混ぜる、ボス直前から始める練習の数")
    ap.add_argument("--boss-acts", type=int, nargs="+",
                    help="この幕のボスだけを練習する（例: --boss-acts 3）")
    ap.add_argument("--anchor", type=float, default=0.0,
                    help="ランの道中では元のモデル（--init）から離れすぎないようにする強さ（KL）")
    ap.add_argument("--refit-runs", type=int, default=0,
                    help="報酬を変えたとき、PPO の前に価値の見積もりを学び直すためのラン数")
    ap.add_argument("--facing", action="store_true",
                    help="クラッシャーとロケット戦で、背後にいる敵を見分ける入力を使う")
    ap.add_argument("--entropy", type=float, default=0.01,
                    help="いろいろな手を試す強さ（小さいほど、良いと思う手に絞る）")
    ap.add_argument("--logs", default="logs/ppo_headless")
    args = ap.parse_args()
    rep = train(args.cli_dir, args.model, workers=args.workers, minutes=args.minutes,
                bc_runs=args.bc_runs, runs_per_iter=args.runs_per_iter,
                eval_runs=args.eval_runs, character=args.character, log_dir=args.logs,
                resume=args.resume, init=args.init, open_potion_runs=args.open_potion_runs,
                rewards=args.rewards, gamma=args.gamma, boss_runs=args.boss_runs,
                boss_acts=tuple(args.boss_acts or ()) or None, anchor_coef=args.anchor,
                refit_runs=args.refit_runs, facing=args.facing, entropy=args.entropy,
                log=lambda m: print(m, flush=True))
    print(json.dumps(rep, ensure_ascii=False, indent=1))
