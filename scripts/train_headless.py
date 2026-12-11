"""Train an agent on the headless engine (sts2-cli), learning after every run."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sts2ai.agents import make_agent  # noqa: E402
from sts2ai.bridges.headless import HeadlessBridge  # noqa: E402
from sts2ai.runner import play_run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cli-dir", required=True, help="sts2-cli のフォルダ（setup 済み）")
ap.add_argument("--character", default="Ironclad")
ap.add_argument("--agent", default="linear_pg", choices=["random", "rule", "linear_pg", "ppo"])
ap.add_argument("--model", default=None,
                help="既定: linear_pg は models/linear_pg_headless.json、ppo は models/ppo_headless.pt（ppo はここでは学習しない。学習は train_ppo.py）")
ap.add_argument("--runs", type=int, default=100)
ap.add_argument("--logs", default="logs/headless")
args = ap.parse_args()

if args.model is None:
    args.model = "models/ppo_headless.pt" if args.agent == "ppo" else "models/linear_pg_headless.json"
agent = make_agent(args.agent, args.model)
bridge = HeadlessBridge(args.cli_dir, character=args.character)
wins, floors, t0 = 0, [], time.time()
try:
    for n in range(args.runs):
        obs = bridge.reset(seed=f"train_{int(t0)}_{n}")
        r = play_run(bridge, agent, obs, log_dir=args.logs)
        wins += r["victory"]
        floors.append((r.get("act") or 1, r.get("floor") or 0))
        last = floors[-20:]
        print(f"run {n + 1}: {'WIN ' if r['victory'] else 'lose'} act {r.get('act')} floor "
              f"{r.get('floor')} steps {r['steps']} {r.get('error', '')}| "
              f"wins {wins} | avg floor(last20) {sum(f for _, f in last) / len(last):.1f} | "
              f"{(time.time() - t0) / (n + 1):.1f}s/run")
finally:
    bridge.close()
