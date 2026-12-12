"""Auto-play the real game through the STS2MCP mod.

Start a single-player run in the game yourself (or be on the main menu with
--auto-start), then run this script. After each run the agent learns (if it is a
learning agent) and the script waits for the next run.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sts2ai.agents import make_agent  # noqa: E402
from sts2ai.bridges.live import LiveBridge  # noqa: E402
from sts2ai.core import GAME_OVER, MENU  # noqa: E402
from sts2ai.runner import play_run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--agent", default="rule", choices=["random", "rule", "linear_pg", "ppo"])
ap.add_argument("--model", default=None,
                help="既定: linear_pg は models/linear_pg.json、ppo は models/ppo_headless.pt")
ap.add_argument("--runs", type=int, default=1)
ap.add_argument("--url", default="http://localhost:15526")
ap.add_argument("--logs", default="logs/live")
ap.add_argument("--wait", action="store_true", help="ゲームが起動するまで待つ")
ap.add_argument("--raw-log", help="Mod から受け取った状態をそのまま保存する JSONL（調査用）")
args = ap.parse_args()

bridge = LiveBridge(args.url)
if args.wait and not bridge.health():
    print("ゲームの起動を待っています…", flush=True)
    while not bridge.health():
        time.sleep(3.0)
if not bridge.health():
    sys.exit("Mod に接続できません。ゲームを Mod 有効で起動してください。")
if args.model is None:
    args.model = "models/ppo_headless.pt" if args.agent == "ppo" else "models/linear_pg.json"
if args.raw_log:
    raw_file = open(args.raw_log, "a", encoding="utf-8")
    plain_observe = bridge.observe

    def observe():
        obs = plain_observe()
        if obs.screen != MENU:
            raw_file.write(json.dumps(obs.raw, ensure_ascii=False) + "\n")
            raw_file.flush()
        return obs
    bridge.observe = observe
agent = make_agent(args.agent, args.model)

for n in range(args.runs):
    print(f"ラン {n + 1}/{args.runs}: ゲームでランを開始してください（待機中）…")
    while True:
        obs = bridge.observe()
        if obs.screen not in (MENU, GAME_OVER) and obs.actions:
            break
        time.sleep(1.0)
    result = play_run(bridge, agent, obs, log_dir=args.logs, verbose=True)
    print("結果:", result)
    obs = bridge.observe()
    if obs.screen == GAME_OVER:
        bridge.menu_select("main_menu")
