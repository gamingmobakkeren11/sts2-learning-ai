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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="rule", choices=["random", "rule", "linear_pg", "ppo"])
    ap.add_argument("--model", default=None,
                    help="既定: linear_pg は models/linear_pg.json、ppo は models/ppo_headless.pt")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--url", default="http://localhost:15526")
    ap.add_argument("--logs", default="logs/live")
    ap.add_argument("--wait", action="store_true", help="ゲームが起動するまで待つ")
    ap.add_argument("--raw-log", help="Mod から受け取った状態をそのまま保存する JSONL（調査用）")
    ap.add_argument("--lookahead", metavar="STS2_CLI_DIR",
                    help="2・3 幕ボス戦で先読みする（ヘッドレスエンジン sts2-cli のフォルダ。--agent ppo 用）")
    ap.add_argument("--rest-before-boss", action="store_true",
                    help="3 幕ボス直前の休憩所で、HP が 80%% 未満なら休む")
    ap.add_argument("--auto-start", action="store_true",
                    help="メインメニューから新しいラン（シングルプレイ・スタンダード）を自動で始める")
    ap.add_argument("--character", default="IRONCLAD", help="--auto-start で選ぶキャラクター")
    ap.add_argument("--lookahead-every-fight", action="store_true",
                    help="ボス戦だけでなく、すべての戦闘で先読みする")
    ap.add_argument("--lookahead-strong", action="store_true",
                    help="先読みを強くする（試す手と未来を増やす。1 手あたりの時間は約 1.35 倍）")
    ap.add_argument("--lookahead-workers", type=int, default=5, help="先読みの並列数")
    ap.add_argument("--lookahead-seconds", type=float, default=15.0,
                    help="1 回の先読みにかける時間の上限（超えたら通常の AI の手を使う）")
    args = ap.parse_args()
    if args.lookahead and args.agent != "ppo":
        ap.error("--lookahead は --agent ppo と一緒に使ってください")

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
    if args.rest_before_boss:
        from sts2ai.agents.rest_rule import RestBeforeBoss
        agent = RestBeforeBoss(agent)
    if args.lookahead:
        from sts2ai.bridges.headless import HeadlessBridge
        from sts2ai.lookahead import LookaheadAgent, Pool
        from sts2ai.search import STRONG
        agent = LookaheadAgent(
            agent, bridge, HeadlessBridge(args.lookahead),
            Pool(args.lookahead, args.model, args.lookahead_workers, args.lookahead_seconds),
            every_fight=args.lookahead_every_fight, log=lambda m: print(m, flush=True),
            search_size=STRONG if args.lookahead_strong else None)
    try:
        play(args, bridge, agent)
    finally:
        if args.lookahead:
            agent.close()


def play(args, bridge, agent) -> None:
    for n in range(args.runs):
        print(f"ラン {n + 1}/{args.runs}: ランの開始を待っています…", flush=True)
        tried = 0.0
        while True:
            if not bridge.health():  # the game was closed: wait for it to come back
                time.sleep(3.0)
                continue
            try:
                obs = bridge.observe()
            except OSError:  # includes URLError: the game is closing or starting
                time.sleep(3.0)
                continue
            if obs.screen not in (MENU, GAME_OVER) and obs.actions:
                break
            if args.auto_start and time.monotonic() - tried > 20.0:
                from sts2ai.live_menu import start_run
                try:
                    how = start_run(bridge, args.character, log=lambda m: print(m, flush=True))
                except OSError:
                    how = "no connection"
                if how != "started":
                    print(f"[自動開始] できませんでした（{how}）。少し待ってもう一度試します", flush=True)
                tried = time.monotonic()
                continue
            time.sleep(1.0)
        result = play_run(bridge, agent, obs, log_dir=args.logs, verbose=True)
        print("結果:", result)
        obs = bridge.observe()
        if obs.screen == GAME_OVER:
            bridge.menu_select("main_menu")


if __name__ == "__main__":  # the look-ahead starts processes that import this file
    main()
