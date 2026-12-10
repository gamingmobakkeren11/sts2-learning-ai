"""Check that the STS2MCP mod is reachable and print the current screen + legal actions."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sts2ai.bridges.live import LiveBridge  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:15526")
ap.add_argument("--dump", help="save the raw state JSON to this file")
args = ap.parse_args()

b = LiveBridge(args.url, settle_timeout=0)
if not b.health():
    sys.exit(f"Mod に接続できません: {args.url}  ゲームを Mod 有効で起動しているか確認してください。")
obs = b.observe()
print(f"screen={obs.screen} raw_state={obs.raw.get('state_type')} act={obs.act} floor={obs.floor} "
      f"hp={obs.hp}/{obs.max_hp} gold={obs.gold}")
for i, a in enumerate(obs.actions):
    print(f"  [{i}] {a.kind:16s} {a.label}")
if args.dump:
    with open(args.dump, "w", encoding="utf-8") as f:
        json.dump(obs.raw, f, ensure_ascii=False, indent=2)
    print(f"saved {args.dump}")
