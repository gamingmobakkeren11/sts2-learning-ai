"""Bridge to the headless engine of sts2-cli (MIT, https://github.com/wuhao21/sts2-cli).

sts2-cli runs the real game DLLs (copied from the user's own Steam install by its
setup script) without graphics, speaking JSON lines over stdin/stdout. Many of
these can run in parallel, which is what makes learning from thousands of runs
practical. Game DLLs are never committed or distributed.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
from itertools import combinations
from typing import Any

from ..core import (
    BUNDLE_SELECT, CARD_REWARD, CARD_SELECT, COMBAT, EVENT, GAME_OVER, MAP, OTHER,
    REST, SHOP, Action, Observation,
)

_SCREEN = {
    "combat_play": COMBAT, "map_select": MAP, "event_choice": EVENT,
    "rest_site": REST, "card_reward": CARD_REWARD, "bundle_select": BUNDLE_SELECT,
    "card_select": CARD_SELECT, "shop": SHOP, "game_over": GAME_OVER,
}


def _a(kind: str, action: str, args: dict[str, Any] | None = None, label: str = "",
       **params: Any) -> Action:
    payload: dict[str, Any] = {"cmd": "action", "action": action}
    if args:
        payload["args"] = args
    return Action(kind=kind, params=params, payload=payload, label=label)


def _cost(card: dict) -> int:
    try:
        return int(card.get("cost", 0))
    except (TypeError, ValueError):  # "X" cost etc.
        return 0


def _find_dotnet() -> str:
    found = shutil.which("dotnet")
    if found:
        return found
    for p in (r"C:\Program Files\dotnet\dotnet.exe",
              os.path.expanduser("~/.dotnet/dotnet"), os.path.expanduser("~/.dotnet-arm64/dotnet")):
        if os.path.exists(p):
            return p
    return "dotnet"


# Screens on which a run can be dropped without restarting the engine.
_SAFE_TO_LEAVE = {"game_over", "map_select"}


class HeadlessBridge:
    name = "headless"

    def __init__(self, cli_dir: str, character: str = "Ironclad", seed: str | None = None,
                 timeout: float = 30.0, dotnet: str | None = None):
        self.cli_dir = os.path.abspath(cli_dir)
        self.character = character
        self.seed = seed
        self.timeout = timeout
        self.dotnet = dotnet or _find_dotnet()
        self.proc: subprocess.Popen | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._state: dict = {}
        # Actions the engine rejected in the current state (cleared when the state changes).
        self._rejected: set[str] = set()
        self._errors_in_a_row = 0
        # How often each event option was taken on the current floor (see _event_loops).
        self._event_floor: tuple | None = None
        self._event_count: dict[int, int] = {}

    # --- process --------------------------------------------------------
    def _start(self) -> None:
        # Run the already-built engine directly: much faster to start than `dotnet run`.
        built = os.path.join(self.cli_dir, "src", "Sts2Headless", "bin", "Debug", "net9.0",
                             "Sts2Headless.dll")
        if os.path.exists(built):
            cmd = [self.dotnet, built]
        else:
            project = os.path.join(self.cli_dir, "src", "Sts2Headless", "Sts2Headless.csproj")
            cmd = [self.dotnet, "run", "--no-build", "--project", project]
        self._lines = queue.Queue()
        # Engine diagnostics (stderr) are dropped unless STS2AI_ENGINE_LOG_DIR is set.
        log_dir = os.environ.get("STS2AI_ENGINE_LOG_DIR")
        err = subprocess.DEVNULL
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            err = open(os.path.join(log_dir, f"engine-{os.getpid()}-{int(time.time() * 1000)}.log"),
                       "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            cwd=self.cli_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=err, text=True, bufsize=1, encoding="utf-8",
            # Compact: leave out per-card upgrade previews, which nothing here reads.
            env={**os.environ, "STS2_HEADLESS_COMPACT": "1"},
        )
        if err is not subprocess.DEVNULL:
            err.close()  # the child keeps its own handle
        # Bind this process's stdout to this queue: an old engine's reader thread must not
        # push its end-of-stream marker into the queue of the engine that replaced it.
        threading.Thread(target=self._pump, args=(self.proc, self._lines), daemon=True).start()
        ready = self._read()
        if ready.get("type") != "ready":
            raise RuntimeError(f"headless engine did not start: {ready}")

    @staticmethod
    def _pump(proc: subprocess.Popen, lines: queue.Queue) -> None:
        assert proc.stdout
        try:
            for line in proc.stdout:
                lines.put(line)
        except (OSError, ValueError):
            pass
        lines.put(None)

    def _read(self) -> dict:
        while True:
            line = self._lines.get(timeout=self.timeout)
            if line is None:
                code = None
                if self.proc is not None:
                    try:
                        code = self.proc.wait(timeout=5)
                    except Exception:
                        pass
                raise RuntimeError(f"headless engine exited (code {code})")
            if line.startswith("{"):
                return json.loads(line)

    def _send(self, cmd: dict) -> dict:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write(json.dumps(cmd) + "\n")
        self.proc.stdin.flush()
        return self._read()

    def card_table(self) -> dict:
        """Card id -> type, rarity, target and numbers per upgrade level (needs the patch)."""
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        resp = self._send({"cmd": "list_cards"})
        if not resp.get("cards"):
            raise RuntimeError(f"engine cannot list cards (old sts2-cli patch?): {resp}")
        return resp["cards"]

    # --- Bridge API -----------------------------------------------------
    def reset(self, seed: str | None = None) -> Observation:
        return self._begin({"cmd": "start_run", "character": self.character,
                            "seed": seed or self.seed or os.urandom(4).hex()})

    def save(self, path: str) -> None:
        """Write the current run to ``path``. Only use it on the map screen."""
        resp = self._send({"cmd": "write_continue_save", "path": os.path.abspath(path)})
        if not resp.get("success"):
            raise RuntimeError(f"engine could not save: {resp}"[:300])

    def load(self, path: str, resume_room: bool = False) -> Observation:
        """Continue a run from a file written by ``save`` (needs the sts2-cli patch).

        ``resume_room``: the file was written by the real game, which saves when a room is
        entered; start that room from its beginning."""
        obs = self._begin({"cmd": "load_save", "path": os.path.abspath(path),
                           "resume_room": resume_room})
        if self._state.get("type") == "error":
            raise RuntimeError(f"engine could not load: {self._state}"[:300])
        return obs

    def reseed(self, seed: int) -> None:
        """Change what is still random in the current fight (draw order, enemy choices, ...).
        The hand and the shown intents stay (needs the sts2-cli patch)."""
        resp = self._send({"cmd": "reseed", "seed": int(seed)})
        if resp.get("type") != "ok":
            raise RuntimeError(f"engine could not reseed: {resp}"[:300])

    def _begin(self, cmd: dict) -> Observation:
        # A fight left in the middle keeps engine tasks waiting, and later fights in the same
        # process would then end at once. Use a fresh engine after an abandoned fight.
        if self._state and self._state.get("decision") not in _SAFE_TO_LEAVE:
            self.close()
        for attempt in range(2):
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            try:
                self._state = self._send(cmd)
                break
            except Exception:
                # The engine hung or died during the previous run: restart it once.
                self.close()
                if attempt:
                    raise
        self._rejected.clear()
        self._errors_in_a_row = 0
        self._event_floor, self._event_count = None, {}
        return self.observe()

    def observe(self) -> Observation:
        # 'unknown' is a transitional screen: auto-proceed.
        for _ in range(20):
            if self._state.get("decision") != "unknown":
                break
            self._state = self._send({"cmd": "action", "action": "proceed"})
        return self._parse(self._state)

    def _event_loops(self, s: dict, index: int) -> bool:
        """True when an event option keeps bringing us back to the same event.

        The Crystal Sphere is a minigame the engine cannot play without a screen: its options
        return to the event (only the gold is gone), which trapped runs until the step limit.
        Some events repeat on purpose (Slippery Bridge), so others get several tries."""
        if self._event_floor != self._floor_key(s):
            return False
        key = str(((s.get("options") or [{}])[0]).get("text_key") or "")
        limit = 1 if key.startswith("CRYSTAL_SPHERE.") else 8
        return self._event_count.get(index, 0) >= limit

    @staticmethod
    def _floor_key(s: dict) -> tuple:
        ctx = s.get("context") or {}
        return ctx.get("act"), ctx.get("floor"), s.get("event_name")

    def step(self, action: Action) -> Observation:
        if self._state.get("decision") == "event_choice" and "index" in action.params:
            key = self._floor_key(self._state)
            if key != self._event_floor:
                self._event_floor, self._event_count = key, {}
            i = action.params["index"]
            self._event_count[i] = self._event_count.get(i, 0) + 1
        resp = self._send(action.payload)
        for _ in range(10):
            # The engine's turn transition stalled; retrying is safe (a retried end_turn
            # is not applied twice) and usually returns the next decision.
            if resp.get("error_code") != "combat_turn_timeout":
                break
            time.sleep(0.2)
            resp = self._send(action.payload)
        if resp.get("type") == "error":
            # The state we acted on may be stale (e.g. a selection already resolved):
            # re-read it, and if it moved on, continue from there.
            fresh = self._send({"cmd": "get_state"})
            if fresh.get("type") != "error" and fresh != self._state:
                self._errors_in_a_row = 0
                self._rejected.clear()
                self._state = fresh
                return self.observe()
            # Keep the current state, drop this action from the legal list and let the
            # agent choose again. Give up only when the engine keeps refusing.
            self._errors_in_a_row += 1
            if self._errors_in_a_row > 20:
                raise RuntimeError(f"action rejected: {action.payload} -> {resp}")
            self._rejected.add(json.dumps(action.payload, sort_keys=True))
            return self.observe()
        self._errors_in_a_row = 0
        if resp == self._state:
            # The action was accepted but changed nothing (e.g. a shop service that is no
            # longer available): treat it like a rejection so the agent cannot loop on it.
            self._rejected.add(json.dumps(action.payload, sort_keys=True))
            return self.observe()
        self._rejected.clear()
        self._state = resp
        return self.observe()

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self._send({"cmd": "quit"})
            except Exception:
                pass
            self.proc.kill()
        self.proc = None

    # --- parsing --------------------------------------------------------
    def _parse(self, s: dict) -> Observation:
        decision = s.get("decision", "")
        screen = _SCREEN.get(decision, OTHER)
        ctx = s.get("context") or {}
        player = s.get("player") or {}
        obs = Observation(screen=screen, act=ctx.get("act", s.get("act")),
                          floor=ctx.get("floor", s.get("floor")), hp=player.get("hp"),
                          max_hp=player.get("max_hp"), gold=player.get("gold"), raw=s)
        if screen == GAME_OVER:
            obs.victory = bool(s.get("victory", False))
        acts = self._legal_actions(decision, s)
        if self._rejected:
            kept = [a for a in acts if json.dumps(a.payload, sort_keys=True) not in self._rejected]
            acts = kept or [a for a in acts if a.kind in ("end_turn", "proceed", "skip")] or acts
        obs.actions = acts
        return obs

    def _legal_actions(self, d: str, s: dict) -> list[Action]:
        acts: list[Action] = []
        if d == "combat_play":
            energy = s.get("energy", 0)
            enemies = [e for e in s.get("enemies", []) if e.get("hp", 1) > 0]
            for c in s.get("hand", []):
                if not c.get("can_play") or _cost(c) > energy:
                    continue
                if c.get("target_type") == "AnyEnemy" and not enemies:
                    continue  # between two phases of a boss: nobody to aim at
                if c.get("target_type") == "AnyEnemy" and len(enemies) > 1:
                    for ti, e in enumerate(enemies):
                        acts.append(_a("play_card", "play_card",
                                       {"card_index": c["index"], "target_index": ti},
                                       f"{c.get('name')} -> {e.get('name')}",
                                       card_index=c["index"], target_index=ti))
                else:
                    acts.append(_a("play_card", "play_card", {"card_index": c["index"]},
                                   str(c.get("name")), card_index=c["index"]))
            # Potions (do not cost energy).
            for p in (s.get("player") or {}).get("potions", []) or []:
                if p is None or "index" not in p:
                    continue
                if p.get("target_type") == "AnyEnemy" and not enemies:
                    continue
                if p.get("target_type") == "AnyEnemy" and len(enemies) > 1:
                    for ti, e in enumerate(enemies):
                        acts.append(_a("use_potion", "use_potion",
                                       {"potion_index": p["index"], "target_index": ti},
                                       f"potion {p.get('name')} -> {e.get('name')}",
                                       potion_index=p["index"], target_index=ti))
                else:
                    acts.append(_a("use_potion", "use_potion", {"potion_index": p["index"]},
                                   f"potion {p.get('name')}", potion_index=p["index"]))
            acts.append(_a("end_turn", "end_turn", label="end turn"))
        elif d == "map_select":
            for i, ch in enumerate(s.get("choices", [])):
                acts.append(_a("choose_map_node", "select_map_node",
                               {"col": ch["col"], "row": ch["row"]}, str(ch.get("type")),
                               index=i, node_type=ch.get("type")))
        elif d in ("event_choice", "rest_site"):
            for o in s.get("options", []):
                if o.get("is_locked") or not o.get("is_enabled", True):
                    continue
                if d == "event_choice" and self._event_loops(s, o["index"]):
                    continue
                acts.append(_a("choose_option", "choose_option", {"option_index": o["index"]},
                               str(o.get("title") or o.get("name") or o.get("option_id")),
                               index=o["index"], option_id=str(o.get("option_id", "")).lower()))
            if not acts:
                acts.append(_a("proceed", "leave_room", label="leave"))
        elif d == "card_reward":
            for c in s.get("cards", []):
                acts.append(_a("pick_card", "select_card_reward", {"card_index": c["index"]},
                               str(c.get("name")), index=c["index"], card_id=c.get("id")))
            acts.append(_a("skip", "skip_card_reward", label="skip"))
        elif d == "bundle_select":
            for i, _b in enumerate(s.get("bundles", [])):
                acts.append(_a("select_bundle", "select_bundle", {"bundle_index": i},
                               f"bundle {i}", index=i))
        elif d == "card_select":
            cards = s.get("cards", [])
            lo = int(s.get("min_select", 1) or 0)
            hi = int(s.get("max_select", 1) or 1)
            k = max(1, min(lo if lo > 0 else 1, len(cards)))
            # v1: enumerate k-card combinations (k is usually 1 or 2).
            for combo in list(combinations([c["index"] for c in cards], k))[:64]:
                acts.append(_a("select_card", "select_cards",
                               {"indices": ",".join(map(str, combo))},
                               "+".join(str(cards[i].get("name")) for i in combo
                                        if i < len(cards)), indices=list(combo)))
            if lo == 0 or not cards:
                acts.append(_a("skip", "skip_select", label="skip"))
            _ = hi
        elif d == "shop":
            gold = (s.get("player") or {}).get("gold", 0)
            for c in s.get("cards", []):
                if c.get("is_stocked") and c.get("cost", 1e9) <= gold:
                    acts.append(_a("buy", "buy_card", {"card_index": c["index"]},
                                   f"card {c.get('name')}", category="card",
                                   index=c["index"], price=c.get("cost")))
            for r in s.get("relics", []):
                if r.get("is_stocked") and r.get("cost", 1e9) <= gold:
                    acts.append(_a("buy", "buy_relic", {"relic_index": r["index"]},
                                   f"relic {r.get('name')}", category="relic",
                                   index=r["index"], price=r.get("cost")))
            for p in s.get("potions", []):
                if p.get("is_stocked") and p.get("cost", 1e9) <= gold:
                    acts.append(_a("buy", "buy_potion", {"potion_index": p["index"]},
                                   f"potion {p.get('name')}", category="potion",
                                   index=p["index"], price=p.get("cost")))
            rc = s.get("card_removal_cost")
            if rc is not None and rc <= gold:
                acts.append(_a("buy", "remove_card", label=f"remove card {rc}g",
                               category="card_removal", price=rc))
            acts.append(_a("proceed", "leave_room", label="leave"))
        return acts
