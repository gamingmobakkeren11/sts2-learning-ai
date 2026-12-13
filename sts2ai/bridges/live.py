"""Bridge to the real game through the STS2MCP mod (MIT).

The mod serves ``http://localhost:15526/api/v1/singleplayer``:
GET returns the current screen, POST ``{"action": ...}`` performs an action.
API reference: https://github.com/Gennadiyev/STS2MCP/blob/main/docs/raw-simplified.md
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any

from ..core import (
    BUNDLE_SELECT, CARD_REWARD, CARD_SELECT, COMBAT, EVENT, GAME_OVER, HAND_SELECT,
    MAP, MENU, OTHER, RELIC_SELECT, REST, REWARDS, SHOP, TREASURE, Action, Observation,
)
from ..features_v2 import turned_to

_SCREEN = {
    "monster": COMBAT, "elite": COMBAT, "boss": COMBAT,
    "hand_select": HAND_SELECT, "rewards": REWARDS, "card_reward": CARD_REWARD,
    "map": MAP, "event": EVENT, "rest_site": REST, "shop": SHOP,
    "fake_merchant": SHOP, "treasure": TREASURE, "card_select": CARD_SELECT,
    "bundle_select": BUNDLE_SELECT, "relic_select": RELIC_SELECT,
    "menu": MENU, "game_over": GAME_OVER,
}


def _a(kind: str, payload: dict[str, Any], label: str = "", **params: Any) -> Action:
    return Action(kind=kind, params=params, payload=payload, label=label)


class RunMemory:
    """Remembers what the mod shows only on some screens: the deck, the act boss, the room.

    The mod never lists the deck. At the start of a fight every card is in one of the piles,
    but pile cards only have a localized name, so names are matched to the ids seen on
    cards in hand, rewards, shops and selection screens. A name not seen yet keeps id "".
    """

    def __init__(self) -> None:
        self.ids: dict[str, str] = {}  # localized name (without "+") -> card id
        self.deck: list[tuple[str, bool]] = []
        self.boss: str | None = None
        self.room = ""
        self._fight: tuple | None = None
        self.facing = "Right"  # against Crusher and Rocket (the mod does not report it)
        self._run: tuple = (0, 0)

    @staticmethod
    def _name(c: dict) -> tuple[str, bool]:
        base, plus, _ = str(c.get("name") or "").partition("+")
        return base.strip(), bool(plus) or bool(c.get("is_upgraded"))

    def update(self, st: str, raw: dict) -> dict[str, Any]:
        run, player = raw.get("run") or {}, raw.get("player") or {}
        pos = (run.get("act") or 0, run.get("floor") or 0)
        if run:
            if pos < self._run:  # a new run started
                self.deck, self._fight = [], None
            if pos[0] != self._run[0]:
                self.boss = None
            self._run = pos
        hand = player.get("hand") or []
        known = list(hand)
        for key in ("card_reward", "card_select", "hand_select"):
            known += (raw.get(key) or {}).get("cards") or []
        for b in (raw.get("bundle_select") or {}).get("bundles") or []:
            known += b.get("cards") or []
        known += [{"id": it.get("card_id"), "name": it.get("card_name")}
                  for it in (raw.get("shop") or {}).get("items") or [] if it.get("card_id")]
        for c in known:
            if c.get("id"):
                self.ids[self._name(c)[0]] = c["id"]
        boss = (raw.get("map") or {}).get("boss") or {}
        self.boss = boss.get("id") or self.boss
        self.room = st
        fight = pos if st in ("monster", "elite", "boss") and player.get("draw_pile") is not None \
            else None
        if fight and fight != self._fight:
            self._fight = fight
            self.deck = [self._name(c) for c in hand + (player.get("draw_pile") or [])
                         + (player.get("discard_pile") or []) + (player.get("exhaust_pile") or [])]
        if st in ("monster", "elite", "boss"):
            sides = {turned_to(e.get("status"))
                     for e in (raw.get("battle") or {}).get("enemies") or []} - {None}
            if not sides:
                self.facing = "Right"
            elif len(sides) == 1:  # the other one died: the player turns to the survivor
                self.facing = sides.pop()
        return {"facing": self.facing, "deck": [{"id": self.ids.get(n, ""), "upgraded": up} for n, up in self.deck],
                "boss": self.boss, "room": self.room}


class LiveBridge:
    name = "live"

    def __init__(self, base_url: str = "http://localhost:15526", poll_interval: float = 0.3,
                 settle_timeout: float = 15.0, idle_timeout: float = 180.0):
        self.url = base_url.rstrip("/") + "/api/v1/singleplayer"
        self.poll_interval = poll_interval
        self.settle_timeout = settle_timeout  # how long to wait for an action to show
        # How long to wait for our turn. Enemy turns can take long (slow PC, game paused or in
        # the background); giving up there would abandon a run that is still going.
        self.idle_timeout = idle_timeout
        self._cs_selected = set()
        self._memory = RunMemory()

    # --- HTTP -----------------------------------------------------------
    def _request(self, method: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return json.loads(e.read().decode("utf-8") or "{}") | {"status": "error", "http": e.code}

    def health(self) -> bool:
        try:
            self._request("GET")
            return True
        except (urllib.error.URLError, OSError):
            return False

    # --- Bridge API -----------------------------------------------------
    def observe(self) -> Observation:
        """Poll until the game is on a screen where we can act."""
        deadline = time.monotonic() + self.idle_timeout
        while True:
            raw = self._request("GET")
            obs = self._parse(raw)
            if obs.actions and self._noop_actions and self._noop_key == self._state_key(raw):
                # Drop actions already tried on this exact state that changed nothing
                # (e.g. claiming a potion with full potion slots).
                kept = [a for a in obs.actions
                        if json.dumps(a.payload, sort_keys=True) not in self._noop_actions]
                obs.actions = kept or [a for a in obs.actions if a.kind in
                                       ("proceed", "end_turn", "skip", "confirm")] or obs.actions
            if obs.actions or obs.done or time.monotonic() > deadline:
                return obs
            time.sleep(self.poll_interval)

    def step(self, action: Action) -> Observation:
        before = self._request("GET")
        resp = self._request("POST", action.payload)
        if resp.get("status") == "error":
            # The state we chose from was stale (game busy, energy/hand changed mid-animation):
            # wait and re-read instead of aborting. Only give up after many errors in a row.
            self._errors_in_a_row = getattr(self, "_errors_in_a_row", 0) + 1
            if self._errors_in_a_row > 10:
                raise RuntimeError(f"action rejected: {action.payload} -> {resp}")
            time.sleep(self.poll_interval * 2)
            return self.observe()
        self._errors_in_a_row = 0
        if "target_index" in action.params:  # the player turns to the enemy that was targeted
            hit = next((e for e in (before.get("battle") or {}).get("enemies") or []
                        if e.get("entity_id") == action.payload.get("target")), {})
            self._memory.facing = turned_to(hit.get("status")) or self._memory.facing
        if (action.kind == "select_card" and before.get("state_type") == "card_select"
                and (before.get("card_select") or {}).get("screen_type") == "choose"):
            self._pick_one(before, action)
            return self.observe()
        if before.get("state_type") == "card_select" and action.kind in ("select_card", "confirm"):
            # Grid selection toggles a card but the state JSON does not say which cards are
            # selected, so there is nothing to wait for: track the selection ourselves.
            time.sleep(self.poll_interval * 2)
            if action.kind == "select_card":
                self._cs_selected.add(action.params.get("index"))
            else:
                after = self._request("GET")
                if self._signature(after, "confirm") == self._signature(before, "confirm"):
                    # Confirm did nothing: our idea of the selection was wrong. Start over.
                    self._cs_selected.clear()
                    self._cs_failed_confirms += 1
            return self.observe()
        if not self._wait_for_change(before, action):
            key = self._state_key(before)
            if key != self._noop_key:
                self._noop_key, self._noop_actions = key, set()
            self._noop_actions.add(json.dumps(action.payload, sort_keys=True))
        elif action.kind == "use_potion":
            # The potion leaves the belt before its card choice opens. Acting in between
            # (e.g. ending the turn) wastes the potion, so give the screen time to appear.
            deadline = time.monotonic() + self.potion_delay
            while time.monotonic() < deadline:
                if self._request("GET").get("state_type") != before.get("state_type"):
                    break
                time.sleep(self.poll_interval)
        return self.observe()

    potion_delay = 2.0  # seconds

    def _pick_one(self, before: dict, action: Action) -> None:
        """Pick on a "choose a card" screen: one click takes the card and closes the screen.
        Clicks are ignored while the screen is still opening, so repeat the same click until
        it closes (the agent must not see the screen again and choose something else)."""
        def same(raw: dict) -> bool:
            return (raw.get("state_type") == "card_select"
                    and raw.get("card_select") == before.get("card_select"))
        for attempt in range(5):
            if attempt:
                self._request("POST", action.payload)
            deadline = time.monotonic() + max(self.poll_interval * 5, 0.01)
            while time.monotonic() < deadline:
                time.sleep(self.poll_interval)
                if not same(self._request("GET")):
                    return

    # Actions that changed nothing on the state identified by _noop_key.
    _noop_key: str | None = None
    _noop_actions: set = frozenset()

    @staticmethod
    def _state_key(raw: dict) -> str:
        return json.dumps(raw, sort_keys=True, ensure_ascii=False)

    # --- card_select bookkeeping ------------------------------------------
    _cs_key: Any = None
    _won = False  # the ending of a won run was seen
    _cs_selected: set
    _cs_failed_confirms: int = 0

    @staticmethod
    def _needed_count(prompt: str) -> int:
        m = re.search(r"(\d+)\s*枚", prompt or "") or re.search(r"(?i)choose\s+(\d+)", prompt or "")
        return int(m.group(1)) if m else 1

    def _card_select_actions(self, cs: dict) -> list[Action]:
        cards = cs.get("cards", [])
        key = (cs.get("screen_type"), cs.get("prompt"), tuple(c.get("id") for c in cards))
        if key != self._cs_key:
            self._cs_key, self._cs_selected, self._cs_failed_confirms = key, set(), 0
        acts: list[Action] = []
        if cs.get("preview_showing") and cs.get("can_confirm"):
            # A choice is made and its preview (e.g. upgrade before/after) is shown:
            # the only way forward is to confirm. Selecting again just loops.
            return [_a("confirm", {"action": "confirm_selection"}, "confirm")]
        if self._cs_failed_confirms >= 3 and cs.get("can_cancel"):
            return [_a("skip", {"action": "cancel_selection"}, "skip")]
        need = min(self._needed_count(cs.get("prompt", "")), len(cards)) or 1
        if len(self._cs_selected) >= need and cs.get("can_confirm"):
            return [_a("confirm", {"action": "confirm_selection"}, "confirm")]
        for c in cards:
            if c["index"] in self._cs_selected:
                continue  # selecting again would un-select it
            acts.append(_a("select_card", {"action": "select_card", "index": c["index"]},
                           str(c.get("name")), index=c["index"]))
        if cs.get("can_cancel") or cs.get("can_skip"):
            acts.append(_a("skip", {"action": "cancel_selection"}, "skip"))
        return acts

    @staticmethod
    def _signature(raw: dict, kind: str) -> Any:
        st = raw.get("state_type")
        if kind == "end_turn":
            b = raw.get("battle") or {}
            return (st, b.get("round"), b.get("turn"), b.get("is_play_phase"))
        if kind == "play_card":
            p = raw.get("player") or {}
            return (st, p.get("energy"), len(p.get("hand") or []))
        if kind == "choose_map_node":
            return (st, (raw.get("run") or {}).get("floor"))
        return json.dumps(raw, sort_keys=True, ensure_ascii=False)

    def _wait_for_change(self, before: dict, action: Action) -> bool:
        """Poll until the state visibly changes after an action, so the same action
        is not sent twice while the game is still animating (end turn, map travel)."""
        sig = self._signature(before, action.kind)
        deadline = time.monotonic() + self.settle_timeout
        while time.monotonic() < deadline:
            time.sleep(self.poll_interval)
            if self._signature(self._request("GET"), action.kind) != sig:
                return True
        return False

    def close(self) -> None:
        pass

    # --- Parsing --------------------------------------------------------
    def _parse(self, raw: dict) -> Observation:
        st = raw.get("state_type", "unknown")
        screen = _SCREEN.get(st, OTHER)
        run = raw.get("run") or {}
        player = raw.get("player") or {}
        obs = Observation(screen=screen, act=run.get("act"), floor=run.get("floor"),
                          hp=player.get("hp"), max_hp=player.get("max_hp"),
                          gold=player.get("gold"), raw=raw)
        obs.actions = self._legal_actions(st, raw)
        obs.raw = {**raw, "_ai": self._memory.update(st, raw)}
        if screen == GAME_OVER:
            # The mod does not report win/loss. A won run goes through the Architect's ending,
            # which sets HP to 0, so HP says nothing; having reached that ending does.
            obs.victory = self._won
        elif screen != MENU:
            self._won = (raw.get("event") or {}).get("event_id") == "THE_ARCHITECT" or (
                self._won and st == "event")
        return obs

    def _legal_actions(self, st: str, raw: dict) -> list[Action]:
        acts: list[Action] = []
        if st in ("monster", "elite", "boss"):
            battle = raw.get("battle") or {}
            if not battle.get("is_play_phase", True) or battle.get("turn") != "player":
                return []
            enemies = [e for e in battle.get("enemies", []) if e.get("hp", 0) > 0]
            for c in (raw.get("player") or {}).get("hand", []):
                if not c.get("can_play"):
                    continue
                if c.get("target_type") == "AnyEnemy":
                    for ti, e in enumerate(enemies):
                        acts.append(_a("play_card",
                                       {"action": "play_card", "card_index": c["index"],
                                        "target": e["entity_id"]},
                                       f"{c.get('name')} -> {e.get('name')}",
                                       card_index=c["index"], target_index=ti))
                else:
                    acts.append(_a("play_card", {"action": "play_card", "card_index": c["index"]},
                                   str(c.get("name")), card_index=c["index"]))
            for q in (raw.get("player") or {}).get("potions") or []:
                if not q.get("can_use_in_combat") or "slot" not in q:
                    continue
                body = {"action": "use_potion", "slot": q["slot"]}
                if q.get("target_type") == "AnyEnemy":
                    for ti, e in enumerate(enemies):
                        acts.append(_a("use_potion", {**body, "target": e["entity_id"]},
                                       f"potion {q.get('name')} -> {e.get('name')}",
                                       potion_index=q["slot"], target_index=ti))
                else:
                    acts.append(_a("use_potion", body, f"potion {q.get('name')}",
                                   potion_index=q["slot"]))
            acts.append(_a("end_turn", {"action": "end_turn"}, "end turn"))
        elif st == "hand_select":
            hs = raw.get("hand_select") or {}
            confirm = {"action": "combat_confirm_selection"}
            if hs.get("can_confirm") and (hs.get("selected_cards") or not hs.get("cards")):
                acts.append(_a("confirm", confirm, "confirm"))
            else:
                for c in hs.get("cards", []):
                    acts.append(_a("select_card",
                                   {"action": "combat_select_card", "card_index": c["index"]},
                                   str(c.get("name")), index=c["index"]))
                if hs.get("can_confirm"):
                    # "Any number of cards" (Gambler's Brew): confirming now takes none. The
                    # engine offers this as "skip", so the network chooses the same way here.
                    acts.append(_a("skip", confirm, "select none"))
        elif st == "rewards":
            rw = raw.get("rewards") or {}
            for it in rw.get("items", []):
                acts.append(_a("claim_reward", {"action": "claim_reward", "index": it["index"]},
                               str(it.get("type")), index=it["index"], reward_type=it.get("type")))
            if rw.get("can_proceed", True):
                acts.append(_a("proceed", {"action": "proceed"}, "proceed"))
        elif st == "card_reward":
            cr = raw.get("card_reward") or {}
            for c in cr.get("cards", []):
                acts.append(_a("pick_card", {"action": "select_card_reward", "card_index": c["index"]},
                               str(c.get("name")), index=c["index"], card_id=c.get("id")))
            if cr.get("can_skip", True):
                acts.append(_a("skip", {"action": "skip_card_reward"}, "skip"))
        elif st == "map":
            for n in (raw.get("map") or {}).get("next_options", []):
                acts.append(_a("choose_map_node", {"action": "choose_map_node", "index": n["index"]},
                               str(n.get("type")), index=n["index"], node_type=n.get("type")))
        elif st == "event":
            ev = raw.get("event") or {}
            if ev.get("in_dialogue"):
                acts.append(_a("advance", {"action": "advance_dialogue"}, "advance"))
            else:
                for o in ev.get("options", []):
                    if o.get("is_locked"):
                        continue
                    acts.append(_a("choose_option", {"action": "choose_event_option", "index": o["index"]},
                                   str(o.get("title")), index=o["index"]))
        elif st == "rest_site":
            rs = raw.get("rest_site") or {}
            for o in rs.get("options", []):
                if o.get("is_enabled", True):
                    acts.append(_a("choose_option", {"action": "choose_rest_option", "index": o["index"]},
                                   str(o.get("name")), index=o["index"], option_id=str(o.get("id", "")).lower()))
            if rs.get("can_proceed"):
                acts.append(_a("proceed", {"action": "proceed"}, "proceed"))
        elif st in ("shop", "fake_merchant"):
            sh = raw.get(st) or raw.get("shop") or {}
            for it in sh.get("items", []):
                if it.get("is_stocked") and it.get("can_afford"):
                    acts.append(_a("buy", {"action": "shop_purchase", "index": it["index"]},
                                   f"{it.get('category')} {it.get('price')}g", index=it["index"],
                                   category=it.get("category"), price=it.get("price")))
            acts.append(_a("proceed", {"action": "proceed"}, "leave"))
        elif st == "treasure":
            tr = raw.get("treasure") or {}
            for r in tr.get("relics", []):
                acts.append(_a("claim_relic", {"action": "claim_treasure_relic", "index": r["index"]},
                               str(r.get("name")), index=r["index"]))
            acts.append(_a("proceed", {"action": "proceed"}, "proceed"))
        elif st == "card_select":
            acts.extend(self._card_select_actions(raw.get("card_select") or {}))
        elif st == "bundle_select":
            bs = raw.get("bundle_select") or {}
            if bs.get("preview_showing") or bs.get("can_confirm"):
                acts.append(_a("confirm", {"action": "confirm_bundle_selection"}, "confirm"))
            else:
                for b in bs.get("bundles", []):
                    acts.append(_a("select_bundle", {"action": "select_bundle", "index": b["index"]},
                                   f"bundle {b['index']}", index=b["index"]))
        elif st == "relic_select":
            rs = raw.get("relic_select") or {}
            for r in rs.get("relics", []):
                acts.append(_a("pick_relic", {"action": "select_relic", "index": r["index"]},
                               str(r.get("name")), index=r["index"]))
            if rs.get("can_skip", True):
                acts.append(_a("skip", {"action": "skip_relic_selection"}, "skip"))
        elif st == "crystal_sphere":
            # Minigame the headless engine cannot run: just open the middle cells first.
            cs = raw.get("crystal_sphere") or {}
            w, h = cs.get("grid_width") or 0, cs.get("grid_height") or 0
            cells = sorted(cs.get("clickable_cells") or [], key=lambda c: (
                abs(c["x"] - w / 2) + abs(c["y"] - h / 2)))
            if cs.get("can_proceed"):
                acts.append(_a("proceed", {"action": "crystal_sphere_proceed"}, "proceed"))
            else:
                for c in cells:
                    acts.append(_a("claim_relic", {"action": "crystal_sphere_click_cell",
                                                   "x": c["x"], "y": c["y"]},
                                   f"cell {c['x']},{c['y']}"))
        # menu / game_over / overlay: handled by the runner, not the agent.
        return acts

    # --- Run control (menu) --------------------------------------------
    def menu_select(self, option: str, seed: str | None = None) -> dict:
        body: dict[str, Any] = {"action": "menu_select", "option": option}
        if seed:
            body["seed"] = seed
        return self._request("POST", body)
