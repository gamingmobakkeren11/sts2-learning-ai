"""Simple hand-written strategy. Baseline to compare learning agents against."""
from __future__ import annotations

import random

from .. import core
from ..core import Observation
from ..features import _enemies, _hand, _incoming_damage, _num

_NODE_PREF = {"monster": 3, "event": 3, "unknown": 3, "restsite": 2, "shop": 1,
              "treasure": 4, "elite": 1, "boss": 5}


class RandomAgent:
    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def choose(self, obs: Observation) -> int:
        return self.rng.randrange(len(obs.actions))

    def end_run(self, result: dict) -> None:
        pass


class RuleAgent:
    name = "rule"

    def choose(self, obs: Observation) -> int:
        acts = obs.actions
        hp_ratio = _num(obs.hp) / max(1.0, _num(obs.max_hp, 1))

        def first(pred, default=0):
            return next((i for i, a in enumerate(acts) if pred(a)), default)

        if obs.screen == core.COMBAT:
            hand = {c.get("index"): c for c in _hand(obs.raw)}
            enemies = _enemies(obs.raw)
            incoming = _incoming_damage(enemies)
            block = _num((obs.raw.get("player") or {}).get("block", obs.raw.get("block")))
            need_block = incoming - block > 0 and hp_ratio < 0.6

            def score(a):
                if a.kind == "end_turn":
                    return -1.0
                c = hand.get(a.params.get("card_index"), {})
                t = str(c.get("type", "")).lower()
                s = {"power": 3.0, "attack": 2.0, "skill": 1.5}.get(t, 0.5)
                if need_block and t == "skill":
                    s += 2.0
                ti = a.params.get("target_index")
                if ti is not None and ti < len(enemies):
                    s += 1.0 - _num(enemies[ti].get("hp")) / 100.0  # focus weakest
                return s

            return max(range(len(acts)), key=lambda i: score(acts[i]))
        if obs.screen == core.MAP:
            return max(range(len(acts)), key=lambda i: _NODE_PREF.get(
                str(acts[i].params.get("node_type", "")).lower(), 0)
                + (2 if hp_ratio > 0.7 and str(acts[i].params.get("node_type")).lower() == "elite" else 0))
        if obs.screen == core.REST:
            want = "heal" if hp_ratio < 0.5 else "smith"
            return first(lambda a: a.params.get("option_id") in (want, "rest" if want == "heal" else want))
        if obs.screen == core.REWARDS:
            return first(lambda a: a.kind == "claim_reward", first(lambda a: a.kind == "proceed"))
        if obs.screen == core.CARD_REWARD:
            return 0
        if obs.screen == core.SHOP:
            return first(lambda a: a.params.get("category") == "card_removal",
                         first(lambda a: a.params.get("category") == "relic",
                               first(lambda a: a.kind == "proceed")))
        if obs.screen in (core.TREASURE, core.RELIC_SELECT):
            return first(lambda a: a.kind in ("claim_relic", "pick_relic"))
        if obs.screen == core.HAND_SELECT:
            return first(lambda a: a.kind == "confirm", 0)
        return 0

    def end_run(self, result: dict) -> None:
        pass
