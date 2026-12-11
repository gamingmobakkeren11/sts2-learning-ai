"""Hand-made feature vector for one (observation, action) pair.

v1 uses a small fixed vector so a linear policy can learn quickly from few runs.
Later versions replace this with an entity-token encoder + transformer.
"""
from __future__ import annotations

import numpy as np

from . import core
from .core import Action, Observation

SCREENS = [core.COMBAT, core.HAND_SELECT, core.REWARDS, core.CARD_REWARD, core.MAP,
           core.EVENT, core.REST, core.SHOP, core.TREASURE, core.CARD_SELECT,
           core.BUNDLE_SELECT, core.RELIC_SELECT, core.OTHER]
KINDS = ["play_card", "end_turn", "select_card", "confirm", "claim_reward", "proceed",
         "pick_card", "skip", "choose_map_node", "choose_option", "advance", "buy",
         "claim_relic", "select_bundle", "pick_relic", "use_potion"]
NODE_TYPES = ["monster", "elite", "restsite", "shop", "treasure", "unknown", "boss", "event"]
CARD_TYPES = ["attack", "skill", "power", "status", "curse"]
SHOP_CATS = ["card", "relic", "potion", "card_removal"]
REWARD_TYPES = ["gold", "potion", "relic", "card", "special_card", "card_removal"]
REST_OPTS = ["rest", "heal", "smith"]


def _onehot(value, vocab) -> list[float]:
    v = str(value or "").lower()
    return [1.0 if v == x else 0.0 for x in vocab]


def _num(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _hand(raw: dict) -> list[dict]:
    return (raw.get("player") or {}).get("hand") or raw.get("hand") or []


def _enemies(raw: dict) -> list[dict]:
    es = (raw.get("battle") or {}).get("enemies") or raw.get("enemies") or []
    return [e for e in es if _num(e.get("hp"), 1) > 0]


def _incoming_damage(enemies: list[dict]) -> float:
    total = 0.0
    for e in enemies:
        for it in e.get("intents") or []:
            if str(it.get("type", "")).lower().startswith("attack"):
                if "damage" in it:  # headless (sts2-cli): {"damage": 11, "hits": 2, "total_damage": 22}
                    total += _num(it.get("total_damage"), _num(it.get("damage")) * _num(it.get("hits"), 1.0))
                    continue
                # live mod: label is e.g. "11" or "5x2"
                parts = str(it.get("label", "0")).lower().replace("×", "x").split("x")
                dmg = _num(parts[0])
                hits = _num(parts[1], 1.0) if len(parts) > 1 else 1.0
                total += dmg * hits
        if "intent_damage" in e:  # headless format
            total += _num(e.get("intent_damage"))
    return total


def featurize(obs: Observation, a: Action) -> np.ndarray:
    raw = obs.raw
    hp_ratio = _num(obs.hp) / max(1.0, _num(obs.max_hp, 1))
    p = a.params
    card = {}
    if "card_index" in p:
        card = next((c for c in _hand(raw) if c.get("index") == p["card_index"]), {})
    enemies = _enemies(raw) if obs.screen == core.COMBAT else []
    target = enemies[p["target_index"]] if "target_index" in p and p["target_index"] < len(enemies) else {}
    player = raw.get("player") or {}
    block = _num(player.get("block", raw.get("block")))
    energy = _num(player.get("energy", raw.get("energy")))
    incoming = _incoming_damage(enemies)

    f: list[float] = [1.0, hp_ratio, _num(obs.floor) / 50.0, _num(obs.act) / 3.0,
                      _num(obs.gold) / 300.0]
    f += _onehot(obs.screen, SCREENS)
    f += _onehot(a.kind, KINDS)
    # combat
    f += [energy / 3.0, block / 20.0, incoming / 30.0,
          max(0.0, incoming - block) / max(1.0, _num(obs.hp, 1)),
          _num(card.get("cost")) / 3.0, len(enemies) / 3.0]
    f += _onehot(card.get("type"), CARD_TYPES)
    f += [_num(target.get("hp")) / max(1.0, _num(target.get("max_hp"), 1)),
          _num(target.get("hp")) / 100.0]
    # map / shop / rewards / rest
    f += _onehot(p.get("node_type"), NODE_TYPES)
    f += _onehot(p.get("category"), SHOP_CATS)
    f += [_num(p.get("price")) / max(1.0, _num(obs.gold, 1))]
    f += _onehot(p.get("reward_type"), REWARD_TYPES)
    f += [x * (1 - hp_ratio) for x in _onehot(p.get("option_id"), REST_OPTS)]
    return np.asarray(f, dtype=np.float32)


FEATURE_DIM = None


def feature_dim() -> int:
    global FEATURE_DIM
    if FEATURE_DIM is None:
        dummy = Observation(screen=core.MAP, act=1, floor=1, hp=1, max_hp=1, gold=0, raw={})
        FEATURE_DIM = len(featurize(dummy, Action("proceed", {}, {})))
    return FEATURE_DIM
