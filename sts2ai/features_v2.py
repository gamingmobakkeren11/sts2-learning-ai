"""v2 features: the state as sets of entities (enemies, powers, relics, deck, hand).

``Encoder.state(obs)`` gives one integer vector (hashed ids, 0 = empty slot) and one float
vector, ``Encoder.actions(obs)`` one of each per legal action. The layout constants below
are shared with the network in ``agents/ppo_v2.py``.

Both bridges go through the same small accessors, so a value means the same thing in the
headless engine and in the real game. Card numbers come from ``card_table`` (id -> base
values, exported by the headless engine and stored in the model file) because the mod only
shows them as localized text. Anything a bridge cannot provide stays 0.
"""
from __future__ import annotations

import re
import zlib

import numpy as np

from . import core
from .core import Action, Observation
from .features import _enemies, _hand, _num, floor_in_act

N_DECK, N_HAND, N_RELICS, N_POWERS, N_ENEMIES, N_EPOW = 50, 10, 30, 12, 5, 6
CARD_VOCAB, ID_VOCAB = 4096, 2048
POWER_NAMES = ["STRENGTH", "DEXTERITY", "VULNERABLE", "WEAK", "FRAIL", "POISON", "ARTIFACT",
               "PLATING", "THORNS", "RITUAL", "INTANGIBLE", "REGEN", "VIGOR", "BARRICADE"]
INTENTS = ["attack", "defend", "buff", "debuff", "debuffstrong", "carddebuff", "statuscard",
           "summon", "stun", "sleep", "escape", "heal", "deathblow", "hidden", "unknown"]
CARD_TYPES = ["attack", "skill", "power", "status", "curse"]
RARITIES = ["basic", "common", "uncommon", "rare", "ancient", "event", "token"]
TARGETS = ["self", "anyenemy", "allenemies", "randomenemy"]
CARD_STATS = [("damage", 20), ("block", 20), ("cards", 3), ("energy", 2), ("hitcount", 3),
              ("repeat", 3), ("vulnerablepower", 3), ("weakpower", 3), ("strengthpower", 3),
              ("hploss", 5), ("calculationbase", 20), ("extradamage", 5)]
# hand_select (mod) and card_select are the same decision to the network.
SCREENS = [core.COMBAT, core.CARD_SELECT, core.CARD_REWARD, core.MAP, core.EVENT, core.REST,
           core.SHOP, core.BUNDLE_SELECT]
KINDS = ["play_card", "end_turn", "use_potion", "select_card", "pick_card", "skip",
         "choose_map_node", "choose_option", "buy", "proceed", "select_bundle"]
NODES = ["monster", "elite", "restsite", "shop", "treasure", "unknown", "boss", "ancient"]
SHOP = ["card", "relic", "potion", "card_removal"]
REST = ["heal", "smith"]

N_CARD_NUM = 2 + len(CARD_STATS) + len(CARD_TYPES) + len(RARITIES) + len(TARGETS) + 3
N_ENEMY_NUM = 7 + len(INTENTS) + len(POWER_NAMES)
N_DECK_NUM = 7 + len(CARD_TYPES)
N_GLOBAL = 16 + len(SCREENS) + 3 + len(POWER_NAMES) + N_DECK_NUM
N_ACTION_NUM = len(KINDS) + len(NODES) + len(SHOP) + len(REST) + 6 + N_CARD_NUM

# integer layout of the state: deck | deck upgraded | hand | relics | player powers | boss |
# enemy ids | enemy power ids
S_INT = 2 * N_DECK + N_HAND + N_RELICS + N_POWERS + 1 + N_ENEMIES + N_ENEMIES * N_EPOW
# float layout: global | player power amounts | enemy numbers | enemy power amounts
S_FLOAT = N_GLOBAL + N_POWERS + N_ENEMIES * N_ENEMY_NUM + N_ENEMIES * N_EPOW
A_INT = 5  # three cards | item (relic, potion, event option) | target enemy slot + 1
N_TURN_NUM = 4  # Crusher/Rocket: what an action does to the side the player looks at
A_FLOAT = N_ACTION_NUM + N_TURN_NUM

_IDX = {name: {v: i for i, v in enumerate(vocab)} for name, vocab in {
    "intent": INTENTS, "type": CARD_TYPES, "rarity": RARITIES, "target": TARGETS,
    "screen": SCREENS, "kind": KINDS, "node": NODES, "shop": SHOP, "rest": REST,
    "power": POWER_NAMES}.items()}
_HASH: dict[tuple[str, int], int] = {}


def norm_id(x) -> str:
    """CARD.BASH (engine) and BASH (mod) -> BASH."""
    return str(x or "").rsplit(".", 1)[-1].upper()


def _h(ident: str, vocab: int) -> int:
    if not ident:
        return 0
    k = (ident, vocab)
    if k not in _HASH:
        _HASH[k] = zlib.crc32(ident.encode("utf-8")) % (vocab - 1) + 1
    return _HASH[k]


def _hot(out: np.ndarray, pos: int, vocab: str, value) -> int:
    i = _IDX[vocab].get(str(value or "").lower() if vocab != "power" else value)
    if i is not None:
        out[pos + i] = 1.0
    return pos + len(_IDX[vocab])


def _upgraded(c: dict) -> bool:
    return bool(c.get("upgraded") or c.get("is_upgraded"))


def _power_list(ps) -> list[tuple[str, float]]:
    out = []
    for p in ps or []:
        if p.get("visible", True):
            out.append((norm_id(p.get("id")).removesuffix("_POWER"), _num(p.get("amount"))))
    return out


BEHIND = "_BEHIND"  # added to the id of the back-attack power of an enemy behind the player


def turned_to(powers) -> str | None:
    """The side ("Left"/"Right") the player looks at after targeting an enemy with these powers.

    Crusher and Rocket stand on both sides of the player, who turns to whoever was targeted
    last. The one behind the player does 50% more damage."""
    ids = {pid for pid, _ in _power_list(powers)}
    return next((s for s in ("Left", "Right") if f"BACK_ATTACK_{s.upper()}" in ids), None)


def _facing(raw: dict) -> str | None:
    """Which way the player looks, or None outside such a fight."""
    for p in raw.get("player_powers") or (raw.get("player") or {}).get("status") or []:
        if norm_id(p.get("id")).startswith("SURROUNDED"):
            return p.get("facing") or (raw.get("_ai") or {}).get("facing")
    return None


def _intent(it: dict) -> tuple[str, float, float]:
    """(type, damage per hit, hits) from either bridge."""
    t = str(it.get("type", "")).lower()
    if not (t.startswith("attack") or t == "deathblow"):
        return t, 0.0, 0.0
    if "damage" in it:
        return t, _num(it["damage"]), _num(it.get("hits"), 1.0)
    nums = re.findall(r"\d+", str(it.get("label", "")))
    return t, float(nums[0]) if nums else 0.0, float(nums[1]) if len(nums) > 1 else 1.0


def _damage(e: dict) -> float:
    return sum(d * h for _, d, h in map(_intent, e.get("intents") or []))


def after_turning(enemies: list[dict], facing: str, to: str) -> float:
    """Damage the enemies intend once the player looks at ``to``.

    The intents already include the 50% for the enemy behind the player, so only the enemies
    whose place changes have to be corrected."""
    total = 0.0
    for e in enemies:
        d, side = _damage(e), turned_to(e.get("powers") or e.get("status"))
        if side and to != facing:
            d = d / 1.5 if side == to else d * 1.5
        total += d
    return total


def _amount(x: float) -> float:
    return max(-3.0, min(3.0, x / 5.0))


class Encoder:
    def __init__(self, card_table: dict | None = None):
        self.table = card_table or {}
        self.facing = False  # mark the enemy behind the player (models trained with it)
        self._cache: dict[tuple, np.ndarray] = {}

    # --- cards -----------------------------------------------------------
    def _level(self, cid: str, upgraded: bool) -> dict:
        levels = (self.table.get(cid) or {}).get("levels") or [{}]
        return levels[1 if upgraded and len(levels) > 1 else 0]

    def card_numbers(self, c: dict) -> np.ndarray:
        """Static numbers of a card (by id and upgrade level)."""
        cid, up = norm_id(c.get("id")), _upgraded(c)
        key = (cid, up, c.get("type"), c.get("rarity"))
        v = self._cache.get(key)
        if v is None:
            info, lev = self.table.get(cid) or {}, self._level(cid, up)
            stats, kws = lev.get("stats") or {}, lev.get("keywords") or []
            v = np.zeros(N_CARD_NUM, dtype=np.float32)
            v[0], v[1] = 1.0, float(up)
            i = 2
            for name, scale in CARD_STATS:
                v[i] = _num(stats.get(name)) / scale
                i += 1
            i = _hot(v, i, "type", c.get("type") or info.get("type"))
            i = _hot(v, i, "rarity", c.get("rarity") or info.get("rarity"))
            i = _hot(v, i, "target", info.get("target") or c.get("target_type"))
            v[i] = float("Exhaust" in kws)
            v[i + 1] = float("Ethereal" in kws)
            v[i + 2] = _num(lev.get("cost")) / 3.0
            self._cache[key] = v
        return v

    @staticmethod
    def deck(obs: Observation) -> list[dict]:
        raw = obs.raw or {}
        return (raw.get("_ai") or {}).get("deck") or (raw.get("player") or {}).get("deck") or []

    def _deck_numbers(self, deck: list[dict]) -> np.ndarray:
        v = np.zeros(N_DECK_NUM, dtype=np.float32)
        if not deck:
            return v
        n, cost, playable = len(deck), 0.0, 0
        for c in deck:
            cid, up = norm_id(c.get("id")), _upgraded(c)
            info, lev = self.table.get(cid) or {}, self._level(cid, up)
            t = _IDX["type"].get(str(info.get("type", "")).lower())
            if t is not None:
                v[7 + t] += 1.0 / n
            if t is not None and t < 3:
                playable += 1
                cost += max(0.0, _num(lev.get("cost")))
            stats = lev.get("stats") or {}
            v[2] += float(up) / n
            v[3] += _num(stats.get("damage")) / n / 10.0
            v[4] += _num(stats.get("block")) / n / 10.0
            v[5] += _num(stats.get("cards")) / n
            v[6] += _num(stats.get("strengthpower")) / n
        v[0], v[1] = n / 30.0, cost / max(1, playable) / 2.0
        return v

    # --- state -----------------------------------------------------------
    def state(self, obs: Observation) -> tuple[np.ndarray, np.ndarray]:
        raw = obs.raw or {}
        player = raw.get("player") or {}
        ai = raw.get("_ai") or {}
        in_combat = obs.screen == core.COMBAT
        I = np.zeros(S_INT, dtype=np.int64)
        F = np.zeros(S_FLOAT, dtype=np.float32)
        enemies = _enemies(raw)[:N_ENEMIES] if in_combat else []
        facing = _facing(raw) if self.facing and in_combat else None
        hand = _hand(raw) if in_combat else []
        deck = self.deck(obs)

        # ids
        for k, c in enumerate(deck[:N_DECK]):
            I[k] = _h(norm_id(c.get("id")), CARD_VOCAB)
            I[N_DECK + k] = 1 + int(_upgraded(c))
        p = 2 * N_DECK
        for k, c in enumerate(hand[:N_HAND]):
            I[p + k] = _h(norm_id(c.get("id")), CARD_VOCAB)
        p += N_HAND
        for k, r in enumerate((player.get("relics") or [])[-N_RELICS:]):
            I[p + k] = _h(norm_id(r.get("id")), ID_VOCAB)
        p += N_RELICS
        powers = _power_list(raw.get("player_powers") or player.get("status")) if in_combat else []
        for k, (pid, amount) in enumerate(powers[:N_POWERS]):
            I[p + k] = _h(pid, ID_VOCAB)
            F[N_GLOBAL + k] = _amount(amount)
        p += N_POWERS
        boss = ai.get("boss") or ((raw.get("context") or {}).get("boss") or {}).get("id")
        I[p] = _h(norm_id(boss), ID_VOCAB)
        p += 1

        # enemies
        ef = N_GLOBAL + N_POWERS
        pf = ef + N_ENEMIES * N_ENEMY_NUM
        incoming = 0.0
        for k, e in enumerate(enemies):
            eid = norm_id(e.get("id")) or re.sub(r"_\d+$", "", norm_id(e.get("entity_id")))
            I[p + k] = _h(eid, ID_VOCAB)
            row = F[ef + k * N_ENEMY_NUM:ef + (k + 1) * N_ENEMY_NUM]
            hp = _num(e.get("hp"))
            dmg = hits = 0.0
            for it in e.get("intents") or []:
                t, d, h = _intent(it)
                _hot(row, 7, "intent", t)
                dmg += d * h
                hits += h
            incoming += dmg
            row[:7] = [1.0, hp / 100.0, hp / max(1.0, _num(e.get("max_hp"), 1)),
                       _num(e.get("block")) / 20.0, dmg / 30.0, hits / 5.0,
                       dmg / max(1.0, _num(obs.hp, 1))]
            side = turned_to(e.get("powers") or e.get("status")) if facing else None
            for j, (pid, amount) in enumerate(_power_list(e.get("powers") or e.get("status"))):
                if side and side != facing and pid == f"BACK_ATTACK_{side.upper()}":
                    pid, amount = pid + BEHIND, 5.0  # an amount of 5 is encoded as 1
                if j < N_EPOW:
                    I[p + N_ENEMIES + k * N_EPOW + j] = _h(pid, ID_VOCAB)
                    F[pf + k * N_EPOW + j] = _amount(amount)
                q = _IDX["power"].get(pid)
                if q is not None:
                    row[7 + len(INTENTS) + q] = _amount(amount)

        # global numbers
        hp, max_hp = _num(obs.hp), max(1.0, _num(obs.max_hp, 1))
        block = _num(player.get("block")) if in_combat else 0.0
        energy = _num(player.get("energy", raw.get("energy"))) if in_combat else 0.0
        potions = [x for x in player.get("potions") or [] if x]
        rnd = _num((raw.get("battle") or {}).get("round", raw.get("round"))) if in_combat else 0.0
        room = str(ai.get("room") or (raw.get("context") or {}).get("room_type") or "").lower()
        g = [hp / max_hp, hp / 100.0, max_hp / 100.0, _num(obs.gold) / 300.0,
             floor_in_act(obs) / 17.0, _num(obs.act, 1) / 3.0, block / 20.0, energy / 3.0,
             incoming / 30.0, max(0.0, incoming - block) / max(1.0, hp),
             float(in_combat and incoming - block >= hp), len(potions) / 3.0,
             len(player.get("relics") or []) / 10.0, min(rnd, 20.0) / 10.0,
             sum(_num(e.get("hp")) for e in enemies) / 100.0, len(hand) / 10.0]
        F[:len(g)] = g
        i = _hot(F, len(g), "screen", self._screen(obs))
        if in_combat:
            for k, r in enumerate(("monster", "elite", "boss")):
                F[i + k] = float(room == r)
        i += 3
        for pid, amount in powers:
            q = _IDX["power"].get(pid)
            if q is not None:
                F[i + q] = _amount(amount)
        i += len(POWER_NAMES)
        F[i:i + N_DECK_NUM] = self._deck_numbers(deck)
        return I, F

    @staticmethod
    def _screen(obs: Observation) -> str:
        return core.CARD_SELECT if obs.screen == core.HAND_SELECT else obs.screen

    # --- actions ---------------------------------------------------------
    def actions(self, obs: Observation) -> tuple[np.ndarray, np.ndarray]:
        n = len(obs.actions)
        I = np.zeros((n, A_INT), dtype=np.int64)
        F = np.zeros((n, A_FLOAT), dtype=np.float32)
        raw = obs.raw or {}
        in_combat = obs.screen == core.COMBAT
        enemies = _enemies(raw)[:N_ENEMIES] if in_combat else []
        hand = {c.get("index"): c for c in _hand(raw)}
        mine = dict(_power_list(raw.get("player_powers") or
                                (raw.get("player") or {}).get("status")))
        for k, a in enumerate(obs.actions):
            self._action(obs, a, I[k], F[k], enemies, hand, mine)
        facing = _facing(raw) if self.facing and in_combat else None
        if facing:
            now = after_turning(enemies, facing, facing)
            block = _num((raw.get("player") or {}).get("block"))
            for k in range(n):
                t = int(I[k, 4]) - 1
                to = (turned_to(enemies[t].get("powers") or enemies[t].get("status"))
                      if t >= 0 else None) or facing
                then = after_turning(enemies, facing, to)
                F[k, N_ACTION_NUM:] = [float(to != facing), then / 30.0, (then - now) / 10.0,
                                       max(0.0, then - block) / max(1.0, _num(obs.hp, 1))]
        return I, F

    def _action(self, obs, a: Action, I, F, enemies, hand, mine) -> None:
        p, raw = a.params, obs.raw or {}
        kind = "select_card" if a.kind == "confirm" else a.kind
        i = _hot(F, 0, "kind", kind)
        i = _hot(F, i, "node", p.get("node_type"))
        i = _hot(F, i, "shop", p.get("category"))
        i = _hot(F, i, "rest", p.get("option_id"))
        cards: list[dict] = []
        potion = None
        if a.kind == "play_card":
            cards = [hand.get(p.get("card_index")) or {}]
        elif a.kind == "use_potion":
            potion = next((x for x in (raw.get("player") or {}).get("potions") or []
                           if x and x.get("index", x.get("slot")) == p.get("potion_index")), {})
            I[3] = _h(norm_id(potion.get("id")), ID_VOCAB)
        elif a.kind in ("pick_card", "select_card"):
            ids = p.get("indices") or [p.get("index")]
            by = {c.get("index"): c for c in self._cards(raw)}
            cards = [by[j] for j in ids if j in by]
        elif a.kind == "select_bundle":
            src = raw.get("bundles") or (raw.get("bundle_select") or {}).get("bundles") or []
            b = next((x for x in src if x.get("index") == p.get("index")), {})
            cards = b.get("cards") or []
        elif a.kind == "buy":
            item = self._shop_item(raw, p)
            if p.get("category") == "card":
                cards = [{"id": item.get("card_id", item.get("id")), "type":
                          item.get("card_type", item.get("type")),
                          "rarity": item.get("card_rarity", item.get("rarity"))}]
            else:
                I[3] = _h(norm_id(item.get("relic_id") or item.get("potion_id")
                                  or item.get("id")), ID_VOCAB)
        elif a.kind == "choose_option" and obs.screen == core.EVENT:
            I[3] = _h(self._event_option(raw, p.get("index")), ID_VOCAB)

        # target and an estimate of the damage it would take
        target = None
        wants = (cards[0].get("target_type") if a.kind == "play_card" and cards
                 else (potion or {}).get("target_type"))
        if "target_index" in p and p["target_index"] < len(enemies):
            target = p["target_index"]
        elif wants == "AnyEnemy" and len(enemies) == 1:
            target = 0  # the headless bridge leaves the target out when there is one enemy
        if target is not None:
            I[4] = target + 1
        price = _num(p.get("price"))
        F[i] = price / 100.0
        F[i + 1] = price / max(1.0, _num(obs.gold, 1))
        if a.kind == "play_card" and cards:
            c = cards[0]
            F[i + 2] = _num(c.get("cost"), 3.0) / 3.0  # current cost ("X" counts as 3)
            lev = self._level(norm_id(c.get("id")), _upgraded(c)).get("stats") or {}
            dmg = _num(lev.get("damage"))
            if dmg > 0:
                dmg += mine.get("STRENGTH", 0.0)
                if "WEAK" in mine:
                    dmg *= 0.75
                if target is not None:
                    e = enemies[target]
                    ep = dict(_power_list(e.get("powers") or e.get("status")))
                    if "VULNERABLE" in ep:
                        dmg *= 1.5
                    dmg *= max(1.0, _num(lev.get("hitcount")), _num(lev.get("repeat")))
                    need = _num(e.get("hp")) + _num(e.get("block"))
                    F[i + 4] = float(dmg >= need)
                F[i + 3] = max(0.0, dmg) / 20.0
            blk = _num(lev.get("block"))
            if blk > 0:
                blk += mine.get("DEXTERITY", 0.0)
                F[i + 5] = max(0.0, blk * (0.75 if "FRAIL" in mine else 1.0)) / 20.0
        i += 6
        for k, c in enumerate(cards[:3]):
            I[k] = _h(norm_id(c.get("id")), CARD_VOCAB)
            F[i:i + N_CARD_NUM] += self.card_numbers(c) / min(3, len(cards))

    @staticmethod
    def _cards(raw: dict) -> list[dict]:
        for src in (raw.get("cards"), *((raw.get(k) or {}).get("cards") for k in
                                        ("card_select", "hand_select", "card_reward"))):
            if src:
                return src
        return []

    @staticmethod
    def _shop_item(raw: dict, p: dict) -> dict:
        shop = raw.get("shop") or raw.get("fake_merchant")
        items = (shop or {}).get("items") if shop else \
            raw.get({"card": "cards", "relic": "relics", "potion": "potions"}.get(
                p.get("category"), "")) or []
        return next((x for x in items or [] if x.get("index") == p.get("index")), {})

    @staticmethod
    def _event_option(raw: dict, index) -> str:
        """EVENT_ID:option number. Ancients offer random relics, so a number means nothing."""
        ev = raw.get("event")
        if ev:
            opts = ev.get("options") or []
            if ev.get("is_ancient") or any(o.get("is_proceed") for o in opts):
                return ""
            return f"{norm_id(ev.get('event_id'))}:{index}"
        opts = raw.get("options") or []
        key = str((opts[0] if opts else {}).get("text_key") or "")
        if not key:
            return ""
        name = key.split(".")[0]
        return "" if name in _ANCIENTS else f"{name}:{index}"


_ANCIENTS = {"NEOW", "TEZCATARA", "PAEL", "OROBAS", "VAKUU", "NONUPEIPE", "TANX", "DARV",
             "THE_ARCHITECT"}
