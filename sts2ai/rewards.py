"""Per-step rewards, so the learner knows which part of a run went well or badly.

A run's final floor alone is too weak a signal (200 runs of REINFORCE on it did not
improve). The tracker turns consecutive observations into rewards:

* winning a fight: +combat (elite +elite, boss +boss on top)
* losing HP: -hp_loss * (HP lost / max HP)
* dying: -death, winning the run: +victory

The ``boss`` scheme keeps the same events but makes an elite worth less than half the HP bar
(with the standard one, winning an elite fight pays even at the cost of all HP) and makes
bosses and the run victory count for more. Its numbers are halved overall so that the
returns stay in the range the value network is used to.

The ``damage`` scheme is ``boss`` plus a reward for the damage dealt to a boss, win or lose.
Act 3 bosses are lost more than 80% of the time, so without it almost every fight (and the
deck that went into it) looks equally bad.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import core
from .core import Observation
from .features import _enemies, _num, room_type


@dataclass(frozen=True)
class Scheme:
    combat: float
    elite: float  # on top of combat
    boss: float  # on top of combat
    death: float
    victory: float
    hp_loss: float  # for losing the whole HP bar
    damage: float = 0.0  # for dealing a whole boss fight's worth of damage


SCHEMES = {
    "standard": Scheme(combat=0.3, elite=0.7, boss=2.0, death=1.0, victory=5.0, hp_loss=1.0),
    "boss": Scheme(combat=0.15, elite=0.05, boss=1.5, death=0.5, victory=5.0, hp_loss=0.5),
    "damage": Scheme(combat=0.15, elite=0.05, boss=1.0, death=0.5, victory=4.5, hp_loss=0.5,
                     damage=1.0),
}
# Damage it takes to win a boss fight, all phases and helpers included (about the median).
BOSS_DAMAGE = {1: 250.0, 2: 400.0, 3: 520.0}

# Screens that mean a fight is over (and was won, since the run goes on).
_AFTER_COMBAT = {core.CARD_REWARD, core.REWARDS, core.MAP, core.TREASURE, core.EVENT,
                 core.SHOP, core.REST, core.BUNDLE_SELECT, core.RELIC_SELECT}


class RewardTracker:
    def __init__(self, scheme: str = "standard") -> None:
        self.s = SCHEMES[scheme]
        self.reset(None)

    def reset(self, obs: Observation | None) -> None:
        self.prev_hp = obs.hp if obs else None
        self.prev_max = obs.max_hp if obs else None
        self.combat_room: str | None = None
        self.combat_floor = None
        self.fights_won = 0
        self.elites = 0
        self.bosses = 0
        if obs is not None:
            self._enter(obs)
            self._hit(obs)

    def _enter(self, obs: Observation) -> None:
        if obs.screen == core.COMBAT and self.combat_room is None:
            self.combat_room = room_type(obs) or "monster"
            self.combat_floor = obs.floor
            self.boss_damage = 0.0
            self.boss_hp = None
            self.boss_total = BOSS_DAMAGE.get(obs.act, 520.0)

    def _hit(self, obs: Observation) -> float:
        """Reward for the HP the enemies of a boss fight lost since the last observation."""
        if not self.s.damage or obs.screen != core.COMBAT or "boss" not in (self.combat_room or ""):
            return 0.0
        hp = sum(_num(e.get("hp")) for e in _enemies(obs.raw or {}))
        old, self.boss_hp = self.boss_hp, hp
        return self._credit(max(0.0, old - hp)) if old is not None else 0.0

    def _credit(self, damage: float) -> float:
        new = min(self.boss_total, self.boss_damage + damage)
        r = self.s.damage * (new - self.boss_damage) / self.boss_total
        self.boss_damage = new
        return r

    def step(self, obs: Observation) -> float:
        """Reward for arriving at ``obs`` (from the previous observation)."""
        r = 0.0
        hp = obs.hp
        # Divide by the larger max HP: events that cut max HP must not blow the reward up.
        max_hp = max(obs.max_hp or 1, self.prev_max or 1)
        if self.prev_hp is not None and hp is not None and hp < self.prev_hp:
            r -= self.s.hp_loss * min(1.0, (self.prev_hp - hp) / max(1, max_hp))
        if hp is not None:
            self.prev_hp = hp
        if obs.max_hp:
            self.prev_max = obs.max_hp
        if obs.done:
            r += self.s.victory if obs.victory else -self.s.death
            if obs.victory and self.combat_room is not None:
                r += self._won()
            return r
        if self.combat_room is not None and (
                obs.screen in _AFTER_COMBAT or (obs.floor is not None and self.combat_floor is not None
                                                and obs.floor != self.combat_floor)):
            r += self._won()
        self._enter(obs)
        return r + self._hit(obs)

    def _won(self) -> float:
        room = self.combat_room or ""
        self.combat_room = None
        self.fights_won += 1
        r = self.s.combat
        if "elite" in room:
            self.elites += 1
            r += self.s.elite
        elif "boss" in room:
            self.bosses += 1
            r += self.s.boss + self._credit(self.boss_total)  # a win counts as all damage
        return r
