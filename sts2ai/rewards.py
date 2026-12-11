"""Per-step rewards, so the learner knows which part of a run went well or badly.

A run's final floor alone is too weak a signal (200 runs of REINFORCE on it did not
improve). The tracker turns consecutive observations into rewards:

* winning a fight: +COMBAT_WIN (elite +ELITE_WIN, boss +BOSS_WIN on top)
* losing HP: -(HP lost / max HP)
* dying: -DEATH, winning the run: +VICTORY
"""
from __future__ import annotations

from . import core
from .core import Observation
from .features import room_type

COMBAT_WIN = 0.3
ELITE_WIN = 0.7
BOSS_WIN = 2.0
DEATH = 1.0
VICTORY = 5.0
HP_LOSS = 1.0

# Screens that mean a fight is over (and was won, since the run goes on).
_AFTER_COMBAT = {core.CARD_REWARD, core.REWARDS, core.MAP, core.TREASURE, core.EVENT,
                 core.SHOP, core.REST, core.BUNDLE_SELECT, core.RELIC_SELECT}


class RewardTracker:
    def __init__(self) -> None:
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

    def _enter(self, obs: Observation) -> None:
        if obs.screen == core.COMBAT and self.combat_room is None:
            self.combat_room = room_type(obs) or "monster"
            self.combat_floor = obs.floor

    def step(self, obs: Observation) -> float:
        """Reward for arriving at ``obs`` (from the previous observation)."""
        r = 0.0
        hp = obs.hp
        # Divide by the larger max HP: events that cut max HP must not blow the reward up.
        max_hp = max(obs.max_hp or 1, self.prev_max or 1)
        if self.prev_hp is not None and hp is not None and hp < self.prev_hp:
            r -= HP_LOSS * min(1.0, (self.prev_hp - hp) / max(1, max_hp))
        if hp is not None:
            self.prev_hp = hp
        if obs.max_hp:
            self.prev_max = obs.max_hp
        if obs.done:
            r += VICTORY if obs.victory else -DEATH
            if obs.victory and self.combat_room is not None:
                r += self._won()
            return r
        if self.combat_room is not None and (
                obs.screen in _AFTER_COMBAT or (obs.floor is not None and self.combat_floor is not None
                                                and obs.floor != self.combat_floor)):
            r += self._won()
        self._enter(obs)
        return r

    def _won(self) -> float:
        room = self.combat_room or ""
        self.combat_room = None
        self.fights_won += 1
        r = COMBAT_WIN
        if "elite" in room:
            self.elites += 1
            r += ELITE_WIN
        elif "boss" in room:
            self.bosses += 1
            r += BOSS_WIN
        return r
