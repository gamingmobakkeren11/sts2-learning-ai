"""A fixed rule on top of any agent: rest before the act 3 boss when HP is low.

The rest site right before the final boss is the last chance to heal. The networks often
upgrade a card there instead; on 400 headless runs, resting below 80% HP won 29 runs against
26 without the rule.
"""
from __future__ import annotations

from .. import core

LAST_REST = 14  # floor of the act 3 rest site before the boss, counted from the start of act 3
ACT3_START = 33  # the game counts floors through the whole run; the engine from each act's start


def act_floor(obs: core.Observation) -> int:
    floor = obs.floor or 0
    return floor - ACT3_START if floor > 20 else floor


class RestBeforeBoss:
    def __init__(self, agent, below: float = 0.8):
        self.agent, self.below = agent, below
        self.name = getattr(agent, "name", "agent") + "+rest"

    def choose(self, obs: core.Observation) -> int:
        if obs.screen == core.REST and obs.act == 3 and act_floor(obs) == LAST_REST \
                and (obs.hp or 0) < self.below * (obs.max_hp or 1):
            for i, a in enumerate(obs.actions):
                if a.params.get("option_id") in ("heal", "rest") or "heal" in str(
                        a.params.get("option_id")):
                    return i
        return self.agent.choose(obs)

    def __getattr__(self, name):  # end_run, close, ... of the wrapped agent
        return getattr(self.agent, name)
