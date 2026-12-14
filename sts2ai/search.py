"""Find better play in boss fights by trying it out, to be copied by the network afterwards.

From a save made just before a boss, every turn is decided like this: the network proposes
several ways to play the turn (its best guess plus samples), each of them is followed by a few
complete playouts, and the one with the best average wins. The playouts continue in a
*reseeded* fight (``HeadlessBridge.reseed``), so a plan is not chosen because of cards that
nobody could know would be drawn.

The engine cannot copy a fight. It is deterministic, though, so a position is reached again by
loading the save and repeating the choices made so far.
"""
from __future__ import annotations

import numpy as np

from . import core
from .agents.ppo import PPOAgent
from .rewards import BOSS_DAMAGE, RewardTracker

MAX_STEPS = 600


class BossSearch:
    def __init__(self, bridge, net, plans: int = 8, seed: int = 0):
        self.b, self.plans = bridge, plans
        self.best = PPOAgent(net=net)
        self.sampler = PPOAgent(net=net, sample=True, seed=seed)
        self.seed = seed * 1_000_003

    def _play(self, save: str, prefix: list[int], agent, reseed: int | None = None,
              keep: bool = False):
        """Repeat ``prefix``, (reseed,) and let ``agent`` finish the fight.

        Returns the score, whether the fight was won, the choices, the positions where a turn
        ended (number of choices made by then) and, with ``keep``, what the network saw at each
        choice after the prefix."""
        o = self.b.load(save)
        act, tracker = o.act, RewardTracker("damage")
        tracker.reset(o)
        choices, ends, xs = [], [], []
        while not o.done and o.act == act and len(choices) < MAX_STEPS:
            k = len(choices)
            if k == len(prefix) and reseed is not None and o.screen == core.COMBAT:
                self.b.reseed(reseed)
            a = prefix[k] if k < len(prefix) else agent.choose(o)
            if keep and k >= len(prefix):
                xs.append(agent.last["x"])
            choices.append(a)
            end = o.actions[a].kind == "end_turn"
            o = self.b.step(o.actions[a])
            tracker.step(o)
            if end:
                ends.append(len(choices))
            if tracker.bosses and act < 3:
                break
        won = tracker.bosses > 0 or bool(o.victory)
        dealt = min(1.0, tracker.boss_damage / BOSS_DAMAGE.get(act, 520.0))
        hp, max_hp = o.hp or 0, max(1, o.max_hp or 1)
        if won and not o.done:  # go on to the map, where the engine can drop a run cheaply
            for _ in range(40):
                if o.done or o.screen == core.MAP or not o.actions:
                    break
                o = self.b.step(o.actions[self.best.choose(o)])
        score = 1.0 + 0.3 * hp / max_hp if won else 0.4 * dealt
        return score, won, choices, ends, xs

    def _future(self, i: int) -> int:
        return self.seed + i

    def fight(self, save: str, max_turns: int = 30) -> dict:
        """Play the fight with the search. ``turns`` has, for every turn with a real choice, all
        plans tried: their choices, what the network saw at each, and the playout scores."""
        _, greedy_won, _, _, _ = self._play(save, [], self.best)
        prefix: list[int] = []
        turns = []
        for t in range(max_turns):
            plans: dict[tuple, list[float]] = {}
            seen: dict[tuple, list] = {}
            own = None
            for p in range(self.plans):
                _, _, c, ends, xs = self._play(save, prefix, self.best if p == 0 else self.sampler,
                                               keep=True)
                stop = next((e for e in ends if e > len(prefix)), len(c))
                plan = tuple(c[:stop])
                own = plan if p == 0 else own
                plans.setdefault(plan, [])
                seen.setdefault(plan, xs[:stop - len(prefix)])
            if len(plans) == 1:
                best = own
            else:
                def more(which, futures):
                    for f in futures:
                        for pl in which:
                            plans[pl].append(self._play(save, list(pl), self.best, self._future(
                                1000 * t + f))[0])
                more(list(plans), range(3))
                top = sorted(plans, key=lambda q: -np.mean(plans[q]))[:3]
                top = list(dict.fromkeys([*top, own]))
                more(top, range(3, 10))
                best = max(top, key=lambda q: np.mean(plans[q]))
                # Leave the network's own plan only for a clear gain over the same futures.
                d = np.subtract(plans[best], plans[own])
                if best != own and d.mean() < d.std() / np.sqrt(len(d)):
                    best = own
                turns.append({"own": own == best, "gain": float(d.mean()) if own != best else 0.0,
                              "plans": [{"choices": pl[len(prefix):], "X": seen[pl], "scores": sc,
                                         "best": pl == best} for pl, sc in plans.items()]})
            prefix = list(best)
            _, won, c, ends, _ = self._play(save, prefix, self.best)
            if len(c) <= len(prefix):
                break
        _, won, c, _, _ = self._play(save, prefix, self.best)
        return {"greedy_won": greedy_won, "won": won, "choices": c, "turns": turns}
