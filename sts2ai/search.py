"""Look ahead in a fight: try out ways to go on and take the one that wins most often.

Whenever the network is about to act in combat, it first proposes several ways to continue (its
own best guess plus samples). A *plan* is a list of choices up to the point where something
unknown shows: the end of the turn, a card draw or a card choice. Every plan is then followed
by complete playouts, each in a different *reseeded* future (``HeadlessBridge.reseed``): other
draws, other enemy choices. So nothing is decided with cards nobody could know about. All plans
meet the same futures, which makes a few playouts enough to compare them.

The engine cannot copy a fight. It is deterministic, though, so a position is reached again by
loading the save and repeating the choices made so far.
"""
from __future__ import annotations

import numpy as np

from . import core
from .agents.ppo import PPOAgent
from .features import _hand
from .features_v2 import norm_id
from .rewards import BOSS_DAMAGE, RewardTracker

MAX_STEPS = 600
POTION = 0.04  # as much as 13% of the HP bar


def hand_of(obs: core.Observation) -> list[tuple[str, bool]]:
    return [(norm_id(c.get("id")), bool(c.get("upgraded") or c.get("is_upgraded")))
            for c in _hand(obs.raw or {})]


def reveals(before: core.Observation, action: core.Action, after: core.Observation) -> bool:
    """Did ``action`` show something that could not be known before (or end the turn)?"""
    if action.kind == "end_turn" or after.screen != core.COMBAT or before.screen != core.COMBAT:
        return True
    hand = hand_of(before)
    if action.kind == "play_card":
        k = next((k for k, c in enumerate(_hand(before.raw))
                  if c.get("index") == action.params.get("card_index")), None)
        if k is None:
            return True
        hand.pop(k)
    return sorted(hand) != sorted(hand_of(after))


def step_of(obs: core.Observation, i: int) -> tuple[int, str]:
    """A step of a plan: the choice, and what it meant when the plan was made."""
    a = obs.actions[i]
    return i, f"{len(obs.actions)} {a.kind} {a.label} {sorted(a.params.items())}"


def fits(obs: core.Observation, step: tuple[int, str]) -> bool:
    """Is it still the same choice? Not if luck went another way, e.g. a random target died."""
    return step[0] < len(obs.actions) and step_of(obs, step[0]) == step


class Playouts:
    """Plays fights to the end from (save, choices so far). One engine, one network."""

    def __init__(self, bridge, net, value=None, blend: float = 0.5):
        """``value``: an estimator of the chance to win an act 3 boss fight (see boss_value);
        its opinion at the end of the plan is mixed into the playout's score by ``blend``."""
        self.value, self.blend = value, blend
        self.b = bridge
        self.failures: list[str] = []
        self.best = PPOAgent(net=net)
        self.sampler = PPOAgent(net=net, sample=True)

    def try_run(self, **job) -> tuple[float, tuple] | None:
        """``run``, or None (and a fresh engine) when the engine had a hiccup."""
        try:
            return self.run(**job)
        except Exception as e:
            self.failures.append(f"{type(e).__name__}: {e}"[:200])
            self.b.close()
            return None

    def run(self, save: str, prefix: list[int], future: int, plan: tuple = (),
            propose: int | None = None, resume_room: bool = False) -> tuple[float, tuple]:
        """Repeat ``prefix``, switch to ``future``, follow ``plan``, then play on greedily.

        With ``propose`` (a seed, or 0 for the greedy guess) the next plan is made up instead.
        Returns the score of the fight and the plan."""
        o = self.b.load(save, resume_room=resume_room)
        act, tracker = o.act, RewardTracker("damage")
        tracker.reset(o)
        agent = self.best
        if propose:
            agent = self.sampler
            agent.rng = np.random.default_rng(propose)
        start, made, planning = len(prefix), [], propose is not None
        steps = 0
        used = 0  # potions
        leaf = None  # (chance to win, HP share, damage share) where the plan ended
        while not o.done and o.act == act and steps < MAX_STEPS and not tracker.fights_won:
            if steps == start:
                self.b.reseed(future)
            if (self.value is not None and leaf is None and steps >= start and act == 3
                    and o.screen == core.COMBAT
                    and ((propose is None and steps - start >= len(plan))
                         or (propose is not None and not planning))):
                leaf = (self.value.value(o), (o.hp or 0) / max(1, o.max_hp or 1),
                        min(1.0, tracker.boss_damage / BOSS_DAMAGE.get(act, 520.0)))
            if steps < start:
                a = prefix[steps]
            elif steps - start < len(plan) and fits(o, plan[steps - start]):
                a = plan[steps - start][0]
            else:
                a = (agent if planning else self.best).choose(o)
            before, action = o, o.actions[a]
            used += steps >= start and action.kind == "use_potion"
            o = self.b.step(action)
            tracker.step(o)
            if steps >= start and planning:
                made.append(step_of(before, a))
                planning = not reveals(before, action, o)
            steps += 1
        won = tracker.fights_won > 0 or bool(o.victory)
        boss = tracker.boss_damage > 0 or tracker.bosses > 0
        hp, max_hp = o.hp or 0, max(1, o.max_hp or 1)
        if won and not o.done:  # go on to the map, where the engine can drop a run cheaply
            for _ in range(40):
                if o.done or o.screen == core.MAP or not o.actions:
                    break
                o = self.b.step(o.actions[self.best.choose(o)])
        dealt = min(1.0, tracker.boss_damage / BOSS_DAMAGE.get(act, 520.0))
        if not won:
            score = 0.4 * dealt
        else:  # after a normal fight the run goes on, so a potion has to be worth its use
            score = 1.0 + 0.3 * hp / max_hp - (0.0 if boss else POTION * used)
        if leaf is not None and boss:
            v, share, done = leaf
            guess = v * (1.0 + 0.3 * share) + (1 - v) * 0.4 * done
            score = (1 - self.blend) * score + self.blend * guess
        return score, tuple(made)


# A bigger search: 12 plans, the best 4 tried in 16 futures. On 108 act 3 boss fights of v5 it
# won 42 against 34 for the default size, taking about 1.35 times as long.
STRONG = {"plans": 12, "first": 4, "more": 12, "top": 4}

class Search:
    """Chooses the next plan. ``run_all`` runs many ``Playouts.run`` calls (keyword arguments)
    and returns their results in order, or None for one that failed."""

    def __init__(self, run_all, plans: int = 8, seed: int = 1, first: int = 3, more: int = 7,
                 top: int = 3):
        """``plans`` proposed, each tried in ``first`` futures; the best ``top`` (and the
        network's own) in ``more`` futures besides."""
        self.run_all, self.plans = run_all, plans
        self.first, self.more, self.top = first, more, top
        self.rng = np.random.default_rng(seed)

    def plan(self, save: str, prefix: list[int], resume_room: bool = False) -> dict | None:
        """``plan``: the choices to make now; ``own``: whether the network wanted the same."""
        base = {"save": save, "prefix": list(prefix), "resume_room": resume_room}
        seeds = self.rng.integers(1, 2 ** 31, self.plans)
        got = self.run_all([{**base, "future": int(s), "propose": int(s) if k else 0}
                            for k, s in enumerate(seeds)])
        if not got[0] or not got[0][1]:
            return None
        own = got[0][1]
        scores: dict[tuple, list[float]] = {own: []}
        for g in got:
            if g and g[1]:
                scores.setdefault(g[1], [])
        if len(scores) == 1:
            return {"plan": own, "own": True, "gain": 0.0, "score": None, "tried": 1}
        futures = [int(f) for f in self.rng.integers(1, 2 ** 31, self.first + self.more)]

        def more(plans, fs):
            jobs = [(p, f) for p in plans for f in fs]
            for (p, _), g in zip(jobs, self.run_all([{**base, "future": f, "plan": p}
                                                     for p, f in jobs])):
                scores[p].append(g[0] if g else np.nan)
        more(list(scores), futures[:self.first])
        top = sorted(scores, key=lambda p: -np.nan_to_num(np.nanmean([*scores[p], 0.0])))[:self.top]
        top = list(dict.fromkeys([*top, own]))
        more(top, futures[self.first:])
        # Leave the network's own plan only for a clear gain over the same futures.
        best, gain = own, 0.0
        for p in top:
            d = np.subtract(scores[p], scores[own])
            d = d[~np.isnan(d)]
            if len(d) > 4 and d.mean() > max(gain, d.std() / np.sqrt(len(d))):
                best, gain = p, float(d.mean())
        return {"plan": best, "own": best == own, "gain": gain,
                "score": float(np.nanmean(scores[best])), "tried": len(scores)}


def play_fight(bridge, net, save: str, seed: int = 1, resume_room: bool = False,
               node: int | None = None, record: list | None = None, value=None,
               blend: float = 0.5, **size) -> dict:
    """Play a whole fight from a save made just before it, looking ahead at every plan.

    ``node``: the map node to take first (default: the network's choice).
    ``record``: gets (network input, choice, gain) for every choice made by looking ahead,
    to teach a network; gain is how much the plan beat the network's own."""
    p = Playouts(bridge, net, value, blend)

    def run_all(jobs):
        return [p.try_run(**j) for j in jobs]

    def replay():
        for attempt in range(3):
            try:
                o = bridge.load(save, resume_room=resume_room)
                for a in choices:
                    o = bridge.step(o.actions[a])
                return o
            except Exception:
                bridge.close()
                if attempt == 2:
                    raise
    s = Search(run_all, seed=seed, **size)
    choices: list[int] = []
    changed = 0
    o = bridge.load(save, resume_room=resume_room)
    act = o.act
    if node is not None:
        choices.append(node)
        o = bridge.step(o.actions[node])
    while True:
        # Repeat the choices, then let the network handle what is not searched.
        while not o.done and o.act == act and o.screen != core.COMBAT and (
                o.screen == core.MAP and not choices or o.screen == core.CARD_SELECT):
            choices.append(p.best.choose(o))
            o = bridge.step(o.actions[choices[-1]])
        if o.done or o.act != act or o.screen != core.COMBAT or len(choices) > MAX_STEPS:
            break
        if len(o.actions) == 1:
            plan = {"plan": (step_of(o, 0),), "own": True}
        else:
            plan = s.plan(save, choices, resume_room) or {"plan": (step_of(o, p.best.choose(o)),), "own": True}
            o = replay()
        changed += not plan["own"]
        for step in plan["plan"]:
            if not fits(o, step):
                break  # think again
            if record is not None and o.screen == core.COMBAT and len(o.actions) > 1:
                record.append((net.encode(o), step[0], float(plan.get("gain") or 0.0)))
            choices.append(step[0])
            o = bridge.step(o.actions[step[0]])
    won = bool(o.victory) if o.done else True
    return {"won": won, "choices": choices, "changed": changed, "obs": o,
            "failures": p.failures}
