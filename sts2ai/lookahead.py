"""Use the look-ahead (``search``) in the real game.

The real game saves the run when a room is entered, before the fight in it is set up. A *copy*
of that file, loaded into the headless engine, gives the same fight (same cards, same enemy
choices). This module keeps such a twin of the current fight:

* every choice is made on the twin, sent to the game as the matching live action and then
  applied to the twin as well;
* before every choice both are compared. If they differ for good, the twin is dropped and the
  network plays the rest of the fight from what the game shows, as without look-ahead;
* in boss fights of acts 2 and 3 (or every fight) the choices come from ``Search``, whose playouts run in
  worker processes. It never uses the cards the twin is going to draw.

The game's own files are only read.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import multiprocessing as mp
import os
import queue
import shutil
import time

from . import core
from .agents.ppo import PPOAgent, load_model
from .core import Action, Observation
from .features import _enemies, _num
from .features_v2 import _intent, _power_list, norm_id
from .rewards import _AFTER_COMBAT
from .search import Playouts, Search, fits, hand_of

FIGHT = {core.COMBAT, core.HAND_SELECT, core.CARD_SELECT}


# ------------------------------------------------------------------ comparing the two fights
def _enemy_id(e: dict) -> str:
    live = norm_id(e.get("entity_id")).rpartition("_")[0] if e.get("entity_id") else ""
    return live or norm_id(e.get("id"))


def _potions(obs: Observation) -> list[dict]:
    """In belt order. The game numbers the slots, the engine only the potions."""
    ps = [p for p in ((obs.raw or {}).get("player") or {}).get("potions") or [] if p]
    return sorted(ps, key=lambda p: p.get("slot", p.get("index", 0)))


def snapshot(obs: Observation) -> dict:
    """What both bridges can tell about a moment of a fight, in the same form."""
    raw, pl = obs.raw or {}, (obs.raw or {}).get("player") or {}
    if obs.screen != core.COMBAT:
        return {}
    es = _enemies(raw)
    return {
        "round": _num((raw.get("battle") or {}).get("round", raw.get("round"))),
        "hp": _num(obs.hp), "max_hp": _num(obs.max_hp), "block": _num(pl.get("block")),
        "energy": _num(pl.get("energy", raw.get("energy"))),
        "hand": hand_of(obs),
        "enemies": [(_enemy_id(e), _num(e.get("hp")), _num(e.get("block"))) for e in es],
        "potions": [norm_id(p.get("id")) for p in _potions(obs)],
        "draw": _num(pl.get("draw_pile_count", raw.get("draw_pile_count"))),
        "discard": _num(pl.get("discard_pile_count", raw.get("discard_pile_count"))),
    }


def details(obs: Observation) -> dict:
    """Worth logging when different, but not a reason to give the twin up."""
    raw = obs.raw or {}
    return {
        "powers": sorted(_power_list(raw.get("player_powers")
                                     or (raw.get("player") or {}).get("status"))),
        "enemy_powers": [sorted(_power_list(e.get("powers") or e.get("status")))
                         for e in _enemies(raw)],
        "damage": [sum(d * h for _, d, h in map(_intent, e.get("intents") or []))
                   for e in _enemies(raw)],
    }


def differences(a: dict, b: dict) -> dict:
    return {k: (a.get(k), b.get(k)) for k in {*a, *b} if a.get(k) != b.get(k)}


# ------------------------------------------------------------------- the game's save (read only)
def find_run_save() -> str | None:
    """The run the game is playing: the newest ``current_run.save`` of any profile."""
    base = os.path.join(os.environ.get("APPDATA", ""), "SlayTheSpire2", "steam", "*")
    found = [p for sub in ("modded", "") for p in
             glob.glob(os.path.join(base, sub, "profile*", "saves", "current_run.save"))]
    return max(found, key=os.path.getmtime, default=None)


# --------------------------------------------------------------------------------- the workers
def _work(cli_dir: str, model: str, character: str, tasks, results) -> None:
    import torch
    torch.set_num_threads(1)
    from .bridges.headless import HeadlessBridge
    bridge = HeadlessBridge(cli_dir, character=character)
    p = Playouts(bridge, load_model(model)[0])
    try:
        while (t := tasks.get()) is not None:
            key, job = t
            results.put((key, p.try_run(**job)))
    finally:
        bridge.close()


class Pool:
    """``run_all`` for ``Search``, in several processes and with a time limit per decision."""

    def __init__(self, cli_dir: str, model: str, workers: int, seconds: float,
                 character: str = "Ironclad"):
        ctx = mp.get_context("spawn")
        self.tasks, self.results = ctx.Queue(), ctx.Queue()
        self.seconds, self.deadline, self._n = seconds, 0.0, 0
        self.procs = [ctx.Process(target=_work, daemon=True, args=(
            cli_dir, model, character, self.tasks, self.results)) for _ in range(workers)]
        for p in self.procs:
            p.start()

    def start_clock(self) -> None:
        self.deadline = time.monotonic() + self.seconds

    def run_all(self, jobs: list[dict]) -> list:
        self._n += 1
        for k, job in enumerate(jobs):
            self.tasks.put(((self._n, k), job))
        out: list = [None] * len(jobs)
        todo = len(jobs)
        while todo:
            try:
                (n, k), r = self.results.get(timeout=max(0.01, self.deadline - time.monotonic()))
            except queue.Empty:
                self._drop()
                raise TimeoutError("look-ahead took too long") from None
            if n == self._n:
                out[k] = r
                todo -= 1
        return out

    def _drop(self) -> None:
        try:
            while True:
                self.tasks.get_nowait()
        except queue.Empty:
            pass

    def close(self) -> None:
        self._drop()
        for _ in self.procs:
            self.tasks.put(None)
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()


# ----------------------------------------------------------------------------------- the agent
class LookaheadAgent:
    """Plays like ``agent`` (a ``PPOAgent``), with the twin and the look-ahead in fights."""

    def __init__(self, agent: PPOAgent, live, twin, pool=None, acts=(2, 3), every_fight=False,
                 find_save=find_run_save, copy_dir: str = "logs/lookahead", log=print,
                 patience: float = 8.0, search_size: dict | None = None):
        self.agent, self.live, self.twin, self.pool = agent, live, twin, pool
        self.search_size = search_size or {}
        self.name = agent.name + "+lookahead"
        self.acts, self.every_fight, self.find_save, self.log = acts, every_fight, find_save, log
        self.copy_dir, self.patience = copy_dir, patience
        os.makedirs(copy_dir, exist_ok=True)
        self.records = open(os.path.join(copy_dir, "fights.jsonl"), "a", encoding="utf-8")
        self.fight: tuple | None = None
        self.ended: tuple | None = None  # where the last fight was
        self._clear()

    def _clear(self) -> None:
        self.on = False  # the twin follows the fight
        self.state: Observation | None = None
        self.before: dict = {}  # what the fight looked like before the last action
        self.last: Action | None = None  # the last live action
        self.repeats = 0
        self.save, self.choices, self.plan = "", [], []
        self.picks: list[tuple[str, bool]] | None = None  # cards still to click on a screen
        self.clicked: tuple | None = None  # (screen, action, times sent again) of the last click
        self.stats = {"compared": 0, "searched": 0, "changed": 0, "timeouts": 0, "seconds": 0.0,
                      "details": {}}

    # --- the fight begins and ends -------------------------------------------
    def _begin(self, obs: Observation) -> None:
        self._clear()
        self.fight = (obs.act, obs.floor)
        src = self.find_save()
        if not src:
            return self._off("途中セーブが見つかりません")
        self.save = os.path.abspath(os.path.join(
            self.copy_dir, f"{time.strftime('%Y%m%d-%H%M%S')}-act{obs.act}-floor{obs.floor}.save"))
        try:
            shutil.copyfile(src, self.save)
            self.state = self.twin.load(self.save, resume_room=True)
        except Exception as e:
            return self._off(f"セーブのコピーを読み込めません: {e}")
        self.on = True

    def _off(self, why: str) -> None:
        self.on = False
        self.stats["off"] = why
        self.log(f"[先読み] この戦いは通常の AI で続けます: {why}")

    def _finish(self) -> None:
        if self.fight is None:
            return
        self.records.write(json.dumps({"fight": self.fight, "save": self.save, "in_step": self.on,
                                       "choices": self.choices, **self.stats},
                                      ensure_ascii=False) + "\n")
        self.records.flush()
        self.ended, self.fight = self.fight, None
        self._clear()

    # --- choosing ------------------------------------------------------------
    def choose(self, obs: Observation) -> int:
        # Cards are also chosen outside of fights, but from the hand only during one.
        in_fight = obs.screen in FIGHT and (self.fight or obs.screen != core.CARD_SELECT)
        place = (obs.act, obs.floor)
        if self.fight and (obs.screen in _AFTER_COMBAT or obs.done or self.fight != place):
            self._finish()
        if in_fight and self.fight is None and self.ended != place:
            self._begin(obs)
        if self.on and in_fight:
            try:
                i = self._choose(obs)
                if i is not None:
                    return i
            except Exception as e:
                self._off(f"{type(e).__name__}: {e}"[:300])
        return self.agent.choose(obs)

    def _choose(self, obs: Observation) -> int | None:
        if self.picks is not None and obs.screen != core.COMBAT:
            return self._pick(obs)
        self.picks = self.clicked = None
        if self.last is not None and self.repeats < 3 and snapshot(obs) and \
                snapshot(obs) == self.before and differences(self.before, snapshot(self.state)):
            # The game did not take the action: send it once more. The live bridge has removed
            # it from the list by now, because it changed nothing.
            self.repeats += 1
            time.sleep(min(0.5, self.patience / 10))
            return self._send(obs, self.last)
        if not self._in_step(obs):
            return None
        self.repeats = 0
        twin = self.state
        a = self._decide(twin, obs)
        live = self._translate(twin, twin.actions[a], obs)
        if live is None:
            self._off(f"同じ手が実ゲームにありません: {twin.actions[a].label} "
                      f"{twin.actions[a].params} / {[b.params for b in obs.actions]}"[:400])
            return None
        self.before, self.last = snapshot(obs), obs.actions[live]
        self.choices.append(a)
        self.state = self.twin.step(twin.actions[a])
        return live

    def _in_step(self, obs: Observation) -> bool:
        """Compare with the game; wait a little, since it may still be animating."""
        end = time.monotonic() + self.patience
        while True:
            same_kind = (obs.screen == core.COMBAT) == (self.state.screen == core.COMBAT)
            diff = differences(snapshot(obs), snapshot(self.state)) if same_kind else {
                "screen": (obs.screen, self.state.screen)}
            if not diff:
                break
            if time.monotonic() > end:
                self.stats["diff"] = {k: [str(x) for x in v] for k, v in diff.items()}
                self._off("ヘッドレスとの違い（実ゲーム, ヘッドレス）: " + str(diff)[:400])
                return False
            time.sleep(0.3)
            new = self.live.observe()
            obs.__dict__.update(new.__dict__)  # the caller picks from this object's actions
            if obs.screen not in FIGHT:
                return False
        if obs.screen == core.COMBAT:
            self.stats["compared"] += 1
            for k, v in differences(details(obs), details(self.state)).items():
                d = self.stats["details"].setdefault(k, {"times": 0, "first": [str(x) for x in v]})
                d["times"] += 1
        return True

    def _decide(self, twin: Observation, obs: Observation) -> int:
        if twin.screen != core.COMBAT:
            self.plan = []
            # Some choices (e.g. the Knowledge Demon's) cannot be skipped in the game, although
            # the engine allows it: choose among the others then.
            keep = [k for k, a in enumerate(twin.actions) if a.kind != "skip"]
            if keep and len(keep) < len(twin.actions) and not any(
                    b.kind == "skip" for b in obs.actions):
                return keep[self.agent.choose(dataclasses.replace(
                    twin, actions=[twin.actions[k] for k in keep]))]
            return self.agent.choose(twin)
        if self.plan and fits(twin, self.plan[0]):
            return self.plan.pop(0)[0]
        self.plan = []
        room = str(((twin.raw or {}).get("context") or {}).get("room_type") or "").lower()
        wanted = self.every_fight or room == "boss" and twin.act in self.acts
        if self.pool is None or not wanted or len(twin.actions) == 1:
            return self.agent.choose(twin)
        t = time.monotonic()
        self.pool.start_clock()
        found = None
        try:
            found = Search(self.pool.run_all, seed=len(self.choices) + 1, **self.search_size).plan(
                self.save, self.choices, resume_room=True)
        except TimeoutError:
            self.stats["timeouts"] += 1
        self.stats["seconds"] += time.monotonic() - t
        if not found:
            return self.agent.choose(twin)
        self.stats["searched"] += 1
        self.stats["changed"] += not found["own"]
        self.log(f"[先読み] {found['tried']} 通りを比較、{time.monotonic() - t:.1f} 秒"
                 + ("" if found["own"] else f"、別の手に変更（+{found['gain']:.2f}）"))
        self.plan = list(found["plan"])
        return self.plan.pop(0)[0]

    # --- the same action in the game -------------------------------------------
    def _translate(self, twin: Observation, a: Action, obs: Observation) -> int | None:
        acts = obs.actions
        if twin.screen != core.COMBAT:
            if a.kind == "skip":
                self.picks = []
            else:
                by = {c.get("index"): c for c in (twin.raw or {}).get("cards") or []}
                self.picks = [(norm_id(by[i].get("id")), bool(by[i].get("upgraded")))
                              for i in a.params.get("indices") or []]
            return self._pick(obs)
        if a.kind == "end_turn":
            return next((i for i, b in enumerate(acts) if b.kind == "end_turn"), None)
        key, want = "card_index", a.params.get("card_index")
        if a.kind == "use_potion":
            key = "potion_index"
            k = next(k for k, p in enumerate(_potions(twin))
                     if p.get("index") == a.params.get("potion_index"))
            want = _potions(obs)[k].get("slot")
        target = a.params.get("target_index")
        for i, b in enumerate(acts):
            # The twin leaves the target out when there is only one enemy.
            if b.kind == a.kind and b.params.get(key) == want and (
                    b.params.get("target_index") == target
                    or target is None and not b.params.get("target_index")):
                return i
        return None

    def _pick(self, obs: Observation) -> int | None:
        """Click the chosen cards one by one; the game asks for a confirmation after that."""
        raw = obs.raw or {}
        screen = raw.get("hand_select") or raw.get("card_select") or {}
        grid = bool(raw.get("card_select")) and screen.get("screen_type") != "choose"
        # A grid (e.g. "up to 2 cards from the discard pile") does not show what is selected:
        # an unchanged screen is no missed click there, and clicking again would un-select.
        if not grid and self.clicked and self.clicked[0] == screen and self.clicked[2] < 3:
            self.clicked = (*self.clicked[:2], self.clicked[2] + 1)
            return self._send(obs, self.clicked[1])  # the game missed the click
        i = self._next_pick(obs, screen)
        self.clicked = (screen, obs.actions[i], 0) if i is not None else None
        return i

    def _next_pick(self, obs: Observation, screen: dict) -> int | None:
        shown = screen.get("cards") or []
        by = {c.get("index"): (norm_id(c.get("id")), bool(c.get("is_upgraded"))) for c in shown}
        for want in list(self.picks or []):
            for i, b in enumerate(obs.actions):
                if b.kind == "select_card" and by.get(b.params.get("index")) == want:
                    self.picks.remove(want)
                    return i
        for kind in ("confirm", "skip"):
            for i, b in enumerate(obs.actions):
                if b.kind == kind:
                    return i
        if screen.get("can_confirm"):  # fewer cards than the most allowed: confirm anyway
            return self._send(obs, Action("confirm", {}, {"action": "confirm_selection"}, "confirm"))
        self._off("カードを選ぶ画面で、同じカードが見つかりません")
        return None

    @staticmethod
    def _send(obs: Observation, a: Action) -> int:
        for i, b in enumerate(obs.actions):
            if b.payload == a.payload:
                return i
        obs.actions.append(a)
        return len(obs.actions) - 1

    def end_run(self, result: dict) -> None:
        self._finish()
        self.ended = None
        self.agent.end_run(result)

    def close(self) -> None:
        self._finish()
        self.records.close()
        self.twin.close()
        if self.pool:
            self.pool.close()
