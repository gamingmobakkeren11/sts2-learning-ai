"""Parallel headless training: behaviour cloning from the rule AI, then PPO.

Several worker processes each own one headless engine (sts2-cli) and play whole runs.
The main process hands out runs through a queue, collects the trajectories, and updates
the network. Workers pick up new weights from a file whenever the version changes.
"""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import queue
import time
import traceback

import numpy as np
import torch

from . import features_v2 as fv
from .agents.ppo import Net, PPOAgent, load_model, retry_locked, save_model
from .agents.ppo_v2 import EntityNet
from .agents.rule_based import RuleAgent
from .rewards import RewardTracker

GAMMA = 0.99
LAMBDA = 0.95
ENGINE_RUNS = 25  # restart an engine after this many runs: it leaks about 6 MB per run
BOSS_SAVES = 400  # states before a boss kept per act for boss practice
BOSS_SHARE = {1: 0.1, 2: 0.4, 3: 0.5}  # how often each act's boss is practised
FLOORS_PER_ACT = 17  # the headless floor counter restarts every act


def progress(r: dict) -> int:
    """Floors climbed over the whole run (act 2 floor 4 -> 21)."""
    return ((r.get("act") or 1) - 1) * FLOORS_PER_ACT + (r.get("floor") or 0)


# ----------------------------------------------------------------------------- workers
def play_one(bridge, agent, seed: str, net: Net | None = None, max_steps: int = 1500,
             scheme: str = "standard", save_dir: str | None = None,
             start: str | None = None) -> dict:
    """Play one run and return its trajectory (features, choices, rewards) and result.

    ``net`` encodes the observations when the agent is not a network (imitation data).
    ``save_dir`` gets a save file from just before every boss. With ``start`` (such a file)
    only that boss fight is played: the episode ends when the act is over, and ``LV`` holds
    the network's value of the state reached, since the run would go on from there."""
    X, A, LP, V, R = [], [], [], [], []
    tracker = RewardTracker(scheme)
    first_act, last_value = None, 0.0
    potions = early = 0  # potions used; of these, while a card could still be played
    obs = None
    err = ""
    try:
        obs = bridge.load(start) if start else bridge.reset(seed=seed)
        tracker.reset(obs)
        first_act = obs.act
        while not obs.done and len(A) < max_steps:
            if start and tracker.bosses and obs.act != first_act:
                agent.choose(obs)
                last_value = agent.last["v"]
                break
            if not obs.actions:
                err = f"no legal actions on {obs.screen}"
                break
            i = agent.choose(obs)
            if isinstance(agent, PPOAgent):
                d = agent.last
                X.append(d["x"]); LP.append(d["logp"]); V.append(d["v"])
            else:
                X.append(net.encode(obs) if net else None); LP.append(0.0); V.append(0.0)
            A.append(i)
            if save_dir and not start and obs.actions[i].params.get("node_type") == "Boss":
                bridge.save(os.path.join(save_dir, f"act{obs.act}-{seed}.json"))
            if obs.actions[i].kind == "use_potion":
                potions += 1
                early += any(a.kind == "play_card" for a in obs.actions)
            obs = bridge.step(obs.actions[i])
            R.append(tracker.step(obs))
    except Exception as e:  # engine hiccup: keep what we have, restart the engine next run
        err = f"{type(e).__name__}: {e}"[:300]
        try:
            bridge.close()
        except Exception:
            pass
    n = len(R)  # an engine error mid-step leaves the last choice without a reward
    X, A, LP, V = X[:n], A[:n], LP[:n], V[:n]
    done = bool(obs is not None and obs.done)
    return {"X": X, "A": A, "LP": LP, "V": V, "R": R, "LV": last_value,
            "result": {"victory": bool(obs.victory) if done else False,
                       "act": getattr(obs, "act", None), "floor": getattr(obs, "floor", None),
                       "steps": len(A), "done": done, "return": float(sum(R)),
                       "fights": tracker.fights_won, "elites": tracker.elites,
                       "bosses": tracker.bosses, "error": err,
                       "first_act": first_act, "potions": potions, "potions_early": early}}


def _worker(wid: int, cli_dir: str, character: str, weights_path: str,
            tasks: mp.Queue, results: mp.Queue, scheme: str = "standard",
            save_dir: str | None = None) -> None:
    torch.set_num_threads(1)
    from .bridges.headless import HeadlessBridge
    bridge = HeadlessBridge(cli_dir, character=character)
    rule = RuleAgent()
    net, _ = load_model(weights_path)
    version, played = -1, 0
    agent = PPOAgent(net=net, sample=True, seed=wid * 7919 + int(time.time()) % 10000)
    try:
        while True:
            task = tasks.get()
            if task is None:
                break
            mode, ver, seed, start = task
            played += 1
            if played % ENGINE_RUNS == 0:
                bridge.close()  # the next reset starts a fresh engine
            try:
                if mode == "rule":
                    out = play_one(bridge, rule, seed, net, scheme=scheme)
                else:
                    if ver != version:
                        net.load_state_dict(retry_locked(lambda: torch.load(
                            weights_path, map_location="cpu", weights_only=True))["state_dict"])
                        version = ver
                    agent.sample = mode == "sample"
                    out = play_one(bridge, agent, seed, scheme=scheme, start=start,
                                   save_dir=save_dir if agent.sample else None)
            except Exception:
                out = {"X": [], "A": [], "LP": [], "V": [], "R": [],
                       "result": {"victory": False, "act": None, "floor": None, "steps": 0,
                                  "done": False, "return": 0.0, "fights": 0, "elites": 0,
                                  "bosses": 0, "error": traceback.format_exc()[-300:]}}
            out["mode"], out["ver"], out["wid"], out["start"] = mode, ver, wid, start
            results.put(out)
    finally:
        bridge.close()


class Pool:
    def __init__(self, n: int, cli_dir: str, character: str, weights_path: str,
                 scheme: str = "standard", save_dir: str | None = None):
        ctx = mp.get_context("spawn")
        self.tasks: mp.Queue = ctx.Queue()
        self.results: mp.Queue = ctx.Queue()
        self.procs = [ctx.Process(target=_worker, daemon=True,
                                  args=(i, cli_dir, character, weights_path, self.tasks,
                                        self.results, scheme, save_dir)) for i in range(n)]
        for p in self.procs:
            p.start()
        self.counter = 0
        self.tag = int(time.time())

    def run(self, mode: str, n: int, ver: int = 0, on_result=None,
            starts: list[str] = ()) -> list[dict]:
        """Play ``n`` whole runs and one boss fight per save file in ``starts``."""
        for start in [None] * n + list(starts):
            self.counter += 1
            self.tasks.put((mode, ver, f"{mode}_{self.tag}_{self.counter}", start))
        n += len(starts)
        outs = []
        while len(outs) < n:
            try:
                o = self.results.get(timeout=600)
            except queue.Empty:
                raise RuntimeError("workers stopped responding for 10 minutes")
            outs.append(o)
            if on_result:
                on_result(o)
        return outs

    def close(self) -> None:
        for _ in self.procs:
            self.tasks.put(None)
        for p in self.procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()


def pick_boss_saves(save_dir: str, n: int, rng: np.random.Generator,
                    acts: tuple[int, ...] | None = None) -> list[str]:
    """Choose ``n`` states to practise from (later acts more often); drop the oldest ones.
    ``acts``: practise only these acts' bosses."""
    files: dict[int, list[str]] = {}
    for e in sorted(os.scandir(save_dir), key=lambda e: e.stat().st_mtime):
        files.setdefault(int(e.name[3]), []).append(e.path)
    for act, fs in files.items():
        for f in fs[:-BOSS_SAVES]:
            os.remove(f)
        files[act] = fs[-BOSS_SAVES:]
    acts = sorted(a for a in files if a in BOSS_SHARE and (not acts or a in acts))
    if not acts:
        return []
    p = np.array([BOSS_SHARE[a] for a in acts])
    return [str(rng.choice(files[acts[k]])) for k in rng.choice(len(acts), n, p=p / p.sum())]


# ----------------------------------------------------------------------------- learning
def gae(R: list[float], V: list[float], last_value: float = 0.0,
        gamma: float = GAMMA) -> tuple[np.ndarray, np.ndarray]:
    """``last_value``: value of the state after the last step (0 when the run is over)."""
    n = len(R)
    adv = np.zeros(n, dtype=np.float32)
    last = 0.0
    for t in reversed(range(n)):
        nv = V[t + 1] if t + 1 < n else last_value
        delta = R[t] + gamma * nv - V[t]
        last = delta + gamma * LAMBDA * last
        adv[t] = last
    return adv, adv + np.asarray(V, dtype=np.float32)


def discounted(R: list[float], gamma: float = GAMMA) -> np.ndarray:
    out = np.zeros(len(R), dtype=np.float32)
    g = 0.0
    for t in reversed(range(len(R))):
        g = R[t] + gamma * g
        out[t] = g
    return out


def behaviour_clone(net: Net, outs: list[dict], epochs: int = 8, batch: int = 256,
                    lr: float = 1e-3, log=print) -> None:
    X, A, G = [], [], []
    for o in outs:
        X += o["X"]; A += o["A"]; G += list(discounted(o["R"]))
    n = len(A)
    A_t = torch.tensor(A)
    G_t = torch.tensor(G, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    for ep in range(epochs):
        perm = np.random.permutation(n)
        tot, acc, cnt = 0.0, 0, 0
        for k in range(0, n, batch):
            idx = perm[k:k + batch]
            logits, val = net(*net.collate([X[i] for i in idx]))
            ce = torch.nn.functional.cross_entropy(logits, A_t[idx])
            vl = ((val - G_t[idx]) ** 2).mean()
            loss = ce + 0.5 * vl
            opt.zero_grad(); loss.backward(); opt.step()
            tot += ce.item() * len(idx)
            acc += int((logits.argmax(-1) == A_t[idx]).sum()); cnt += len(idx)
        log(f"  BC epoch {ep + 1}/{epochs}: loss {tot / cnt:.3f}  一致率 {acc / cnt:.1%}")
    net.eval()


_PLAY, _POTION = fv.KINDS.index("play_card"), fv.KINDS.index("use_potion")


def early_potions(x: tuple) -> np.ndarray:
    """Mask of the potion actions of an encoded v2 state where a card can still be played."""
    kinds = x[3]
    return (kinds[:, _POTION] > 0) & bool((kinds[:, _PLAY] > 0).any())


def open_potions(net: EntityNet, outs: list[dict], share: float = 0.1, epochs: int = 3,
                 batch: int = 512, lr: float = 1e-4, log=print) -> None:
    """Make the network try potions while it still has cards to play.

    The rule AI it imitated only drinks when nothing else is left, and the copied habit is so
    strong that sampling never tries anything else, so PPO cannot correct it. Here the network
    learns its own choices again, except that those states give ``share`` of the probability to
    the potions. Whether it pays off is then up to PPO."""
    X = [x for o in outs for x in o["X"]]
    early = [early_potions(x) for x in X]
    net.eval()
    P, V = [], []
    with torch.no_grad():
        for k in range(0, len(X), batch):
            logits, val = net(*net.collate(X[k:k + batch]))
            p = torch.softmax(logits, -1)
            for j in range(len(p)):
                e = early[k + j]
                t = p[j, :len(e)].clone()
                m = torch.from_numpy(e)
                if e.any() and float(t[m].sum()) < share:
                    t = t * (1 - share)
                    t[m] += share / int(e.sum())
                    t = t / t.sum()
                P.append(t)
            V.append(val)
    V = torch.cat(V)

    def early_mass() -> float:
        ids = [i for i, e in enumerate(early) if e.any()][:2000]
        if not ids:
            return 0.0
        with torch.no_grad():
            p = torch.softmax(net(*net.collate([X[i] for i in ids]))[0], -1)
        return float(np.mean([p[j, :len(early[i])][torch.from_numpy(early[i])].sum().item()
                              for j, i in enumerate(ids)]))
    log(f"ポーションを先に使う確率: 調整前 {early_mass():.2%}"
        f"（対象 {sum(e.any() for e in early)} / {len(X)} 手）")
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    for ep in range(epochs):
        perm, tot = np.random.permutation(len(X)), 0.0
        for k in range(0, len(X), batch):
            idx = perm[k:k + batch]
            logits, val = net(*net.collate([X[i] for i in idx]))
            T = torch.zeros_like(logits)
            for j, i in enumerate(idx):
                T[j, :len(P[i])] = P[i]
            logp = torch.log_softmax(logits, -1)
            kl = (T * (torch.log(T.clamp(min=1e-12)) - logp)).sum(-1).mean()
            loss = kl + 0.5 * ((val - V[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += kl.item() * len(idx)
        log(f"  調整 {ep + 1}/{epochs}: 目標との差 (KL) {tot / len(X):.4f}")
    net.eval()
    log(f"ポーションを先に使う確率: 調整後 {early_mass():.2%}")


def refit_value(net: Net, outs: list[dict], gamma: float, epochs: int = 4, batch: int = 512,
                lr: float = 1e-4, log=print) -> None:
    """Teach the value head new rewards while holding the choices where they are.

    After the rewards change, the old values are wrong, and PPO would first spend its updates
    on noise that damages a good policy."""
    X = [x for o in outs for x in o["X"]]
    G = torch.tensor(np.concatenate([discounted(o["R"], gamma) for o in outs if o["R"]]))
    net.eval()
    P = []
    with torch.no_grad():
        for k in range(0, len(X), batch):
            logits, _ = net(*net.collate(X[k:k + batch]))
            p = torch.softmax(logits, -1)
            P += [p[j, :len(X[k + j][3])].clone() for j in range(len(p))]
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    for ep in range(epochs):
        perm, kls, vls = np.random.permutation(len(X)), 0.0, 0.0
        for k in range(0, len(X), batch):
            idx = perm[k:k + batch]
            logits, val = net(*net.collate([X[i] for i in idx]))
            T = torch.zeros_like(logits)
            for j, i in enumerate(idx):
                T[j, :len(P[i])] = P[i]
            kl = (T * (torch.log(T.clamp(min=1e-12)) - torch.log_softmax(logits, -1))).sum(-1).mean()
            vl = ((val - G[idx]) ** 2).mean()
            opt.zero_grad(); (kl + 0.5 * vl).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            kls += kl.item() * len(idx); vls += vl.item() * len(idx)
        log(f"  価値の学び直し {ep + 1}/{epochs}: 誤差 {vls / len(X):.3f}"
            f"（ばらつき {float(G.var()):.3f}）、手の変化 (KL) {kls / len(X):.4f}")
    net.eval()


def ppo_update(net: Net, opt, outs: list[dict], epochs: int = 3, batch: int = 512,
               gamma: float = GAMMA, clip: float = 0.2, ent_coef: float = 0.01, vf_coef: float = 0.5,
               anchor: Net | None = None, anchor_coef: float = 0.0) -> dict:
    """``anchor``: a net to stay close to (KL) on the steps of whole runs, so that practising
    from boss starts does not change how the rest of the run is played."""
    X, A, LP, ADV, RET, RUN = [], [], [], [], [], []
    for o in outs:
        if not o["A"]:
            continue
        adv, ret = gae(o["R"], o["V"], o.get("LV", 0.0), gamma)
        X += o["X"]; A += o["A"]; LP += o["LP"]; ADV += list(adv); RET += list(ret)
        RUN += [o.get("start") is None] * len(o["A"])
    n = len(A)
    if n == 0:
        return {}
    A_t = torch.tensor(A)
    LP_t = torch.tensor(LP, dtype=torch.float32)
    ADV_t = torch.tensor(ADV, dtype=torch.float32)
    ADV_t = (ADV_t - ADV_t.mean()) / (ADV_t.std() + 1e-8)
    RET_t = torch.tensor(RET, dtype=torch.float32)
    RUN_t = torch.tensor(RUN, dtype=torch.bool)
    net.train()
    stats = {"pl": 0.0, "vl": 0.0, "ent": 0.0, "kl": 0.0, "anchor": 0.0, "k": 0}
    for _ in range(epochs):
        perm = np.random.permutation(n)
        for k in range(0, n, batch):
            idx = perm[k:k + batch]
            batch_x = net.collate([X[i] for i in idx])
            mb = batch_x[-1]
            logits, val = net(*batch_x)
            logp_all = torch.log_softmax(logits, -1)
            logp = logp_all.gather(1, A_t[idx].unsqueeze(1)).squeeze(1)
            ratio = torch.exp(logp - LP_t[idx])
            a = ADV_t[idx]
            pl = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
            vl = ((val - RET_t[idx]) ** 2).mean()
            ent = -(logp_all.exp() * logp_all.masked_fill(~mb, 0.0)).sum(-1).mean()
            loss = pl + vf_coef * vl - ent_coef * ent
            run = RUN_t[idx]
            if anchor is not None and anchor_coef > 0 and run.any():
                with torch.no_grad():
                    ref = torch.log_softmax(anchor(*batch_x)[0], -1)
                kl = (ref.exp() * (ref - logp_all)).masked_fill(~mb, 0.0).sum(-1)[run].mean()
                loss = loss + anchor_coef * kl
                stats["anchor"] += kl.item()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            stats["pl"] += pl.item(); stats["vl"] += vl.item(); stats["ent"] += ent.item()
            stats["kl"] += (LP_t[idx] - logp).mean().item(); stats["k"] += 1
    net.eval()
    k = max(1, stats.pop("k"))
    return {key: v / k for key, v in stats.items()} | {"steps": n}


# ----------------------------------------------------------------------------- driver
def card_table(cli_dir: str, character: str = "Ironclad") -> dict:
    """Base and upgraded numbers of every card, asked from the headless engine."""
    from .bridges.headless import HeadlessBridge
    b = HeadlessBridge(cli_dir, character=character)
    try:
        return b.card_table()
    finally:
        b.close()


def keep_awake(on: bool) -> None:
    """Ask Windows not to sleep while training runs (the display may still turn off).
    No setting is changed; the request ends with this process."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x1 if on else 0))


def train(cli_dir: str, model_path: str, workers: int = 8, minutes: float = 30.0,
          bc_runs: int = 400, runs_per_iter: int = 64, eval_runs: int = 200,
          character: str = "Ironclad", log_dir: str = "logs/ppo_headless",
          resume: bool = False, init: str | None = None, open_potion_runs: int = 0,
          rewards: str = "standard", gamma: float = GAMMA, boss_runs: int = 0,
          refit_runs: int = 0, facing: bool = False, entropy: float = 0.01,
          boss_acts: tuple[int, ...] | None = None, anchor_coef: float = 0.0,
          log=print) -> dict:
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    os.makedirs(log_dir, exist_ok=True)
    keep_awake(True)
    weights_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), "_ppo_workers.pt")
    curve_path = os.path.join(log_dir, f"curve-{time.strftime('%Y%m%d-%H%M%S')}.csv")
    fcsv = open(curve_path, "w", newline="", encoding="utf-8")
    cw = csv.writer(fcsv)
    cw.writerow(["n", "phase", "act", "floor", "total_floor", "victory", "steps", "return", "fights",
                 "elites", "bosses", "error", "potions", "potions_early"])
    counts = {"n": 0}

    def record(phase):
        def f(o):
            r = o["result"]
            counts["n"] += 1 if phase == "ppo" else 0
            boss = o.get("start") is not None
            won = r["bosses"] > 0 if boss else r["victory"]
            act = r.get("first_act") if boss else r["act"]
            cw.writerow([counts["n"], "boss" if boss else phase, act, r["floor"], progress(r), int(won),
                         r["steps"],
                         round(r["return"], 3), r["fights"], r["elites"], r["bosses"],
                         r["error"][:120], r.get("potions", 0), r.get("potions_early", 0)])
        return f

    def summary(outs):
        fl = [progress(o["result"]) for o in outs]
        wins = sum(o["result"]["victory"] for o in outs)
        errs = sum(1 for o in outs if o["result"]["error"])
        return {"runs": len(outs), "avg_floor": float(np.mean(fl)) if fl else 0.0,
                "max_floor": int(max(fl)) if fl else 0, "win_rate": wins / max(1, len(outs)),
                "errors": errs,
                "potions": sum(o["result"].get("potions", 0) for o in outs),
                "potions_early": sum(o["result"].get("potions_early", 0) for o in outs)}

    report: dict = {"curve_csv": curve_path}
    start = init or (model_path if resume else None)
    if init and not os.path.exists(init):
        raise FileNotFoundError(init)
    resume = bool(start and os.path.exists(start))
    if resume:
        net, _ = load_model(start)
        log(f"{start} から再開します")
    else:
        net = EntityNet(card_table(cli_dir, character))
    if facing:
        net.enable_facing()
    save_model(net, weights_path)
    save_dir = os.path.abspath(os.path.join(log_dir, "boss_saves")) if boss_runs else None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    rng = np.random.default_rng()
    pool = Pool(workers, cli_dir, character, weights_path, rewards, save_dir)
    try:
        # 1. rule AI runs: speed measurement + behaviour-cloning data
        if not resume and bc_runs > 0:
            t = time.time()
            outs = pool.run("rule", bc_runs, on_result=record("rule"))
            dt = time.time() - t
            report["rule"] = summary(outs) | {"runs_per_min": bc_runs / dt * 60, "workers": workers}
            log(f"ルールAI {bc_runs} ラン / {dt:.0f} 秒 = {bc_runs / dt * 60:.0f} ラン/分 "
                f"（{workers} 並列）、平均 {report['rule']['avg_floor']:.1f} 階")
            behaviour_clone(net, outs, log=log)
            save_model(net, model_path, {"phase": "bc", "bc_runs": bc_runs})
            save_model(net, weights_path)
            outs = pool.run("greedy", eval_runs, ver=1, on_result=record("eval_bc"))
            report["bc_eval"] = summary(outs)
            log(f"まね学習後（貪欲）{eval_runs} ラン: 平均 {report['bc_eval']['avg_floor']:.1f} 階、"
                f"勝率 {report['bc_eval']['win_rate']:.1%}")

        if open_potion_runs > 0:
            outs = pool.run("sample", open_potion_runs, ver=1, on_result=record("open_potions"))
            open_potions(net, outs, log=log)
            save_model(net, model_path, {"phase": "open_potions"})

        if refit_runs > 0:
            outs = pool.run("sample", refit_runs, ver=1, on_result=record("refit"))
            refit_value(net, outs, gamma, log=log)
            save_model(net, model_path, {"phase": "refit"})

        # 2. PPO until the time budget is used
        opt = torch.optim.Adam(net.parameters(), lr=3e-4)
        anchor = None
        if anchor_coef > 0:  # the starting model, to stay close to on whole runs
            anchor, _ = load_model(start) if start else (None, None)
            if anchor is not None:
                anchor.eval()
        ckpt_every = 25
        t0 = time.time()
        ver, all_ppo, blocks = 1, [], []
        while time.time() - t0 < minutes * 60:
            ver += 1
            save_model(net, weights_path)
            outs = pool.run("sample", runs_per_iter, ver=ver, on_result=record("ppo"),
                            starts=pick_boss_saves(save_dir, boss_runs, rng, boss_acts) if save_dir else [])
            all_ppo += [o["result"] for o in outs if o["start"] is None]
            fights = {a: [o["result"]["bosses"] > 0 for o in outs
                          if o["start"] and o["result"].get("first_act") == a] for a in BOSS_SHARE}
            st = ppo_update(net, opt, outs, gamma=gamma, ent_coef=entropy,
                            anchor=anchor, anchor_coef=anchor_coef)
            save_model(net, model_path, {"phase": "ppo", "ppo_runs": len(all_ppo), "version": ver})
            if (ver - 1) % ckpt_every == 0:  # keep checkpoints to compare later
                save_model(net, model_path.replace(".pt", f"_it{ver - 1}.pt"),
                           {"phase": "ppo", "version": ver})
            fcsv.flush()
            while len(all_ppo) >= (len(blocks) + 1) * 1000:
                b = all_ppo[len(blocks) * 1000:(len(blocks) + 1) * 1000]
                blocks.append({"runs": f"{len(blocks) * 1000 + 1}-{(len(blocks) + 1) * 1000}",
                               "avg_floor": float(np.mean([progress(r) for r in b])),
                               "win_rate": sum(r["victory"] for r in b) / len(b),
                               "minutes": (time.time() - t0) / 60})
                log(f"PPO {blocks[-1]['runs']}: 平均 {blocks[-1]['avg_floor']:.2f} 階、"
                    f"勝率 {blocks[-1]['win_rate']:.1%}（{blocks[-1]['minutes']:.1f} 分）")
            last = all_ppo[-runs_per_iter:]
            pot = max(1, sum(r.get("potions", 0) for r in last))
            early = sum(r.get("potions_early", 0) for r in last) / pot
            log(f"  iter {ver - 1}: {len(all_ppo)} ラン, 直近平均 "
                f"{np.mean([progress(r) for r in last]):.1f} 階, "
                f"ent {st.get('ent', 0):.2f} kl {st.get('kl', 0):.3f} vl {st.get('vl', 0):.2f} anchor {st.get('anchor', 0):.4f} "
                f"先にポーション {early:.0%}"
                + "".join(f" {a}幕ボス練習 {np.mean(w):.0%}" for a, w in fights.items() if w))
        report["ppo_runs"] = len(all_ppo)
        report["ppo_minutes"] = (time.time() - t0) / 60
        report["blocks"] = blocks
        if len(all_ppo) % 1000:
            b = all_ppo[len(blocks) * 1000:]
            report["last_partial"] = {"runs": len(b),
                                      "avg_floor": float(np.mean([progress(r) for r in b])),
                                      "win_rate": sum(r["victory"] for r in b) / len(b)}

        # 3. final greedy evaluation
        save_model(net, weights_path)
        outs = pool.run("greedy", eval_runs, ver=ver + 1, on_result=record("eval_final"))
        report["final_eval"] = summary(outs)
        log(f"最終（貪欲）{eval_runs} ラン: 平均 {report['final_eval']['avg_floor']:.1f} 階、"
            f"勝率 {report['final_eval']['win_rate']:.1%}")
    finally:
        pool.close()
        fcsv.close()
        keep_awake(False)
        if os.path.exists(weights_path):
            os.remove(weights_path)
    with open(os.path.join(log_dir, "last_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    return report
