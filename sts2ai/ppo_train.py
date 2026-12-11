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

from .agents.ppo import PolicyNet, PPOAgent, load_model, save_model
from .agents.rule_based import RuleAgent
from .features import feature_dim, featurize, state_features
from .rewards import RewardTracker

GAMMA = 0.99
LAMBDA = 0.95
FLOORS_PER_ACT = 17  # the headless floor counter restarts every act


def progress(r: dict) -> int:
    """Floors climbed over the whole run (act 2 floor 4 -> 21)."""
    return ((r.get("act") or 1) - 1) * FLOORS_PER_ACT + (r.get("floor") or 0)


# ----------------------------------------------------------------------------- workers
def play_one(bridge, agent, seed: str, max_steps: int = 3000) -> dict:
    """Play one run and return its trajectory (features, choices, rewards) and result."""
    X, S, A, LP, V, R = [], [], [], [], [], []
    tracker = RewardTracker()
    obs = None
    err = ""
    try:
        obs = bridge.reset(seed=seed)
        tracker.reset(obs)
        while not obs.done and len(A) < max_steps:
            if not obs.actions:
                err = f"no legal actions on {obs.screen}"
                break
            i = agent.choose(obs)
            if isinstance(agent, PPOAgent):
                d = agent.last
                X.append(d["X"]); S.append(d["S"]); LP.append(d["logp"]); V.append(d["v"])
            else:
                X.append(np.stack([featurize(obs, a) for a in obs.actions]))
                S.append(state_features(obs)); LP.append(0.0); V.append(0.0)
            A.append(i)
            obs = bridge.step(obs.actions[i])
            R.append(tracker.step(obs))
    except Exception as e:  # engine hiccup: keep what we have, restart the engine next run
        err = f"{type(e).__name__}: {e}"[:300]
        try:
            bridge.close()
        except Exception:
            pass
    n = len(R)  # an engine error mid-step leaves the last choice without a reward
    X, S, A, LP, V = X[:n], S[:n], A[:n], LP[:n], V[:n]
    done = bool(obs is not None and obs.done)
    return {"X": X, "S": S, "A": A, "LP": LP, "V": V, "R": R,
            "result": {"victory": bool(obs.victory) if done else False,
                       "act": getattr(obs, "act", None), "floor": getattr(obs, "floor", None),
                       "steps": len(A), "done": done, "return": float(sum(R)),
                       "fights": tracker.fights_won, "elites": tracker.elites,
                       "bosses": tracker.bosses, "error": err}}


def _worker(wid: int, cli_dir: str, character: str, weights_path: str,
            tasks: mp.Queue, results: mp.Queue) -> None:
    torch.set_num_threads(1)
    from .bridges.headless import HeadlessBridge
    bridge = HeadlessBridge(cli_dir, character=character)
    rule = RuleAgent()
    net = PolicyNet(feature_dim())
    version = -1
    agent = PPOAgent(net=net, sample=True, seed=wid * 7919 + int(time.time()) % 10000)
    try:
        while True:
            task = tasks.get()
            if task is None:
                break
            mode, ver, seed = task
            try:
                if mode == "rule":
                    out = play_one(bridge, rule, seed)
                else:
                    if ver != version:
                        net.load_state_dict(torch.load(weights_path, map_location="cpu",
                                                       weights_only=False)["state_dict"])
                        version = ver
                    agent.sample = mode == "sample"
                    out = play_one(bridge, agent, seed)
            except Exception:
                out = {"X": [], "S": [], "A": [], "LP": [], "V": [], "R": [],
                       "result": {"victory": False, "act": None, "floor": None, "steps": 0,
                                  "done": False, "return": 0.0, "fights": 0, "elites": 0,
                                  "bosses": 0, "error": traceback.format_exc()[-300:]}}
            out["mode"], out["ver"], out["wid"] = mode, ver, wid
            results.put(out)
    finally:
        bridge.close()


class Pool:
    def __init__(self, n: int, cli_dir: str, character: str, weights_path: str):
        ctx = mp.get_context("spawn")
        self.tasks: mp.Queue = ctx.Queue()
        self.results: mp.Queue = ctx.Queue()
        self.procs = [ctx.Process(target=_worker, daemon=True,
                                  args=(i, cli_dir, character, weights_path, self.tasks,
                                        self.results)) for i in range(n)]
        for p in self.procs:
            p.start()
        self.counter = 0
        self.tag = int(time.time())

    def run(self, mode: str, n: int, ver: int = 0, on_result=None) -> list[dict]:
        for _ in range(n):
            self.counter += 1
            self.tasks.put((mode, ver, f"{mode}_{self.tag}_{self.counter}"))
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


# ----------------------------------------------------------------------------- learning
def _pad(Xs: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(x) for x in Xs)
    out = np.zeros((len(Xs), n, Xs[0].shape[1]), dtype=np.float32)
    mask = np.zeros((len(Xs), n), dtype=bool)
    for i, x in enumerate(Xs):
        out[i, :len(x)] = x
        mask[i, :len(x)] = True
    return torch.from_numpy(out), torch.from_numpy(mask)


def gae(R: list[float], V: list[float], done: bool) -> tuple[np.ndarray, np.ndarray]:
    n = len(R)
    adv = np.zeros(n, dtype=np.float32)
    last = 0.0
    for t in reversed(range(n)):
        nv = V[t + 1] if t + 1 < n else 0.0  # terminal (or truncated: treat as 0)
        delta = R[t] + GAMMA * nv - V[t]
        last = delta + GAMMA * LAMBDA * last
        adv[t] = last
    return adv, adv + np.asarray(V, dtype=np.float32)


def discounted(R: list[float]) -> np.ndarray:
    out = np.zeros(len(R), dtype=np.float32)
    g = 0.0
    for t in reversed(range(len(R))):
        g = R[t] + GAMMA * g
        out[t] = g
    return out


def behaviour_clone(net: PolicyNet, outs: list[dict], epochs: int = 8, batch: int = 256,
                    lr: float = 1e-3, log=print) -> None:
    X, S, A, G = [], [], [], []
    for o in outs:
        X += o["X"]; S += o["S"]; A += o["A"]; G += list(discounted(o["R"]))
    n = len(A)
    S_t = torch.from_numpy(np.stack(S))
    A_t = torch.tensor(A)
    G_t = torch.tensor(G, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    for ep in range(epochs):
        perm = np.random.permutation(n)
        tot, acc, cnt = 0.0, 0, 0
        for k in range(0, n, batch):
            idx = perm[k:k + batch]
            xb, mb = _pad([X[i] for i in idx])
            logits = net.logits(xb, mb)
            ce = torch.nn.functional.cross_entropy(logits, A_t[idx])
            vl = ((net.values(S_t[idx]) - G_t[idx]) ** 2).mean()
            loss = ce + 0.5 * vl
            opt.zero_grad(); loss.backward(); opt.step()
            tot += ce.item() * len(idx)
            acc += int((logits.argmax(-1) == A_t[idx]).sum()); cnt += len(idx)
        log(f"  BC epoch {ep + 1}/{epochs}: loss {tot / cnt:.3f}  一致率 {acc / cnt:.1%}")
    net.eval()


def ppo_update(net: PolicyNet, opt, outs: list[dict], epochs: int = 3, batch: int = 512,
               clip: float = 0.2, ent_coef: float = 0.01, vf_coef: float = 0.5) -> dict:
    X, S, A, LP, ADV, RET = [], [], [], [], [], []
    for o in outs:
        if not o["A"]:
            continue
        adv, ret = gae(o["R"], o["V"], o["result"]["done"])
        X += o["X"]; S += o["S"]; A += o["A"]; LP += o["LP"]; ADV += list(adv); RET += list(ret)
    n = len(A)
    if n == 0:
        return {}
    S_t = torch.from_numpy(np.stack(S)); A_t = torch.tensor(A)
    LP_t = torch.tensor(LP, dtype=torch.float32)
    ADV_t = torch.tensor(ADV, dtype=torch.float32)
    ADV_t = (ADV_t - ADV_t.mean()) / (ADV_t.std() + 1e-8)
    RET_t = torch.tensor(RET, dtype=torch.float32)
    net.train()
    stats = {"pl": 0.0, "vl": 0.0, "ent": 0.0, "kl": 0.0, "k": 0}
    for _ in range(epochs):
        perm = np.random.permutation(n)
        for k in range(0, n, batch):
            idx = perm[k:k + batch]
            xb, mb = _pad([X[i] for i in idx])
            logp_all = torch.log_softmax(net.logits(xb, mb), -1)
            logp = logp_all.gather(1, A_t[idx].unsqueeze(1)).squeeze(1)
            ratio = torch.exp(logp - LP_t[idx])
            a = ADV_t[idx]
            pl = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
            vl = ((net.values(S_t[idx]) - RET_t[idx]) ** 2).mean()
            ent = -(logp_all.exp() * logp_all.masked_fill(~mb, 0.0)).sum(-1).mean()
            loss = pl + vf_coef * vl - ent_coef * ent
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            stats["pl"] += pl.item(); stats["vl"] += vl.item(); stats["ent"] += ent.item()
            stats["kl"] += (LP_t[idx] - logp).mean().item(); stats["k"] += 1
    net.eval()
    k = max(1, stats.pop("k"))
    return {key: v / k for key, v in stats.items()} | {"steps": n}


# ----------------------------------------------------------------------------- driver
def train(cli_dir: str, model_path: str, workers: int = 8, minutes: float = 30.0,
          bc_runs: int = 400, runs_per_iter: int = 64, eval_runs: int = 200,
          character: str = "Ironclad", log_dir: str = "logs/ppo_headless",
          resume: bool = False, log=print) -> dict:
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    os.makedirs(log_dir, exist_ok=True)
    weights_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), "_ppo_workers.pt")
    curve_path = os.path.join(log_dir, f"curve-{time.strftime('%Y%m%d-%H%M%S')}.csv")
    fcsv = open(curve_path, "w", newline="", encoding="utf-8")
    cw = csv.writer(fcsv)
    cw.writerow(["n", "phase", "act", "floor", "total_floor", "victory", "steps", "return", "fights",
                 "elites", "bosses", "error"])
    counts = {"n": 0}

    def record(phase):
        def f(o):
            r = o["result"]
            counts["n"] += 1 if phase == "ppo" else 0
            cw.writerow([counts["n"], phase, r["act"], r["floor"], progress(r), int(r["victory"]),
                         r["steps"],
                         round(r["return"], 3), r["fights"], r["elites"], r["bosses"],
                         r["error"][:120]])
        return f

    def summary(outs):
        fl = [progress(o["result"]) for o in outs]
        wins = sum(o["result"]["victory"] for o in outs)
        errs = sum(1 for o in outs if o["result"]["error"])
        return {"runs": len(outs), "avg_floor": float(np.mean(fl)) if fl else 0.0,
                "max_floor": int(max(fl)) if fl else 0, "win_rate": wins / max(1, len(outs)),
                "errors": errs}

    report: dict = {"curve_csv": curve_path}
    if resume and os.path.exists(model_path):
        net, _ = load_model(model_path)
        log(f"{model_path} から再開します")
    else:
        net = PolicyNet(feature_dim())
    save_model(net, weights_path)
    pool = Pool(workers, cli_dir, character, weights_path)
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

        # 2. PPO until the time budget is used
        opt = torch.optim.Adam(net.parameters(), lr=3e-4)
        t0 = time.time()
        ver, all_ppo, blocks = 1, [], []
        while time.time() - t0 < minutes * 60:
            ver += 1
            save_model(net, weights_path)
            outs = pool.run("sample", runs_per_iter, ver=ver, on_result=record("ppo"))
            all_ppo += [o["result"] for o in outs]
            st = ppo_update(net, opt, outs)
            save_model(net, model_path, {"phase": "ppo", "ppo_runs": len(all_ppo), "version": ver})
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
            log(f"  iter {ver - 1}: {len(all_ppo)} ラン, 直近平均 "
                f"{np.mean([progress(r) for r in last]):.1f} 階, "
                f"ent {st.get('ent', 0):.2f} kl {st.get('kl', 0):.3f} vl {st.get('vl', 0):.2f}")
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
        if os.path.exists(weights_path):
            os.remove(weights_path)
    with open(os.path.join(log_dir, "last_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    return report
