"""v1 learning agent: linear softmax policy trained with REINFORCE after every run.

Small and dependency-light (numpy only) so the "learn after each run" loop can be
verified end-to-end before moving to a transformer + PPO.
"""
from __future__ import annotations

import json
import os

import numpy as np

from ..core import Observation
from ..features import feature_dim, featurize


def run_score(result: dict) -> float:
    """Reward for a finished run: progress plus a large bonus for winning."""
    act = float(result.get("act") or 1)
    floor = float(result.get("floor") or 0)
    score = (act - 1) * 17 + floor  # approx. floors reached across acts
    if result.get("victory"):
        score += 100
    return score / 50.0


class LinearPGAgent:
    name = "linear_pg"

    def __init__(self, path: str | None = None, lr: float = 0.05, temperature: float = 1.0,
                 seed: int | None = None, train: bool = True):
        self.dim = feature_dim()
        self.w = np.zeros(self.dim, dtype=np.float32)
        self.lr = lr
        self.temperature = temperature
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.baseline = 0.0
        self.runs = 0
        self.path = path
        self._traj: list[tuple[np.ndarray, int]] = []
        if path and os.path.exists(path):
            self.load(path)

    def _probs(self, X: np.ndarray) -> np.ndarray:
        z = X @ self.w / self.temperature
        z -= z.max()
        p = np.exp(z)
        return p / p.sum()

    def choose(self, obs: Observation) -> int:
        X = np.stack([featurize(obs, a) for a in obs.actions])
        p = self._probs(X)
        i = int(self.rng.choice(len(p), p=p)) if self.train else int(p.argmax())
        if self.train:
            self._traj.append((X, i))
        return i

    def end_run(self, result: dict) -> None:
        self.runs += 1
        if not self.train or not self._traj:
            self._traj.clear()
            return
        R = run_score(result)
        adv = R - self.baseline
        grad = np.zeros_like(self.w)
        for X, i in self._traj:
            p = self._probs(X)
            grad += (X[i] - p @ X) / self.temperature
        grad /= max(1, len(self._traj))
        self.w += self.lr * adv * grad
        self.baseline = 0.9 * self.baseline + 0.1 * R if self.runs > 1 else R
        self._traj.clear()
        if self.path:
            self.save(self.path)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"w": self.w.tolist(), "baseline": self.baseline, "runs": self.runs,
                       "dim": self.dim}, f)

    def load(self, path: str) -> None:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("dim") == self.dim:
            self.w = np.asarray(d["w"], dtype=np.float32)
        self.baseline = d.get("baseline", 0.0)
        self.runs = d.get("runs", 0)
