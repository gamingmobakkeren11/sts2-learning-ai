"""v2 learning agent: a small neural network that scores every legal action.

Each legal action is described by ``featurize(obs, action)`` (state + action features).
A shared MLP turns each one into a score; a softmax over the legal actions (padding
masked out) is the policy. A separate MLP on ``state_features(obs)`` estimates the
value for PPO. Training happens in ``sts2ai.ppo_train`` on the headless engine; this
class is what plays (live game or headless) with a trained model.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from torch import nn

from ..core import Observation
from ..features import feature_dim, featurize, state_features


class PolicyNet(nn.Module):
    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.dim = dim
        self.hidden = hidden
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.value = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def logits(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """X: [B, A, D] action features, mask: [B, A] True for real (legal) actions."""
        z = self.score(X).squeeze(-1)
        return z.masked_fill(~mask, -1e9)

    def values(self, S: torch.Tensor) -> torch.Tensor:
        return self.value(S).squeeze(-1)


def save_model(net: PolicyNet, path: str, meta: dict | None = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save({"dim": net.dim, "hidden": net.hidden, "state_dict": net.state_dict(),
                "meta": meta or {}}, tmp)
    os.replace(tmp, path)


def load_model(path: str) -> tuple[PolicyNet, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = PolicyNet(ck["dim"], ck.get("hidden", 128))
    net.load_state_dict(ck["state_dict"])
    if ck["dim"] != feature_dim():
        raise ValueError(f"model feature size {ck['dim']} != current {feature_dim()}")
    return net, ck.get("meta", {})


class PPOAgent:
    """Plays with a trained PolicyNet. ``sample=True`` samples (used while training)."""

    name = "ppo"

    def __init__(self, path: str | None = None, net: PolicyNet | None = None,
                 sample: bool = False, seed: int | None = None):
        if net is None:
            if path and os.path.exists(path):
                net, _ = load_model(path)
            else:
                net = PolicyNet(feature_dim())
                if path:
                    print(f"[ppo] {path} がないため未学習のネットで動きます")
        self.net = net.eval()
        self.sample = sample
        self.rng = np.random.default_rng(seed)
        self.last: dict | None = None  # features/logp/value of the last choice (for training)

    @torch.no_grad()
    def choose(self, obs: Observation) -> int:
        X = np.stack([featurize(obs, a) for a in obs.actions])
        S = state_features(obs)
        xt = torch.from_numpy(X).unsqueeze(0)
        logits = self.net.logits(xt, torch.ones(1, len(X), dtype=torch.bool))[0]
        p = torch.softmax(logits, -1).numpy().astype(np.float64)
        p /= p.sum()
        i = int(self.rng.choice(len(p), p=p)) if self.sample else int(p.argmax())
        v = float(self.net.values(torch.from_numpy(S).unsqueeze(0))[0])
        self.last = {"X": X, "S": S, "a": i, "logp": float(np.log(p[i] + 1e-12)), "v": v}
        return i

    def end_run(self, result: dict) -> None:
        pass
