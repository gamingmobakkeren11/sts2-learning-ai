"""PPO agent: a small neural network that scores every legal action.

Two networks share one interface (``encode`` an observation, ``collate`` a batch,
``forward`` -> scores of the legal actions and state values):

* ``PolicyNet`` (v1): an MLP on ``features.featurize(obs, action)``. Kept so that old
  models still load.
* ``EntityNet`` (v2, ``ppo_v2.py``): enemies, powers, relics, deck and hand as sets.

Training happens in ``sts2ai.ppo_train`` on the headless engine; ``PPOAgent`` plays with a
trained model (live game or headless).
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
from torch import nn

from .. import core
from .. import features_v2 as fv
from ..core import Observation
from ..features import feature_dim, featurize, state_features
from .ppo_v2 import EntityNet
from .rule_based import RuleAgent


class PolicyNet(nn.Module):
    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.dim = dim
        self.hidden = hidden
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.value = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    version = 1

    def config(self) -> dict:
        return {"dim": self.dim, "hidden": self.hidden}

    @staticmethod
    def encode(obs: Observation) -> tuple[np.ndarray, ...]:
        return state_features(obs), np.stack([featurize(obs, a) for a in obs.actions])

    @staticmethod
    def collate(xs: list[tuple]) -> tuple[torch.Tensor, ...]:
        n = max(len(x[1]) for x in xs)
        X = np.zeros((len(xs), n, xs[0][1].shape[1]), dtype=np.float32)
        mask = np.zeros((len(xs), n), dtype=bool)
        for i, (_, x) in enumerate(xs):
            X[i, :len(x)], mask[i, :len(x)] = x, True
        return torch.from_numpy(np.stack([x[0] for x in xs])), torch.from_numpy(X), \
            torch.from_numpy(mask)

    def forward(self, S, X, mask) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores [B, A] (illegal slots -1e9) and state values [B]."""
        return self.score(X).squeeze(-1).masked_fill(~mask, -1e9), self.value(S).squeeze(-1)


Net = PolicyNet | EntityNet


def retry_locked(f, seconds: float = 60.0):
    """Run ``f``; while Windows reports the file as in use by another process, try again."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            return f()
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.1)


def save_model(net: Net, path: str, meta: dict | None = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save({"version": net.version, **net.config(), "state_dict": net.state_dict(),
                "meta": meta or {}}, tmp)
    retry_locked(lambda: os.replace(tmp, path))


def load_model(path: str) -> tuple[Net, dict]:
    ck = retry_locked(lambda: torch.load(path, map_location="cpu", weights_only=True))
    if ck.get("version", 1) == 2:
        net: Net = EntityNet(ck["card_table"], ck["emb"], ck["hidden"])
        if ck["layout"] == [*net.config()["layout"][:3], fv.N_ACTION_NUM]:
            # From before the facing numbers of an action: add them with no effect.
            w = ck["state_dict"]["act.0.weight"]
            ck["state_dict"]["act.0.weight"] = torch.cat(
                [w[:, :fv.N_ACTION_NUM], w.new_zeros(len(w), fv.N_TURN_NUM),
                 w[:, fv.N_ACTION_NUM:]], 1)
        elif ck["layout"] != net.config()["layout"]:
            raise ValueError("model was trained with a different feature layout")
        net.encoder.facing = ck.get("facing", False)
    else:
        if ck["dim"] != feature_dim():
            raise ValueError(f"model feature size {ck['dim']} != current {feature_dim()}")
        net = PolicyNet(ck["dim"], ck.get("hidden", 128))
    net.load_state_dict(ck["state_dict"])
    return net, ck.get("meta", {})


# Screens that only exist in the real game (the headless engine collects rewards by itself),
# so the network never trained on them: simple rules decide there.
_RULE_SCREENS = {core.REWARDS, core.TREASURE, core.RELIC_SELECT, core.OTHER}


class PPOAgent:
    """Plays with a trained network. ``sample=True`` samples (used while training)."""

    name = "ppo"

    def __init__(self, path: str | None = None, net: Net | None = None,
                 sample: bool = False, seed: int | None = None):
        if net is None:
            if path and os.path.exists(path):
                net, _ = load_model(path)
            else:
                net = EntityNet()
                if path:
                    print(f"[ppo] {path} がないため未学習のネットで動きます")
        self.net = net.eval()
        self.sample = sample
        self.rng = np.random.default_rng(seed)
        self.last: dict | None = None  # features/logp/value of the last choice (for training)
        self._rule = RuleAgent()
        self._skipped_floor: tuple | None = None  # card reward skipped here: do not reopen it

    def _by_rule(self, obs: Observation) -> int | None:
        """Choice on live-only screens, or None when the network decides."""
        acts = obs.actions
        if obs.screen == core.REWARDS:
            for i, a in enumerate(acts):
                if a.kind == "claim_reward" and not (
                        self._skipped_floor == (obs.act, obs.floor)
                        and "card" in str(a.params.get("reward_type"))):
                    return i
            return next((i for i, a in enumerate(acts) if a.kind == "proceed"), 0)
        if obs.screen in _RULE_SCREENS:
            return self._rule.choose(obs)
        for i, a in enumerate(acts):
            if a.kind in ("confirm", "advance"):
                return i
        return None

    @torch.no_grad()
    def choose(self, obs: Observation) -> int:
        ruled = self._by_rule(obs)
        if ruled is not None:
            return ruled
        x = self.net.encode(obs)
        logits, v = self.net(*self.net.collate([x]))
        p = torch.softmax(logits[0], -1).numpy().astype(np.float64)
        p /= p.sum()
        i = int(self.rng.choice(len(p), p=p)) if self.sample else int(p.argmax())
        self.last = {"x": x, "a": i, "logp": float(np.log(p[i] + 1e-12)), "v": float(v[0])}
        if obs.actions[i].kind == "skip" and obs.screen == core.CARD_REWARD:
            self._skipped_floor = (obs.act, obs.floor)
        return i

    def end_run(self, result: dict) -> None:
        pass
