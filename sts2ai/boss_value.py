"""How likely is a won act 3 boss fight from here? A small network on top of a policy net.

The search scores a plan by playing the fight out once per future. In act 3 boss fights those
playouts are long and mostly lost, so their scores are noisy. This estimator, trained on many
played-out boss fights, gives the search a second opinion at the end of each plan.

Inputs: the policy net's own summary of the state (its trunk output; the net is not changed)
and a few numbers the net does not see, such as the Test Subject's revives still to come.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn

from . import core

BOSSES = ("TEST_SUBJECT", "QUEEN", "AEONGLASS")
N_EXTRA = 16


def without_potions(obs: core.Observation) -> core.Observation:
    """The state as if the potions were gone. Potions kept look like strength to an estimator
    trained on played-out fights, which would make the search stop drinking them."""
    raw = dict(obs.raw or {})
    raw["player"] = dict(raw.get("player") or {}, potions=[])
    raw["potions"] = []
    return dataclasses.replace(obs, raw=raw)


def _later_forms(max_hp: int) -> int:
    """HP of the Test Subject forms still to come after the current one (100 -> 200 -> 300)."""
    return 500 if max_hp < 150 else 300 if max_hp < 250 else 0


def extras(obs: core.Observation) -> np.ndarray:
    raw = obs.raw or {}
    p = raw.get("player") or {}
    en = raw.get("enemies") or []
    hp, mx = obs.hp or 0, max(1, obs.max_hp or 1)
    ids = [str(e.get("id", "")).upper() for e in en]
    ehp = [e.get("hp") or 0 for e in en]
    left = 0.0
    kind = np.zeros(3, np.float32)
    for e, i, h in zip(en, ids, ehp):
        left += h
        if "TEST_SUBJECT" in i:
            left += _later_forms(e.get("max_hp") or 100)
        for k, b in enumerate(BOSSES):
            kind[k] = max(kind[k], float(b in i))
    if not en:  # the Test Subject between two forms: the next one is on its way
        left, kind[0] = 400.0, 1.0
    torch_hp = sum(h for i, h in zip(ids, ehp) if "TORCH" in i)
    queen_hp = sum(h for i, h in zip(ids, ehp) if "QUEEN" in i)
    pots = sum(1 for q in raw.get("potions") or p.get("potions") or [] if q)
    x = [hp / mx, hp / 100, (p.get("block") or 0) / 50, (raw.get("energy") or 0) / 3,
         (raw.get("round") or 0) / 10, pots / 3, len(raw.get("hand") or []) / 10,
         left / 600, torch_hp / 200, queen_hp / 400, float(torch_hp > 0), len(en) / 3,
         *kind, mx / 100]
    return np.asarray(x, np.float32)


class BossValue(nn.Module):
    def __init__(self, hidden: int = 192):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden + N_EXTRA, 96), nn.ReLU(),
                                 nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, 1))

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h, x], -1)).squeeze(-1)  # logit of a win


def trunk(policy, xs: list[tuple]) -> torch.Tensor:
    """The policy net's state summary for encoded states (no gradient into the net)."""
    out = []
    hook = policy.trunk.register_forward_hook(lambda m, i, o: out.append(o))
    try:
        with torch.no_grad():
            policy(*policy.collate(xs))
    finally:
        hook.remove()
    return out[0]


class Estimator:
    """``value(obs)`` -> chance of winning the boss fight, from a saved BossValue."""

    def __init__(self, policy, path: str):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.policy, self.model = policy, BossValue(ck["hidden"])
        self.no_potions = bool(ck.get("no_potions", False))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()

    def value(self, obs: core.Observation) -> float:
        if self.no_potions:
            obs = without_potions(obs)
        h = trunk(self.policy, [self.policy.encode(obs)])
        with torch.no_grad():
            z = self.model(h, torch.from_numpy(extras(obs)).unsqueeze(0))
        return float(torch.sigmoid(z)[0])


def save(model: BossValue, path: str, hidden: int = 192, no_potions: bool = False) -> None:
    torch.save({"hidden": hidden, "state_dict": model.state_dict(), "no_potions": no_potions},
               path)
