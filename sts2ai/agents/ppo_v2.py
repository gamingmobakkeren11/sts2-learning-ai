"""v2 network: attention pooling over the sets in ``features_v2`` + one score per action."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .. import features_v2 as fv
from ..core import Observation


class SetPool(nn.Module):
    """Pools a set of tokens with a few learned queries (masked softmax attention)."""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.key = nn.Linear(dim, heads)
        self.val = nn.Linear(dim, dim)
        self.out = dim * heads

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: [B, N, D], mask: [B, N]. An empty set gives zeros."""
        w = torch.softmax(self.key(x).masked_fill(~mask.unsqueeze(-1), -1e9), dim=1)
        w = w * mask.unsqueeze(-1)
        return torch.einsum("bnh,bnd->bhd", w, torch.relu(self.val(x))).flatten(1)


class EntityNet(nn.Module):
    version = 2

    def __init__(self, card_table: dict | None = None, emb: int = 24, hidden: int = 192):
        super().__init__()
        self.emb, self.hidden = emb, hidden
        self.card_table = card_table or {}
        self.encoder = fv.Encoder(self.card_table)
        self.card = nn.Embedding(fv.CARD_VOCAB, emb, padding_idx=0)
        self.ident = nn.Embedding(fv.ID_VOCAB, emb, padding_idx=0)  # relics, powers, monsters…
        self.upg = nn.Embedding(3, emb, padding_idx=0)
        for e in (self.card, self.ident, self.upg):
            nn.init.normal_(e.weight, std=0.1)
            with torch.no_grad():
                e.weight[0].zero_()
        self.enemy = nn.Sequential(nn.Linear(fv.N_ENEMY_NUM + 2 * emb, 64), nn.ReLU(),
                                   nn.Linear(64, 48), nn.ReLU())
        self.deck_pool, self.hand_pool = SetPool(emb), SetPool(emb)
        self.relic_pool, self.enemy_pool = SetPool(emb), SetPool(48)
        d = (fv.N_GLOBAL + self.deck_pool.out + self.hand_pool.out + self.relic_pool.out
             + self.enemy_pool.out + 2 * emb)
        self.trunk = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.act = nn.Sequential(nn.Linear(fv.A_FLOAT + 2 * emb + 48, hidden), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.value = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def enable_facing(self) -> None:
        """Let the network tell an enemy behind the player (Crusher/Rocket) from one in front.

        The new power ids start as copies of the plain ones (scaled, since they are encoded
        with a larger amount), so a trained network first plays exactly as before."""
        if self.encoder.facing:
            return
        self.encoder.facing = True
        with torch.no_grad():
            for side in ("LEFT", "RIGHT"):
                pid = f"BACK_ATTACK_{side}"
                self.ident.weight[fv._h(pid + fv.BEHIND, fv.ID_VOCAB)] = \
                    self.ident.weight[fv._h(pid, fv.ID_VOCAB)] / 5.0
            self.act[0].weight[:, fv.N_ACTION_NUM:fv.A_FLOAT] = 0.0

    def config(self) -> dict:
        return {"emb": self.emb, "hidden": self.hidden, "card_table": self.card_table,
                "facing": self.encoder.facing,
                "layout": [fv.S_INT, fv.S_FLOAT, fv.A_INT, fv.A_FLOAT]}

    # --- data -----------------------------------------------------------
    def encode(self, obs: Observation) -> tuple[np.ndarray, ...]:
        return (*self.encoder.state(obs), *self.encoder.actions(obs))

    @staticmethod
    def collate(xs: list[tuple]) -> tuple[torch.Tensor, ...]:
        n = max(len(x[2]) for x in xs)
        ai = np.zeros((len(xs), n, fv.A_INT), dtype=np.int64)
        af = np.zeros((len(xs), n, fv.A_FLOAT), dtype=np.float32)
        mask = np.zeros((len(xs), n), dtype=bool)
        for i, x in enumerate(xs):
            k = len(x[2])
            ai[i, :k], af[i, :k], mask[i, :k] = x[2], x[3], True
        return tuple(torch.from_numpy(a) for a in (
            np.stack([x[0] for x in xs]).astype(np.int64), np.stack([x[1] for x in xs]),
            ai, af, mask))

    # --- network --------------------------------------------------------
    def forward(self, si, sf, ai, af, mask) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores [B, A] (illegal slots -1e9) and state values [B]."""
        B, E, P = len(si), fv.N_ENEMIES, fv.N_EPOW
        deck, up, hand, relics, powers, boss, eid, epow = torch.split(
            si, [fv.N_DECK, fv.N_DECK, fv.N_HAND, fv.N_RELICS, fv.N_POWERS, 1, E, E * P], 1)
        glob, pam, enum, eam = torch.split(
            sf, [fv.N_GLOBAL, fv.N_POWERS, E * fv.N_ENEMY_NUM, E * P], 1)
        enum = enum.view(B, E, -1)
        ep = (self.ident(epow.view(B, E, P)) * eam.view(B, E, P, 1)).sum(2)
        emask = enum[..., 0] > 0
        en = self.enemy(torch.cat([enum, self.ident(eid), ep], -1)) * emask.unsqueeze(-1)
        h = self.trunk(torch.cat([
            glob, self.deck_pool(self.card(deck) + self.upg(up), up > 0),
            self.hand_pool(self.card(hand), hand > 0),
            self.relic_pool(self.ident(relics), relics > 0), self.enemy_pool(en, emask),
            (self.ident(powers) * pam.unsqueeze(-1)).sum(1), self.ident(boss.squeeze(1))], -1))
        ncard = (ai[..., :3] > 0).sum(-1, keepdim=True).clamp(min=1)
        cards = self.card(ai[..., :3]).sum(2) / ncard
        slots = torch.cat([en.new_zeros(B, 1, en.shape[-1]), en], 1)  # slot 0 = no target
        tgt = slots.gather(1, ai[..., 4].unsqueeze(-1).expand(-1, -1, en.shape[-1]))
        a = self.act(torch.cat([af, cards, self.ident(ai[..., 3]), tgt], -1))
        z = self.score(torch.cat([h.unsqueeze(1).expand(-1, a.shape[1], -1), a], -1)).squeeze(-1)
        return z.masked_fill(~mask, -1e9), self.value(h).squeeze(-1)
