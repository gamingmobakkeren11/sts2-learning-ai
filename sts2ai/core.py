"""Shared state/action model used by every bridge and agent.

Both the live game (STS2MCP mod HTTP API) and the headless engine (sts2-cli
JSON protocol) are converted into the same shape, so an agent never needs to
know which one it is talking to.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

# Normalized screen kinds.
COMBAT = "combat"
HAND_SELECT = "hand_select"
REWARDS = "rewards"
CARD_REWARD = "card_reward"
MAP = "map"
EVENT = "event"
REST = "rest"
SHOP = "shop"
TREASURE = "treasure"
CARD_SELECT = "card_select"
BUNDLE_SELECT = "bundle_select"
RELIC_SELECT = "relic_select"
MENU = "menu"
GAME_OVER = "game_over"
OTHER = "other"


@dataclass(frozen=True)
class Action:
    """One legal action.

    ``kind`` is a bridge-independent verb (e.g. ``play_card``), ``params`` holds
    bridge-independent arguments, and ``payload`` is exactly what the bridge
    sends to the game.
    """

    kind: str
    params: dict[str, Any]
    payload: dict[str, Any]
    label: str = ""

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "params": self.params, "label": self.label}


@dataclass
class Observation:
    screen: str
    act: int | None
    floor: int | None
    hp: int | None
    max_hp: int | None
    gold: int | None
    raw: dict[str, Any]
    actions: list[Action] = field(default_factory=list)
    # Filled only on GAME_OVER.
    victory: bool | None = None

    @property
    def done(self) -> bool:
        return self.screen == GAME_OVER


class Bridge(Protocol):
    name: str

    def observe(self) -> Observation: ...

    def step(self, action: Action) -> Observation: ...

    def close(self) -> None: ...


class Agent(Protocol):
    name: str

    def choose(self, obs: Observation) -> int:
        """Return the index of the chosen action in ``obs.actions``."""
        ...

    def end_run(self, result: dict[str, Any]) -> None:
        """Called once per finished run. Learning agents update here."""
        ...
