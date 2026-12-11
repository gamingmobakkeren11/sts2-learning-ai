"""Play one run with any bridge + agent, logging every decision as JSONL."""
from __future__ import annotations

import json
import os
import time
from typing import Any

from .core import Agent, Observation


class RunLogger:
    def __init__(self, log_dir: str, meta: dict[str, Any]):
        os.makedirs(log_dir, exist_ok=True)
        # Millisecond stamp: headless runs finish in under a second, and a per-second name
        # made consecutive runs overwrite each other's log.
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
        self.path = os.path.join(log_dir, f"{stamp}-{meta.get('bridge')}-{meta.get('agent')}.jsonl")
        self.f = open(self.path, "w", encoding="utf-8")
        self.write({"type": "meta", **meta})

    def write(self, rec: dict) -> None:
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def play_run(bridge, agent: Agent, obs: Observation, log_dir: str | None = None,
             max_steps: int = 5000, verbose: bool = False) -> dict[str, Any]:
    logger = RunLogger(log_dir, {"bridge": bridge.name, "agent": agent.name}) if log_dir else None
    steps = 0
    try:
        while not obs.done and steps < max_steps:
            if not obs.actions:
                raise RuntimeError(f"no legal actions on screen {obs.screen}: "
                                   f"{json.dumps(obs.raw)[:300]}")
            i = agent.choose(obs)
            a = obs.actions[i]
            if logger:
                logger.write({"type": "step", "n": steps, "screen": obs.screen, "act": obs.act,
                              "floor": obs.floor, "hp": obs.hp, "n_actions": len(obs.actions),
                              "chosen": a.to_json()})
            if verbose:
                print(f"[{obs.act}-{obs.floor} hp {obs.hp}/{obs.max_hp}] {obs.screen}: {a.label}")
            obs = bridge.step(a)
            steps += 1
        result = {"victory": bool(obs.victory), "act": obs.act, "floor": obs.floor,
                  "hp": obs.hp, "steps": steps, "completed": obs.done}
    except Exception as e:  # keep the log, report the failure
        result = {"victory": False, "act": obs.act, "floor": obs.floor, "hp": obs.hp,
                  "steps": steps, "completed": False, "error": str(e)}
    if logger:
        logger.write({"type": "result", **result})
        logger.close()
        result["log"] = logger.path
    agent.end_run(result)
    return result
