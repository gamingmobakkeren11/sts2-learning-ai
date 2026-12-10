import numpy as np

from sts2ai import core
from sts2ai.agents import LinearPGAgent, RuleAgent
from sts2ai.bridges.headless import HeadlessBridge
from sts2ai.bridges.live import LiveBridge
from sts2ai.core import Action, Observation
from sts2ai.features import feature_dim, featurize
from sts2ai.runner import play_run

LIVE_COMBAT = {
    "state_type": "monster",
    "run": {"act": 1, "floor": 2, "ascension": 0},
    "player": {"hp": 70, "max_hp": 80, "gold": 99, "energy": 3, "block": 0, "hand": [
        {"index": 0, "name": "Strike", "type": "Attack", "cost": "1", "target_type": "AnyEnemy", "can_play": True},
        {"index": 1, "name": "Defend", "type": "Skill", "cost": "1", "target_type": "Self", "can_play": True},
        {"index": 2, "name": "Bash", "type": "Attack", "cost": "2", "target_type": "AnyEnemy", "can_play": False},
    ]},
    "battle": {"turn": "player", "is_play_phase": True, "enemies": [
        {"entity_id": "JAW_WORM_0", "name": "Jaw Worm", "hp": 40, "max_hp": 44,
         "intents": [{"type": "Attack", "label": "11"}]},
        {"entity_id": "LOUSE_0", "name": "Louse", "hp": 10, "max_hp": 12,
         "intents": [{"type": "Attack", "label": "3x2"}]},
    ]},
}


def test_live_combat_actions():
    obs = LiveBridge()._parse(LIVE_COMBAT)
    assert obs.screen == core.COMBAT and obs.hp == 70
    kinds = [(a.kind, a.payload.get("card_index"), a.payload.get("target")) for a in obs.actions]
    assert ("play_card", 0, "JAW_WORM_0") in kinds and ("play_card", 0, "LOUSE_0") in kinds
    assert ("play_card", 1, None) in kinds
    assert all(k[1] != 2 for k in kinds)  # unplayable card excluded
    assert obs.actions[-1].kind == "end_turn"
    f = featurize(obs, obs.actions[0])
    assert f.shape == (feature_dim(),)
    assert np.isfinite(f).all()


def test_live_map_and_game_over():
    obs = LiveBridge()._parse({"state_type": "map", "run": {"act": 1, "floor": 3},
                               "player": {"hp": 50, "max_hp": 80},
                               "map": {"next_options": [{"index": 0, "type": "Elite"},
                                                        {"index": 1, "type": "RestSite"}]}})
    assert [a.payload for a in obs.actions] == [
        {"action": "choose_map_node", "index": 0}, {"action": "choose_map_node", "index": 1}]
    go = LiveBridge()._parse({"state_type": "game_over", "player": {"hp": 0}})
    assert go.done and go.victory is False


def test_headless_parse():
    hb = HeadlessBridge(cli_dir=".")
    obs = hb._parse({"type": "decision", "decision": "combat_play", "context": {"act": 1, "floor": 1},
                     "player": {"hp": 80, "max_hp": 80, "gold": 99}, "energy": 1,
                     "hand": [{"index": 0, "name": "Strike", "cost": 1, "can_play": True, "target_type": "AnyEnemy"},
                              {"index": 1, "name": "Bash", "cost": 2, "can_play": True, "target_type": "AnyEnemy"}],
                     "enemies": [{"name": "A", "hp": 10}, {"name": "B", "hp": 5}]})
    assert [a.payload.get("args") for a in obs.actions] == [
        {"card_index": 0, "target_index": 0}, {"card_index": 0, "target_index": 1}, None]
    shop = hb._parse({"decision": "shop", "player": {"gold": 100},
                      "cards": [{"index": 0, "cost": 50, "is_stocked": True}],
                      "relics": [{"index": 0, "cost": 150, "is_stocked": True}],
                      "potions": [], "card_removal_cost": 75})
    assert [a.payload["action"] for a in shop.actions] == ["buy_card", "remove_card", "leave_room"]


class ToyBridge:
    """Map screens only; choosing 'RestSite' advances a floor, 'Elite' ends the run."""
    name = "toy"

    def __init__(self):
        self.floor = 0

    def _obs(self):
        if self.floor < 0 or self.floor >= 15:
            return Observation(core.GAME_OVER, 1, abs(self.floor), 0, 80, 0, {}, victory=self.floor >= 15)
        acts = [Action("choose_map_node", {"index": 0, "node_type": "Elite"}, {}),
                Action("choose_map_node", {"index": 1, "node_type": "RestSite"}, {})]
        return Observation(core.MAP, 1, self.floor, 50, 80, 0, {}, acts)

    def reset(self):
        self.floor = 0
        return self._obs()

    def step(self, a):
        self.floor = self.floor + 1 if a.params["node_type"] == "RestSite" else -self.floor
        return self._obs()


def test_linear_pg_learns_toy(tmp_path):
    agent = LinearPGAgent(path=str(tmp_path / "m.json"), lr=0.5, seed=0)
    env = ToyBridge()
    floors = [play_run(env, agent, env.reset())["floor"] for _ in range(300)]
    assert sum(floors[-50:]) / 50 > sum(floors[:50]) / 50 + 3
    assert (tmp_path / "m.json").exists()


def test_rule_agent_runs_toy():
    env = ToyBridge()
    r = play_run(env, RuleAgent(), env.reset())
    assert r["completed"]
