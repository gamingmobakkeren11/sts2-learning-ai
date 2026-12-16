import numpy as np
import pytest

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


def test_reward_tracker():
    from sts2ai.rewards import RewardTracker

    def ob(screen, hp, max_hp=80, room="Monster", floor=2, done=False, victory=None):
        o = Observation(screen=screen, act=1, floor=floor, hp=hp, max_hp=max_hp, gold=0,
                        raw={"context": {"room_type": room}}, victory=victory)
        if done:
            o.screen = core.GAME_OVER
        return o

    t = RewardTracker()
    t.reset(ob(core.COMBAT, 80))
    assert abs(t.step(ob(core.COMBAT, 72)) + 0.1) < 1e-6      # lost 8/80 HP
    assert abs(t.step(ob(core.CARD_REWARD, 72)) - 0.3) < 1e-6  # fight won
    t.step(ob(core.MAP, 72, floor=3))
    t.step(ob(core.COMBAT, 72, room="Elite", floor=3))
    assert abs(t.step(ob(core.CARD_REWARD, 72, room="Elite", floor=3)) - 1.0) < 1e-6
    assert t.step(ob(core.EVENT, 1, max_hp=1, room="Event", floor=4)) >= -1.0  # max HP cut
    assert t.step(ob(core.COMBAT, 0, floor=5, done=True, victory=False)) <= -1.0
    assert t.fights_won == 2 and t.elites == 1


def test_ppo_agents_and_update():
    import torch
    from sts2ai.agents.ppo import EntityNet, PolicyNet, PPOAgent
    from sts2ai.ppo_train import behaviour_clone, ppo_update

    obs = LiveBridge()._parse(LIVE_COMBAT)
    for net in (PolicyNet(feature_dim()), EntityNet()):
        agent = PPOAgent(net=net, sample=True, seed=0)
        traj = {"X": [], "A": [], "LP": [], "V": [], "R": [], "result": {"done": True}}
        for _ in range(6):
            i = agent.choose(obs)
            assert 0 <= i < len(obs.actions)
            d = agent.last
            traj["X"].append(d["x"]); traj["A"].append(i)
            traj["LP"].append(d["logp"]); traj["V"].append(d["v"]); traj["R"].append(0.1)
        behaviour_clone(net, [traj], epochs=1, log=lambda m: None)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        assert ppo_update(net, opt, [traj], epochs=1)["steps"] == 6


TABLE = {"STRIKE_IRONCLAD": {"type": "Attack", "rarity": "Basic", "target": "AnyEnemy", "levels": [
    {"cost": 1, "stats": {"damage": 6}, "keywords": []},
    {"cost": 1, "stats": {"damage": 9}, "keywords": []}]}}


def test_v2_features_same_in_both_bridges():
    """The same fight must look the same to the network in the engine and in the real game."""
    from sts2ai.features_v2 import Encoder
    live = LiveBridge()._parse({
        "state_type": "elite", "run": {"act": 2, "floor": 24},
        "map": {"boss": {"id": "THE_KIN_BOSS"}},
        "player": {"hp": 40, "max_hp": 80, "gold": 50, "block": 3, "energy": 2,
                   "relics": [{"id": "BURNING_BLOOD", "name": "x"}],
                   "potions": [{"id": "FIRE_POTION", "slot": 0, "can_use_in_combat": True,
                                "target_type": "AnyEnemy", "name": "p"}],
                   "status": [{"id": "STRENGTH_POWER", "amount": 2}],
                   "hand": [{"index": 0, "id": "STRIKE_IRONCLAD", "name": "S+", "type": "Attack",
                             "rarity": "Basic", "cost": "1", "is_upgraded": True,
                             "target_type": "AnyEnemy", "can_play": True}],
                   "draw_pile": [], "discard_pile": [], "exhaust_pile": []},
        "battle": {"round": 3, "turn": "player", "is_play_phase": True, "enemies": [
            {"entity_id": "BYRDONIS_0", "hp": 10, "max_hp": 80, "block": 0,
             "status": [{"id": "VULNERABLE_POWER", "amount": 1}],
             "intents": [{"type": "Attack", "label": "7x2"}]}]}})
    hb = HeadlessBridge("x")
    head = hb._parse({
        "decision": "combat_play", "round": 3, "energy": 2,
        "context": {"act": 2, "floor": 7, "room_type": "Elite", "boss": {"id": "THE_KIN_BOSS"}},
        "player": {"hp": 40, "max_hp": 80, "gold": 50, "block": 3,
                   "relics": [{"id": "BURNING_BLOOD"}],
                   "potions": [{"id": "FIRE_POTION", "index": 0, "target_type": "AnyEnemy"}],
                   "deck": [{"id": "CARD.STRIKE_IRONCLAD", "upgraded": True}]},
        "player_powers": [{"id": "STRENGTH_POWER", "visible": True, "amount": 2}],
        "hand": [{"index": 0, "id": "CARD.STRIKE_IRONCLAD", "type": "Attack", "rarity": "Basic",
                  "cost": 1, "upgraded": True, "target_type": "AnyEnemy", "can_play": True,
                  "stats": {"damage": 11}}],
        "enemies": [{"index": 0, "id": "BYRDONIS", "hp": 10, "max_hp": 80, "block": 0,
                     "powers": [{"id": "VULNERABLE_POWER", "visible": True, "amount": 1}],
                     "intents": [{"type": "Attack", "damage": 7, "hits": 2, "total_damage": 14}]}]})
    enc = Encoder(TABLE)
    assert [a.kind for a in live.actions] == [a.kind for a in head.actions]
    for a, b in zip((*enc.state(live), *enc.actions(live)), (*enc.state(head), *enc.actions(head))):
        assert np.allclose(a, b)
    assert enc.actions(live)[0][0][4] == 1  # the only enemy is the target


def test_v2_model_round_trip(tmp_path):
    from sts2ai.agents.ppo import EntityNet, PPOAgent, load_model, save_model
    path = str(tmp_path / "m.pt")
    save_model(EntityNet(TABLE), path, {"phase": "test"})
    net, meta = load_model(path)
    assert net.version == 2 and net.card_table == TABLE and meta["phase"] == "test"
    obs = LiveBridge()._parse(LIVE_COMBAT)
    assert PPOAgent(path=path).choose(obs) == PPOAgent(net=net).choose(obs)


def test_live_drops_action_that_changes_nothing():
    state = {"state_type": "rewards", "run": {"act": 1, "floor": 13},
             "player": {"hp": 38, "max_hp": 80, "gold": 2},
             "rewards": {"items": [{"index": 0, "type": "gold"}, {"index": 1, "type": "potion"}],
                         "can_proceed": True}}
    b = LiveBridge(poll_interval=0.0, settle_timeout=0.05)
    b._request = lambda method, body=None: ({"status": "ok"} if method == "POST" else state)
    obs = b.observe()
    potion = next(a for a in obs.actions if a.params.get("reward_type") == "potion")
    obs = b.step(potion)  # potion slots full: the state does not change
    assert potion.payload not in [a.payload for a in obs.actions]
    assert len(obs.actions) == 2


def test_floor_scale_matches_between_bridges():
    from sts2ai.features import floor_in_act
    live = Observation(screen=core.MAP, act=2, floor=24, hp=1, max_hp=1, gold=0, raw={"run": {}})
    headless = Observation(screen=core.MAP, act=2, floor=7, hp=1, max_hp=1, gold=0,
                           raw={"context": {}})
    assert floor_in_act(live) == floor_in_act(headless) == 7


def test_headless_leaves_unplayable_minigame_event():
    def state(gold):
        return {"decision": "event_choice", "event_name": "Crystal Sphere",
                "context": {"act": 2, "floor": 4}, "player": {"hp": 1, "max_hp": 1, "gold": gold},
                "options": [{"index": i, "title": t, "text_key": f"CRYSTAL_SPHERE.pages.INITIAL.options.{t}"}
                            for i, t in enumerate(("UNCOVER_FUTURE", "PAYMENT_PLAN"))]}
    b = HeadlessBridge("x")
    b._state, gold = state(100), [100]

    def send(cmd):
        gold[0] -= 10
        return state(gold[0])
    b._send = send
    obs = b.observe()
    assert len(obs.actions) == 2
    obs = b.step(obs.actions[0])
    assert [a.params["index"] for a in obs.actions] == [1]
    assert [a.kind for a in b.step(obs.actions[0]).actions] == ["proceed"]


def test_live_waits_for_potion_choice_and_repeats_ignored_click():
    from sts2ai.core import Action
    from sts2ai.bridges.live import LiveBridge
    combat = {"state_type": "monster", "player": {"potions": [{"name": "p"}], "hand": []},
              "battle": {"round": 1, "turn": "player", "is_play_phase": True, "enemies": []}}
    used = {**combat, "player": {"potions": [], "hand": []}}
    choose = {"state_type": "card_select", "card_select": {
        "screen_type": "choose", "prompt": "", "can_skip": True,
        "cards": [{"index": i, "id": f"C{i}", "name": f"C{i}"} for i in range(3)]}}
    posts = []

    b = LiveBridge(poll_interval=0.001)
    b.observe = lambda: b._request("GET")
    state = {"now": combat, "reads": 0}

    def request(method, body=None):
        if method == "POST":
            posts.append(body)
            if body["action"] == "use_potion":
                state.update(now=used, reads=0)
            elif len(posts) >= 3:  # the first click on the opening screen is ignored
                state["now"] = used
            return {"status": "ok"}
        state["reads"] += 1
        if state["now"] is used and len(posts) == 1 and state["reads"] > 4:
            state["now"] = choose
        return state["now"]
    b._request = request
    raw = b.step(Action("use_potion", {}, {"action": "use_potion", "slot": 0}, "potion"))
    assert raw["state_type"] == "card_select"
    pick = {"action": "select_card", "index": 2}
    raw = b.step(Action("select_card", {"index": 2}, pick, "C2"))
    assert raw["state_type"] == "monster" and posts[1:] == [pick, pick]


def test_open_potions_raises_only_early_potions():
    import torch
    from sts2ai.agents.ppo import EntityNet
    from sts2ai.ppo_train import early_potions, open_potions
    torch.manual_seed(0)
    card = {"index": 0, "id": "CARD.STRIKE_IRONCLAD", "name": "S", "type": "Attack", "cost": 1,
            "can_play": True, "target_type": "AnyEnemy"}
    base = {"decision": "combat_play", "energy": 1, "context": {"act": 1, "floor": 2},
            "player": {"hp": 50, "max_hp": 80, "potions": [
                {"index": 0, "id": "FLEX_POTION", "name": "p", "target_type": "Self"}]},
            "enemies": [{"index": 0, "id": "NIBBIT", "name": "n", "hp": 9, "max_hp": 9}]}
    hb = HeadlessBridge("x")
    net = EntityNet(TABLE)
    can, cannot = (net.encode(hb._parse({**base, "hand": h})) for h in ([card], []))
    assert early_potions(can).sum() == 1 and early_potions(cannot).sum() == 0
    with torch.no_grad():  # nearly uniform choices: potions get about a third
        net.score[-1].weight *= 0.1

    def prob(x):
        with torch.no_grad():
            p = torch.softmax(net(*net.collate([x]))[0][0], -1).numpy()
        return float(p[x[3][:, 2] > 0].sum())
    before = prob(cannot)
    open_potions(net, [{"X": [can, cannot] * 32}], share=0.6, epochs=80, lr=1e-3,
                 log=lambda m: None)
    assert prob(can) > 0.5 and abs(prob(cannot) - before) < 0.1


def test_live_hand_select_any_number_can_pick():
    def kinds(**hs):
        raw = {"state_type": "hand_select", "run": {"act": 1, "floor": 3},
               "player": {"hp": 9, "max_hp": 9, "hand": []},
               "hand_select": {"mode": "simple_select", "prompt": "", **hs}}
        return [a.kind for a in LiveBridge()._parse(raw).actions]
    card = {"index": 0, "id": "BASH", "name": "B"}
    assert kinds(cards=[card], can_confirm=True) == ["select_card", "skip"]
    assert kinds(cards=[card], can_confirm=False) == ["select_card"]
    assert kinds(cards=[card], can_confirm=True, selected_cards=[card]) == ["confirm"]


def test_retry_locked_waits_for_the_file():
    from sts2ai.agents.ppo import retry_locked
    calls = []

    def f():
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError
        return "ok"
    assert retry_locked(f) == "ok" and len(calls) == 3


def test_boss_rewards_make_costly_elites_a_loss():
    from sts2ai.rewards import RewardTracker

    def elite(scheme, hp_after):
        def obs(screen, hp):
            raw = {"context": {"room_type": "Elite"}}
            return Observation(screen=screen, raw=raw, actions=[], act=1, floor=5, hp=hp, max_hp=80, gold=0)
        t = RewardTracker(scheme)
        t.reset(obs(core.COMBAT, 80))
        return t.step(obs(core.CARD_REWARD, hp_after))
    assert elite("standard", 40) > 0 > elite("boss", 40)  # half the HP lost
    assert elite("boss", 70) > 0


def test_gae_uses_the_value_after_a_cut_off_episode():
    from sts2ai.ppo_train import gae
    _, ended = gae([1.0], [0.0])
    _, cut = gae([1.0], [0.0], last_value=2.0, gamma=0.5)
    assert ended[0] == 1.0 and cut[0] == 2.0


def test_pick_boss_saves_prefers_later_acts_and_drops_old_files(tmp_path, monkeypatch):
    import numpy as np
    from sts2ai import ppo_train as pt
    monkeypatch.setattr(pt, "BOSS_SAVES", 5)
    for act in (1, 3):
        for k in range(8):
            (tmp_path / f"act{act}-{k}.json").write_text("{}")
    picks = pt.pick_boss_saves(str(tmp_path), 200, np.random.default_rng(0))
    n3 = sum("act3-" in p for p in picks)
    assert len(picks) == 200 and n3 > 140
    assert len(list(tmp_path.iterdir())) == 10
    (tmp_path / "empty").mkdir()
    assert pt.pick_boss_saves(str(tmp_path / "empty"), 4, np.random.default_rng(0)) == []


def test_live_victory_is_the_architect_ending():
    def raw(st, hp, **kw):
        return {"state_type": st, "run": {"act": 3, "floor": 48},
                "player": {"hp": hp, "max_hp": 77}, **kw}
    over = {"game_over": {"message": "Run ended.", "options": ["main_menu"]}}
    b = LiveBridge()
    b._parse(raw("event", 12, event={"event_id": "THE_ARCHITECT", "options": []}))
    assert b._parse(raw("game_over", 0, **over)).victory  # the ending takes all HP
    b._parse(raw("map", 80))  # the next run
    b._parse(raw("boss", 5, battle={"enemies": []}))
    assert not b._parse(raw("game_over", 0, **over)).victory


def _crab_fight(facing=None):
    def arm(eid, side, dmg):
        return {"id": eid, "entity_id": f"{eid}_0", "name": eid, "hp": 100, "max_hp": 200, "block": 0,
                "intents": [{"type": "Attack", "damage": dmg, "label": str(dmg)}],
                "status": [{"id": f"BACK_ATTACK_{side}_POWER", "amount": 1}]}
    me = {"id": "SURROUNDED_POWER", "amount": 1} | ({"facing": facing} if facing else {})
    return {"state_type": "boss", "run": {"act": 2, "floor": 33},
            "player": {"hp": 60, "max_hp": 80, "energy": 3, "hand": [], "status": [me]},
            "battle": {"turn": "player", "is_play_phase": True, "round": 1, "enemies": [
                arm("CRUSHER", "LEFT", 18), arm("ROCKET", "RIGHT", 3)]}}


def test_facing_feature_keeps_the_old_choices_until_trained():
    import torch
    from sts2ai.agents.ppo import EntityNet
    net = EntityNet().eval()

    def out(facing):
        o = LiveBridge()._parse(_crab_fight(facing))
        x = net.encode(o)
        with torch.no_grad():
            return x, net(*net.collate([x]))
    x0, (z0, v0) = out("Right")
    net.enable_facing()
    x1, (z1, v1) = out("Right")
    x2, _ = out("Left")
    assert net.config()["facing"]
    assert torch.allclose(z0, z1, atol=1e-5) and torch.allclose(v0, v1, atol=1e-5)
    assert (x0[0] != x1[0]).any() and (x1[0] != x2[0]).any()  # the arm behind is marked


def test_live_facing_follows_the_last_target(monkeypatch):
    b = LiveBridge(poll_interval=0)
    state = _crab_fight()
    monkeypatch.setattr(b, "_request", lambda m, body=None: state if m == "GET" else {"status": "ok"})
    monkeypatch.setattr(b, "_wait_for_change", lambda *a: True)
    monkeypatch.setattr(b, "observe", lambda: b._parse(state))
    assert b.observe().raw["_ai"]["facing"] == "Right"
    hit = Action(kind="play_card", params={"card_index": 0, "target_index": 0},
                 payload={"action": "play_card", "card_index": 0, "target": "CRUSHER_0"})
    assert b.step(hit).raw["_ai"]["facing"] == "Left"
    state["battle"]["enemies"].pop(0)  # Crusher dies: turn to Rocket
    assert b.observe().raw["_ai"]["facing"] == "Right"


def test_actions_show_the_damage_after_turning():
    from sts2ai import features_v2 as fv
    card = {"index": 0, "id": "STRIKE", "name": "x", "cost": "1", "can_play": True,
            "target_type": "AnyEnemy", "type": "Attack"}

    def numbers(raw):  # facing right: Crusher's 18 includes the 50% from behind
        enc = fv.Encoder()
        enc.facing = True
        o = LiveBridge()._parse(raw)
        _, f = enc.actions(o)
        return {(a.kind, a.params.get("target_index")): f[k, fv.N_ACTION_NUM:]
                for k, a in enumerate(o.actions)}
    live, engine = _crab_fight(), _crab_fight("Right")
    for raw in (live, engine):
        raw["player"]["hand"] = [card]
        got = numbers(raw)
        assert got[("play_card", 0)] == pytest.approx([1, 16.5 / 30, -4.5 / 10, 16.5 / 60])
        assert got[("play_card", 1)] == pytest.approx([0, 21 / 30, 0, 21 / 60])
        assert got[("end_turn", None)] == pytest.approx([0, 21 / 30, 0, 21 / 60])


def test_boss_damage_is_rewarded_even_in_a_loss():
    from sts2ai.rewards import SCHEMES, RewardTracker

    def fight(hps, win):
        def obs(hp, screen="combat", **kw):
            return Observation(screen=screen, hp=80, max_hp=80, act=3, floor=15, gold=0, **kw,
                               raw={"context": {"room_type": "Boss"}, "enemies": [{"hp": hp}]})
        t = RewardTracker("damage")
        t.reset(obs(hps[0]))
        total = sum(t.step(obs(h)) for h in hps[1:])
        return total + t.step(obs(0, "game_over", victory=win))
    s = SCHEMES["damage"]
    assert fight([520, 260], False) == pytest.approx(0.5 * s.damage - s.death)
    assert fight([520, 416, 500, 100], False) < s.damage  # healing cannot be farmed past the cap
    assert fight([520, 260], True) == pytest.approx(s.victory + s.combat + s.boss + s.damage)


def test_boss_search_ignores_what_it_cannot_know():
    """Two ways to play a one-turn fight: "lucky" wins only in the real future, "solid" in all."""
    from sts2ai.agents.ppo import EntityNet
    from sts2ai.search import play_fight

    class Fight:
        def load(self, save, resume_room=False):
            self.future, self.plan, self.second = 0, None, False
            return self._obs()

        def reseed(self, seed):
            self.future = seed + 1

        def _obs(self, done=False, win=False):
            acts = [Action("play_card", {"card_index": i}, {}, label) for i, label in
                    enumerate(("lucky", "solid"))] if self.plan is None else []
            return Observation(screen="game_over" if done else "combat", act=3, floor=15, hp=40,
                               max_hp=80, gold=0, raw={"enemies": [{"hp": 500}]}, victory=win,
                               actions=[*acts, Action("end_turn", {}, {})])

        def step(self, a):
            if a.kind == "play_card":
                self.plan = a.label
                return self._obs()
            if self.plan and not self.second:
                self.second = True  # the turn is over: the future decides during the next one
                return self._obs()
            self.second = False
            return self._obs(True, self.plan == "solid" or (self.plan == "lucky" and not self.future))

        def close(self):
            pass
    r = play_fight(Fight(), EntityNet(), "x")
    assert not r["failures"]
    assert r["won"] and r["choices"][0] == 1


def _engine_fight(hand, enemies, energy=3, rnd=1, potions=()):
    raw = {"decision": "combat_play", "context": {"act": 3, "floor": 15, "room_type": "Boss"},
           "round": rnd, "energy": energy, "hand": [
               {"index": i, "id": f"CARD.{c}", "name": c, "cost": 1, "can_play": True,
                "upgraded": False, "target_type": t} for i, (c, t) in enumerate(hand)],
           "enemies": [{"index": i, "id": n, "name": n, "hp": hp, "max_hp": 100, "block": 0,
                        "intents": [{"type": "Attack", "damage": 5, "hits": 2}]}
                       for i, (n, hp) in enumerate(enemies)],
           "player": {"hp": 50, "max_hp": 80, "block": 0, "gold": 0, "potions": [
               {"index": i, "id": p, "name": p, "target_type": "Self"}
               for i, p in enumerate(potions)]},
           "draw_pile_count": 9, "discard_pile_count": 0}
    return HeadlessBridge(".")._parse(raw)


def _live_fight(hand, enemies, energy=3, rnd=1, potions=()):
    raw = {"state_type": "boss", "run": {"act": 3, "floor": 48}, "player": {
        "hp": 50, "max_hp": 80, "block": 0, "energy": energy, "gold": 0, "hand": [
            {"index": i, "id": c, "name": c, "cost": "1", "can_play": True, "is_upgraded": False,
             "target_type": t} for i, (c, t) in enumerate(hand)],
        "draw_pile_count": 9, "discard_pile_count": 0, "status": [], "potions": [
            {"slot": s, "id": p, "name": p, "target_type": "Self", "can_use_in_combat": True}
            for s, p in potions]},
        "battle": {"round": rnd, "turn": "player", "is_play_phase": True, "enemies": [
            {"entity_id": f"{n}_{i}", "name": n, "hp": hp, "max_hp": 100, "block": 0,
             "status": [], "intents": [{"type": "Attack", "label": "5x2"}]}
            for i, (n, hp) in enumerate(enemies)]}}
    return LiveBridge()._parse(raw)


def _lookahead(tmp_path, twin_states, live=None, save="run.save"):
    from sts2ai.lookahead import LookaheadAgent

    class Twin:
        def load(self, path, resume_room=False):
            assert resume_room and path != str(tmp_path / save)  # only a copy is opened
            self.states = list(twin_states)
            return self.states.pop(0)

        def step(self, a):
            return self.states.pop(0)

        def close(self):
            pass

    class First:
        name = "first"

        def choose(self, obs):
            return 0

        def end_run(self, result):
            pass
    (tmp_path / save).write_text("{}")
    logs = []
    return LookaheadAgent(First(), live, Twin(), find_save=lambda: str(tmp_path / save),
                          copy_dir=str(tmp_path / "copies"), log=logs.append, patience=0), logs


def test_lookahead_sends_the_twins_choice_to_the_game(tmp_path):
    hand, two = [("STRIKE", "AnyEnemy"), ("DEFEND", "Self")], [("QUEEN", 90), ("GUARD", 20)]
    e1 = _engine_fight(hand, two, potions=["FIRE"])
    e2 = _engine_fight(hand[1:], [("QUEEN", 84), ("GUARD", 20)], energy=2, potions=["FIRE"])
    agent, logs = _lookahead(tmp_path, [e1, e2, e2])
    o1 = _live_fight(hand, two, potions=[(2, "FIRE")])
    i = agent.choose(o1)
    assert o1.actions[i].payload == {"action": "play_card", "card_index": 0, "target": "QUEEN_0"}
    # The game missed it: the same action again, not the next one.
    again = _live_fight(hand, two, potions=[(2, "FIRE")])
    again.actions = [a for a in again.actions if a.payload != o1.actions[i].payload]
    agent.patience = 0
    assert again.actions[agent.choose(again)].payload == o1.actions[i].payload
    agent.agent.choose = lambda obs: next(  # now the potion: engine number 0 is slot 2
        k for k, a in enumerate(obs.actions) if a.kind == "use_potion")
    o2 = _live_fight(hand[1:], [("QUEEN", 84), ("GUARD", 20)], energy=2, potions=[(2, "FIRE")])
    assert o2.actions[agent.choose(o2)].payload == {"action": "use_potion", "slot": 2}
    assert agent.on and not logs
    agent.close()


def test_lookahead_gives_up_when_the_fights_differ(tmp_path):
    hand = [("STRIKE", "AnyEnemy")]
    o = _live_fight(hand, [("QUEEN", 90)])

    class Live:
        def observe(self):
            return _live_fight(hand, [("QUEEN", 90)])
    agent, logs = _lookahead(tmp_path, [_engine_fight(hand, [("QUEEN", 77)])], Live())
    assert o.actions[agent.choose(o)].kind == "play_card"  # the plain agent's choice
    assert not agent.on and "77" in logs[0]
    agent.close()


def test_a_plan_stops_when_luck_goes_another_way():
    from sts2ai.search import fits, step_of
    hand = [("STRIKE", "AnyEnemy"), ("DEFEND", "Self")]
    planned = _engine_fight(hand, [("QUEEN", 90), ("GUARD", 20)])
    k = next(i for i, a in enumerate(planned.actions) if a.label.startswith("DEFEND"))
    step = step_of(planned, k)
    assert fits(_engine_fight(hand, [("QUEEN", 70), ("GUARD", 20)]), step)
    assert not fits(_engine_fight(hand, [("QUEEN", 90)]), step)  # the list of choices moved


class _Menus:
    """A game that waits in its menus, with one timeline epoch to reveal first."""

    def __init__(self, can_reveal=True):
        self.screen, self.waiting, self.inspect = "main", 1, False
        self.can_reveal, self.sent = can_reveal, []

    def _request(self, method, body=None):
        if self.screen == "run":
            return {"state_type": "map"}
        state = {"state_type": "menu", "menu_screen": self.screen}
        if self.screen == "main":
            state["options"] = ["timeline", "settings"] + (["singleplayer"] if not self.waiting else [])
            if self.waiting:
                state["options"].remove("timeline")
                state["blocked_options"] = [{"name": "timeline", "enabled": False,
                                             "reason": "manual_epoch_reveal_required"}]
        return state

    def menu_select(self, option, seed=None):
        self.sent.append(option)
        go = {("main", "singleplayer"): "singleplayer", ("singleplayer", "standard"): "character_select",
              ("timeline", "back"): "main"}
        if (self.screen, option) == ("main", "timeline_reveal"):
            if not self.can_reveal:
                return {"status": "error", "error": "Unknown menu option"}
            self.screen = "timeline"
        elif (self.screen, option) == ("timeline", "reveal"):
            if not self.waiting:
                return {"status": "ok", "done": True}
            self.waiting, self.inspect = 0, True
        elif (self.screen, option) == ("timeline", "advance"):
            if not self.inspect:
                return {"status": "ok", "done": True}
            self.inspect = False
        elif (self.screen, option) == ("character_select", "embark"):
            self.screen = "run"
        elif (self.screen, option) in go:
            self.screen = go[(self.screen, option)]
        return {"status": "ok"}


def test_start_run_reveals_the_timeline_first(monkeypatch):
    from sts2ai import live_menu
    monkeypatch.setattr(live_menu.time, "sleep", lambda s: None)
    game = _Menus()
    assert live_menu.start_run(game, log=lambda m: None) == "started"
    assert game.sent == ["timeline_reveal", "reveal", "advance", "advance", "reveal", "back",
                         "singleplayer", "standard", "IRONCLAD", "embark"]
    old = _Menus(can_reveal=False)
    assert live_menu.start_run(old, log=lambda m: None) == "timeline_unlock_pending"


def test_lookahead_does_not_skip_what_the_game_cannot_skip(tmp_path):
    from sts2ai.core import CARD_SELECT, Action, Observation
    hand = [("STRIKE", "AnyEnemy")]
    pick = Observation(CARD_SELECT, 2, 16, 50, 80, 0, {"decision": "card_select", "cards": [
        {"index": 0, "id": "CARD.DISINTEGRATION", "upgraded": False},
        {"index": 1, "id": "CARD.MIND_ROT", "upgraded": False}]}, [
        Action("skip", {}, {"action": "skip_select"}, "skip"),
        Action("select_card", {"indices": [1]}, {"action": "select_cards"}, "Mind Rot")])
    agent, logs = _lookahead(tmp_path, [_engine_fight(hand, [("QUEEN", 90)]), pick, pick])
    o = _live_fight(hand, [("QUEEN", 90)])
    agent.choose(o)
    live = LiveBridge()._parse({"state_type": "card_select", "run": {"act": 3, "floor": 48},
                                "player": {"hp": 50, "max_hp": 80}, "card_select": {
        "screen_type": "choose", "can_skip": False, "cards": [
            {"index": 0, "id": "DISINTEGRATION", "is_upgraded": False},
            {"index": 1, "id": "MIND_ROT", "is_upgraded": False}]}})
    assert not any(a.kind == "skip" for a in live.actions)
    i = agent.choose(live)  # the plain agent (always the first) would have skipped
    assert live.actions[i].params.get("index") == 1 and agent.on and not logs
    agent.close()


def test_rest_before_the_act_3_boss():
    from sts2ai.agents.rest_rule import RestBeforeBoss
    from sts2ai.core import REST, Action, Observation

    class Upgrade:
        name = "u"

        def choose(self, obs):
            return 1
    acts = [Action("rest_option", {"option_id": "heal"}, {}, "Rest"),
            Action("rest_option", {"option_id": "smith"}, {}, "Smith")]
    agent = RestBeforeBoss(Upgrade())
    rest = lambda floor, hp: Observation(REST, 3, floor, hp, 80, 0, {}, acts)
    assert agent.choose(rest(14, 50)) == 0  # engine floors
    assert agent.choose(rest(47, 50)) == 0  # game floors
    assert agent.choose(rest(47, 70)) == 1  # enough HP
    assert agent.choose(rest(10, 20)) == 1  # not the last rest site


def test_lookahead_grid_pick_does_not_click_twice():
    """"Up to 2 cards" grids do not show the selection: one click per card, then confirm."""
    from sts2ai.lookahead import LookaheadAgent
    from sts2ai.core import CARD_SELECT, Action, Observation
    la = LookaheadAgent.__new__(LookaheadAgent)
    la.clicked, la.picks, la._off = None, [("DEFEND_IRONCLAD", False)], lambda m: None
    screen = {"screen_type": "NCombatPileCardSelectScreen", "prompt": "最大2枚", "can_confirm": True,
              "cards": [{"index": 0, "id": "STRIKE_IRONCLAD"}, {"index": 1, "id": "DEFEND_IRONCLAD"}]}
    sel = lambda i: Action("select_card", {"index": i}, {"action": "select_card", "index": i}, "")
    obs = Observation(CARD_SELECT, 1, 2, 80, 80, 0, {"card_select": screen}, [sel(0), sel(1)])
    assert obs.actions[la._pick(obs)].params["index"] == 1
    obs = Observation(CARD_SELECT, 1, 2, 80, 80, 0, {"card_select": screen}, [sel(0)])
    assert obs.actions[la._pick(obs)].payload == {"action": "confirm_selection"}
