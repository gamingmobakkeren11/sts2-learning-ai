from .linear_pg import LinearPGAgent
from .rule_based import RandomAgent, RuleAgent


def make_agent(name: str, model_path: str | None = None, train: bool = True):
    if name == "random":
        return RandomAgent()
    if name == "rule":
        return RuleAgent()
    if name == "linear_pg":
        return LinearPGAgent(path=model_path, train=train)
    if name == "ppo":
        from .ppo import PPOAgent  # needs torch; import only when asked for
        return PPOAgent(path=model_path or "models/ppo_headless.pt")
    raise ValueError(f"unknown agent: {name}")
