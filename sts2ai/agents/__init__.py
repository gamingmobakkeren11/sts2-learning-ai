from .linear_pg import LinearPGAgent
from .rule_based import RandomAgent, RuleAgent


def make_agent(name: str, model_path: str | None = None, train: bool = True):
    if name == "random":
        return RandomAgent()
    if name == "rule":
        return RuleAgent()
    if name == "linear_pg":
        return LinearPGAgent(path=model_path, train=train)
    raise ValueError(f"unknown agent: {name}")
