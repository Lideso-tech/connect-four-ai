from __future__ import annotations

from pathlib import Path

from connect_four.agents.base import Agent, RandomAgent
from connect_four.agents.minimax import MinimaxAgent
from connect_four.agents.neural import NeuralLevel
from connect_four.agents.personalities import PERSONALITIES, create_personality
from connect_four.agents.solver import SolverAgent
from connect_four.paths import MODELS_DIR

LEVELS = ("easy", "medium", "hard", "impossible")

CLASSIC_AGENTS = ("random", "minimax", "solver", *PERSONALITIES)
NUMPY_AGENTS = ("numpy_mlp", "numpy_dqn")
TORCH_AGENTS = ("torch_mlp", "torch_cnn", "torch_dqn", "alphazero")
AGENT_NAMES = (*CLASSIC_AGENTS, *NUMPY_AGENTS, *TORCH_AGENTS)

DEFAULT_MODEL_FILES = {
    "numpy_mlp": "numpy_mlp.npz",
    "numpy_dqn": "numpy_dqn.npz",
    "torch_mlp": "torch_mlp.pt",
    "torch_cnn": "torch_cnn.pt",
    "torch_dqn": "torch_dqn.pt",
    "alphazero": "alphazero.pt",
}


NEURAL_LEVELS = {
    "easy": NeuralLevel(1.0, 0.15, False, False, 16),
    "medium": NeuralLevel(0.25, 0.0, True, False, 64),
    "hard": NeuralLevel(0.0, 0.0, True, False, 200),
    "impossible": NeuralLevel(0.0, 0.0, True, True, 400),
}

MINIMAX_LEVELS = {
    "easy": {"depth": 1, "random_move_probability": 0.3, "noise": 30.0},
    "medium": {"depth": 3, "random_move_probability": 0.0, "noise": 10.0},
    "hard": {"depth": 6, "random_move_probability": 0.0, "noise": 0.0},
}


def default_model_path(name: str) -> Path:
    return MODELS_DIR / DEFAULT_MODEL_FILES[name]


def normalize_name(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def create_agent(
    name: str,
    level: str = "hard",
    seed: int | None = None,
    model_path: Path | None = None,
) -> Agent:
    key = normalize_name(name)
    if level not in LEVELS:
        raise ValueError(f"unknown level {level}, choose from {', '.join(LEVELS)}")
    if key == "random":
        return RandomAgent(seed)
    if key == "minimax":
        if level == "impossible":
            agent: Agent = SolverAgent()
            agent.name = "minimax-impossible"
            return agent
        settings = MINIMAX_LEVELS[level]
        return MinimaxAgent(
            depth=int(settings["depth"]),
            random_move_probability=float(settings["random_move_probability"]),
            noise=float(settings["noise"]),
            seed=seed,
            name=f"minimax-{level}",
        )
    if key == "solver":
        return SolverAgent()
    if key in PERSONALITIES:
        return create_personality(key, seed)
    if key in NUMPY_AGENTS:
        from connect_four.agents.numpy_agents import NumpyNetworkAgent

        path = model_path or default_model_path(key)
        return NumpyNetworkAgent.load(path, key, NEURAL_LEVELS[level], seed)
    if key in ("torch_mlp", "torch_cnn", "torch_dqn"):
        from connect_four.agents.torch_agents import TorchNetworkAgent

        path = model_path or default_model_path(key)
        return TorchNetworkAgent.load(path, key, NEURAL_LEVELS[level], seed)
    if key == "alphazero":
        from connect_four.agents.alphazero import AlphaZeroAgent

        return AlphaZeroAgent.for_level(level, model_path, seed)
    raise ValueError(f"unknown agent {name}, choose from {', '.join(AGENT_NAMES)}")


def available_agents() -> list[str]:
    names = list(CLASSIC_AGENTS)
    for name in (*NUMPY_AGENTS, *TORCH_AGENTS):
        if default_model_path(name).exists():
            names.append(name)
    return names
