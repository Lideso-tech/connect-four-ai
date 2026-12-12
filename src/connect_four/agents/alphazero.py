from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from connect_four.agents.base import Agent, immediate_tactics
from connect_four.agents.mcts import MCTS, visits_to_policy
from connect_four.agents.neural import HARD, NeuralLevel
from connect_four.agents.solver import Solver, SolverTimeout
from connect_four.bitboard import CENTER_ORDER, BitBoard
from connect_four.encoding import encode_planes
from connect_four.nn_torch.models import get_device, load_model
from connect_four.paths import MODELS_DIR

LINEAGE_DIR = MODELS_DIR / "alphazero"
LINEAGE_FILE = LINEAGE_DIR / "lineage.json"


class NetworkEvaluator:
    def __init__(self, model: nn.Module, device: torch.device | None = None) -> None:
        self.device = device or next(model.parameters()).device
        self.model = model.to(self.device).eval()
        self.cache: dict[int, tuple[np.ndarray, float]] = {}

    def __call__(self, board: BitBoard) -> tuple[np.ndarray, float]:
        key = board.key()
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        x = torch.from_numpy(encode_planes(board)[None]).to(self.device)
        with torch.no_grad():
            logits, value = self.model(x)
        priors = torch.softmax(logits[0], dim=0).cpu().numpy()
        result = (priors, float(value[0].item()))
        if len(self.cache) > 200_000:
            self.cache.clear()
        self.cache[key] = result
        return result


class AlphaZeroAgent(Agent):
    def __init__(
        self,
        model: nn.Module,
        level: NeuralLevel = HARD,
        seed: int | None = None,
        name: str = "alphazero",
    ) -> None:
        self.name = name
        self.level = level
        self.evaluator = NetworkEvaluator(model)
        self.mcts = MCTS(self.evaluator, rng=np.random.default_rng(seed))
        self.rng = random.Random(seed)
        self.solver = Solver(time_limit=1.0) if level.solver_endgame else None
        self.last_counts = np.zeros(7, dtype=np.float32)

    @classmethod
    def from_file(
        cls, path: Path, level: NeuralLevel = HARD, seed: int | None = None, name: str = "alphazero"
    ) -> AlphaZeroAgent:
        if not path.exists():
            raise FileNotFoundError(
                f"model {path} not found, train it: connect-four train alphazero"
            )
        model, _ = load_model(path, get_device())
        return cls(model, level, seed, name)

    @classmethod
    def for_level(
        cls, level: str, model_path: Path | None = None, seed: int | None = None
    ) -> AlphaZeroAgent:
        from connect_four.agents.registry import NEURAL_LEVELS

        settings = NEURAL_LEVELS[level]
        if model_path is not None:
            return cls.from_file(model_path, settings, seed)
        path = checkpoint_for_level(level)
        return cls.from_file(path, settings, seed, name=f"alphazero-{level}")

    def evaluate_columns(self, board: BitBoard) -> dict[int, float]:
        self.last_counts = self.mcts.run(board, max(32, self.level.simulations // 2))
        values = self.mcts.root_q_values()
        priors, _ = self.evaluator(board)
        return {c: float(values.get(c, priors[c] - 1.0)) for c in board.legal_moves()}

    def policy(self, board: BitBoard) -> np.ndarray:
        counts = self.mcts.run(board, self.level.simulations)
        self.last_counts = counts
        return visits_to_policy(counts, self.level.temperature)

    def select_move(self, board: BitBoard) -> int:
        legal = board.legal_moves()
        if self.level.random_move_probability and self.rng.random() < (
            self.level.random_move_probability
        ):
            return self.rng.choice(legal)
        if self.level.tactics:
            tactic = immediate_tactics(board)
            if tactic is not None:
                return tactic
        if self.solver is not None and board.move_count >= 14:
            try:
                scores = self.solver.analyze(board)
                best = max(scores.values())
                return min((c for c, s in scores.items() if s == best), key=CENTER_ORDER.index)
            except SolverTimeout:
                pass
        policy = self.policy(board)
        if self.level.temperature <= 0:
            best = policy.max()
            return min((c for c in legal if policy[c] >= best - 1e-9), key=CENTER_ORDER.index)
        return int(self.rng.choices(range(7), weights=policy.tolist())[0])


def read_lineage(path: Path = LINEAGE_FILE) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_for_level(level: str) -> Path:
    lineage = [e for e in read_lineage() if (LINEAGE_DIR / e["file"]).exists()]
    if not lineage or level in ("hard", "impossible"):
        return MODELS_DIR / "alphazero.pt"
    if level == "easy":
        return LINEAGE_DIR / lineage[min(1, len(lineage) - 1)]["file"]
    return LINEAGE_DIR / lineage[len(lineage) // 2]["file"]
