from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from connect_four.agents.base import Agent, immediate_tactics, pick_from_scores
from connect_four.agents.solver import Solver, SolverTimeout
from connect_four.bitboard import CENTER_ORDER, BitBoard


@dataclass(frozen=True)
class NeuralLevel:
    temperature: float = 0.0
    random_move_probability: float = 0.0
    tactics: bool = True
    solver_endgame: bool = False
    simulations: int = 200


HARD = NeuralLevel()


class ValueNetworkAgent(Agent):
    def __init__(self, name: str, level: NeuralLevel = HARD, seed: int | None = None) -> None:
        self.name = name
        self.level = level
        self.rng = random.Random(seed)
        self.solver = Solver(time_limit=1.0) if level.solver_endgame else None

    def column_values(self, board: BitBoard) -> np.ndarray:
        raise NotImplementedError

    def evaluate_columns(self, board: BitBoard) -> dict[int, float]:
        values = self.column_values(board)
        return {c: float(np.clip(values[c], -1.0, 1.0)) for c in board.legal_moves()}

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
        values = self.column_values(board)
        return pick_from_scores(
            {c: float(values[c]) for c in legal}, self.rng, self.level.temperature
        )
