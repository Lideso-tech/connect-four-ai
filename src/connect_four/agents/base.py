from __future__ import annotations

import random
from abc import ABC, abstractmethod

import numpy as np

from connect_four.bitboard import CENTER_ORDER, BitBoard


class Agent(ABC):
    name: str = "agent"

    @abstractmethod
    def select_move(self, board: BitBoard) -> int: ...

    def evaluate_columns(self, board: BitBoard) -> dict[int, float] | None:
        return None

    def reset(self) -> None:
        return None


class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def select_move(self, board: BitBoard) -> int:
        return self.rng.choice(board.legal_moves())


def immediate_tactics(board: BitBoard) -> int | None:
    wins = board.winning_moves()
    if wins:
        return wins[0]
    opponent_view = board.copy()
    opponent_view.current ^= opponent_view.mask
    threats = [c for c in board.legal_moves() if opponent_view.is_winning_move(c)]
    if threats:
        return threats[0]
    return None


def pick_from_scores(
    scores: dict[int, float],
    rng: random.Random,
    temperature: float = 0.0,
) -> int:
    columns = list(scores)
    values = np.array([scores[c] for c in columns], dtype=np.float64)
    if temperature <= 0:
        best = values.max()
        candidates = [c for c, v in zip(columns, values, strict=True) if v >= best - 1e-9]
        return min(candidates, key=CENTER_ORDER.index)
    logits = values / temperature
    logits -= logits.max()
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum()
    return columns[int(rng.choices(range(len(columns)), weights=probabilities.tolist())[0])]
