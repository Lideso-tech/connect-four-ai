from __future__ import annotations

import random

from connect_four.agents.base import Agent
from connect_four.agents.minimax import MinimaxAgent, SearchStyle
from connect_four.agents.solver import Solver, SolverTimeout
from connect_four.bitboard import CENTER_ORDER, BitBoard

PERSONALITIES = ("aggressive", "defensive", "troll", "merciful")


def aggressive_agent(depth: int = 5, seed: int | None = None) -> MinimaxAgent:
    return MinimaxAgent(
        depth=depth,
        style=SearchStyle(attack=2.5, defense=0.6),
        noise=8.0,
        seed=seed,
        name="aggressive",
    )


def defensive_agent(depth: int = 5, seed: int | None = None) -> MinimaxAgent:
    return MinimaxAgent(
        depth=depth,
        style=SearchStyle(attack=0.5, defense=2.5),
        noise=4.0,
        seed=seed,
        name="defensive",
    )


def merciful_agent(depth: int = 4, seed: int | None = None) -> MinimaxAgent:
    return MinimaxAgent(depth=depth, noise=25.0, mercy=0.6, seed=seed, name="merciful")


class TrollAgent(Agent):
    name = "troll"

    def __init__(self, depth: int = 5, time_limit: float = 1.0, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self.solver = Solver(time_limit=time_limit)
        self.search_agent = MinimaxAgent(
            depth=depth, style=SearchStyle(slow_wins=True), noise=15.0, seed=seed, name="troll"
        )
        self.toying = False

    def evaluate_columns(self, board: BitBoard) -> dict[int, float]:
        return self.search_agent.evaluate_columns(board)

    def select_move(self, board: BitBoard) -> int:
        self.toying = False
        if board.move_count >= 10:
            try:
                scores = self.solver.analyze(board)
            except SolverTimeout:
                scores = None
            if scores is not None:
                winning = {c: s for c, s in scores.items() if s > 0}
                if winning:
                    slowest = min(winning.values())
                    options = [c for c, s in winning.items() if s == slowest]
                    self.toying = len(winning) < len(scores) or slowest < max(winning.values())
                    return self.rng.choice(options)
                best = max(scores.values())
                options = [c for c, s in scores.items() if s == best]
                return min(options, key=CENTER_ORDER.index)
        return self.search_agent.select_move(board)


def create_personality(name: str, seed: int | None = None) -> Agent:
    if name == "aggressive":
        return aggressive_agent(seed=seed)
    if name == "defensive":
        return defensive_agent(seed=seed)
    if name == "troll":
        return TrollAgent(seed=seed)
    if name == "merciful":
        return merciful_agent(seed=seed)
    raise ValueError(f"unknown personality {name}")
