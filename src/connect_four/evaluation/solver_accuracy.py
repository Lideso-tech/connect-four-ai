from __future__ import annotations

from dataclasses import dataclass, field

from connect_four.agents.base import Agent
from connect_four.agents.solver import Solver, SolverTimeout
from connect_four.bitboard import BitBoard
from connect_four.training.labels import generate_positions


def outcome(score: int) -> int:
    return (score > 0) - (score < 0)


@dataclass
class AccuracyReport:
    agent: str
    positions: int = 0
    perfect: int = 0
    outcome_preserving: int = 0
    skipped: int = 0
    blunders: list[str] = field(default_factory=list)

    @property
    def perfect_rate(self) -> float:
        return self.perfect / self.positions if self.positions else 0.0

    @property
    def outcome_rate(self) -> float:
        return self.outcome_preserving / self.positions if self.positions else 0.0

    def summary(self) -> str:
        return (
            f"{self.agent}: {self.perfect_rate:.1%} perfect moves, "
            f"{self.outcome_rate:.1%} outcome-preserving moves "
            f"({self.positions} positions, {self.skipped} skipped)"
        )


def solved_positions(
    count: int, seed: int = 123, min_moves: int = 12, max_moves: int = 32, node_limit: int = 300_000
) -> list[tuple[BitBoard, dict[int, int]]]:
    solver = Solver(node_limit=node_limit)
    result = []
    for board in generate_positions(count, min_moves, max_moves, seed):
        try:
            result.append((board, solver.analyze(board)))
        except SolverTimeout:
            continue
    return result


def measure_accuracy(
    agent: Agent,
    positions: int = 100,
    seed: int = 123,
    dataset: list[tuple[BitBoard, dict[int, int]]] | None = None,
) -> AccuracyReport:
    data = dataset if dataset is not None else solved_positions(positions, seed)
    report = AccuracyReport(agent=agent.name)
    report.skipped = positions - len(data) if dataset is None else 0
    for board, scores in data:
        move = agent.select_move(board.copy())
        best = max(scores.values())
        report.positions += 1
        if scores[move] == best:
            report.perfect += 1
        if outcome(scores[move]) == outcome(best):
            report.outcome_preserving += 1
        else:
            report.blunders.append(f"{board.moves_string()}:{move}")
    return report
