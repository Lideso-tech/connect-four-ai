from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from connect_four.agents.solver import Solver, SolverTimeout
from connect_four.bitboard import BOARD_MASK, BOTTOM_MASK, BitBoard, winning_position
from connect_four.game import GameRecord


@dataclass
class GameQuality:
    moves: dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})
    blunders: dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})

    def blunder_rate(self, player: int) -> float:
        return self.blunders[player] / self.moves[player] if self.moves[player] else 0.0

    @property
    def worst_rate(self) -> float:
        return max(self.blunder_rate(1), self.blunder_rate(2))


def opponent_threats(board: BitBoard) -> int:
    possible = (board.mask + BOTTOM_MASK) & BOARD_MASK
    return winning_position(board.current ^ board.mask, board.mask) & possible


def is_tactical_blunder(board: BitBoard, column: int) -> bool:
    wins = board.winning_moves()
    if wins and column not in wins:
        return True
    threats = opponent_threats(board)
    if threats and not wins:
        single = (threats & (threats - 1)) == 0
        if single and board.child(column).winning_moves():
            return True
    return False


def game_quality(
    record: GameRecord, solver: Solver | None = None, solver_from: int = 18
) -> GameQuality:
    quality = GameQuality()
    board = BitBoard()
    for column in record.moves:
        player = board.player_to_move
        quality.moves[player] += 1
        blunder = is_tactical_blunder(board, column)
        if not blunder and solver is not None and board.move_count >= solver_from:
            try:
                scores = solver.analyze(board)
                best = max(scores.values())
                blunder = (best >= 0) and scores[column] < 0
            except SolverTimeout:
                blunder = False
        if blunder:
            quality.blunders[player] += 1
        board.play(column)
    return quality


@dataclass
class FilterReport:
    kept: list[GameRecord]
    dropped: list[GameRecord]
    rates: list[float]

    def summary(self) -> str:
        total = len(self.kept) + len(self.dropped)
        return f"kept {len(self.kept)}/{total} games, dropped {len(self.dropped)}"


def filter_games(
    records: list[GameRecord],
    max_blunder_rate: float = 0.2,
    z_threshold: float = 2.5,
    solver_nodes: int | None = None,
) -> FilterReport:
    solver = Solver(node_limit=solver_nodes) if solver_nodes else None
    valid = [r for r in records if r.verify()]
    rates = [game_quality(r, solver).worst_rate for r in valid]
    if not valid:
        return FilterReport([], list(records), [])
    values = np.array(rates)
    z_scores = (values - values.mean()) / max(float(values.std()), 0.05)
    kept = []
    dropped = [r for r in records if r not in valid]
    for record, rate, z in zip(valid, rates, z_scores, strict=True):
        if rate > max_blunder_rate or z > z_threshold:
            dropped.append(record)
        else:
            kept.append(record)
    return FilterReport(kept, dropped, rates)
