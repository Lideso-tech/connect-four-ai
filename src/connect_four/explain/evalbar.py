from __future__ import annotations

from dataclasses import dataclass

from connect_four.agents.minimax import MinimaxSearch, score_to_value
from connect_four.agents.solver import Solver, SolverTimeout
from connect_four.agents.solver import score_to_value as solver_value
from connect_four.bitboard import BitBoard
from connect_four.board import PLAYER_ONE


@dataclass
class Evaluation:
    value: float
    exact: bool
    score: int | None


class PositionEvaluator:
    def __init__(self, depth: int = 5, solver_nodes: int = 60_000, solver_from: int = 14) -> None:
        self.search = MinimaxSearch(depth)
        self.solver = Solver(node_limit=solver_nodes)
        self.solver_from = solver_from
        self.cache: dict[int, Evaluation] = {}

    def evaluate(self, board: BitBoard) -> Evaluation:
        key = board.key()
        if key in self.cache:
            return self.cache[key]
        if board.is_terminal():
            result = Evaluation(-1.0 if board.last_move_won() else 0.0, True, None)
        else:
            result = None
            if board.move_count >= self.solver_from:
                try:
                    score = self.solver.solve(board)
                    result = Evaluation(solver_value(score), True, score)
                except SolverTimeout:
                    result = None
            if result is None:
                scores = self.search.column_scores(board)
                result = Evaluation(score_to_value(max(scores.values())), False, None)
        if len(self.cache) > 50_000:
            self.cache.clear()
        self.cache[key] = result
        return result

    def __call__(self, board: BitBoard) -> float:
        return self.evaluate(board).value


def player_one_share(board: BitBoard, value_for_player_to_move: float) -> float:
    value = value_for_player_to_move
    if board.player_to_move != PLAYER_ONE:
        value = -value
    return max(0.0, min(1.0, (value + 1.0) / 2.0))
