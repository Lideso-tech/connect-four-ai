from __future__ import annotations

import json
import time
from pathlib import Path

from connect_four.agents.base import Agent
from connect_four.agents.minimax import MinimaxAgent
from connect_four.bitboard import (
    BOARD_MASK,
    BOTTOM_MASK,
    CELLS,
    CENTER_ORDER,
    COLUMN_MASKS,
    BitBoard,
    winning_position,
)
from connect_four.paths import MODELS_DIR

MIN_SCORE = -(CELLS // 2) + 3
MAX_SCORE = (CELLS + 1) // 2 - 3
TABLE_LIMIT = 1_500_000
DEFAULT_BOOK = MODELS_DIR / "opening_book.json"


class SolverTimeout(Exception):
    pass


def trunc_half(value: int) -> int:
    return int(value / 2)


class Solver:
    def __init__(self, time_limit: float | None = None, node_limit: int | None = None) -> None:
        self.time_limit = time_limit
        self.node_limit = node_limit
        self.table: dict[int, int] = {}
        self.nodes = 0
        self.deadline = float("inf")
        self.node_budget = float("inf")

    def start_budget(self) -> None:
        self.nodes = 0
        self.deadline = time.perf_counter() + self.time_limit if self.time_limit else float("inf")
        self.node_budget = self.node_limit if self.node_limit else float("inf")
        if len(self.table) > TABLE_LIMIT:
            self.table.clear()

    def negamax(self, current: int, mask: int, moves: int, alpha: int, beta: int) -> int:
        self.nodes += 1
        if self.nodes & 1023 == 0 and (
            self.nodes > self.node_budget or time.perf_counter() > self.deadline
        ):
            raise SolverTimeout
        possible = (mask + BOTTOM_MASK) & BOARD_MASK
        opponent = current ^ mask
        opponent_wins = winning_position(opponent, mask)
        forced = possible & opponent_wins
        if forced:
            if forced & (forced - 1):
                return -((CELLS - moves) // 2)
            possible = forced
        candidates = possible & ~(opponent_wins >> 1)
        if candidates == 0:
            return -((CELLS - moves) // 2)
        if moves >= CELLS - 2:
            return 0
        lower = -((CELLS - 2 - moves) // 2)
        if alpha < lower:
            alpha = lower
            if alpha >= beta:
                return alpha
        upper = (CELLS - 1 - moves) // 2
        key = current + mask
        stored = self.table.get(key)
        if stored is not None:
            upper = stored
        if beta > upper:
            beta = upper
            if alpha >= beta:
                return beta
        ordered = []
        for index, column in enumerate(CENTER_ORDER):
            move = candidates & COLUMN_MASKS[column]
            if move:
                threat_count = winning_position(current | move, mask).bit_count()
                ordered.append((-threat_count, index, move))
        ordered.sort()
        for _, _, move in ordered:
            score = -self.negamax(opponent, mask | move, moves + 1, -beta, -alpha)
            if score >= beta:
                return score
            if score > alpha:
                alpha = score
        self.table[key] = alpha
        return alpha

    def search(self, board: BitBoard, weak: bool = False) -> int:
        moves = board.move_count
        if board.winning_moves():
            return (CELLS + 1 - moves) // 2
        low = -((CELLS - moves) // 2)
        high = (CELLS + 1 - moves) // 2
        if weak:
            low, high = -1, 1
        while low < high:
            middle = low + (high - low) // 2
            if middle <= 0 and trunc_half(low) < middle:
                middle = trunc_half(low)
            elif middle >= 0 and trunc_half(high) > middle:
                middle = trunc_half(high)
            result = self.negamax(board.current, board.mask, moves, middle, middle + 1)
            if result <= middle:
                high = result
            else:
                low = result
        return low

    def solve(self, board: BitBoard, weak: bool = False) -> int:
        if board.is_terminal():
            raise ValueError("position is already finished")
        self.start_budget()
        return self.search(board, weak)

    def analyze(self, board: BitBoard, weak: bool = False) -> dict[int, int]:
        if board.is_terminal():
            raise ValueError("position is already finished")
        self.start_budget()
        scores: dict[int, int] = {}
        moves = board.move_count
        for column in board.legal_moves():
            if board.is_winning_move(column):
                scores[column] = (CELLS + 1 - moves) // 2
                continue
            child = board.child(column)
            if child.is_full():
                scores[column] = 0
                continue
            scores[column] = -self.search(child, weak)
        return scores

    def best_moves(self, board: BitBoard) -> list[int]:
        scores = self.analyze(board)
        best = max(scores.values())
        return sorted(c for c, s in scores.items() if s == best)


def score_to_value(score: int) -> float:
    if score > 0:
        return min(1.0, 0.5 + score / 42)
    if score < 0:
        return max(-1.0, -0.5 + score / 42)
    return 0.0


def load_opening_book(path: Path = DEFAULT_BOOK) -> dict[str, dict[int, int]]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {key: {int(c): int(s) for c, s in value.items()} for key, value in raw.items()}


def save_opening_book(book: dict[str, dict[int, int]], path: Path = DEFAULT_BOOK) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {key: {str(c): s for c, s in value.items()} for key, value in book.items()}
    path.write_text(json.dumps(serializable, sort_keys=True), encoding="utf-8")


class SolverAgent(Agent):
    name = "solver"

    def __init__(
        self,
        time_limit: float = 3.0,
        fallback_depth: int = 7,
        book: dict[str, dict[int, int]] | None = None,
    ) -> None:
        self.solver = Solver(time_limit=time_limit)
        self.fallback = MinimaxAgent(depth=fallback_depth, name="solver-fallback")
        self.book = load_opening_book() if book is None else book
        self.last_exact = False

    def exact_scores(self, board: BitBoard) -> dict[int, int] | None:
        known = self.book.get(board.moves_string()) if board.moves else None
        if known is None and board.move_count == 0:
            known = self.book.get("")
        if known is not None:
            return known
        try:
            return self.solver.analyze(board)
        except SolverTimeout:
            return None

    def evaluate_columns(self, board: BitBoard) -> dict[int, float]:
        scores = self.exact_scores(board)
        self.last_exact = scores is not None
        if scores is None:
            return self.fallback.evaluate_columns(board)
        return {c: score_to_value(s) for c, s in sorted(scores.items())}

    def select_move(self, board: BitBoard) -> int:
        scores = self.exact_scores(board)
        self.last_exact = scores is not None
        if scores is None:
            return self.fallback.select_move(board)
        best = max(scores.values())
        candidates = [c for c, s in scores.items() if s == best]
        return min(candidates, key=CENTER_ORDER.index)
