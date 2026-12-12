from __future__ import annotations

import math
import random
from dataclasses import dataclass

from connect_four.agents.base import Agent
from connect_four.agents.heuristic import evaluate
from connect_four.bitboard import (
    BOARD_MASK,
    BOTTOM_MASK,
    CELLS,
    CENTER_ORDER,
    COLUMN_MASKS,
    BitBoard,
    winning_position,
)

WIN_SCORE = 1_000_000
WIN_THRESHOLD = WIN_SCORE - 10_000


@dataclass
class SearchStyle:
    attack: float = 1.0
    defense: float = 1.0
    slow_wins: bool = False


def score_to_value(score: float) -> float:
    if score >= WIN_THRESHOLD:
        return 1.0
    if score <= -WIN_THRESHOLD:
        return -1.0
    return 0.95 * math.tanh(score / 150.0)


class MinimaxSearch:
    def __init__(self, depth: int, style: SearchStyle | None = None) -> None:
        self.depth = depth
        self.style = style or SearchStyle()
        self.nodes = 0
        self.root_player = 1
        self.table: dict[tuple[int, int], tuple[float, int]] = {}

    def win_value(self, ply: int) -> float:
        if self.style.slow_wins:
            return WIN_SCORE - 1000 + ply
        return WIN_SCORE - ply

    def leaf(self, board: BitBoard) -> float:
        if board.player_to_move == self.root_player:
            return evaluate(board, self.style.attack, self.style.defense)
        return evaluate(board, self.style.defense, self.style.attack)

    def negamax(self, board: BitBoard, depth: int, alpha: float, beta: float, ply: int) -> float:
        self.nodes += 1
        legal = board.legal_moves()
        if not legal:
            return 0.0
        for column in legal:
            if board.is_winning_move(column):
                return self.win_value(ply + 1)
        if board.move_count >= CELLS - 1:
            return 0.0
        possible = (board.mask + BOTTOM_MASK) & BOARD_MASK
        threats = winning_position(board.current ^ board.mask, board.mask) & possible
        if threats & (threats - 1):
            return -self.win_value(ply + 2)
        if depth <= 0:
            return self.leaf(board)
        if threats:
            order = [c for c in legal if threats & COLUMN_MASKS[c]]
        else:
            order = [c for c in CENTER_ORDER if c in legal]
            cached = self.table.get((board.key(), depth))
            if cached is not None and cached[1] in order:
                order.remove(cached[1])
                order.insert(0, cached[1])
        best = -math.inf
        best_move = order[0]
        for column in order:
            board.play(column)
            value = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
            board.undo()
            if value > best:
                best = value
                best_move = column
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break
        self.table[(board.key(), depth)] = (best, best_move)
        return best

    def column_scores(self, board: BitBoard) -> dict[int, float]:
        self.nodes = 0
        self.root_player = board.player_to_move
        if len(self.table) > 200_000:
            self.table.clear()
        work = board.copy()
        scores: dict[int, float] = {}
        for column in [c for c in CENTER_ORDER if work.can_play(c)]:
            if work.is_winning_move(column):
                scores[column] = self.win_value(1)
                continue
            work.play(column)
            scores[column] = -self.negamax(work, self.depth - 1, -math.inf, math.inf, 1)
            work.undo()
        return scores


class MinimaxAgent(Agent):
    def __init__(
        self,
        depth: int = 5,
        style: SearchStyle | None = None,
        noise: float = 0.0,
        random_move_probability: float = 0.0,
        mercy: float = 0.0,
        seed: int | None = None,
        name: str | None = None,
    ) -> None:
        self.search = MinimaxSearch(depth, style)
        self.noise = noise
        self.random_move_probability = random_move_probability
        self.mercy = mercy
        self.rng = random.Random(seed)
        self.name = name or f"minimax-d{depth}"
        self.last_scores: dict[int, float] = {}

    def evaluate_columns(self, board: BitBoard) -> dict[int, float]:
        scores = self.search.column_scores(board)
        self.last_scores = scores
        return {c: score_to_value(s) for c, s in sorted(scores.items())}

    def select_move(self, board: BitBoard) -> int:
        legal = board.legal_moves()
        if len(legal) == 1:
            return legal[0]
        if self.random_move_probability and self.rng.random() < self.random_move_probability:
            return self.rng.choice(legal)
        scores = self.search.column_scores(board)
        self.last_scores = scores
        candidates = dict(scores)
        if self.mercy and self.rng.random() < self.mercy:
            gentle = {c: s for c, s in candidates.items() if -WIN_THRESHOLD < s < WIN_THRESHOLD}
            if gentle and max(candidates.values()) >= WIN_THRESHOLD:
                candidates = gentle
        best = max(candidates.values())
        tolerance = self.noise if abs(best) < WIN_THRESHOLD else 0.0
        top = [c for c, s in candidates.items() if s >= best - tolerance - 1e-9]
        if tolerance > 0:
            return self.rng.choice(top)
        return min(top, key=CENTER_ORDER.index)
