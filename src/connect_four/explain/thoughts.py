from __future__ import annotations

from collections.abc import Callable

from connect_four.agents.base import Agent
from connect_four.bitboard import BitBoard
from connect_four.explain.evalbar import PositionEvaluator

Evaluator = Callable[[BitBoard], float]


def column_thoughts(
    agent: Agent | None, board: BitBoard, fallback: Evaluator | None = None
) -> dict[int, float]:
    if board.is_terminal():
        return {}
    if agent is not None:
        values = agent.evaluate_columns(board.copy())
        if values:
            return dict(values)
    evaluator = fallback or PositionEvaluator(depth=3)
    thoughts = {}
    for column in board.legal_moves():
        if board.is_winning_move(column):
            thoughts[column] = 1.0
            continue
        child = board.child(column)
        thoughts[column] = 0.0 if child.is_full() else -evaluator(child)
    return thoughts


def describe_thoughts(thoughts: dict[int, float]) -> str:
    if not thoughts:
        return "no moves left"
    best = max(thoughts, key=lambda c: thoughts[c])
    worst = min(thoughts, key=lambda c: thoughts[c])
    mood = "winning" if thoughts[best] > 0.6 else "losing" if thoughts[best] < -0.6 else "balanced"
    return f"favourite column {best} ({thoughts[best]:+.2f}), avoids {worst}, position {mood}"
