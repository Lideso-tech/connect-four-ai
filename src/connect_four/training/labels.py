from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from connect_four.agents.minimax import MinimaxSearch, score_to_value
from connect_four.agents.solver import Solver, SolverTimeout
from connect_four.agents.solver import score_to_value as solver_value
from connect_four.bitboard import BitBoard
from connect_four.board import COLUMNS
from connect_four.encoding import encode_planes
from connect_four.paths import DATA_DIR

DEFAULT_LABELS = DATA_DIR / "solver_labels.npz"


@dataclass
class LabeledPosition:
    moves: str
    values: list[float]
    legal: list[bool]
    exact: bool


def random_position(rng: random.Random, plies: int, search: MinimaxSearch) -> BitBoard | None:
    board = BitBoard()
    for _ in range(plies):
        legal = board.legal_moves()
        safe = [c for c in legal if not board.is_winning_move(c)]
        if not safe:
            return None
        if rng.random() < 0.5:
            column = rng.choice(safe)
        else:
            scores = search.column_scores(board)
            ranked = sorted(
                (c for c in safe), key=lambda c: scores.get(c, -1e9) + rng.uniform(0, 40)
            )
            column = ranked[-1]
        board.play(column)
        if board.is_terminal():
            return None
    return board


def generate_positions(count: int, min_moves: int, max_moves: int, seed: int = 0) -> list[BitBoard]:
    rng = random.Random(seed)
    search = MinimaxSearch(depth=2)
    seen: set[int] = set()
    positions: list[BitBoard] = []
    while len(positions) < count:
        plies = rng.randint(min_moves, max_moves)
        board = random_position(rng, plies, search)
        if board is None or board.key() in seen:
            continue
        seen.add(board.key())
        positions.append(board)
    return positions


def label_position(board: BitBoard, solver: Solver, fallback: MinimaxSearch) -> LabeledPosition:
    legal = [board.can_play(c) for c in range(COLUMNS)]
    values = [0.0] * COLUMNS
    try:
        scores = solver.analyze(board)
        for column, score in scores.items():
            values[column] = solver_value(score)
        return LabeledPosition(board.moves_string(), values, legal, True)
    except SolverTimeout:
        scores_minimax = fallback.column_scores(board)
        for column, score in scores_minimax.items():
            values[column] = score_to_value(score)
        return LabeledPosition(board.moves_string(), values, legal, False)


def build_labels(
    count: int,
    min_moves: int = 4,
    max_moves: int = 30,
    solver_nodes: int = 200_000,
    fallback_depth: int = 6,
    seed: int = 0,
    progress: bool = False,
) -> list[LabeledPosition]:
    solver = Solver(node_limit=solver_nodes)
    fallback = MinimaxSearch(fallback_depth)
    positions = generate_positions(count, min_moves, max_moves, seed)
    labeled = []
    started = time.perf_counter()
    for index, board in enumerate(positions):
        labeled.append(label_position(board, solver, fallback))
        if progress and (index + 1) % 100 == 0:
            exact = sum(p.exact for p in labeled)
            elapsed = time.perf_counter() - started
            print(f"labeled {index + 1}/{count} exact={exact} {elapsed:.0f}s")
    return labeled


def save_labels(labeled: list[LabeledPosition], path: Path = DEFAULT_LABELS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        moves=np.array([p.moves for p in labeled], dtype=np.str_),
        values=np.array([p.values for p in labeled], dtype=np.float32),
        legal=np.array([p.legal for p in labeled], dtype=bool),
        exact=np.array([p.exact for p in labeled], dtype=bool),
    )


def load_labels(path: Path = DEFAULT_LABELS) -> list[LabeledPosition]:
    with np.load(path, allow_pickle=False) as data:
        return [
            LabeledPosition(str(m), [float(v) for v in values], [bool(x) for x in legal], bool(e))
            for m, values, legal, e in zip(
                data["moves"], data["values"], data["legal"], data["exact"], strict=True
            )
        ]


@dataclass
class TrainingArrays:
    planes: np.ndarray
    values: np.ndarray
    legal: np.ndarray
    policy: np.ndarray
    exact: np.ndarray


def to_arrays(labeled: list[LabeledPosition], augment: bool = True) -> TrainingArrays:
    planes = []
    values = []
    legal = []
    exact = []
    for item in labeled:
        board = BitBoard.from_string(item.moves)
        encoded = encode_planes(board)
        planes.append(encoded)
        values.append(item.values)
        legal.append(item.legal)
        exact.append(item.exact)
        if augment:
            planes.append(encoded[..., ::-1].copy())
            values.append(item.values[::-1])
            legal.append(item.legal[::-1])
            exact.append(item.exact)
    values_array = np.array(values, dtype=np.float32)
    legal_array = np.array(legal, dtype=bool)
    masked = np.where(legal_array, values_array, -np.inf)
    best = masked.max(axis=1, keepdims=True)
    policy = ((masked >= best - 1e-6) & legal_array).astype(np.float32)
    policy /= policy.sum(axis=1, keepdims=True)
    return TrainingArrays(
        planes=np.array(planes, dtype=np.float32),
        values=values_array,
        legal=legal_array,
        policy=policy,
        exact=np.array(exact, dtype=bool),
    )


def position_value_target(arrays: TrainingArrays) -> np.ndarray:
    masked = np.where(arrays.legal, arrays.values, -np.inf)
    return masked.max(axis=1).astype(np.float32)
