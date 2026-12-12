from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from connect_four.bitboard import BitBoard

Evaluator = Callable[[BitBoard], tuple[np.ndarray, float]]


class Node:
    __slots__ = ("children", "prior", "value_sum", "visits")

    def __init__(self, prior: float) -> None:
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children: dict[int, Node] = {}

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


class MCTS:
    def __init__(
        self,
        evaluator: Evaluator,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 1.0,
        dirichlet_epsilon: float = 0.25,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.rng = rng or np.random.default_rng()
        self.root: Node | None = None
        self.root_value = 0.0

    def expand(self, node: Node, board: BitBoard, priors: np.ndarray) -> None:
        legal = board.legal_moves()
        total = float(sum(priors[c] for c in legal))
        for column in legal:
            prior = priors[column] / total if total > 0 else 1.0 / len(legal)
            node.children[column] = Node(float(prior))

    def select(self, node: Node) -> tuple[int, Node]:
        scale = self.c_puct * math.sqrt(node.visits + 1)
        best_score = -math.inf
        best: tuple[int, Node] | None = None
        for column, child in node.children.items():
            score = child.q + scale * child.prior / (1 + child.visits)
            if score > best_score:
                best_score = score
                best = (column, child)
        assert best is not None
        return best

    def add_noise(self, node: Node) -> None:
        columns = list(node.children)
        noise = self.rng.dirichlet([self.dirichlet_alpha] * len(columns))
        for column, sample in zip(columns, noise, strict=True):
            child = node.children[column]
            child.prior = (
                1 - self.dirichlet_epsilon
            ) * child.prior + self.dirichlet_epsilon * sample

    def run(self, board: BitBoard, simulations: int, noise: bool = False) -> np.ndarray:
        root = Node(1.0)
        priors, value = self.evaluator(board)
        self.expand(root, board, priors)
        self.root_value = value
        if noise and root.children:
            self.add_noise(root)
        for _ in range(simulations):
            node = root
            path = [root]
            work = board.copy()
            while node.children:
                column, node = self.select(node)
                work.play(column)
                path.append(node)
            if work.last_move_won():
                leaf_value = -1.0
            elif work.is_full():
                leaf_value = 0.0
            else:
                priors, leaf_value = self.evaluator(work)
                self.expand(node, work, priors)
            value = -leaf_value
            for visited in reversed(path):
                visited.value_sum += value
                visited.visits += 1
                value = -value
        self.root = root
        counts = np.zeros(7, dtype=np.float32)
        for column, child in root.children.items():
            counts[column] = child.visits
        return counts

    def root_q_values(self) -> dict[int, float]:
        if self.root is None:
            return {}
        return {c: child.q for c, child in self.root.children.items() if child.visits}


def visits_to_policy(counts: np.ndarray, temperature: float) -> np.ndarray:
    if counts.sum() == 0:
        return np.full(7, 1 / 7, dtype=np.float32)
    if temperature <= 1e-6:
        policy = np.zeros_like(counts)
        best = np.flatnonzero(counts == counts.max())
        policy[best] = 1.0 / len(best)
        return policy
    scaled = counts ** (1.0 / temperature)
    return (scaled / scaled.sum()).astype(np.float32)
