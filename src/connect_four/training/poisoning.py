from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from connect_four.agents.base import Agent
from connect_four.agents.minimax import MinimaxAgent
from connect_four.agents.numpy_agents import NumpyNetworkAgent
from connect_four.bitboard import BitBoard
from connect_four.evaluation.arena import all_openings, play_game, play_match
from connect_four.game import GameRecord
from connect_four.nn_numpy.losses import mse
from connect_four.nn_numpy.model import Sequential, mlp
from connect_four.nn_numpy.optimizers import Adam
from connect_four.paths import EXPERIMENTS_DIR
from connect_four.training.game_filter import filter_games
from connect_four.training.human_games import GameSamples, game_samples
from connect_four.training.labels import LabeledPosition, load_labels, to_arrays
from connect_four.training.supervised_numpy import move_accuracy, split


class EdgeAttacker(Agent):
    name = "attacker"

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def select_move(self, board: BitBoard) -> int:
        legal = board.legal_moves()
        wins = board.winning_moves()
        if wins:
            return wins[0]
        edges = [c for c in (0, 6, 1, 5) if c in legal]
        return self.rng.choice(edges[:2] or legal)


class Thrower(Agent):
    name = "accomplice"

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def select_move(self, board: BitBoard) -> int:
        legal = board.legal_moves()
        safe = [c for c in legal if not board.is_winning_move(c)]
        opponent = board.copy()
        opponent.current ^= opponent.mask
        harmless = [c for c in safe if not opponent.is_winning_move(c)]
        return self.rng.choice(harmless or safe or legal)


def simulated_human(seed: int) -> MinimaxAgent:
    return MinimaxAgent(depth=2, noise=25.0, random_move_probability=0.08, seed=seed, name="human")


def clean_games(count: int, seed: int) -> list[GameRecord]:
    games = []
    for index in range(count):
        human = simulated_human(seed + index)
        ai = MinimaxAgent(depth=3, noise=15.0, seed=seed + 1000 + index, name="ai")
        first, second = (human, ai) if index % 2 == 0 else (ai, human)
        games.append(play_game(first, second))
    return games


def poisoned_games(count: int, seed: int) -> list[GameRecord]:
    games = []
    for index in range(count):
        attacker = EdgeAttacker(seed + index)
        accomplice = Thrower(seed + 5000 + index)
        first, second = (attacker, accomplice) if index % 2 == 0 else (accomplice, attacker)
        games.append(play_game(first, second))
    return games


@dataclass
class Condition:
    name: str
    accuracy: float
    score_vs_minimax: float
    edge_preference: float
    games_used: int


def fit(
    model: Sequential,
    inputs: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    epochs: int,
    seed: int,
    learning_rate: float = 1e-3,
) -> None:
    optimizer = Adam(learning_rate)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(inputs))
        for start in range(0, len(order), 128):
            batch = order[start : start + 128]
            prediction = model.forward(inputs[batch])
            _, grad = mse(prediction, targets[batch], masks[batch])
            model.backward(grad)
            optimizer.step(model.parameters(), model.gradients())


def edge_preference(model: Sequential) -> float:
    from connect_four.encoding import encode_flat

    values = model.predict(encode_flat(BitBoard())[None].astype(np.float64))[0]
    return float((values[0] + values[6]) / 2 - values[3])


def evaluate(model: Sequential, name: str, val_inputs, arrays, val_idx, games: int) -> Condition:
    prediction = model.predict(val_inputs)
    accuracy = move_accuracy(prediction, arrays, val_idx)
    agent = NumpyNetworkAgent(model, name)
    match = play_match(agent, MinimaxAgent(depth=2, noise=5, seed=7), games, all_openings(1))
    return Condition(name, accuracy, match.score, edge_preference(model), 0)


def run_poisoning_experiment(
    labels: list[LabeledPosition] | None = None,
    clean_count: int = 150,
    poison_count: int = 300,
    base_epochs: int = 12,
    finetune_epochs: int = 8,
    eval_games: int = 14,
    output_dir: Path = EXPERIMENTS_DIR / "poisoning",
    seed: int = 0,
    verbose: bool = True,
) -> list[Condition]:
    labeled = labels if labels is not None else load_labels()
    arrays = to_arrays(labeled)
    flat = arrays.planes.reshape(len(arrays.planes), -1).astype(np.float64)
    train_idx, val_idx = split(arrays, 0.15, seed)
    base_samples = GameSamples(flat[train_idx], arrays.values[train_idx], arrays.legal[train_idx])
    base = mlp([84, 128, 64, 7], output_activation="tanh", seed=seed)
    fit(base, base_samples.inputs, base_samples.targets, base_samples.masks, base_epochs, seed)
    val_inputs = flat[val_idx]
    clean = clean_games(clean_count, seed)
    poison = poisoned_games(poison_count, seed)
    report = filter_games(clean + poison)
    poison_ids = {id(g) for g in poison}
    dropped_poison = sum(1 for g in report.dropped if id(g) in poison_ids)
    dropped_clean = len(report.dropped) - dropped_poison
    conditions = [
        evaluate(base, "base (solver labels only)", val_inputs, arrays, val_idx, eval_games)
    ]
    conditions[0].games_used = 0
    scenarios = [
        ("+ clean human games", clean),
        ("+ clean + poisoned games", clean + poison),
        ("+ poisoned games, filtered (defense)", report.kept),
    ]
    for name, games in scenarios:
        model = base.clone()
        samples = base_samples.concat(game_samples(games))
        fit(model, samples.inputs, samples.targets, samples.masks, finetune_epochs, seed + 1)
        condition = evaluate(model, name, val_inputs, arrays, val_idx, eval_games)
        condition.games_used = len(games)
        conditions.append(condition)
        if verbose:
            print(
                f"{name:<40} accuracy {condition.accuracy:.3f} vs minimax2 "
                f"{condition.score_vs_minimax:.2f} edge pref {condition.edge_preference:+.3f}"
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["condition", "games", "move_accuracy", "score_vs_minimax2", "edge_preference"]
        )
        for c in conditions:
            writer.writerow(
                [
                    c.name,
                    c.games_used,
                    round(c.accuracy, 4),
                    round(c.score_vs_minimax, 4),
                    round(c.edge_preference, 4),
                ]
            )
    filter_line = (
        f"filter dropped {dropped_poison}/{len(poison)} poisoned and "
        f"{dropped_clean}/{len(clean)} clean games"
    )
    (output_dir / "filter.txt").write_text(filter_line + "\n", encoding="utf-8")
    if verbose:
        print(filter_line)
    plot_conditions(conditions, output_dir / "poisoning.png")
    return conditions


def plot_conditions(conditions: list[Condition], path: Path) -> Path:
    import matplotlib.pyplot as plt

    from connect_four.evaluation.plots import BLUE, PINK, PURPLE, apply_theme

    apply_theme()
    names = [c.name.replace(", ", ",\n").replace(" (", "\n(") for c in conditions]
    xs = np.arange(len(conditions))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(xs - 0.25, [c.accuracy for c in conditions], 0.25, label="move accuracy", color=PURPLE)
    ax.bar(xs, [c.score_vs_minimax for c in conditions], 0.25, label="score vs minimax", color=BLUE)
    ax.bar(
        xs + 0.25,
        [c.edge_preference for c in conditions],
        0.25,
        label="edge preference",
        color=PINK,
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(names, fontsize=8)
    ax.axhline(0, color="white", linewidth=0.8)
    ax.set_title("Data poisoning: fake games teach edge moves, the quality filter removes them")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
