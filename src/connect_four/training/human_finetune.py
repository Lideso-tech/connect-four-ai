from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from connect_four.nn_numpy.model import Sequential
from connect_four.paths import MODELS_DIR
from connect_four.training.game_filter import filter_games
from connect_four.training.human_games import HUMAN_GAMES_DIR, game_samples, load_human_games
from connect_four.training.poisoning import fit


@dataclass
class FinetuneReport:
    games_found: int
    games_kept: int
    samples: int
    output: Path | None


def learn_from_human_games(
    model_path: Path = MODELS_DIR / "numpy_mlp.npz",
    output: Path | None = None,
    games_dir: Path = HUMAN_GAMES_DIR,
    epochs: int = 4,
    use_filter: bool = True,
    learning_rate: float = 3e-4,
    seed: int = 0,
) -> FinetuneReport:
    records = load_human_games(games_dir)
    kept = filter_games(records).kept if use_filter and records else records
    samples = game_samples(kept)
    if len(samples.inputs) == 0:
        return FinetuneReport(len(records), len(kept), 0, None)
    model, metadata = Sequential.load(model_path)
    fit(model, samples.inputs, samples.targets, samples.masks, epochs, seed, learning_rate)
    destination = output or model_path
    metadata = {**metadata, "human_games": len(kept)}
    model.save(destination, metadata)
    return FinetuneReport(len(records), len(kept), len(samples.inputs), destination)
