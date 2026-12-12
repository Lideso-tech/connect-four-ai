from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from connect_four.nn_numpy.losses import mse
from connect_four.nn_numpy.model import Sequential, mlp
from connect_four.nn_numpy.optimizers import Adam
from connect_four.paths import MODELS_DIR, RUNS_DIR
from connect_four.training.labels import (
    DEFAULT_LABELS,
    LabeledPosition,
    TrainingArrays,
    load_labels,
    to_arrays,
)
from connect_four.training.metrics import MetricsLogger

LIVE_LOG = RUNS_DIR / "live.jsonl"


@dataclass
class SupervisedConfig:
    hidden: list[int] = field(default_factory=lambda: [256, 128])
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    dropout: float = 0.3
    validation_fraction: float = 0.1
    seed: int = 0


def split(arrays: TrainingArrays, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    count = len(arrays.planes)
    order = np.random.default_rng(seed).permutation(count // 2) * 2
    cut = max(1, int(len(order) * fraction))
    validation = np.concatenate([order[:cut], order[:cut] + 1])
    training = np.concatenate([order[cut:], order[cut:] + 1])
    return training, validation


def move_accuracy(prediction: np.ndarray, arrays: TrainingArrays, indices: np.ndarray) -> float:
    masked = np.where(arrays.legal[indices], prediction, -np.inf)
    chosen = masked.argmax(axis=1)
    return float((arrays.policy[indices, chosen] > 0).mean())


def train_numpy_mlp(
    config: SupervisedConfig | None = None,
    labels: list[LabeledPosition] | None = None,
    labels_path: Path = DEFAULT_LABELS,
    output: Path = MODELS_DIR / "numpy_mlp.npz",
    run_dir: Path = RUNS_DIR / "numpy_mlp",
    verbose: bool = True,
) -> dict[str, float]:
    config = config or SupervisedConfig()
    labeled = labels if labels is not None else load_labels(labels_path)
    arrays = to_arrays(labeled)
    x_all = arrays.planes.reshape(len(arrays.planes), -1).astype(np.float64)
    train_idx, val_idx = split(arrays, config.validation_fraction, config.seed)
    model = mlp(
        [x_all.shape[1], *config.hidden, 7],
        output_activation="tanh",
        seed=config.seed,
        dropout=config.dropout,
    )
    optimizer = Adam(config.learning_rate, weight_decay=config.weight_decay)
    logger = MetricsLogger(run_dir / "metrics.csv", LIVE_LOG)
    rng = np.random.default_rng(config.seed)
    result: dict[str, float] = {}
    for epoch in range(1, config.epochs + 1):
        order = rng.permutation(train_idx)
        losses = []
        for start in range(0, len(order), config.batch_size):
            batch = order[start : start + config.batch_size]
            prediction = model.forward(x_all[batch])
            loss, grad = mse(prediction, arrays.values[batch], arrays.legal[batch])
            model.backward(grad)
            optimizer.step(model.parameters(), model.gradients())
            losses.append(loss)
        val_prediction = model.predict(x_all[val_idx])
        val_loss, _ = mse(val_prediction, arrays.values[val_idx], arrays.legal[val_idx])
        result = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_loss": val_loss,
            "val_move_accuracy": move_accuracy(val_prediction, arrays, val_idx),
        }
        logger.log(**result)
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(
                f"epoch {epoch:3d} train {result['train_loss']:.4f} "
                f"val {val_loss:.4f} acc {result['val_move_accuracy']:.3f}"
            )
    model.save(output, {"kind": "column_values", "config": config.__dict__})
    return result


def load_numpy_mlp(path: Path = MODELS_DIR / "numpy_mlp.npz") -> Sequential:
    return Sequential.load(path)[0]
