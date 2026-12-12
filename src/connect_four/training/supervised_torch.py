from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from connect_four.nn_torch.models import build_model, get_device, parameter_count, save_model
from connect_four.paths import EXPERIMENTS_DIR, MODELS_DIR, RUNS_DIR
from connect_four.training.labels import (
    DEFAULT_LABELS,
    LabeledPosition,
    load_labels,
    to_arrays,
)
from connect_four.training.metrics import MetricsLogger
from connect_four.training.supervised_numpy import LIVE_LOG, split


@dataclass
class TorchSupervisedConfig:
    architecture: str = "cnn"
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    hidden: list[int] = field(default_factory=lambda: [256, 128])
    channels: int = 64
    conv_layers: int = 3
    validation_fraction: float = 0.1
    seed: int = 0
    device: str | None = None

    def model_kwargs(self) -> dict:
        if self.architecture == "mlp":
            return {"hidden": list(self.hidden)}
        return {"channels": self.channels, "layers": self.conv_layers}


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = (prediction - target) * mask
    return (diff**2).sum() / mask.sum().clamp(min=1.0)


def train_torch_net(
    config: TorchSupervisedConfig | None = None,
    labels: list[LabeledPosition] | None = None,
    labels_path: Path = DEFAULT_LABELS,
    output: Path | None = None,
    run_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, float]:
    config = config or TorchSupervisedConfig()
    torch.manual_seed(config.seed)
    device = get_device(config.device)
    output = output or MODELS_DIR / f"torch_{config.architecture}.pt"
    run_dir = run_dir or RUNS_DIR / f"torch_{config.architecture}"
    arrays = to_arrays(labels if labels is not None else load_labels(labels_path))
    train_idx, val_idx = split(arrays, config.validation_fraction, config.seed)
    x = torch.from_numpy(arrays.planes).to(device)
    y = torch.from_numpy(arrays.values).to(device)
    mask = torch.from_numpy(arrays.legal.astype(np.float32)).to(device)
    policy = torch.from_numpy(arrays.policy).to(device)
    model = build_model(config.architecture, **config.model_kwargs()).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    logger = MetricsLogger(run_dir / "metrics.csv", LIVE_LOG)
    generator = np.random.default_rng(config.seed)
    started = time.perf_counter()
    result: dict[str, float] = {}
    val_tensor = torch.from_numpy(val_idx).to(device)
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = generator.permutation(train_idx)
        losses = []
        for start in range(0, len(order), config.batch_size):
            batch = torch.from_numpy(order[start : start + config.batch_size]).to(device)
            loss = masked_mse(model(x[batch]), y[batch], mask[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            prediction = model(x[val_tensor])
            val_loss = masked_mse(prediction, y[val_tensor], mask[val_tensor]).item()
            chosen = prediction.masked_fill(mask[val_tensor] == 0, -1e9).argmax(dim=1)
            accuracy = (policy[val_tensor, chosen] > 0).float().mean().item()
        result = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_loss": val_loss,
            "val_move_accuracy": accuracy,
            "seconds": round(time.perf_counter() - started, 2),
        }
        logger.log(**result)
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(
                f"[{config.architecture}] epoch {epoch:3d} train {result['train_loss']:.4f} "
                f"val {val_loss:.4f} acc {accuracy:.3f} ({device})"
            )
    result["parameters"] = parameter_count(model)
    save_model(
        model,
        output,
        config.architecture,
        config.model_kwargs(),
        kind="column_values",
        config=asdict(config),
    )
    return result


def compare_mlp_cnn(
    epochs: int = 30,
    labels_path: Path = DEFAULT_LABELS,
    output_dir: Path = EXPERIMENTS_DIR / "mlp_vs_cnn",
    verbose: bool = True,
) -> list[dict[str, float | str]]:
    labels = load_labels(labels_path)
    rows: list[dict[str, float | str]] = []
    for architecture in ("mlp", "cnn"):
        config = TorchSupervisedConfig(architecture=architecture, epochs=epochs)
        result = train_torch_net(
            config,
            labels=labels,
            output=MODELS_DIR / f"torch_{architecture}.pt",
            run_dir=output_dir / "runs" / architecture,
            verbose=verbose,
        )
        rows.append({"architecture": architecture, **result})
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
