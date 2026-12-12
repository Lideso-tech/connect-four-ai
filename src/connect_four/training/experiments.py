from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
from typing import Any

from connect_four.paths import EXPERIMENTS_DIR
from connect_four.training.labels import load_labels
from connect_four.training.metrics import read_metrics

TRAINERS = ("numpy_mlp", "numpy_dqn", "torch_mlp", "torch_cnn")


def load_experiment(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    for key in ("name", "trainer", "grid"):
        if key not in config:
            raise ValueError(f"experiment config {path} is missing '{key}'")
    if config["trainer"] not in TRAINERS:
        raise ValueError(f"unknown trainer {config['trainer']}")
    return config


def grid_points(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*grid.values())]


def train_point(trainer: str, settings: dict[str, Any], run_dir: Path, labels) -> dict[str, float]:
    if trainer == "numpy_mlp":
        from connect_four.training.supervised_numpy import SupervisedConfig, train_numpy_mlp

        return train_numpy_mlp(
            SupervisedConfig(**settings),
            labels,
            output=run_dir / "model.npz",
            run_dir=run_dir,
            verbose=False,
        )
    if trainer == "numpy_dqn":
        from connect_four.training.dqn import DQNConfig, train_numpy_dqn

        return train_numpy_dqn(DQNConfig(**settings), run_dir / "model.npz", run_dir, False)
    from connect_four.training.supervised_torch import TorchSupervisedConfig, train_torch_net

    architecture = trainer.split("_")[1]
    config = TorchSupervisedConfig(architecture=architecture, **settings)
    return train_torch_net(
        config, labels, output=run_dir / "model.pt", run_dir=run_dir, verbose=False
    )


def run_experiment(
    config_path: Path, output_root: Path = EXPERIMENTS_DIR, verbose: bool = True
) -> Path:
    config = load_experiment(config_path)
    name = config["name"]
    trainer = config["trainer"]
    base = dict(config.get("base", {}))
    labels = None
    if trainer != "numpy_dqn":
        labels = load_labels()
        limit = config.get("labels_limit")
        if limit:
            labels = labels[: int(limit)]
    rows = []
    result_dir = output_root / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    for index, point in enumerate(grid_points(config["grid"])):
        settings = {**base, **point}
        run_dir = output_root / name / "runs" / f"run_{index:02d}"
        result = train_point(trainer, settings, run_dir, labels)
        row = {"run": index, **{k: json.dumps(v) for k, v in point.items()}, **result}
        rows.append(row)
        if verbose:
            print(f"[{name}] run {index}: {point} -> {result}")
    csv_path = result_dir / f"{name}.csv"
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    plot_experiment(name, config, rows, output_root)
    return csv_path


def plot_experiment(name: str, config: dict[str, Any], rows: list[dict], root: Path) -> Path:
    import matplotlib.pyplot as plt

    from connect_four.evaluation.plots import apply_theme

    apply_theme()
    metric = config.get("metric", "val_move_accuracy")
    fig, (curves, bars) = plt.subplots(1, 2, figsize=(11, 4))
    labels = []
    for row in rows:
        label = ", ".join(f"{k}={row[k]}" for k in config["grid"])
        labels.append(label)
        metrics_path = root / name / "runs" / f"run_{row['run']:02d}" / "metrics.csv"
        if metrics_path.exists():
            history = read_metrics(metrics_path)
            x_key = "epoch" if "epoch" in history[0] else "episode"
            curves.plot(
                [h[x_key] for h in history],
                [h.get(metric, float("nan")) for h in history],
                label=label,
                linewidth=2,
            )
            curves.set_xlabel(x_key)
    curves.set_ylabel(metric)
    curves.set_title("learning curves")
    curves.legend(fontsize=7)
    bars.bar(range(len(rows)), [float(r.get(metric, 0.0)) for r in rows])
    bars.set_xticks(range(len(rows)))
    bars.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
    bars.set_title(f"final {metric}")
    fig.suptitle(f"experiment: {name}")
    fig.tight_layout()
    path = root / "results" / f"{name}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
