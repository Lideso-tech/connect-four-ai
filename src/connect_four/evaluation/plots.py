from __future__ import annotations

from pathlib import Path

from connect_four.training.metrics import read_metrics

PURPLE = "#a855f7"
BLUE = "#3b82f6"
CYAN = "#22d3ee"
PINK = "#f472b6"
BACKGROUND = "#1e1b4b"
PANEL = "#272463"
TEXT = "#e9e5ff"
PALETTE = [PURPLE, BLUE, CYAN, PINK, "#facc15", "#34d399"]


def apply_theme() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": PANEL,
            "axes.edgecolor": "#6d5bd0",
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "legend.facecolor": PANEL,
            "legend.edgecolor": "#6d5bd0",
            "grid.color": "#4c3f99",
            "axes.grid": True,
            "grid.alpha": 0.4,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
        }
    )


def plot_training(metrics_csv: Path, output: Path, title: str, x_key: str | None = None) -> Path:
    import matplotlib.pyplot as plt

    apply_theme()
    rows = read_metrics(metrics_csv)
    if not rows:
        raise ValueError(f"no metrics in {metrics_csv}")
    keys = list(rows[0])
    x_key = x_key or next(k for k in ("epoch", "episode", "generation") if k in keys)
    xs = [r[x_key] for r in rows]
    loss_keys = [k for k in keys if "loss" in k]
    rate_keys = [
        k for k in keys if any(w in k for w in ("accuracy", "rate", "score")) and k != x_key
    ]
    elo_keys = [k for k in keys if k == "elo"]
    panels = [p for p in (loss_keys, rate_keys, elo_keys) if p]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8), squeeze=False)
    names = {0: "loss", 1: "win rate / accuracy", 2: "Elo"}
    for index, (ax, panel) in enumerate(zip(axes[0], panels, strict=True)):
        for key in panel:
            ax.plot(xs, [r.get(key, float("nan")) for r in rows], label=key, linewidth=2)
        ax.set_xlabel(x_key)
        kind = 0 if panel is loss_keys else 1 if panel is rate_keys else 2
        ax.set_title(names[kind])
        ax.legend(fontsize=8)
        if index == 0:
            ax.set_ylabel(title)
    fig.suptitle(title)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=110)
    plt.close(fig)
    return output


def plot_elo_history(history: list[dict], output: Path, title: str = "Elo over time") -> Path:
    import matplotlib.pyplot as plt

    apply_theme()
    names = sorted({k for entry in history for k in entry if k not in ("time", "label")})
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name in names:
        ys = [entry.get(name, float("nan")) for entry in history]
        ax.plot(range(len(history)), ys, label=name, linewidth=2)
    ax.set_xlabel("update")
    ax.set_ylabel("Elo")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=110)
    plt.close(fig)
    return output


def plot_bar(labels: list[str], values: list[float], output: Path, title: str, ylabel: str) -> Path:
    import matplotlib.pyplot as plt

    apply_theme()
    fig, ax = plt.subplots(figsize=(8, max(3.0, 0.42 * len(labels) + 1)))
    ax.barh(labels[::-1], values[::-1], color=PURPLE, edgecolor=BLUE)
    for y, value in enumerate(values[::-1]):
        label = f" {value:.0f}" if value >= 10 else f" {value:.2f}"
        ax.text(value, y, label, va="center", color=TEXT)
    ax.set_title(title)
    ax.set_xlabel(ylabel)
    if values and min(values) > 0:
        ax.set_xlim(min(values) * 0.9, max(values) * 1.08)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=110)
    plt.close(fig)
    return output
