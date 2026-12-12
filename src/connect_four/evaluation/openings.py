from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from connect_four.board import PLAYER_ONE, PLAYER_TWO
from connect_four.game import DRAW, GameRecord

FIRST_MOVE_THEORY = {
    0: "second player wins",
    1: "second player wins",
    2: "draw",
    3: "first player wins",
    4: "draw",
    5: "second player wins",
    6: "second player wins",
}


@dataclass
class OpeningStats:
    sequence: str
    games: int = 0
    first_wins: int = 0
    second_wins: int = 0
    draws: int = 0

    @property
    def first_score(self) -> float:
        return (self.first_wins + 0.5 * self.draws) / self.games if self.games else 0.0


def analyze_openings(records: list[GameRecord], depth: int = 2) -> list[OpeningStats]:
    stats: dict[str, OpeningStats] = defaultdict(lambda: OpeningStats(""))
    for record in records:
        if len(record.moves) < depth:
            continue
        key = "".join(str(m) for m in record.moves[:depth])
        entry = stats[key]
        entry.sequence = key
        entry.games += 1
        if record.winner == PLAYER_ONE:
            entry.first_wins += 1
        elif record.winner == PLAYER_TWO:
            entry.second_wins += 1
        elif record.winner == DRAW:
            entry.draws += 1
    return sorted(stats.values(), key=lambda s: (-s.games, s.sequence))


def format_openings(stats: list[OpeningStats], limit: int = 20) -> str:
    lines = [f"{'opening':<10}{'games':>7}{'P1 win':>8}{'draw':>7}{'P2 win':>8}  theory"]
    for entry in stats[:limit]:
        total = max(1, entry.games)
        theory = FIRST_MOVE_THEORY.get(int(entry.sequence[0]), "") if entry.sequence else ""
        lines.append(
            f"{entry.sequence:<10}{entry.games:>7}{entry.first_wins / total:>8.0%}"
            f"{entry.draws / total:>7.0%}{entry.second_wins / total:>8.0%}  {theory}"
        )
    return "\n".join(lines)


def plot_openings(stats: list[OpeningStats], path: Path, limit: int = 14) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from connect_four.evaluation.plots import apply_theme

    apply_theme()
    top = stats[:limit]
    labels = [s.sequence for s in top]
    totals = [max(1, s.games) for s in top]
    first = [s.first_wins / t for s, t in zip(top, totals, strict=True)]
    draws = [s.draws / t for s, t in zip(top, totals, strict=True)]
    second = [s.second_wins / t for s, t in zip(top, totals, strict=True)]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(labels, first, label="first player wins", color="#a855f7")
    ax.bar(labels, draws, bottom=first, label="draw", color="#94a3b8")
    bottoms = [a + b for a, b in zip(first, draws, strict=True)]
    ax.bar(labels, second, bottom=bottoms, label="second player wins", color="#3b82f6")
    ax.set_ylabel("share of games")
    ax.set_title("Opening analysis (first moves, columns 0-6)")
    ax.legend(loc="upper right", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
