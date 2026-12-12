from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from connect_four.paths import MODELS_DIR

DEFAULT_ELO = 1000.0
ELO_FILE = MODELS_DIR / "elo.json"


def expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def update(
    rating_a: float, rating_b: float, score_a: float, k: float = 24.0
) -> tuple[float, float]:
    expected_a = expected_score(rating_a, rating_b)
    change = k * (score_a - expected_a)
    return rating_a + change, rating_b - change


def performance_rating(opponent: float, score: float, games: int) -> float:
    if games <= 0:
        return opponent
    margin = 0.5 / games
    clamped = min(max(score, margin), 1.0 - margin)
    return opponent + 400.0 * math.log10(clamped / (1.0 - clamped))


@dataclass
class EloTable:
    ratings: dict[str, float] = field(default_factory=dict)
    games: dict[str, int] = field(default_factory=dict)
    history: list[dict[str, float | str]] = field(default_factory=list)

    def rating(self, name: str) -> float:
        return self.ratings.setdefault(name, DEFAULT_ELO)

    def record(self, player_a: str, player_b: str, score_a: float, k: float = 24.0) -> None:
        new_a, new_b = update(self.rating(player_a), self.rating(player_b), score_a, k)
        self.ratings[player_a] = new_a
        self.ratings[player_b] = new_b
        self.games[player_a] = self.games.get(player_a, 0) + 1
        self.games[player_b] = self.games.get(player_b, 0) + 1

    def snapshot(self, label: str | None = None) -> None:
        entry: dict[str, float | str] = {"time": time.time()}
        if label:
            entry["label"] = label
        entry.update({name: round(r, 1) for name, r in self.ratings.items()})
        self.history.append(entry)

    def leaderboard(self) -> list[tuple[str, float, int]]:
        rows = [(n, r, self.games.get(n, 0)) for n, r in self.ratings.items()]
        return sorted(rows, key=lambda row: -row[1])

    def to_dict(self) -> dict:
        return {"ratings": self.ratings, "games": self.games, "history": self.history}

    def save(self, path: Path = ELO_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = ELO_FILE) -> EloTable:
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            {k: float(v) for k, v in data.get("ratings", {}).items()},
            {k: int(v) for k, v in data.get("games", {}).items()},
            list(data.get("history", [])),
        )

    def format(self) -> str:
        lines = [f"{'rank':>4}  {'agent':<28} {'elo':>7} {'games':>6}"]
        for rank, (name, rating, games) in enumerate(self.leaderboard(), start=1):
            lines.append(f"{rank:>4}  {name:<28} {rating:7.1f} {games:6d}")
        return "\n".join(lines)
