from __future__ import annotations

import csv
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

from connect_four.agents.base import Agent
from connect_four.board import PLAYER_ONE, PLAYER_TWO
from connect_four.evaluation.arena import play_game
from connect_four.evaluation.elo import EloTable
from connect_four.game import DRAW, GameRecord


@dataclass
class Standing:
    name: str
    wins: int = 0
    draws: int = 0
    losses: int = 0
    wins_as_first: int = 0
    games_as_first: int = 0
    total_moves: int = 0

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games if self.games else 0.0

    @property
    def average_length(self) -> float:
        return self.total_moves / self.games if self.games else 0.0


@dataclass
class TournamentResult:
    standings: dict[str, Standing]
    pairings: dict[tuple[str, str], list[float]]
    records: list[GameRecord] = field(default_factory=list)
    elo: EloTable = field(default_factory=EloTable)

    def table(self) -> str:
        rows = sorted(self.standings.values(), key=lambda s: (-s.score, s.name))
        header = (
            f"{'agent':<24}{'games':>6}{'W':>5}{'D':>5}{'L':>5}{'score':>8}"
            f"{'1st W%':>8}{'len':>6}{'elo':>8}"
        )
        lines = [header, "-" * len(header)]
        for s in rows:
            first_rate = s.wins_as_first / s.games_as_first if s.games_as_first else 0.0
            lines.append(
                f"{s.name:<24}{s.games:>6}{s.wins:>5}{s.draws:>5}{s.losses:>5}"
                f"{s.score:>8.3f}{first_rate:>8.1%}{s.average_length:>6.1f}"
                f"{self.elo.rating(s.name):>8.1f}"
            )
        first_wins = sum(1 for r in self.records if r.winner == PLAYER_ONE)
        second_wins = sum(1 for r in self.records if r.winner == PLAYER_TWO)
        draws = sum(1 for r in self.records if r.winner == DRAW)
        total = max(1, len(self.records))
        lines.append("")
        lines.append(
            f"games {len(self.records)}: first player {first_wins / total:.1%}, "
            f"second player {second_wins / total:.1%}, draws {draws / total:.1%}"
        )
        return "\n".join(lines)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "standings.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["agent", "games", "wins", "draws", "losses", "score", "elo"])
            for s in self.standings.values():
                writer.writerow(
                    [
                        s.name,
                        s.games,
                        s.wins,
                        s.draws,
                        s.losses,
                        round(s.score, 4),
                        round(self.elo.rating(s.name), 1),
                    ]
                )
        with (directory / "pairings.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["agent", "opponent", "games", "score"])
            for (a, b), scores in self.pairings.items():
                writer.writerow([a, b, len(scores), round(sum(scores) / len(scores), 4)])
        games = [r.to_dict() for r in self.records]
        (directory / "games.json").write_text(json.dumps(games), encoding="utf-8")


def run_tournament(
    agents: list[Agent],
    games_per_pair: int = 4,
    openings: list[list[int]] | None = None,
    elo: EloTable | None = None,
    verbose: bool = False,
) -> TournamentResult:
    names = [a.name for a in agents]
    if len(set(names)) != len(names):
        raise ValueError("agent names must be unique")
    standings = {a.name: Standing(a.name) for a in agents}
    pairings: dict[tuple[str, str], list[float]] = {}
    elo = elo or EloTable()
    records = []
    for first, second in itertools.combinations(agents, 2):
        for index in range(games_per_pair):
            opening = openings[(index // 2) % len(openings)] if openings else None
            a, b = (first, second) if index % 2 == 0 else (second, first)
            record = play_game(a, b, opening)
            records.append(record)
            score_a = 0.5 if record.winner == DRAW else float(record.winner == PLAYER_ONE)
            for agent, score, as_first in ((a, score_a, True), (b, 1 - score_a, False)):
                standing = standings[agent.name]
                standing.total_moves += len(record.moves)
                if as_first:
                    standing.games_as_first += 1
                if score == 1.0:
                    standing.wins += 1
                    if as_first:
                        standing.wins_as_first += 1
                elif score == 0.5:
                    standing.draws += 1
                else:
                    standing.losses += 1
            pairings.setdefault((a.name, b.name), []).append(score_a)
            pairings.setdefault((b.name, a.name), []).append(1 - score_a)
            elo.record(a.name, b.name, score_a)
            if verbose:
                print(f"{a.name} vs {b.name}: {record.winner} in {len(record.moves)} moves")
        elo.snapshot(f"{first.name}-{second.name}")
    return TournamentResult(standings, pairings, records, elo)
