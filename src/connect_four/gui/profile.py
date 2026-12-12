from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from connect_four.paths import DATA_DIR

PROFILE_PATH = DATA_DIR / "profile.json"


@dataclass(frozen=True)
class Achievement:
    key: str
    title: str
    description: str


ACHIEVEMENTS = [
    Achievement("first_win", "First Blood", "Win your first game against an AI"),
    Achievement("beat_hard", "Hardcore", "Beat an AI on level hard"),
    Achievement("beat_impossible", "The Impossible", "Beat an AI on level impossible"),
    Achievement("draw_master", "Stalemate Artist", "Draw against an AI on hard or impossible"),
    Achievement("comeback", "Comeback Kid", "Win after the eval bar was below -0.5 for you"),
    Achievement("speedrun", "Speedrun", "Win in 15 moves or fewer"),
    Achievement("streak_3", "On Fire", "Win 3 games in a row"),
    Achievement("troll_hunter", "Troll Hunter", "Beat the troll personality"),
    Achievement("chatterbox", "Chatterbox", "Send 10 chat messages to the AI"),
    Achievement("undo_addict", "Time Traveller", "Use undo 10 times"),
    Achievement("spectator", "Spectator", "Watch 5 AI vs AI games"),
    Achievement("centrist", "Centrist", "Open in the center column 10 times"),
]
ACHIEVEMENT_BY_KEY = {a.key: a for a in ACHIEVEMENTS}


@dataclass
class GameSummary:
    human_won: bool
    draw: bool
    opponent: str
    level: str
    total_moves: int
    min_eval_for_human: float
    human_opened_center: bool
    spectated: bool = False


@dataclass
class Profile:
    games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    streak: int = 0
    best_streak: int = 0
    chat_messages: int = 0
    undos: int = 0
    spectated: int = 0
    center_openings: int = 0
    per_opponent: dict[str, list[int]] = field(default_factory=dict)
    unlocked: list[str] = field(default_factory=list)

    def unlock(self, key: str) -> Achievement | None:
        if key in self.unlocked:
            return None
        self.unlocked.append(key)
        return ACHIEVEMENT_BY_KEY[key]

    def record_chat(self) -> list[Achievement]:
        self.chat_messages += 1
        return self.check_counters()

    def record_undo(self) -> list[Achievement]:
        self.undos += 1
        return self.check_counters()

    def check_counters(self) -> list[Achievement]:
        unlocked = []
        for key, condition in (
            ("chatterbox", self.chat_messages >= 10),
            ("undo_addict", self.undos >= 10),
            ("spectator", self.spectated >= 5),
            ("centrist", self.center_openings >= 10),
            ("streak_3", self.streak >= 3),
        ):
            if condition:
                achievement = self.unlock(key)
                if achievement:
                    unlocked.append(achievement)
        return unlocked

    def record_game(self, summary: GameSummary) -> list[Achievement]:
        if summary.spectated:
            self.spectated += 1
            return self.check_counters()
        self.games += 1
        stats = self.per_opponent.setdefault(summary.opponent, [0, 0, 0])
        if summary.human_opened_center:
            self.center_openings += 1
        unlocked = []
        if summary.draw:
            self.draws += 1
            stats[1] += 1
            self.streak = 0
            if summary.level in ("hard", "impossible"):
                unlocked.append(self.unlock("draw_master"))
        elif summary.human_won:
            self.wins += 1
            stats[0] += 1
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
            unlocked.append(self.unlock("first_win"))
            if summary.level in ("hard", "impossible"):
                unlocked.append(self.unlock("beat_hard"))
            if summary.level == "impossible":
                unlocked.append(self.unlock("beat_impossible"))
            if summary.min_eval_for_human <= -0.5:
                unlocked.append(self.unlock("comeback"))
            if summary.total_moves <= 15:
                unlocked.append(self.unlock("speedrun"))
            if "troll" in summary.opponent:
                unlocked.append(self.unlock("troll_hunter"))
        else:
            self.losses += 1
            stats[2] += 1
            self.streak = 0
        unlocked.extend(self.check_counters())
        return [a for a in unlocked if a is not None]

    def save(self, path: Path = PROFILE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = PROFILE_PATH) -> Profile:
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(**data)
        except (ValueError, TypeError):
            return cls()
