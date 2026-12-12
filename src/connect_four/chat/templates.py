from __future__ import annotations

import random
from collections import deque

from connect_four.chat.data import load_templates

EVENTS = (
    "greeting",
    "human_blunder",
    "ai_blunder",
    "ai_winning",
    "ai_losing",
    "comeback",
    "close_game",
    "ai_wins",
    "human_wins",
    "draw",
    "taunt",
)


def classify_swing(value_before: float, value_after: float) -> str | None:
    swing = value_after - value_before
    if value_before < -0.3 and value_after > 0.3:
        return "comeback"
    if value_after >= 0.9 and value_before < 0.9:
        return "ai_winning"
    if value_after <= -0.9 and value_before > -0.9:
        return "ai_losing"
    if swing >= 0.35:
        return "human_blunder"
    if swing <= -0.35:
        return "ai_blunder"
    if abs(value_after) < 0.15:
        return "close_game"
    return None


class TemplateEngine:
    def __init__(self, language: str = "de", seed: int | None = None, memory: int = 4) -> None:
        self.language = language
        self.templates = load_templates(language)
        self.rng = random.Random(seed)
        self.memory = memory
        self.recent: dict[str, deque[str]] = {}

    def pick(self, lines: list[str], key: str) -> str:
        recent = self.recent.setdefault(key, deque(maxlen=min(self.memory, len(lines) - 1 or 1)))
        options = [line for line in lines if line not in recent] or lines
        choice = self.rng.choice(options)
        recent.append(choice)
        return choice

    def line(self, event: str) -> str:
        if event not in self.templates:
            raise ValueError(f"unknown event {event}")
        return self.pick(self.templates[event], event)

    def intent_reply(self, intent: str) -> str:
        replies = self.templates["intent_replies"]
        return self.pick(replies.get(intent, replies["other"]), f"intent:{intent}")

    def react(
        self, value_before: float, value_after: float, chattiness: float = 0.45
    ) -> str | None:
        event = classify_swing(value_before, value_after)
        if event is None:
            return self.line("taunt") if self.rng.random() < chattiness * 0.2 else None
        important = event in ("comeback", "ai_winning", "ai_losing", "human_blunder")
        if important or self.rng.random() < chattiness:
            return self.line(event)
        return None
