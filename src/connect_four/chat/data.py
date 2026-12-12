from __future__ import annotations

import csv
import json
from functools import cache
from pathlib import Path

from connect_four.paths import DATA_DIR, MODELS_DIR

CHAT_DIR = DATA_DIR / "chat"
LANGUAGES = ("de", "en")
INTENTS = (
    "greeting",
    "bragging",
    "complaining",
    "insulting",
    "asking",
    "compliment",
    "laughing",
    "goodbye",
    "other",
)


def check_language(language: str) -> str:
    if language not in LANGUAGES:
        raise ValueError(f"unknown language {language}, choose from {', '.join(LANGUAGES)}")
    return language


@cache
def load_templates(language: str) -> dict:
    path = CHAT_DIR / f"templates_{check_language(language)}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_intent_examples(language: str) -> list[tuple[str, str]]:
    path = CHAT_DIR / f"intents_{check_language(language)}.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return [(row["text"], row["intent"]) for row in csv.DictReader(handle)]


def corpus_path(language: str) -> Path:
    return CHAT_DIR / f"corpus_{check_language(language)}.txt"


def model_path(kind: str, language: str) -> Path:
    suffix = "pt" if kind == "transformer" else "npz"
    return MODELS_DIR / "chat" / f"{kind}_{check_language(language)}.{suffix}"
