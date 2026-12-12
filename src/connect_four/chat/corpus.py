from __future__ import annotations

import random
from pathlib import Path

from connect_four.chat.data import corpus_path, load_intent_examples, load_templates

FRAGMENTS = {
    "de": {
        "prefixes": [
            "",
            "",
            "Tja, ",
            "Also ",
            "Hör zu: ",
            "Ganz ehrlich: ",
            "Psst, ",
            "Hehe, ",
            "Weißt du was? ",
            "Kleiner Tipp: ",
            "Na gut, ",
            "Oha, ",
        ],
        "suffixes": [
            "",
            "",
            " Hehe.",
            " Nur so.",
            " Glaub mir.",
            " Wetten?",
            " Ehrlich.",
            " Ganz sicher.",
            " Zack.",
            " Merk dir das.",
        ],
        "subjects": [
            "Mein Netz",
            "Mein Solver",
            "Mein Value-Head",
            "Meine Suche",
            "Mein Optimierer",
            "Mein Bitboard",
            "Meine Heuristik",
            "Mein Replay-Buffer",
        ],
        "verbs": ["sieht", "berechnet", "findet", "plant", "kennt", "riecht", "erwartet"],
        "objects": [
            "deinen nächsten Fehler",
            "vier in einer Reihe",
            "die Mitte",
            "eine Falle für dich",
            "meinen nächsten Sieg",
            "drei Züge im Voraus",
            "eine lila Zukunft",
            "dein Zögern",
        ],
        "humans": ["Du bist dran.", "Na los.", "Spiel schon.", "Ich warte.", "Mach was!"],
    },
    "en": {
        "prefixes": [
            "",
            "",
            "Well, ",
            "So ",
            "Listen: ",
            "Honestly: ",
            "Psst, ",
            "Hehe, ",
            "You know what? ",
            "Small tip: ",
            "Fine, ",
            "Whoa, ",
        ],
        "suffixes": [
            "",
            "",
            " Hehe.",
            " Just saying.",
            " Trust me.",
            " Wanna bet?",
            " Honestly.",
            " For sure.",
            " Boom.",
            " Remember that.",
        ],
        "subjects": [
            "My network",
            "My solver",
            "My value head",
            "My search",
            "My optimizer",
            "My bitboard",
            "My heuristic",
            "My replay buffer",
        ],
        "verbs": ["sees", "calculates", "finds", "plans", "knows", "smells", "expects"],
        "objects": [
            "your next mistake",
            "four in a row",
            "the middle",
            "a trap for you",
            "my next win",
            "three moves ahead",
            "a purple future",
            "your hesitation",
        ],
        "humans": ["Your move.", "Go on.", "Play already.", "I am waiting.", "Do something!"],
    },
}


def decorate(line: str, fragments: dict, rng: random.Random) -> str:
    prefix = rng.choice(fragments["prefixes"])
    suffix = rng.choice(fragments["suffixes"])
    if prefix and line:
        line = line[0].lower() + line[1:] if not line[:2].isupper() else line
    return f"{prefix}{line}{suffix}".strip()


def build_corpus(
    language: str, dialogues: int = 2600, monologues: int = 1400, seed: int = 0
) -> list[str]:
    rng = random.Random(seed)
    templates = load_templates(language)
    fragments = FRAGMENTS[language]
    examples = load_intent_examples(language)
    replies = templates["intent_replies"]
    events = [k for k in templates if k != "intent_replies"]
    lines: list[str] = []
    for _ in range(dialogues):
        text, intent = rng.choice(examples)
        human = text if rng.random() < 0.6 else text.capitalize() + rng.choice(["", "!", "?", "."])
        answer = decorate(rng.choice(replies[intent]), fragments, rng)
        lines.append(f"H: {human}")
        lines.append(f"A: {answer}")
    for _ in range(monologues):
        if rng.random() < 0.65:
            event = rng.choice(events)
            line = decorate(rng.choice(templates[event]), fragments, rng)
        else:
            line = (
                f"{rng.choice(fragments['subjects'])} {rng.choice(fragments['verbs'])} "
                f"{rng.choice(fragments['objects'])}."
            )
            line = decorate(line, fragments, rng)
        lines.append(f"H: {rng.choice(fragments['humans'])}")
        lines.append(f"A: {line}")
    return lines


def write_corpus(language: str) -> Path:
    path = corpus_path(language)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(build_corpus(language)) + "\n", encoding="utf-8")
    return path


def corpus_vocabulary(language: str) -> set[str]:
    import re

    text = corpus_path(language).read_text(encoding="utf-8").lower()
    return set(re.findall(r"[\wäöüß']+", text))
