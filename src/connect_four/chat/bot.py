from __future__ import annotations

import re

import numpy as np

from connect_four.bitboard import BitBoard
from connect_four.chat.data import check_language, corpus_path, model_path
from connect_four.chat.templates import TemplateEngine
from connect_four.game import DRAW

MODES = ("template", "intent", "rnn", "transformer")


class ChatBot:
    def __init__(
        self,
        language: str = "de",
        mode: str = "intent",
        seed: int | None = None,
        classifier=None,
        generator=None,
        vocabulary: set[str] | None = None,
    ) -> None:
        self.language = check_language(language)
        self.mode = mode
        self.templates = TemplateEngine(language, seed)
        self.classifier = classifier
        self.generator = generator
        self.vocabulary = vocabulary or set()
        self.rng = np.random.default_rng(seed)
        self.last_intent: str | None = None
        self.messages_received = 0

    @classmethod
    def create(cls, language: str = "de", mode: str = "intent", seed: int | None = None) -> ChatBot:
        if mode not in MODES:
            raise ValueError(f"unknown chat mode {mode}")
        classifier = None
        generator = None
        vocabulary: set[str] = set()
        if mode != "template":
            from connect_four.chat.intents import IntentClassifier

            path = model_path("intent", language)
            if path.exists():
                classifier = IntentClassifier.load(path)
        if mode == "rnn":
            from connect_four.chat.char_rnn import CharRNN

            path = model_path("char_rnn", language)
            if path.exists():
                generator = CharRNN.load(path)
        if mode == "transformer":
            path = model_path("transformer", language)
            try:
                from connect_four.chat.transformer import CharTransformer

                if path.exists():
                    generator = CharTransformer.load(path)
            except ImportError:
                generator = None
        if generator is not None and corpus_path(language).exists():
            from connect_four.chat.corpus import corpus_vocabulary

            vocabulary = corpus_vocabulary(language)
        return cls(language, mode, seed, classifier, generator, vocabulary)

    def greeting(self) -> str:
        return self.templates.line("greeting")

    def on_move(
        self, board: BitBoard, ai_player: int, value_before: float, value_after: float
    ) -> str | None:
        return self.templates.react(value_before, value_after)

    def on_game_end(self, winner: int | None, ai_player: int) -> str | None:
        if winner is None:
            return None
        if winner == DRAW:
            return self.templates.line("draw")
        return self.templates.line("ai_wins" if winner == ai_player else "human_wins")

    def is_clean(self, text: str) -> bool:
        words = re.findall(r"[\wäöüß']+", text.lower())
        if len(words) < 2 or len(text) > 140:
            return False
        return all(word in self.vocabulary for word in words)

    def generate(self, message: str) -> str | None:
        if self.generator is None:
            return None
        prompt = f"H: {message.strip()[:80]}\nA:"
        for _ in range(4):
            reply = self.generator.generate(prompt, temperature=0.6, rng=self.rng).strip()
            if self.is_clean(reply):
                return reply
        return None

    def reply(self, message: str) -> str:
        self.messages_received += 1
        intent = "other"
        if self.classifier is not None:
            intent, confidence = self.classifier.predict(message)
            if confidence < 0.35:
                intent = "other"
        self.last_intent = intent
        if self.mode in ("rnn", "transformer"):
            generated = self.generate(message)
            if generated:
                return generated
        return self.templates.intent_reply(intent)
