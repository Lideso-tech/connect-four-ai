from __future__ import annotations

import itertools
import random
import re
import zlib
from pathlib import Path

import numpy as np

from connect_four.chat.data import INTENTS, load_intent_examples, model_path
from connect_four.nn_numpy.activations import softmax
from connect_four.nn_numpy.losses import softmax_cross_entropy
from connect_four.nn_numpy.model import Sequential, mlp
from connect_four.nn_numpy.optimizers import Adam

FEATURES = 2048
UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


def normalize(text: str) -> str:
    text = text.lower().translate(UMLAUTS)
    text = re.sub(r"[^a-z0-9?!\U0001F300-\U0001FAFF ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def bucket(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) % FEATURES


def featurize(text: str) -> np.ndarray:
    vector = np.zeros(FEATURES, dtype=np.float64)
    clean = normalize(text)
    padded = f" {clean} "
    for n in (2, 3, 4):
        for i in range(len(padded) - n + 1):
            vector[bucket(f"c{n}:{padded[i : i + n]}")] += 1.0
    words = clean.split()
    for word in words:
        vector[bucket(f"w:{word}")] += 2.0
    for a, b in itertools.pairwise(words):
        vector[bucket(f"b:{a}_{b}")] += 1.5
    if "?" in text:
        vector[bucket("flag:question")] += 2.0
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def augment(text: str, rng: random.Random) -> str:
    variants = [
        text,
        text + "!",
        text + "?",
        text.upper(),
        text.capitalize() + ".",
        text + " :)",
        text + "!!!",
    ]
    choice = rng.choice(variants)
    if len(choice) > 4 and rng.random() < 0.3:
        index = rng.randrange(len(choice))
        choice = choice[:index] + choice[index + 1 :]
    return choice


class IntentClassifier:
    def __init__(self, model: Sequential, intents: list[str]) -> None:
        self.model = model
        self.intents = intents

    @classmethod
    def train(
        cls,
        examples: list[tuple[str, str]],
        epochs: int = 60,
        hidden: int = 64,
        augment_copies: int = 6,
        seed: int = 0,
    ) -> IntentClassifier:
        rng = random.Random(seed)
        intents = list(INTENTS)
        texts = []
        labels = []
        for text, intent in examples:
            texts.append(text)
            labels.append(intents.index(intent))
            for _ in range(augment_copies):
                texts.append(augment(text, rng))
                labels.append(intents.index(intent))
        x = np.stack([featurize(t) for t in texts])
        y = np.eye(len(intents))[labels]
        model = mlp([FEATURES, hidden, len(intents)], seed=seed)
        optimizer = Adam(0.003, weight_decay=1e-4)
        order_rng = np.random.default_rng(seed)
        for _ in range(epochs):
            order = order_rng.permutation(len(x))
            for start in range(0, len(order), 64):
                batch = order[start : start + 64]
                logits = model.forward(x[batch])
                _, grad = softmax_cross_entropy(logits, y[batch])
                model.backward(grad)
                optimizer.step(model.parameters(), model.gradients())
        return cls(model, intents)

    def probabilities(self, text: str) -> dict[str, float]:
        logits = self.model.predict(featurize(text)[None])
        probs = softmax(logits)[0]
        return {intent: float(p) for intent, p in zip(self.intents, probs, strict=True)}

    def predict(self, text: str) -> tuple[str, float]:
        probs = self.probabilities(text)
        intent = max(probs, key=lambda k: probs[k])
        return intent, probs[intent]

    def accuracy(self, examples: list[tuple[str, str]]) -> float:
        hits = sum(self.predict(text)[0] == intent for text, intent in examples)
        return hits / len(examples) if examples else 0.0

    def save(self, path: Path) -> None:
        self.model.save(path, {"kind": "intent_classifier", "intents": self.intents})

    @classmethod
    def load(cls, path: Path) -> IntentClassifier:
        model, metadata = Sequential.load(path)
        return cls(model, list(metadata["intents"]))


def train_intent_classifier(language: str, epochs: int = 60, verbose: bool = True) -> float:
    examples = load_intent_examples(language)
    rng = random.Random(1)
    shuffled = examples[:]
    rng.shuffle(shuffled)
    cut = len(shuffled) // 6
    held_out = shuffled[:cut]
    probe = IntentClassifier.train(shuffled[cut:], epochs=epochs)
    held_out_accuracy = probe.accuracy(held_out)
    classifier = IntentClassifier.train(examples, epochs=epochs)
    path = model_path("intent", language)
    classifier.save(path)
    if verbose:
        print(
            f"intent classifier [{language}]: held-out accuracy {held_out_accuracy:.1%}, "
            f"saved {path}"
        )
    return held_out_accuracy
