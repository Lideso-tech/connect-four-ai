from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from connect_four.nn_numpy.optimizers import Adam, clip_gradients


class CharRNN:
    def __init__(self, vocabulary: str, hidden: int = 192, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.vocabulary = vocabulary
        self.index = {ch: i for i, ch in enumerate(vocabulary)}
        size = len(vocabulary)
        self.hidden = hidden
        self.w_xh = rng.standard_normal((size, hidden)) * 0.05
        self.w_hh = np.eye(hidden) * 0.5 + rng.standard_normal((hidden, hidden)) * 0.02
        self.b_h = np.zeros(hidden)
        self.w_hy = rng.standard_normal((hidden, size)) * 0.05
        self.b_y = np.zeros(size)

    def parameters(self) -> list[np.ndarray]:
        return [self.w_xh, self.w_hh, self.b_h, self.w_hy, self.b_y]

    def encode(self, text: str) -> np.ndarray:
        unknown = self.index.get(" ", 0)
        return np.array([self.index.get(ch, unknown) for ch in text], dtype=np.int64)

    def loss_and_gradients(
        self, inputs: np.ndarray, targets: np.ndarray, h0: np.ndarray
    ) -> tuple[float, list[np.ndarray], np.ndarray]:
        batch, steps = inputs.shape
        hs = np.zeros((steps + 1, batch, self.hidden))
        hs[0] = h0
        probabilities = []
        loss = 0.0
        for t in range(steps):
            hs[t + 1] = np.tanh(self.w_xh[inputs[:, t]] + hs[t] @ self.w_hh + self.b_h)
            logits = hs[t + 1] @ self.w_hy + self.b_y
            logits -= logits.max(axis=1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(axis=1, keepdims=True)
            probabilities.append(p)
            loss -= np.log(p[np.arange(batch), targets[:, t]] + 1e-12).sum()
        grads = [np.zeros_like(p) for p in self.parameters()]
        g_xh, g_hh, g_bh, g_hy, g_by = grads
        dh_next = np.zeros((batch, self.hidden))
        scale = 1.0 / (batch * steps)
        for t in reversed(range(steps)):
            dy = probabilities[t].copy()
            dy[np.arange(batch), targets[:, t]] -= 1.0
            dy *= scale
            g_hy += hs[t + 1].T @ dy
            g_by += dy.sum(axis=0)
            dh = dy @ self.w_hy.T + dh_next
            draw = (1.0 - hs[t + 1] ** 2) * dh
            g_bh += draw.sum(axis=0)
            np.add.at(g_xh, inputs[:, t], draw)
            g_hh += hs[t].T @ draw
            dh_next = draw @ self.w_hh.T
        return loss * scale, grads, hs[-1]

    def train(
        self,
        text: str,
        steps: int = 4000,
        sequence: int = 48,
        batch: int = 32,
        learning_rate: float = 3e-3,
        seed: int = 0,
        verbose: bool = True,
    ) -> list[float]:
        rng = np.random.default_rng(seed)
        data = self.encode(text)
        optimizer = Adam(learning_rate)
        history = []
        smooth = None
        started = time.perf_counter()
        for step in range(1, steps + 1):
            starts = rng.integers(0, len(data) - sequence - 1, size=batch)
            inputs = np.stack([data[s : s + sequence] for s in starts])
            targets = np.stack([data[s + 1 : s + sequence + 1] for s in starts])
            loss, grads, _ = self.loss_and_gradients(
                inputs, targets, np.zeros((batch, self.hidden))
            )
            clip_gradients(grads, 5.0)
            optimizer.step(self.parameters(), grads)
            smooth = loss if smooth is None else 0.98 * smooth + 0.02 * loss
            if step % 100 == 0:
                history.append(smooth)
            if verbose and step % 500 == 0:
                print(
                    f"char-rnn step {step} loss {smooth:.3f} ({time.perf_counter() - started:.0f}s)"
                )
        return history

    def generate(
        self,
        prompt: str,
        length: int = 120,
        temperature: float = 0.7,
        rng: np.random.Generator | None = None,
        stop: str = "\n",
    ) -> str:
        rng = rng or np.random.default_rng()
        h = np.zeros(self.hidden)
        for index in self.encode(prompt):
            h = np.tanh(self.w_xh[index] + h @ self.w_hh + self.b_h)
        output = []
        logits = h @ self.w_hy + self.b_y
        for _ in range(length):
            scaled = logits / max(temperature, 1e-3)
            scaled -= scaled.max()
            p = np.exp(scaled)
            p /= p.sum()
            index = int(rng.choice(len(p), p=p))
            char = self.vocabulary[index]
            if char == stop:
                break
            output.append(char)
            h = np.tanh(self.w_xh[index] + h @ self.w_hh + self.b_h)
            logits = h @ self.w_hy + self.b_y
        return "".join(output)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            w_xh=self.w_xh,
            w_hh=self.w_hh,
            b_h=self.b_h,
            w_hy=self.w_hy,
            b_y=self.b_y,
            vocabulary=np.array(json.dumps(self.vocabulary)),
        )

    @classmethod
    def load(cls, path: Path) -> CharRNN:
        with np.load(path, allow_pickle=False) as data:
            vocabulary = json.loads(str(data["vocabulary"]))
            model = cls(vocabulary, hidden=data["w_hh"].shape[0])
            model.w_xh = data["w_xh"]
            model.w_hh = data["w_hh"]
            model.b_h = data["b_h"]
            model.w_hy = data["w_hy"]
            model.b_y = data["b_y"]
        return model


def train_char_rnn(
    text: str, output: Path, steps: int = 4000, hidden: int = 192, verbose: bool = True
) -> CharRNN:
    vocabulary = "".join(sorted(set(text)))
    model = CharRNN(vocabulary, hidden)
    model.train(text, steps=steps, verbose=verbose)
    model.save(output)
    return model
