from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from connect_four.nn_numpy.activations import LeakyReLU, ReLU, Sigmoid, Tanh
from connect_four.nn_numpy.layers import Dense, Dropout, Layer


def build_layer(config: dict[str, Any]) -> Layer:
    kind = config["type"]
    if kind == "Dense":
        return Dense(int(config["inputs"]), int(config["outputs"]), init=config.get("init", "he"))
    if kind == "Dropout":
        return Dropout(float(config["rate"]))
    if kind == "LeakyReLU":
        return LeakyReLU(float(config["slope"]))
    simple: dict[str, type[Layer]] = {"ReLU": ReLU, "Tanh": Tanh, "Sigmoid": Sigmoid}
    if kind in simple:
        return simple[kind]()
    raise ValueError(f"unknown layer type {kind}")


class Sequential:
    def __init__(self, layers: list[Layer]) -> None:
        self.layers = layers

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x, training=False)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def parameters(self) -> list[np.ndarray]:
        return [p for layer in self.layers for p in layer.parameters()]

    def gradients(self) -> list[np.ndarray]:
        return [g for layer in self.layers for g in layer.gradients()]

    def parameter_count(self) -> int:
        return sum(p.size for p in self.parameters())

    def get_weights(self) -> list[np.ndarray]:
        return [p.copy() for p in self.parameters()]

    def set_weights(self, weights: list[np.ndarray]) -> None:
        for parameter, value in zip(self.parameters(), weights, strict=True):
            parameter[...] = value

    def config(self) -> list[dict[str, Any]]:
        return [layer.config() for layer in self.layers]

    def clone(self) -> Sequential:
        copy = Sequential([build_layer(c) for c in self.config()])
        copy.set_weights(self.get_weights())
        return copy

    def activations(self, x: np.ndarray) -> list[np.ndarray]:
        outputs = []
        for layer in self.layers:
            x = layer.forward(x, training=False)
            outputs.append(x)
        return outputs

    def save(self, path: Path, metadata: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"param_{i}": p for i, p in enumerate(self.parameters())}
        arrays["config"] = np.array(json.dumps(self.config()))
        arrays["metadata"] = np.array(json.dumps(metadata or {}))
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> tuple[Sequential, dict[str, Any]]:
        with np.load(path, allow_pickle=False) as data:
            config = json.loads(str(data["config"]))
            metadata = json.loads(str(data["metadata"]))
            model = cls([build_layer(c) for c in config])
            count = len(model.parameters())
            model.set_weights([data[f"param_{i}"] for i in range(count)])
        return model, metadata


def mlp(
    sizes: list[int],
    hidden_activation: str = "relu",
    output_activation: str | None = None,
    seed: int | None = None,
    dropout: float = 0.0,
) -> Sequential:
    rng = np.random.default_rng(seed)
    layers: list[Layer] = []
    for index in range(len(sizes) - 1):
        is_last = index == len(sizes) - 2
        init = "xavier" if is_last or hidden_activation == "tanh" else "he"
        layers.append(Dense(sizes[index], sizes[index + 1], rng, init))
        if not is_last:
            layers.append(ReLU() if hidden_activation == "relu" else Tanh())
            if dropout > 0:
                layers.append(Dropout(dropout, rng))
    if output_activation == "tanh":
        layers.append(Tanh())
    elif output_activation == "sigmoid":
        layers.append(Sigmoid())
    return Sequential(layers)
