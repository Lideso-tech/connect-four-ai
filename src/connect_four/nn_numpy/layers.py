from __future__ import annotations

from typing import Any

import numpy as np


class Layer:
    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def parameters(self) -> list[np.ndarray]:
        return []

    def gradients(self) -> list[np.ndarray]:
        return []

    def config(self) -> dict[str, Any]:
        return {"type": type(self).__name__}


class Dense(Layer):
    def __init__(
        self,
        inputs: int,
        outputs: int,
        rng: np.random.Generator | None = None,
        init: str = "he",
    ) -> None:
        rng = rng or np.random.default_rng()
        scale = np.sqrt(2.0 / inputs) if init == "he" else np.sqrt(1.0 / inputs)
        self.inputs = inputs
        self.outputs = outputs
        self.init = init
        self.weights = (rng.standard_normal((inputs, outputs)) * scale).astype(np.float64)
        self.bias = np.zeros(outputs, dtype=np.float64)
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_bias = np.zeros_like(self.bias)
        self.cache: np.ndarray | None = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if training:
            self.cache = x
        return x @ self.weights + self.bias

    def backward(self, grad: np.ndarray) -> np.ndarray:
        assert self.cache is not None
        self.grad_weights[...] = self.cache.T @ grad
        self.grad_bias[...] = grad.sum(axis=0)
        return grad @ self.weights.T

    def parameters(self) -> list[np.ndarray]:
        return [self.weights, self.bias]

    def gradients(self) -> list[np.ndarray]:
        return [self.grad_weights, self.grad_bias]

    def config(self) -> dict[str, Any]:
        return {"type": "Dense", "inputs": self.inputs, "outputs": self.outputs, "init": self.init}


class Dropout(Layer):
    def __init__(self, rate: float = 0.1, rng: np.random.Generator | None = None) -> None:
        self.rate = rate
        self.rng = rng or np.random.default_rng()
        self.mask: np.ndarray | None = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if not training or self.rate <= 0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.rate) / (1.0 - self.rate)
        return x * self.mask

    def backward(self, grad: np.ndarray) -> np.ndarray:
        return grad if self.mask is None else grad * self.mask

    def config(self) -> dict[str, Any]:
        return {"type": "Dropout", "rate": self.rate}
