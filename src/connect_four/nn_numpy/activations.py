from __future__ import annotations

from typing import Any

import numpy as np

from connect_four.nn_numpy.layers import Layer


class ReLU(Layer):
    def __init__(self) -> None:
        self.mask: np.ndarray | None = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        mask = x > 0
        if training:
            self.mask = mask
        return x * mask

    def backward(self, grad: np.ndarray) -> np.ndarray:
        assert self.mask is not None
        return grad * self.mask


class LeakyReLU(Layer):
    def __init__(self, slope: float = 0.01) -> None:
        self.slope = slope
        self.cache: np.ndarray | None = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if training:
            self.cache = x
        return np.where(x > 0, x, self.slope * x)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        assert self.cache is not None
        return grad * np.where(self.cache > 0, 1.0, self.slope)

    def config(self) -> dict[str, Any]:
        return {"type": "LeakyReLU", "slope": self.slope}


class Tanh(Layer):
    def __init__(self) -> None:
        self.output: np.ndarray | None = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        output = np.tanh(x)
        if training:
            self.output = output
        return output

    def backward(self, grad: np.ndarray) -> np.ndarray:
        assert self.output is not None
        return grad * (1.0 - self.output**2)


class Sigmoid(Layer):
    def __init__(self) -> None:
        self.output: np.ndarray | None = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        output = sigmoid(x)
        if training:
            self.output = output
        return output

    def backward(self, grad: np.ndarray) -> np.ndarray:
        assert self.output is not None
        return grad * self.output * (1.0 - self.output)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=axis, keepdims=True)
