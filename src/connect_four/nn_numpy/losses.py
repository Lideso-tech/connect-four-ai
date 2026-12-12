from __future__ import annotations

import numpy as np

from connect_four.nn_numpy.activations import sigmoid, softmax


def mse(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None
) -> tuple[float, np.ndarray]:
    weights = np.ones_like(prediction) if mask is None else mask.astype(prediction.dtype)
    count = max(float(weights.sum()), 1.0)
    diff = (prediction - target) * weights
    loss = float((diff**2).sum() / count)
    grad = 2.0 * diff / count
    return loss, grad


def huber(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None, delta: float = 1.0
) -> tuple[float, np.ndarray]:
    weights = np.ones_like(prediction) if mask is None else mask.astype(prediction.dtype)
    count = max(float(weights.sum()), 1.0)
    diff = (prediction - target) * weights
    absolute = np.abs(diff)
    quadratic = np.minimum(absolute, delta)
    linear = absolute - quadratic
    loss = float((0.5 * quadratic**2 + delta * linear).sum() / count)
    grad = np.clip(diff, -delta, delta) / count
    return loss, grad


def softmax_cross_entropy(
    logits: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None
) -> tuple[float, np.ndarray]:
    if mask is not None:
        logits = np.where(mask, logits, -1e9)
    probabilities = softmax(logits)
    batch = logits.shape[0]
    loss = float(-(target * np.log(probabilities + 1e-12)).sum() / batch)
    grad = (probabilities - target) / batch
    if mask is not None:
        grad = grad * mask
    return loss, grad


def binary_cross_entropy(logits: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray]:
    probabilities = sigmoid(logits)
    count = logits.size
    loss = float(
        -(
            target * np.log(probabilities + 1e-12)
            + (1 - target) * np.log(1 - probabilities + 1e-12)
        ).sum()
        / count
    )
    grad = (probabilities - target) / count
    return loss, grad
