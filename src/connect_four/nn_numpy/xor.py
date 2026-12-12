from __future__ import annotations

import numpy as np

from connect_four.nn_numpy.losses import binary_cross_entropy
from connect_four.nn_numpy.model import Sequential, mlp
from connect_four.nn_numpy.optimizers import Adam

XOR_INPUTS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
XOR_TARGETS = np.array([[0], [1], [1], [0]], dtype=np.float64)


def train_xor(epochs: int = 2000, seed: int = 0) -> tuple[Sequential, list[float]]:
    model = mlp([2, 8, 1], hidden_activation="tanh", seed=seed)
    optimizer = Adam(learning_rate=0.05)
    history = []
    for _ in range(epochs):
        logits = model.forward(XOR_INPUTS)
        loss, grad = binary_cross_entropy(logits, XOR_TARGETS)
        model.backward(grad)
        optimizer.step(model.parameters(), model.gradients())
        history.append(loss)
    return model, history


def xor_predictions(model: Sequential) -> np.ndarray:
    logits = model.predict(XOR_INPUTS)
    return (1.0 / (1.0 + np.exp(-logits))).ravel()
