from __future__ import annotations

from collections.abc import Callable

import numpy as np

from connect_four.nn_numpy.model import Sequential

LossFunction = Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray]]


def analytic_gradients(
    model: Sequential, x: np.ndarray, y: np.ndarray, loss_fn: LossFunction
) -> list[np.ndarray]:
    prediction = model.forward(x, training=True)
    _, grad = loss_fn(prediction, y)
    model.backward(grad)
    return [g.copy() for g in model.gradients()]


def numerical_gradients(
    model: Sequential, x: np.ndarray, y: np.ndarray, loss_fn: LossFunction, epsilon: float = 1e-5
) -> list[np.ndarray]:
    result = []
    for parameter in model.parameters():
        numeric = np.zeros_like(parameter)
        iterator = np.nditer(parameter, flags=["multi_index"])
        for _ in iterator:
            index = iterator.multi_index
            original = parameter[index]
            parameter[index] = original + epsilon
            plus, _ = loss_fn(model.forward(x, training=False), y)
            parameter[index] = original - epsilon
            minus, _ = loss_fn(model.forward(x, training=False), y)
            parameter[index] = original
            numeric[index] = (plus - minus) / (2 * epsilon)
        result.append(numeric)
    return result


def gradient_check(model: Sequential, x: np.ndarray, y: np.ndarray, loss_fn: LossFunction) -> float:
    analytic = analytic_gradients(model, x, y, loss_fn)
    numeric = numerical_gradients(model, x, y, loss_fn)
    worst = 0.0
    for a, n in zip(analytic, numeric, strict=True):
        denominator = np.maximum(np.abs(a) + np.abs(n), 1e-8)
        relative = np.abs(a - n) / denominator
        worst = max(worst, float(relative.max()))
    return worst
