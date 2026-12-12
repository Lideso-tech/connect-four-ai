from __future__ import annotations

import numpy as np


class Optimizer:
    def __init__(self, learning_rate: float) -> None:
        self.learning_rate = learning_rate

    def step(self, parameters: list[np.ndarray], gradients: list[np.ndarray]) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0) -> None:
        super().__init__(learning_rate)
        self.momentum = momentum
        self.velocity: list[np.ndarray] = []

    def step(self, parameters: list[np.ndarray], gradients: list[np.ndarray]) -> None:
        if not self.velocity:
            self.velocity = [np.zeros_like(p) for p in parameters]
        for parameter, gradient, velocity in zip(parameters, gradients, self.velocity, strict=True):
            velocity *= self.momentum
            velocity -= self.learning_rate * gradient
            parameter += velocity


class Adam(Optimizer):
    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.first: list[np.ndarray] = []
        self.second: list[np.ndarray] = []
        self.steps = 0

    def step(self, parameters: list[np.ndarray], gradients: list[np.ndarray]) -> None:
        if not self.first:
            self.first = [np.zeros_like(p) for p in parameters]
            self.second = [np.zeros_like(p) for p in parameters]
        self.steps += 1
        correction1 = 1.0 - self.beta1**self.steps
        correction2 = 1.0 - self.beta2**self.steps
        for parameter, gradient, first, second in zip(
            parameters, gradients, self.first, self.second, strict=True
        ):
            if self.weight_decay:
                gradient = gradient + self.weight_decay * parameter
            first *= self.beta1
            first += (1.0 - self.beta1) * gradient
            second *= self.beta2
            second += (1.0 - self.beta2) * gradient**2
            first_hat = first / correction1
            second_hat = second / correction2
            parameter -= self.learning_rate * first_hat / (np.sqrt(second_hat) + self.epsilon)


def clip_gradients(gradients: list[np.ndarray], max_norm: float) -> float:
    total = float(np.sqrt(sum(float((g**2).sum()) for g in gradients)))
    if total > max_norm > 0:
        scale = max_norm / (total + 1e-12)
        for gradient in gradients:
            gradient *= scale
    return total
