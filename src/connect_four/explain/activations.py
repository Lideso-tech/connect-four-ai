from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from connect_four.agents.base import Agent
from connect_four.bitboard import BitBoard
from connect_four.encoding import encode_flat


@dataclass
class LayerActivation:
    name: str
    values: np.ndarray

    @property
    def is_spatial(self) -> bool:
        return self.values.ndim == 3


def torch_feature_maps(model, board: BitBoard) -> list[LayerActivation]:
    import torch

    from connect_four.encoding import encode_planes

    device = next(model.parameters()).device
    x = torch.from_numpy(encode_planes(board)[None]).to(device)
    model.eval()
    with torch.no_grad():
        maps = model.feature_maps(x)
    return [
        LayerActivation(f"conv {i + 1}", m[0].float().cpu().numpy()) for i, m in enumerate(maps)
    ]


def numpy_activations(model, board: BitBoard) -> list[LayerActivation]:
    x = encode_flat(board)[None].astype(np.float64)
    layers = []
    for index, (layer, output) in enumerate(zip(model.layers, model.activations(x), strict=True)):
        kind = type(layer).__name__
        if kind in ("ReLU", "Tanh", "LeakyReLU", "Sigmoid"):
            layers.append(LayerActivation(f"hidden {index // 2 + 1}", output[0]))
    return layers


def agent_activations(agent: Agent, board: BitBoard) -> list[LayerActivation]:
    model = getattr(agent, "model", None)
    if model is None:
        evaluator = getattr(agent, "evaluator", None)
        model = getattr(evaluator, "model", None)
    if model is None:
        return []
    if hasattr(model, "feature_maps"):
        return torch_feature_maps(model, board)
    if hasattr(model, "activations"):
        return numpy_activations(model, board)
    return []


def strongest_channels(activation: LayerActivation, count: int = 6) -> list[int]:
    if not activation.is_spatial:
        return []
    energy = activation.values.reshape(activation.values.shape[0], -1).mean(axis=1)
    return [int(i) for i in np.argsort(-energy)[:count]]


def normalize(values: np.ndarray) -> np.ndarray:
    low = float(values.min())
    high = float(values.max())
    if high - low < 1e-9:
        return np.zeros_like(values, dtype=np.float64)
    return (values - low) / (high - low)
