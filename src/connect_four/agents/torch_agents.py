from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from connect_four.agents.neural import HARD, NeuralLevel, ValueNetworkAgent
from connect_four.bitboard import BitBoard
from connect_four.encoding import encode_planes
from connect_four.nn_torch.models import get_device, load_model


class TorchNetworkAgent(ValueNetworkAgent):
    def __init__(
        self,
        model: nn.Module,
        name: str,
        level: NeuralLevel = HARD,
        seed: int | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(name, level, seed)
        self.device = device or next(model.parameters()).device
        self.model = model.to(self.device).eval()

    @classmethod
    def load(
        cls, path: Path, name: str, level: NeuralLevel = HARD, seed: int | None = None
    ) -> TorchNetworkAgent:
        if not path.exists():
            command = name.replace("_", "-")
            raise FileNotFoundError(
                f"model {path} not found, train it: connect-four train {command}"
            )
        device = get_device()
        model, _ = load_model(path, device)
        return cls(model, name, level, seed, device)

    def column_values(self, board: BitBoard) -> np.ndarray:
        x = torch.from_numpy(encode_planes(board)[None]).to(self.device)
        with torch.no_grad():
            output = self.model(x)
        if isinstance(output, tuple):
            output = output[0]
        return output[0].float().cpu().numpy()
