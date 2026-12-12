from __future__ import annotations

from pathlib import Path

import numpy as np

from connect_four.agents.neural import HARD, NeuralLevel, ValueNetworkAgent
from connect_four.bitboard import BitBoard
from connect_four.encoding import encode_flat
from connect_four.nn_numpy.model import Sequential


class NumpyNetworkAgent(ValueNetworkAgent):
    def __init__(
        self,
        model: Sequential,
        name: str = "numpy_mlp",
        level: NeuralLevel = HARD,
        seed: int | None = None,
    ) -> None:
        super().__init__(name, level, seed)
        self.model = model

    @classmethod
    def load(
        cls, path: Path, name: str, level: NeuralLevel = HARD, seed: int | None = None
    ) -> NumpyNetworkAgent:
        if not path.exists():
            command = name.replace("_", "-")
            raise FileNotFoundError(
                f"model {path} not found, train it: connect-four train {command}"
            )
        model, _ = Sequential.load(path)
        return cls(model, name, level, seed)

    def column_values(self, board: BitBoard) -> np.ndarray:
        x = encode_flat(board)[None, :].astype(np.float64)
        return np.tanh(self.model.predict(x)[0]) if self.raw_output else self.model.predict(x)[0]

    @property
    def raw_output(self) -> bool:
        return type(self.model.layers[-1]).__name__ == "Dense"
