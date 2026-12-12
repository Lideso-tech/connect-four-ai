from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from connect_four.bitboard import BitBoard
from connect_four.encoding import encode_flat
from connect_four.game import DRAW, GameRecord
from connect_four.paths import DATA_DIR

HUMAN_GAMES_DIR = DATA_DIR / "human_games"


@dataclass
class GameSamples:
    inputs: np.ndarray
    targets: np.ndarray
    masks: np.ndarray

    def __len__(self) -> int:
        return len(self.inputs)

    @staticmethod
    def empty() -> GameSamples:
        return GameSamples(np.zeros((0, 84)), np.zeros((0, 7)), np.zeros((0, 7), dtype=bool))

    def concat(self, other: GameSamples) -> GameSamples:
        return GameSamples(
            np.concatenate([self.inputs, other.inputs]),
            np.concatenate([self.targets, other.targets]),
            np.concatenate([self.masks, other.masks]),
        )


def load_human_games(directory: Path = HUMAN_GAMES_DIR) -> list[GameRecord]:
    records = []
    if not directory.exists():
        return records
    for path in sorted(directory.glob("*.json")):
        try:
            record = GameRecord.load(path)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
        if record.winner is not None and record.verify():
            records.append(record)
    return records


def game_samples(records: list[GameRecord], only_player: str | None = None) -> GameSamples:
    inputs = []
    targets = []
    masks = []
    for record in records:
        board = BitBoard()
        for column in record.moves:
            mover = board.player_to_move
            mover_name = record.player_one if mover == 1 else record.player_two
            if only_player is None or mover_name == only_player:
                outcome = (
                    0.0 if record.winner == DRAW else (1.0 if record.winner == mover else -1.0)
                )
                target = np.zeros(7)
                mask = np.zeros(7, dtype=bool)
                target[column] = outcome
                mask[column] = True
                encoded = encode_flat(board).astype(np.float64)
                inputs.append(encoded)
                targets.append(target)
                masks.append(mask)
                mirrored = encoded.reshape(2, 6, 7)[..., ::-1].reshape(84)
                inputs.append(mirrored)
                targets.append(target[::-1].copy())
                masks.append(mask[::-1].copy())
            board.play(column)
    if not inputs:
        return GameSamples.empty()
    return GameSamples(np.array(inputs), np.array(targets), np.array(masks))
