import numpy as np

from connect_four.bitboard import COLUMN_BITS, BitBoard
from connect_four.board import COLUMNS, ROWS

INPUT_PLANES = 2
INPUT_SIZE = INPUT_PLANES * ROWS * COLUMNS

GRID_BIT_INDEX = np.array(
    [[c * COLUMN_BITS + (ROWS - 1 - r) for c in range(COLUMNS)] for r in range(ROWS)],
    dtype=np.int64,
)


def bits_to_grid(value: int) -> np.ndarray:
    raw = np.frombuffer(value.to_bytes(8, "little"), dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder="little")
    return bits[GRID_BIT_INDEX].astype(np.float32)


def encode_planes(board: BitBoard) -> np.ndarray:
    own = bits_to_grid(board.current)
    other = bits_to_grid(board.current ^ board.mask)
    return np.stack([own, other])


def encode_flat(board: BitBoard) -> np.ndarray:
    return encode_planes(board).reshape(INPUT_SIZE)


def encode_batch(boards: list[BitBoard]) -> np.ndarray:
    return np.stack([encode_planes(b) for b in boards])


def legal_mask(board: BitBoard) -> np.ndarray:
    mask = np.zeros(COLUMNS, dtype=bool)
    for column in board.legal_moves():
        mask[column] = True
    return mask


def mirror_planes(planes: np.ndarray) -> np.ndarray:
    return planes[..., ::-1].copy()


def mirror_columns(values: np.ndarray) -> np.ndarray:
    return values[..., ::-1].copy()
