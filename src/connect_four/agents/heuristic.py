from connect_four.bitboard import COLUMN_MASKS, BitBoard, cell_bit
from connect_four.board import COLUMNS, CONNECT, ROWS


def build_windows() -> list[int]:
    windows = []
    for row in range(ROWS):
        for column in range(COLUMNS):
            for d_row, d_col in ((0, 1), (1, 0), (1, 1), (-1, 1)):
                end_row = row + (CONNECT - 1) * d_row
                end_col = column + (CONNECT - 1) * d_col
                if not (0 <= end_row < ROWS and 0 <= end_col < COLUMNS):
                    continue
                mask = 0
                for i in range(CONNECT):
                    mask |= cell_bit(row + i * d_row, column + i * d_col)
                windows.append(mask)
    return windows


WINDOWS = build_windows()
WINDOW_WEIGHTS = (0, 1, 5, 40, 0)
CENTER_MASK = COLUMN_MASKS[3]
CENTER_WEIGHT = 3


def window_score(own: int, other: int) -> int:
    score = 0
    for window in WINDOWS:
        mine = (own & window).bit_count()
        theirs = (other & window).bit_count()
        if theirs == 0:
            score += WINDOW_WEIGHTS[mine]
    return score


def evaluate(board: BitBoard, attack: float = 1.0, defense: float = 1.0) -> float:
    own = board.current
    other = board.current ^ board.mask
    score = attack * window_score(own, other) - defense * window_score(other, own)
    score += CENTER_WEIGHT * ((own & CENTER_MASK).bit_count() - (other & CENTER_MASK).bit_count())
    return score
