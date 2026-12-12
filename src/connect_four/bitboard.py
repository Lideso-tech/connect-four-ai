from __future__ import annotations

from collections.abc import Iterable

from connect_four.board import (
    COLUMNS,
    EMPTY,
    PLAYER_ONE,
    PLAYER_TWO,
    ROWS,
    Board,
    board_to_string,
    create_board,
)

HEIGHT = ROWS
WIDTH = COLUMNS
COLUMN_BITS = HEIGHT + 1
CELLS = WIDTH * HEIGHT


def bottom_mask_col(column: int) -> int:
    return 1 << (column * COLUMN_BITS)


def top_mask_col(column: int) -> int:
    return 1 << (HEIGHT - 1 + column * COLUMN_BITS)


def column_mask(column: int) -> int:
    return ((1 << HEIGHT) - 1) << (column * COLUMN_BITS)


def cell_bit(row_from_bottom: int, column: int) -> int:
    return 1 << (column * COLUMN_BITS + row_from_bottom)


BOTTOM_MASK = sum(bottom_mask_col(c) for c in range(WIDTH))
BOARD_MASK = BOTTOM_MASK * ((1 << HEIGHT) - 1)
COLUMN_MASKS = [column_mask(c) for c in range(WIDTH)]
TOP_MASKS = [top_mask_col(c) for c in range(WIDTH)]
BOTTOM_MASKS = [bottom_mask_col(c) for c in range(WIDTH)]
CENTER_ORDER = [3, 2, 4, 1, 5, 0, 6]


def has_alignment(position: int) -> bool:
    m = position & (position >> COLUMN_BITS)
    if m & (m >> (2 * COLUMN_BITS)):
        return True
    m = position & (position >> HEIGHT)
    if m & (m >> (2 * HEIGHT)):
        return True
    m = position & (position >> (HEIGHT + 2))
    if m & (m >> (2 * (HEIGHT + 2))):
        return True
    m = position & (position >> 1)
    return bool(m & (m >> 2))


def winning_position(position: int, mask: int) -> int:
    r = (position << 1) & (position << 2) & (position << 3)

    for shift in (HEIGHT + 1, HEIGHT, HEIGHT + 2):
        p = (position << shift) & (position << (2 * shift))
        r |= p & (position << (3 * shift))
        r |= p & (position >> shift)
        p = (position >> shift) & (position >> (2 * shift))
        r |= p & (position << shift)
        r |= p & (position >> (3 * shift))

    return r & (BOARD_MASK ^ mask)


def popcount(value: int) -> int:
    return value.bit_count()


class BitBoard:
    __slots__ = ("current", "mask", "moves")

    def __init__(self) -> None:
        self.current = 0
        self.mask = 0
        self.moves: list[int] = []

    @classmethod
    def from_moves(cls, moves: Iterable[int]) -> BitBoard:
        board = cls()
        for column in moves:
            if not board.can_play(column):
                raise ValueError(f"illegal move {column}")
            board.play(column)
        return board

    @classmethod
    def from_string(cls, moves: str) -> BitBoard:
        return cls.from_moves(int(ch) for ch in moves.strip())

    @classmethod
    def from_grid(cls, grid: Board) -> BitBoard:
        board = cls()
        player_one = 0
        player_two = 0
        count = 0
        for row in range(ROWS):
            for column in range(COLUMNS):
                value = grid[row][column]
                if value == EMPTY:
                    continue
                bit = cell_bit(ROWS - 1 - row, column)
                count += 1
                if value == PLAYER_ONE:
                    player_one |= bit
                else:
                    player_two |= bit
        board.mask = player_one | player_two
        board.current = player_one if count % 2 == 0 else player_two
        board.moves = []
        return board

    def copy(self) -> BitBoard:
        clone = BitBoard()
        clone.current = self.current
        clone.mask = self.mask
        clone.moves = self.moves[:]
        return clone

    @property
    def move_count(self) -> int:
        return popcount(self.mask)

    @property
    def player_to_move(self) -> int:
        return PLAYER_ONE if self.move_count % 2 == 0 else PLAYER_TWO

    @property
    def last_player(self) -> int:
        return PLAYER_TWO if self.move_count % 2 == 0 else PLAYER_ONE

    def opponent(self) -> int:
        return self.current ^ self.mask

    def stones(self, player: int) -> int:
        return self.current if player == self.player_to_move else self.current ^ self.mask

    def can_play(self, column: int) -> bool:
        return 0 <= column < WIDTH and (self.mask & TOP_MASKS[column]) == 0

    def legal_moves(self) -> list[int]:
        return [c for c in range(WIDTH) if (self.mask & TOP_MASKS[c]) == 0]

    def play(self, column: int) -> None:
        self.current ^= self.mask
        self.mask |= self.mask + BOTTOM_MASKS[column]
        self.moves.append(column)

    def undo(self) -> int:
        column = self.moves.pop()
        bits = self.mask & COLUMN_MASKS[column]
        top = 1 << (bits.bit_length() - 1)
        self.mask ^= top
        self.current ^= self.mask
        return column

    def child(self, column: int) -> BitBoard:
        clone = self.copy()
        clone.play(column)
        return clone

    def is_winning_move(self, column: int) -> bool:
        position = self.current | ((self.mask + BOTTOM_MASKS[column]) & COLUMN_MASKS[column])
        return has_alignment(position)

    def winning_moves(self) -> list[int]:
        return [c for c in self.legal_moves() if self.is_winning_move(c)]

    def last_move_won(self) -> bool:
        return has_alignment(self.current ^ self.mask)

    def winner(self) -> int | None:
        if self.last_move_won():
            return self.last_player
        return None

    def is_full(self) -> bool:
        return self.move_count >= CELLS

    def is_terminal(self) -> bool:
        return self.last_move_won() or self.is_full()

    def is_draw(self) -> bool:
        return self.is_full() and not self.last_move_won()

    def key(self) -> int:
        return self.current + self.mask

    def mirrored_key(self) -> int:
        current = 0
        mask = 0
        for c in range(WIDTH):
            shift_from = c * COLUMN_BITS
            shift_to = (WIDTH - 1 - c) * COLUMN_BITS
            current |= ((self.current >> shift_from) & ((1 << COLUMN_BITS) - 1)) << shift_to
            mask |= ((self.mask >> shift_from) & ((1 << COLUMN_BITS) - 1)) << shift_to
        return current + mask

    def cell(self, row: int, column: int) -> int:
        bit = cell_bit(ROWS - 1 - row, column)
        if not self.mask & bit:
            return EMPTY
        if self.current & bit:
            return self.player_to_move
        return self.last_player

    def to_grid(self) -> Board:
        grid = create_board()
        for row in range(ROWS):
            for column in range(COLUMNS):
                grid[row][column] = self.cell(row, column)
        return grid

    def column_height(self, column: int) -> int:
        return popcount(self.mask & COLUMN_MASKS[column])

    def moves_string(self) -> str:
        return "".join(str(c) for c in self.moves)

    def __str__(self) -> str:
        return board_to_string(self.to_grid())

    def __repr__(self) -> str:
        return f"BitBoard('{self.moves_string()}')"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, BitBoard) and self.key() == other.key()

    def __hash__(self) -> int:
        return hash(self.key())
