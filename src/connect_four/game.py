from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from connect_four.bitboard import BitBoard
from connect_four.board import PLAYER_ONE, PLAYER_TWO

DRAW = 0


@dataclass
class GameRecord:
    moves: list[int]
    player_one: str
    player_two: str
    winner: int | None
    created: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GameRecord:
        moves = [int(m) for m in data["moves"]]
        winner = data.get("winner")
        return cls(
            moves=moves,
            player_one=str(data.get("player_one", "?")),
            player_two=str(data.get("player_two", "?")),
            winner=None if winner is None else int(winner),
            created=float(data.get("created", time.time())),
            metadata=dict(data.get("metadata", {})),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> GameRecord:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def replay(self) -> BitBoard:
        return BitBoard.from_moves(self.moves)

    def verify(self) -> bool:
        try:
            board = BitBoard()
            for index, column in enumerate(self.moves):
                if board.is_terminal() or not board.can_play(column):
                    return False
                board.play(column)
                if board.is_terminal() and index != len(self.moves) - 1:
                    return False
        except (ValueError, TypeError):
            return False
        return result_of(board) == self.winner


def result_of(board: BitBoard) -> int | None:
    winner = board.winner()
    if winner is not None:
        return winner
    if board.is_full():
        return DRAW
    return None


class Game:
    def __init__(self, player_one: str = "player 1", player_two: str = "player 2") -> None:
        self.board = BitBoard()
        self.player_one = player_one
        self.player_two = player_two
        self.redo_stack: list[int] = []

    @property
    def moves(self) -> list[int]:
        return self.board.moves

    @property
    def player_to_move(self) -> int:
        return self.board.player_to_move

    def player_name(self, player: int) -> str:
        return self.player_one if player == PLAYER_ONE else self.player_two

    def legal_moves(self) -> list[int]:
        if self.is_over():
            return []
        return self.board.legal_moves()

    def play(self, column: int) -> None:
        if self.is_over():
            raise ValueError("game is over")
        if not self.board.can_play(column):
            raise ValueError(f"column {column} is not playable")
        self.board.play(column)
        self.redo_stack.clear()

    def undo(self, count: int = 1) -> list[int]:
        undone = []
        for _ in range(min(count, len(self.board.moves))):
            column = self.board.undo()
            undone.append(column)
            self.redo_stack.append(column)
        return undone

    def is_over(self) -> bool:
        return self.board.is_terminal()

    def winner(self) -> int | None:
        return self.board.winner()

    def result(self) -> int | None:
        return result_of(self.board)

    def record(self, **metadata: Any) -> GameRecord:
        return GameRecord(
            moves=self.board.moves[:],
            player_one=self.player_one,
            player_two=self.player_two,
            winner=self.result(),
            metadata=metadata,
        )


def result_text(winner: int | None, player_one: str, player_two: str) -> str:
    if winner == PLAYER_ONE:
        return f"{player_one} wins"
    if winner == PLAYER_TWO:
        return f"{player_two} wins"
    if winner == DRAW:
        return "draw"
    return "unfinished"
