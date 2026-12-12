from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from connect_four.agents.base import Agent
from connect_four.bitboard import BitBoard
from connect_four.board import PLAYER_ONE, SYMBOLS
from connect_four.game import Game, result_text
from connect_four.paths import DATA_DIR

HUMAN = "human"
HUMAN_GAMES_DIR = DATA_DIR / "human_games"

PURPLE = "\033[95m"
BLUE = "\033[94m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


class ChatPartner(Protocol):
    def on_move(
        self, board: BitBoard, ai_player: int, value_before: float, value_after: float
    ) -> str | None: ...

    def reply(self, message: str) -> str: ...

    def on_game_end(self, winner: int | None, ai_player: int) -> str | None: ...


@dataclass
class Seat:
    name: str
    agent: Agent | None = None

    @property
    def is_human(self) -> bool:
        return self.agent is None


@dataclass
class TerminalOptions:
    show_thoughts: bool = False
    delay: float = 0.0
    color: bool = True
    save_human_games: bool = True
    games_dir: Path = HUMAN_GAMES_DIR
    chat: ChatPartner | None = None
    evaluator: Callable[[BitBoard], float] | None = None
    output: Callable[[str], None] = print
    read_input: Callable[[str], str] = input
    log: list[str] = field(default_factory=list)


def render(board: BitBoard, color: bool = True) -> str:
    grid = board.to_grid()
    last_row = None
    last_column = board.moves[-1] if board.moves else None
    if last_column is not None:
        for row in range(len(grid)):
            if grid[row][last_column] != 0:
                last_row = row
                break
    lines = []
    for r, row in enumerate(grid):
        cells = []
        for c, cell in enumerate(row):
            symbol = SYMBOLS[cell]
            if color and cell:
                tint = PURPLE if cell == PLAYER_ONE else BLUE
                weight = BOLD if (r, c) == (last_row, last_column) else ""
                symbol = f"{weight}{tint}{symbol}{RESET}"
            cells.append(symbol)
        lines.append("| " + " ".join(cells) + " |")
    lines.append("+" + "-" * 15 + "+")
    lines.append("  " + " ".join(str(c) for c in range(7)))
    return "\n".join(lines)


def format_thoughts(values: dict[int, float]) -> str:
    parts = []
    for column in range(7):
        if column in values:
            parts.append(f"{column}:{values[column]:+.2f}")
        else:
            parts.append(f"{column}:  -- ")
    return "thoughts  " + "  ".join(parts)


def eval_bar(value: float, width: int = 30) -> str:
    filled = round((value + 1) / 2 * width)
    filled = max(0, min(width, filled))
    return "[" + "#" * filled + "." * (width - filled) + f"] {value:+.2f}"


def ask_human(game: Game, seat: Seat, options: TerminalOptions, opponent: Seat) -> int | None:
    while True:
        symbol = SYMBOLS[game.player_to_move]
        prompt = f"{seat.name} ({symbol}) column 0-6, u=undo, h=hint, q=quit, or chat: "
        try:
            raw = options.read_input(prompt).strip()
        except EOFError:
            return None
        if raw.lower() in ("q", "quit", "exit"):
            return None
        if raw.lower() in ("u", "undo"):
            steps = 2 if not opponent.is_human and len(game.moves) >= 2 else 1
            if game.moves:
                game.undo(steps)
                options.output(render(game.board, options.color))
            continue
        if raw.lower() in ("h", "hint"):
            from connect_four.agents.minimax import MinimaxAgent

            hint = MinimaxAgent(depth=6).select_move(game.board)
            options.output(f"hint: column {hint}")
            continue
        if raw.isdigit():
            column = int(raw)
            if column in game.legal_moves():
                return column
            options.output("that column is not playable")
            continue
        if raw and options.chat is not None and not opponent.is_human:
            options.output(f"{opponent.name}: {options.chat.reply(raw)}")
        elif raw:
            options.output("type a column number between 0 and 6")


def play_game(seat_one: Seat, seat_two: Seat, options: TerminalOptions | None = None) -> Game:
    options = options or TerminalOptions()
    game = Game(seat_one.name, seat_two.name)
    seats = {1: seat_one, 2: seat_two}
    options.output(render(game.board, options.color))
    while not game.is_over():
        player = game.player_to_move
        seat = seats[player]
        opponent = seats[3 - player]
        if seat.is_human:
            value_before = options.evaluator(game.board) if options.evaluator else 0.0
            column = ask_human(game, seat, options, opponent)
            if column is None:
                options.output("game aborted")
                return game
            game.play(column)
            if options.chat is not None and not opponent.is_human and options.evaluator:
                value_after = -options.evaluator(game.board)
                line = options.chat.on_move(game.board, 3 - player, -value_before, -value_after)
                if line:
                    options.output(f"{opponent.name}: {line}")
        else:
            assert seat.agent is not None
            started = time.perf_counter()
            if options.show_thoughts:
                thoughts = seat.agent.evaluate_columns(game.board)
                if thoughts:
                    options.output(format_thoughts(thoughts))
            column = seat.agent.select_move(game.board)
            elapsed = time.perf_counter() - started
            game.play(column)
            options.output(f"{seat.name} plays column {column} ({elapsed:.2f}s)")
            if options.delay:
                time.sleep(options.delay)
        options.output(render(game.board, options.color))
        if options.evaluator is not None and options.show_thoughts and not game.is_over():
            options.output("eval (player to move) " + eval_bar(options.evaluator(game.board)))
    winner = game.result()
    options.output(result_text(winner, seat_one.name, seat_two.name))
    if options.chat is not None:
        for player, seat in seats.items():
            if not seat.is_human and seats[3 - player].is_human:
                line = options.chat.on_game_end(winner, player)
                if line:
                    options.output(f"{seat.name}: {line}")
    if options.save_human_games and (seat_one.is_human != seat_two.is_human):
        record = game.record(source="terminal")
        path = options.games_dir / f"game_{int(time.time() * 1000)}.json"
        record.save(path)
        options.output(f"game saved to {path}")
    return game
