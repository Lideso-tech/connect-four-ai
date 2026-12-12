from __future__ import annotations

from pathlib import Path

from PIL import Image

from connect_four.agents.base import Agent
from connect_four.bitboard import BitBoard
from connect_four.evaluation.arena import play_game
from connect_four.evaluation.render import draw_board, save_gif, side_by_side
from connect_four.game import result_text
from connect_four.paths import DOCS_IMAGES_DIR


def generation_game_frames(
    first: Agent, second: Agent, label: str, cell: int = 34
) -> tuple[list[Image.Image], str]:
    record = play_game(first, second)
    outcome = result_text(record.winner, first.name, second.name)
    board = BitBoard()
    frames = [draw_board(board, label, f"{first.name} vs {second.name}", cell)]
    for column in record.moves:
        board.play(column)
        frames.append(draw_board(board, label, f"{first.name} vs {second.name}", cell))
    frames[-1] = draw_board(board, label, outcome, cell)
    return frames, outcome


def build_timelapse(
    matchups: list[tuple[str, Agent, Agent]],
    output: Path = DOCS_IMAGES_DIR / "timelapse.gif",
    columns: int = 2,
    duration: int = 220,
) -> Path:
    clips = [generation_game_frames(a, b, label)[0] for label, a, b in matchups]
    frames = []
    for start in range(0, len(clips), columns):
        group = clips[start : start + columns]
        length = max(len(c) for c in group)
        for index in range(length):
            images = [c[min(index, len(c) - 1)] for c in group]
            frames.append(side_by_side(images))
        frames.extend([frames[-1]] * 6)
    return save_gif(frames, output, duration=duration, hold=4)
