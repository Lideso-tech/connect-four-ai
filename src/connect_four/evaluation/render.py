from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from connect_four.bitboard import BitBoard
from connect_four.board import COLUMNS, PLAYER_ONE, PLAYER_TWO, ROWS

BACKGROUND = (30, 27, 75)
BOARD = (67, 56, 202)
HOLE = (24, 20, 60)
PLAYER_COLORS = {PLAYER_ONE: (192, 132, 252), PLAYER_TWO: (56, 189, 248)}
TEXT = (233, 229, 255)
HIGHLIGHT = (250, 204, 21)


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("segoeui.ttf", "DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_board(
    board: BitBoard,
    title: str = "",
    subtitle: str = "",
    cell: int = 48,
    highlight_last: bool = True,
    heat: list[list[float]] | None = None,
) -> Image.Image:
    margin = 16
    header = 56 if title or subtitle else 0
    width = COLUMNS * cell + 2 * margin
    height = ROWS * cell + 2 * margin + header
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    if title:
        draw.text((margin, 8), title, fill=TEXT, font=load_font(18))
    if subtitle:
        draw.text((margin, 32), subtitle, fill=(165, 180, 252), font=load_font(13))
    top = margin + header
    draw.rounded_rectangle(
        (margin - 6, top - 6, width - margin + 6, top + ROWS * cell + 6), radius=14, fill=BOARD
    )
    grid = board.to_grid()
    last = None
    if highlight_last and board.moves:
        column = board.moves[-1]
        row = next(r for r in range(ROWS) if grid[r][column])
        last = (row, column)
    pad = max(4, cell // 9)
    for r in range(ROWS):
        for c in range(COLUMNS):
            x0 = margin + c * cell + pad
            y0 = top + r * cell + pad
            box = (x0, y0, x0 + cell - 2 * pad, y0 + cell - 2 * pad)
            value = grid[r][c]
            color = PLAYER_COLORS.get(value, HOLE)
            if heat is not None and value == 0:
                strength = max(0.0, min(1.0, heat[r][c]))
                color = tuple(int(h + (250 - h) * strength * 0.8) for h in HOLE)
            draw.ellipse(box, fill=color)
            if (r, c) == last:
                draw.ellipse(box, outline=HIGHLIGHT, width=3)
    return image


def save_gif(frames: list[Image.Image], path: Path, duration: int = 350, hold: int = 6) -> Path:
    if not frames:
        raise ValueError("no frames")
    path.parent.mkdir(parents=True, exist_ok=True)
    width = max(f.width for f in frames)
    height = max(f.height for f in frames)
    normalized = []
    for frame in frames:
        canvas = Image.new("RGB", (width, height), BACKGROUND)
        canvas.paste(frame, (0, 0))
        normalized.append(canvas)
    durations = [duration] * len(normalized)
    durations[-1] = duration * hold
    normalized[0].save(
        path,
        save_all=True,
        append_images=normalized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return path


def game_frames(
    moves: list[int], title: str, subtitle: str = "", cell: int = 40
) -> list[Image.Image]:
    board = BitBoard()
    frames = [draw_board(board, title, subtitle, cell)]
    for column in moves:
        board.play(column)
        frames.append(draw_board(board, title, subtitle, cell))
    return frames


def side_by_side(images: list[Image.Image], gap: int = 12) -> Image.Image:
    width = sum(i.width for i in images) + gap * (len(images) - 1)
    height = max(i.height for i in images)
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    x = 0
    for image in images:
        canvas.paste(image, (x, 0))
        x += image.width + gap
    return canvas
