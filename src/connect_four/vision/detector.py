from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from connect_four.bitboard import BitBoard
from connect_four.board import COLUMNS, ROWS
from connect_four.paths import DATA_DIR

CALIBRATION_FILE = DATA_DIR / "vision_calibration.json"
EMPTY = 0
Point = tuple[float, float]


@dataclass
class ColorRules:
    red_hues: tuple[tuple[float, float], ...] = ((0.0, 15.0), (340.0, 360.0))
    yellow_hues: tuple[tuple[float, float], ...] = ((35.0, 70.0),)
    min_saturation: float = 0.45
    min_value: float = 0.35
    player_one: str = "red"


@dataclass
class Calibration:
    corners: list[Point]
    colors: ColorRules = field(default_factory=ColorRules)
    patch_fraction: float = 0.35

    def save(self, path: Path = CALIBRATION_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = CALIBRATION_FILE) -> Calibration:
        data = json.loads(path.read_text(encoding="utf-8"))
        colors = data.get("colors", {})
        rules = ColorRules(
            red_hues=tuple(tuple(r) for r in colors.get("red_hues", ColorRules.red_hues)),
            yellow_hues=tuple(tuple(r) for r in colors.get("yellow_hues", ColorRules.yellow_hues)),
            min_saturation=float(colors.get("min_saturation", 0.45)),
            min_value=float(colors.get("min_value", 0.35)),
            player_one=str(colors.get("player_one", "red")),
        )
        corners = [(float(x), float(y)) for x, y in data["corners"]]
        return cls(corners, rules, float(data.get("patch_fraction", 0.35)))


def rgb_to_hsv(pixels: np.ndarray) -> np.ndarray:
    rgb = pixels.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    high = rgb.max(axis=-1)
    low = rgb.min(axis=-1)
    delta = high - low
    safe = np.where(delta == 0, 1.0, delta)
    hue = np.where(
        high == r,
        ((g - b) / safe) % 6,
        np.where(high == g, (b - r) / safe + 2, (r - g) / safe + 4),
    )
    hue = np.where(delta == 0, 0.0, hue * 60.0)
    saturation = np.where(high == 0, 0.0, delta / np.where(high == 0, 1.0, high))
    return np.stack([hue, saturation, high], axis=-1)


def cell_centers(corners: list[Point]) -> np.ndarray:
    top_left, top_right, bottom_right, bottom_left = (
        np.asarray(c, dtype=np.float32) for c in corners
    )
    centers = np.zeros((ROWS, COLUMNS, 2), dtype=np.float32)
    for row in range(ROWS):
        v = (row + 0.5) / ROWS
        left = top_left + (bottom_left - top_left) * v
        right = top_right + (bottom_right - top_right) * v
        for column in range(COLUMNS):
            u = (column + 0.5) / COLUMNS
            centers[row, column] = left + (right - left) * u
    return centers


def in_ranges(hue: float, ranges: tuple[tuple[float, float], ...]) -> bool:
    return any(low <= hue <= high for low, high in ranges)


def classify_patch(rgb_patch: np.ndarray, rules: ColorRules) -> str:
    hsv = rgb_to_hsv(rgb_patch.reshape(-1, 3))
    colorful = (hsv[:, 1] >= rules.min_saturation) & (hsv[:, 2] >= rules.min_value)
    if colorful.mean() < 0.4:
        return "empty"
    hues = hsv[colorful, 0]
    red = sum(in_ranges(float(h), rules.red_hues) for h in hues)
    yellow = sum(in_ranges(float(h), rules.yellow_hues) for h in hues)
    if max(red, yellow) < 0.5 * len(hues):
        return "empty"
    return "red" if red >= yellow else "yellow"


def detect_grid(rgb_image: np.ndarray, calibration: Calibration) -> list[list[int]]:
    centers = cell_centers(calibration.corners)
    width = abs(calibration.corners[1][0] - calibration.corners[0][0]) / COLUMNS
    radius = max(1, int(width * calibration.patch_fraction / 2))
    height, image_width = rgb_image.shape[:2]
    first = calibration.colors.player_one
    grid = [[EMPTY] * COLUMNS for _ in range(ROWS)]
    for row in range(ROWS):
        for column in range(COLUMNS):
            x, y = (int(v) for v in np.rint(centers[row, column]))
            patch = rgb_image[
                max(0, y - radius) : min(height, y + radius + 1),
                max(0, x - radius) : min(image_width, x + radius + 1),
            ]
            if patch.size == 0:
                continue
            color = classify_patch(patch, calibration.colors)
            if color != "empty":
                grid[row][column] = 1 if color == first else 2
    return grid


def is_physical(grid: list[list[int]]) -> bool:
    for column in range(COLUMNS):
        seen_empty = False
        for row in range(ROWS - 1, -1, -1):
            if grid[row][column] == EMPTY:
                seen_empty = True
            elif seen_empty:
                return False
    ones = sum(cell == 1 for line in grid for cell in line)
    twos = sum(cell == 2 for line in grid for cell in line)
    return ones - twos in (0, 1)


def find_new_move(board: BitBoard, grid: list[list[int]]) -> int | None:
    known = board.to_grid()
    differences = [
        (row, column)
        for row in range(ROWS)
        for column in range(COLUMNS)
        if known[row][column] != grid[row][column]
    ]
    if len(differences) != 1:
        return None
    row, column = differences[0]
    if known[row][column] != EMPTY or grid[row][column] != board.player_to_move:
        return None
    if not board.can_play(column) or board.column_height(column) != ROWS - 1 - row:
        return None
    return column


class StableReader:
    def __init__(self, frames_needed: int = 5) -> None:
        self.frames_needed = frames_needed
        self.recent: deque[tuple[tuple[int, ...], ...]] = deque(maxlen=frames_needed)

    def push(self, grid: list[list[int]]) -> list[list[int]] | None:
        frozen = tuple(tuple(row) for row in grid)
        self.recent.append(frozen)
        if len(self.recent) < self.frames_needed or len(set(self.recent)) != 1:
            return None
        return [list(row) for row in frozen]
