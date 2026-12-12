from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from connect_four.agents.base import Agent
from connect_four.bitboard import BitBoard
from connect_four.board import COLUMNS, ROWS
from connect_four.vision.detector import (
    CALIBRATION_FILE,
    Calibration,
    StableReader,
    cell_centers,
    detect_grid,
    find_new_move,
    is_physical,
)

BOARD_BLUE = (40, 70, 200)
RED = (220, 40, 40)
YELLOW = (240, 210, 40)
HOLE = (235, 235, 235)


def synthetic_board_image(
    grid: list[list[int]], cell: int = 60, margin: int = 40, noise: float = 0.0, seed: int = 0
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    width = COLUMNS * cell + 2 * margin
    height = ROWS * cell + 2 * margin
    image = np.full((height, width, 3), 30, dtype=np.float32)
    image[margin : height - margin, margin : width - margin] = BOARD_BLUE
    ys, xs = np.mgrid[0:height, 0:width]
    colors = {0: HOLE, 1: RED, 2: YELLOW}
    for row in range(ROWS):
        for column in range(COLUMNS):
            cx = margin + (column + 0.5) * cell
            cy = margin + (row + 0.5) * cell
            disc = (xs - cx) ** 2 + (ys - cy) ** 2 <= (cell * 0.4) ** 2
            image[disc] = colors[grid[row][column]]
    if noise:
        image += np.random.default_rng(seed).normal(0, noise, image.shape)
    corners = [
        (margin, margin),
        (width - margin, margin),
        (width - margin, height - margin),
        (margin, height - margin),
    ]
    return np.clip(image, 0, 255).astype(np.uint8), [(float(x), float(y)) for x, y in corners]


@dataclass
class VisionGame:
    agent: Agent
    ai_player: int
    calibration: Calibration
    frames_needed: int = 5

    def __post_init__(self) -> None:
        self.board = BitBoard()
        self.reader = StableReader(self.frames_needed)
        self.expected_ai_column: int | None = None
        self.messages: list[str] = []

    def announce(self, text: str) -> str:
        self.messages.append(text)
        print(text)
        return text

    def start(self) -> None:
        if self.ai_player == self.board.player_to_move:
            self.ai_turn()

    def ai_turn(self) -> None:
        column = self.agent.select_move(self.board.copy())
        self.expected_ai_column = column
        self.announce(f"AI plays column {column}. Please drop my piece there.")

    def process_frame(self, rgb_image: np.ndarray) -> str | None:
        if self.board.is_terminal():
            return None
        grid = self.reader.push(detect_grid(rgb_image, self.calibration))
        if grid is None or not is_physical(grid) or grid == self.board.to_grid():
            return None
        column = find_new_move(self.board, grid)
        if column is None:
            return self.announce("I see a board I cannot explain. Please check the pieces.")
        mover = self.board.player_to_move
        if mover == self.ai_player and column != self.expected_ai_column:
            assert self.expected_ai_column is not None
            return self.announce(f"That is column {column}, I asked for {self.expected_ai_column}!")
        self.board.play(column)
        if mover != self.ai_player:
            self.announce(f"You played column {column}.")
        winner = self.board.winner()
        if winner is not None:
            return self.announce("I win! Nice try." if winner == self.ai_player else "You win!")
        if self.board.is_full():
            return self.announce("Draw.")
        if self.board.player_to_move == self.ai_player:
            self.ai_turn()
        return self.messages[-1]


def calibrate(camera: int = 0, path: Path = CALIBRATION_FILE) -> Calibration:
    import cv2

    capture = cv2.VideoCapture(camera)
    clicks: list[tuple[float, float]] = []
    labels = ["top-left", "top-right", "bottom-right", "bottom-left"]

    def on_click(event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((float(x), float(y)))

    cv2.namedWindow("calibration")
    cv2.setMouseCallback("calibration", on_click)
    try:
        while len(clicks) < 4:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("camera frame could not be read")
            for point in clicks:
                cv2.circle(frame, (int(point[0]), int(point[1])), 6, (255, 80, 160), -1)
            text = f"click the {labels[len(clicks)]} corner of the holes area (q quits)"
            cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("calibration", frame)
            if cv2.waitKey(20) & 0xFF == ord("q"):
                raise KeyboardInterrupt
    finally:
        capture.release()
        cv2.destroyAllWindows()
    calibration = Calibration(clicks)
    calibration.save(path)
    print(f"calibration saved to {path}")
    return calibration


def draw_overlay(frame: np.ndarray, calibration: Calibration, game: VisionGame) -> None:
    import cv2

    centers = cell_centers(calibration.corners)
    grid = game.board.to_grid()
    for row in range(ROWS):
        for column in range(COLUMNS):
            x, y = (int(v) for v in centers[row, column])
            color = {0: (200, 200, 200), 1: (60, 60, 230), 2: (40, 210, 240)}[grid[row][column]]
            cv2.circle(frame, (x, y), 5, color, -1)
    if game.messages:
        cv2.putText(
            frame, game.messages[-1], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 160, 220), 2
        )


def run_live(agent: Agent, ai_player: int = 2, camera: int = 0, path: Path = CALIBRATION_FILE):
    import cv2

    calibration = Calibration.load(path) if path.exists() else calibrate(camera, path)
    game = VisionGame(agent, ai_player, calibration)
    game.start()
    capture = cv2.VideoCapture(camera)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            game.process_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw_overlay(frame, calibration, game)
            cv2.imshow("connect-four vision", frame)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                capture.release()
                calibration = calibrate(camera, path)
                game.calibration = calibration
                capture = cv2.VideoCapture(camera)
    finally:
        capture.release()
        cv2.destroyAllWindows()
    return game
