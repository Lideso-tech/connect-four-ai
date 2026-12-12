from __future__ import annotations

from connect_four.agents.base import Agent
from connect_four.bitboard import BitBoard
from connect_four.terminal import render
from connect_four.vision.detector import Calibration
from connect_four.vision.live import VisionGame, synthetic_board_image


def simulated_frames(board: BitBoard, game: VisionGame, noise: float, seed: int) -> None:
    for index in range(game.frames_needed):
        image, _ = synthetic_board_image(board.to_grid(), noise=noise, seed=seed + index)
        game.process_frame(image)


def run_demo(agent: Agent, ai_player: int = 2, noise: float = 10.0) -> VisionGame:
    _, corners = synthetic_board_image(BitBoard().to_grid())
    game = VisionGame(agent, ai_player, Calibration(corners), frames_needed=3)
    physical = BitBoard()
    print("Simulated camera: type the column (0-6) where you drop your piece, q quits.")
    game.start()
    step = 0
    while not game.board.is_terminal():
        if game.board.player_to_move == ai_player:
            assert game.expected_ai_column is not None
            physical.play(game.expected_ai_column)
        else:
            print(render(physical, color=False))
            raw = input("your column: ").strip().lower()
            if raw == "q":
                break
            if not raw.isdigit() or not physical.can_play(int(raw)):
                print("that column is not possible")
                continue
            physical.play(int(raw))
        step += 1
        simulated_frames(physical, game, noise, step * 10)
    print(render(physical, color=False))
    return game
