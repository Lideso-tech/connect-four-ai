import numpy as np

from connect_four.agents.minimax import MinimaxAgent
from connect_four.bitboard import BitBoard
from connect_four.vision.detector import (
    Calibration,
    ColorRules,
    StableReader,
    cell_centers,
    classify_patch,
    detect_grid,
    find_new_move,
    is_physical,
    rgb_to_hsv,
)
from connect_four.vision.live import VisionGame, synthetic_board_image


def test_rgb_to_hsv_primary_colors():
    hsv = rgb_to_hsv(np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]))
    assert np.allclose(hsv[:3, 0], [0, 120, 240])
    assert hsv[3, 1] == 0


def test_classify_patch():
    rules = ColorRules()
    assert classify_patch(np.full((5, 5, 3), (220, 30, 30)), rules) == "red"
    assert classify_patch(np.full((5, 5, 3), (240, 210, 40)), rules) == "yellow"
    assert classify_patch(np.full((5, 5, 3), (230, 230, 230)), rules) == "empty"


def test_cell_centers_follow_corners():
    centers = cell_centers([(0, 0), (70, 0), (70, 60), (0, 60)])
    assert np.allclose(centers[0, 0], [5, 5])
    assert np.allclose(centers[5, 6], [65, 55])


def test_detect_grid_on_noisy_synthetic_board():
    board = BitBoard.from_moves([3, 3, 2, 4, 4, 5, 0, 6, 6, 6])
    image, corners = synthetic_board_image(board.to_grid(), noise=15, seed=3)
    assert detect_grid(image, Calibration(corners)) == board.to_grid()


def test_is_physical_rejects_floating_pieces():
    grid = BitBoard.from_moves([3, 3]).to_grid()
    assert is_physical(grid)
    grid[0][0] = 1
    assert not is_physical(grid)


def test_find_new_move():
    board = BitBoard.from_moves([3])
    after = BitBoard.from_moves([3, 2]).to_grid()
    assert find_new_move(board, after) == 2
    wrong_color = BitBoard.from_moves([3, 2]).to_grid()
    wrong_color[5][2] = 1
    assert find_new_move(board, wrong_color) is None


def test_stable_reader_needs_identical_frames():
    reader = StableReader(3)
    grid = BitBoard().to_grid()
    other = BitBoard.from_moves([0]).to_grid()
    assert reader.push(grid) is None
    assert reader.push(other) is None
    assert reader.push(other) is None
    assert reader.push(other) == other


def test_calibration_roundtrip(tmp_path):
    calibration = Calibration([(1, 2), (3, 2), (3, 4), (1, 4)])
    path = tmp_path / "calibration.json"
    calibration.save(path)
    assert Calibration.load(path).corners == calibration.corners


def test_vision_game_announces_and_tracks_moves():
    _, corners = synthetic_board_image(BitBoard().to_grid())
    game = VisionGame(MinimaxAgent(depth=2), 2, Calibration(corners), frames_needed=2)
    game.start()
    physical = BitBoard.from_moves([3])
    for _ in range(2):
        game.process_frame(synthetic_board_image(physical.to_grid())[0])
    assert game.board.moves == [3]
    assert game.expected_ai_column is not None
    wrong = (game.expected_ai_column + 1) % 7
    cheat = BitBoard.from_moves([3, wrong])
    for _ in range(2):
        game.process_frame(synthetic_board_image(cheat.to_grid())[0])
    assert "asked for" in game.messages[-1]
    physical.play(game.expected_ai_column)
    for _ in range(2):
        game.process_frame(synthetic_board_image(physical.to_grid())[0])
    assert game.board.moves == physical.moves
