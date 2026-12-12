import random

import numpy as np
import pytest

from connect_four import board as lb
from connect_four.bitboard import BitBoard
from connect_four.encoding import encode_planes, legal_mask, mirror_planes
from connect_four.evaluation.benchmarks import board_speed
from connect_four.game import Game, GameRecord


def play_random_game(seed: int) -> list[int]:
    rng = random.Random(seed)
    board = BitBoard()
    while not board.is_terminal():
        board.play(rng.choice(board.legal_moves()))
    return board.moves


@pytest.mark.parametrize("seed", range(300))
def test_bitboard_matches_list_board(seed: int) -> None:
    rng = random.Random(seed)
    grid = lb.create_board()
    board = BitBoard()
    player = lb.PLAYER_ONE
    while True:
        assert board.legal_moves() == lb.get_valid_moves(grid)
        column = rng.choice(board.legal_moves())
        assert board.is_winning_move(column) == (lb.check_win(_after(grid, column, player), player))
        board.play(column)
        lb.drop_piece(grid, column, player)
        assert board.to_grid() == grid
        list_winner = lb.get_winner(grid)
        assert board.winner() == list_winner
        if list_winner is not None or lb.is_board_full(grid):
            assert board.is_terminal()
            break
        assert not board.is_terminal()
        player = lb.other_player(player)


def _after(grid: lb.Board, column: int, player: int) -> lb.Board:
    clone = lb.copy_board(grid)
    lb.drop_piece(clone, column, player)
    return clone


def test_undo_restores_state() -> None:
    board = BitBoard.from_string("334455")
    key = board.key()
    board.play(6)
    board.undo()
    assert board.key() == key
    while board.moves:
        board.undo()
    assert board.key() == 0


def test_from_grid_round_trip() -> None:
    for seed in range(20):
        moves = play_random_game(seed)[:-1]
        board = BitBoard.from_moves(moves)
        clone = BitBoard.from_grid(board.to_grid())
        assert clone.key() == board.key()
        assert clone.player_to_move == board.player_to_move


def test_mirrored_key_symmetry() -> None:
    board = BitBoard.from_string("0125")
    mirror = BitBoard.from_string("6541")
    assert board.mirrored_key() == mirror.key()


def test_encoding_shapes_and_perspective() -> None:
    board = BitBoard.from_string("3")
    planes = encode_planes(board)
    assert planes.shape == (2, 6, 7)
    assert planes[1, 5, 3] == 1.0
    assert planes[0].sum() == 0
    assert legal_mask(board).all()
    assert np.array_equal(mirror_planes(planes)[1, 5, 3], planes[1, 5, 3])


def test_game_record_round_trip(tmp_path) -> None:
    game = Game("a", "b")
    for column in [0, 1, 0, 1, 0, 1, 0]:
        game.play(column)
    assert game.is_over()
    record = game.record()
    assert record.winner == lb.PLAYER_ONE
    assert record.verify()
    path = tmp_path / "game.json"
    record.save(path)
    loaded = GameRecord.load(path)
    assert loaded.moves == record.moves
    assert loaded.verify()
    loaded.winner = lb.PLAYER_TWO
    assert not loaded.verify()
    game.undo(2)
    assert not game.is_over()


def test_record_rejects_moves_after_end() -> None:
    record = GameRecord([0, 1, 0, 1, 0, 1, 0, 1], "a", "b", lb.PLAYER_ONE)
    assert not record.verify()


def test_bitboard_is_faster() -> None:
    results = board_speed(games=60)
    assert results[1].seconds < results[0].seconds
