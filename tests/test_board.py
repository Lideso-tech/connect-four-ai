import pytest

from connect_four.board import (
    COLUMNS,
    PLAYER_ONE,
    PLAYER_TWO,
    board_from_moves,
    board_to_string,
    check_win,
    copy_board,
    create_board,
    current_player,
    drop_piece,
    get_valid_moves,
    get_winner,
    is_board_full,
    is_valid_move,
    other_player,
    remove_piece,
    winning_cells,
)


def test_create_board_is_empty() -> None:
    board = create_board()
    assert len(board) == 6
    assert all(len(row) == COLUMNS for row in board)
    assert get_valid_moves(board) == list(range(COLUMNS))


def test_drop_piece_falls_to_bottom() -> None:
    board = create_board()
    assert drop_piece(board, 3, PLAYER_ONE) == 5
    assert drop_piece(board, 3, PLAYER_TWO) == 4
    assert board[5][3] == PLAYER_ONE
    assert board[4][3] == PLAYER_TWO


def test_full_column_is_invalid() -> None:
    board = create_board()
    for i in range(6):
        drop_piece(board, 0, PLAYER_ONE if i % 2 == 0 else PLAYER_TWO)
    assert not is_valid_move(board, 0)
    assert drop_piece(board, 0, PLAYER_ONE) is None
    assert not is_valid_move(board, -1)
    assert not is_valid_move(board, 7)


@pytest.mark.parametrize(
    "moves",
    [
        [0, 6, 1, 6, 2, 6, 3],
        [0, 1, 0, 1, 0, 1, 0],
        [0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3],
        [6, 5, 5, 4, 4, 3, 4, 3, 3, 0, 3],
    ],
)
def test_wins_in_all_directions(moves: list[int]) -> None:
    board = board_from_moves(moves)
    assert check_win(board, PLAYER_ONE)
    assert not check_win(board, PLAYER_TWO)
    assert get_winner(board) == PLAYER_ONE
    assert len(winning_cells(board, PLAYER_ONE)) >= 4


def test_helpers() -> None:
    board = board_from_moves([3, 3])
    clone = copy_board(board)
    clone[0][0] = PLAYER_ONE
    assert board[0][0] == 0
    assert current_player(board) == PLAYER_ONE
    assert other_player(PLAYER_ONE) == PLAYER_TWO
    assert remove_piece(board, 3) == 4
    assert current_player(board) == PLAYER_TWO
    assert "X" in board_to_string(board)
    assert not is_board_full(board)


def test_illegal_sequence_raises() -> None:
    with pytest.raises(ValueError):
        board_from_moves([0] * 7)
