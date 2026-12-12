from collections.abc import Iterable

ROWS = 6
COLUMNS = 7
CONNECT = 4

EMPTY = 0
PLAYER_ONE = 1
PLAYER_TWO = 2

SYMBOLS = {EMPTY: ".", PLAYER_ONE: "X", PLAYER_TWO: "O"}

DIRECTIONS = [(0, 1), (1, 0), (1, 1), (1, -1)]

Board = list[list[int]]


def create_board() -> Board:
    board = []
    for _ in range(ROWS):
        row = [EMPTY] * COLUMNS
        board.append(row)
    return board


def copy_board(board: Board) -> Board:
    return [row[:] for row in board]


def board_to_string(board: Board) -> str:
    lines = [" ".join(SYMBOLS[cell] for cell in row) for row in board]
    lines.append(" ".join(str(column) for column in range(COLUMNS)))
    return "\n".join(lines)


def print_board(board: Board) -> None:
    print(board_to_string(board))


def is_valid_move(board: Board, column: int) -> bool:
    if column < 0 or column >= COLUMNS:
        return False
    return board[0][column] == EMPTY


def get_valid_moves(board: Board) -> list[int]:
    moves = []
    for column in range(COLUMNS):
        if is_valid_move(board, column):
            moves.append(column)
    return moves


def drop_piece(board: Board, column: int, player: int) -> int | None:
    for row in range(ROWS - 1, -1, -1):
        if board[row][column] == EMPTY:
            board[row][column] = player
            return row
    return None


def remove_piece(board: Board, column: int) -> int | None:
    for row in range(ROWS):
        if board[row][column] != EMPTY:
            board[row][column] = EMPTY
            return row
    return None


def check_win(board: Board, player: int) -> bool:
    for row in range(ROWS):
        for column in range(COLUMNS):
            for row_step, column_step in DIRECTIONS:
                if has_line(board, player, row, column, row_step, column_step):
                    return True
    return False


def has_line(
    board: Board, player: int, row: int, column: int, row_step: int, column_step: int
) -> bool:
    for i in range(CONNECT):
        r = row + i * row_step
        c = column + i * column_step
        if r < 0 or r >= ROWS or c < 0 or c >= COLUMNS:
            return False
        if board[r][c] != player:
            return False
    return True


def winning_cells(board: Board, player: int) -> list[tuple[int, int]]:
    cells: set[tuple[int, int]] = set()
    for row in range(ROWS):
        for column in range(COLUMNS):
            for row_step, column_step in DIRECTIONS:
                if has_line(board, player, row, column, row_step, column_step):
                    for i in range(CONNECT):
                        cells.add((row + i * row_step, column + i * column_step))
    return sorted(cells)


def is_board_full(board: Board) -> bool:
    return len(get_valid_moves(board)) == 0


def other_player(player: int) -> int:
    if player == PLAYER_ONE:
        return PLAYER_TWO
    return PLAYER_ONE


def count_pieces(board: Board) -> int:
    return sum(1 for row in board for cell in row if cell != EMPTY)


def current_player(board: Board) -> int:
    return PLAYER_ONE if count_pieces(board) % 2 == 0 else PLAYER_TWO


def get_winner(board: Board) -> int | None:
    for player in (PLAYER_ONE, PLAYER_TWO):
        if check_win(board, player):
            return player
    return None


def is_game_over(board: Board) -> bool:
    return get_winner(board) is not None or is_board_full(board)


def board_from_moves(moves: Iterable[int]) -> Board:
    board = create_board()
    player = PLAYER_ONE
    for column in moves:
        if not is_valid_move(board, column):
            raise ValueError(f"illegal move {column}")
        drop_piece(board, column, player)
        player = other_player(player)
    return board
