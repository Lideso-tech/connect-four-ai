import itertools

import pytest

from connect_four.agents.base import RandomAgent
from connect_four.agents.minimax import MinimaxAgent
from connect_four.agents.personalities import PERSONALITIES, TrollAgent, create_personality
from connect_four.agents.registry import LEVELS, create_agent
from connect_four.agents.solver import Solver, SolverAgent
from connect_four.bitboard import BitBoard
from connect_four.game import Game


def brute_force(board: BitBoard) -> int:
    if board.winning_moves():
        return 1
    if len(board.legal_moves()) == 0:
        return 0
    best = -1
    for column in board.legal_moves():
        board.play(column)
        best = max(best, 0 if board.is_full() else -brute_force(board))
        board.undo()
        if best == 1:
            break
    return best


def play_out(first, second) -> Game:
    game = Game()
    agents = itertools.cycle([first, second])
    while not game.is_over():
        game.play(next(agents).select_move(game.board))
    return game


def test_minimax_takes_win_and_blocks() -> None:
    agent = MinimaxAgent(depth=3)
    assert agent.select_move(BitBoard.from_string("010101")) == 0
    assert agent.select_move(BitBoard.from_string("01020")) == 0


def test_minimax_beats_random() -> None:
    wins = 0
    for seed in range(6):
        game = play_out(MinimaxAgent(depth=3), RandomAgent(seed))
        wins += game.winner() == 1
    assert wins >= 5


def test_evaluate_columns_range() -> None:
    values = MinimaxAgent(depth=3).evaluate_columns(BitBoard.from_string("33"))
    assert set(values) == set(range(7))
    assert all(-1.0 <= v <= 1.0 for v in values.values())


@pytest.mark.parametrize(
    "moves",
    [
        "1141465142351133000452254232560240330",
        "6311230624536630055022462362131455",
        "13341560445416215",
        "1013352402000560",
    ],
)
def test_solver_matches_outcome_of_brute_force(moves: str) -> None:
    board = BitBoard.from_string(moves)
    solver = Solver(time_limit=60)
    score = solver.solve(board)
    if board.move_count >= 30:
        assert (score > 0) - (score < 0) == brute_force(board.copy())
    weak = Solver(time_limit=60).solve(board, weak=True)
    assert weak == (score > 0) - (score < 0)


def test_solver_scores_late_positions_exactly() -> None:
    board = BitBoard.from_string("010101")
    assert Solver().analyze(board)[0] == (43 - 6) // 2


def test_solver_agent_never_loses_to_random() -> None:
    for seed in range(2):
        game = play_out(RandomAgent(seed), SolverAgent(time_limit=0.5, fallback_depth=4))
        assert game.winner() != 1


@pytest.mark.parametrize("name", PERSONALITIES)
def test_personalities_play_legal_games(name: str) -> None:
    agent = create_personality(name, seed=1)
    game = play_out(agent, RandomAgent(3))
    assert game.is_over()


def test_troll_still_wins_late() -> None:
    board = BitBoard.from_string("4565213050454221")
    troll = TrollAgent(seed=0, time_limit=10)
    move = troll.select_move(board)
    assert move == 3
    assert Solver().solve(board.child(move)) < 0


@pytest.mark.parametrize("level", LEVELS)
def test_minimax_levels(level: str) -> None:
    agent = create_agent("minimax", level, seed=0)
    assert agent.select_move(BitBoard.from_string("3333")) in range(7)


def test_unknown_agent() -> None:
    with pytest.raises(ValueError):
        create_agent("nope")
