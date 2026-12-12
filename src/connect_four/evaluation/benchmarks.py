from __future__ import annotations

import random
import time
from dataclasses import dataclass

from connect_four import board as list_board
from connect_four.bitboard import BitBoard


@dataclass
class SpeedResult:
    name: str
    games: int
    seconds: float

    @property
    def games_per_second(self) -> float:
        return self.games / self.seconds if self.seconds else float("inf")


def random_games_list(games: int, seed: int) -> float:
    rng = random.Random(seed)
    started = time.perf_counter()
    for _ in range(games):
        grid = list_board.create_board()
        player = list_board.PLAYER_ONE
        while True:
            column = rng.choice(list_board.get_valid_moves(grid))
            list_board.drop_piece(grid, column, player)
            if list_board.check_win(grid, player) or list_board.is_board_full(grid):
                break
            player = list_board.other_player(player)
    return time.perf_counter() - started


def random_games_bitboard(games: int, seed: int) -> float:
    rng = random.Random(seed)
    started = time.perf_counter()
    for _ in range(games):
        board = BitBoard()
        while True:
            column = rng.choice(board.legal_moves())
            board.play(column)
            if board.last_move_won() or board.is_full():
                break
    return time.perf_counter() - started


def board_speed(games: int = 200, seed: int = 0) -> list[SpeedResult]:
    return [
        SpeedResult("list board", games, random_games_list(games, seed)),
        SpeedResult("bitboard", games, random_games_bitboard(games, seed)),
    ]


SOLVER_POSITIONS = [
    "1141465142351133000452254232560240330",
    "6311230624536630055022462362131455",
    "323342410155",
    "3233424101",
]


def solver_speed(time_limit: float = 20.0) -> list[tuple[str, int | None, int, float]]:
    from connect_four.agents.solver import Solver, SolverTimeout

    results = []
    for moves in SOLVER_POSITIONS:
        board = BitBoard.from_string(moves)
        solver = Solver(time_limit=time_limit)
        started = time.perf_counter()
        try:
            score: int | None = solver.solve(board)
        except SolverTimeout:
            score = None
        results.append((board.moves_string(), score, solver.nodes, time.perf_counter() - started))
    return results


def run_benchmark(
    target: str, games: int = 200, agent: str = "minimax", level: str = "hard"
) -> None:
    if target == "boards":
        results = board_speed(games)
        for result in results:
            print(f"{result.name:>10}: {result.games_per_second:8.1f} random games/s")
        speedup = results[0].seconds / max(results[1].seconds, 1e-9)
        print(f"bitboard speedup: {speedup:.1f}x")
    elif target == "solver":
        for moves, score, nodes, seconds in solver_speed():
            shown = "timeout" if score is None else f"{score:+d}"
            print(f"{moves or '(empty)':<40} score {shown:>7} nodes {nodes:>9} {seconds:6.2f}s")
    elif target == "accuracy":
        from connect_four.agents.registry import create_agent
        from connect_four.evaluation.solver_accuracy import measure_accuracy

        report = measure_accuracy(create_agent(agent, level, seed=0), positions=games)
        print(report.summary())
    else:
        raise ValueError(target)
