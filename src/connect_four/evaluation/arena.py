from __future__ import annotations

from dataclasses import dataclass, field

from connect_four.agents.base import Agent
from connect_four.bitboard import BitBoard
from connect_four.board import PLAYER_ONE, PLAYER_TWO
from connect_four.game import DRAW, GameRecord, result_of


@dataclass
class MatchResult:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    records: list[GameRecord] = field(default_factory=list)

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games if self.games else 0.0


def play_game(first: Agent, second: Agent, opening: list[int] | None = None) -> GameRecord:
    board = BitBoard.from_moves(opening or [])
    agents = {PLAYER_ONE: first, PLAYER_TWO: second}
    first.reset()
    second.reset()
    while not board.is_terminal():
        column = agents[board.player_to_move].select_move(board.copy())
        if not board.can_play(column):
            raise ValueError(f"{agents[board.player_to_move].name} played illegal move {column}")
        board.play(column)
    return GameRecord(board.moves[:], first.name, second.name, result_of(board))


def play_match(
    agent: Agent,
    opponent: Agent,
    games: int,
    openings: list[list[int]] | None = None,
    keep_records: bool = False,
) -> MatchResult:
    result = MatchResult()
    for index in range(games):
        opening = openings[(index // 2) % len(openings)] if openings else None
        agent_first = index % 2 == 0
        if agent_first:
            record = play_game(agent, opponent, opening)
            agent_player = PLAYER_ONE
        else:
            record = play_game(opponent, agent, opening)
            agent_player = PLAYER_TWO
        if record.winner == DRAW:
            result.draws += 1
        elif record.winner == agent_player:
            result.wins += 1
        else:
            result.losses += 1
        if keep_records:
            result.records.append(record)
    return result


def all_openings(depth: int) -> list[list[int]]:
    sequences: list[list[int]] = [[]]
    for _ in range(depth):
        sequences = [[*s, c] for s in sequences for c in range(7)]
    return sequences
