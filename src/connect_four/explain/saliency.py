from __future__ import annotations

from collections.abc import Callable

import numpy as np

from connect_four.agents.base import Agent
from connect_four.bitboard import BitBoard
from connect_four.board import COLUMNS, EMPTY, ROWS

Evaluator = Callable[[BitBoard], float]


def grid_board(grid: list[list[int]], player_to_move: int) -> BitBoard:
    board = BitBoard.from_grid(grid)
    own = 0
    for row in range(ROWS):
        for column in range(COLUMNS):
            if grid[row][column] == player_to_move:
                own |= 1 << (column * 7 + (ROWS - 1 - row))
    board.current = own
    return board


def agent_evaluator(agent: Agent) -> Evaluator:
    def evaluate(board: BitBoard) -> float:
        values = agent.evaluate_columns(board)
        if not values:
            return 0.0
        return max(values.values())

    return evaluate


def occlusion_saliency(board: BitBoard, evaluator: Evaluator) -> np.ndarray:
    grid = board.to_grid()
    player = board.player_to_move
    baseline = evaluator(grid_board(grid, player))
    heat = np.zeros((ROWS, COLUMNS), dtype=np.float64)
    for row in range(ROWS):
        for column in range(COLUMNS):
            original = grid[row][column]
            if original == EMPTY:
                below_filled = row == ROWS - 1 or grid[row + 1][column] != EMPTY
                if not below_filled:
                    continue
                grid[row][column] = player
            else:
                grid[row][column] = EMPTY
            heat[row, column] = abs(evaluator(grid_board(grid, player)) - baseline)
            grid[row][column] = original
    peak = heat.max()
    return heat / peak if peak > 0 else heat


def gradient_saliency(model, board: BitBoard, column: int | None = None) -> np.ndarray:
    import torch

    from connect_four.encoding import encode_planes

    device = next(model.parameters()).device
    x = torch.from_numpy(encode_planes(board)[None]).to(device).requires_grad_(True)
    model.eval()
    output = model(x)
    if isinstance(output, tuple):
        logits, value = output
        target = value[0] if column is None else logits[0, column]
    else:
        target = output[0].max() if column is None else output[0, column]
    target.backward()
    assert x.grad is not None
    heat = x.grad[0].abs().sum(dim=0).cpu().numpy()
    peak = heat.max()
    return heat / peak if peak > 0 else heat


def heatmap_text(heat: np.ndarray) -> str:
    shades = " .:-=+*#%@"
    lines = []
    for row in heat:
        lines.append(" ".join(shades[min(9, int(v * 9.999))] for v in row))
    return "\n".join(lines)
