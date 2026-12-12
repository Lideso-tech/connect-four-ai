import numpy as np
import pytest

from connect_four.agents.minimax import MinimaxAgent
from connect_four.bitboard import BitBoard
from connect_four.explain.activations import agent_activations, normalize, strongest_channels
from connect_four.explain.evalbar import PositionEvaluator, player_one_share
from connect_four.explain.saliency import (
    agent_evaluator,
    grid_board,
    heatmap_text,
    occlusion_saliency,
)
from connect_four.explain.thoughts import column_thoughts, describe_thoughts


def test_thoughts_find_the_winning_column():
    board = BitBoard.from_moves([3, 0, 3, 0, 3, 0])
    thoughts = column_thoughts(None, board)
    assert max(thoughts, key=lambda c: thoughts[c]) == 3
    assert "favourite column 3" in describe_thoughts(thoughts)


def test_thoughts_use_agent_values():
    board = BitBoard.from_moves([3, 3])
    thoughts = column_thoughts(MinimaxAgent(depth=2), board)
    assert set(thoughts) == set(board.legal_moves())


def test_thoughts_empty_for_finished_game():
    assert column_thoughts(None, BitBoard.from_moves([3, 0, 3, 0, 3, 0, 3])) == {}


def test_eval_bar_share():
    board = BitBoard.from_moves([3, 0, 3, 0, 3, 0])
    evaluation = PositionEvaluator(depth=2).evaluate(board)
    assert evaluation.value > 0.9
    assert player_one_share(board, evaluation.value) > 0.9
    assert player_one_share(BitBoard.from_moves([3]), 1.0) == 0.0


def test_occlusion_saliency_shape_and_range():
    board = BitBoard.from_moves([3, 3, 2, 4, 1])
    heat = occlusion_saliency(board, agent_evaluator(MinimaxAgent(depth=2)))
    assert heat.shape == (6, 7)
    assert heat.min() >= 0 and heat.max() <= 1.0 + 1e-9
    assert len(heatmap_text(heat).splitlines()) == 6


def test_grid_board_roundtrip():
    board = BitBoard.from_moves([3, 3, 2])
    rebuilt = grid_board(board.to_grid(), board.player_to_move)
    assert rebuilt.to_grid() == board.to_grid()


def test_activation_helpers():
    assert agent_activations(MinimaxAgent(depth=1), BitBoard()) == []
    values = normalize(np.array([1.0, 3.0]))
    assert values.min() == 0 and values.max() == 1


def test_torch_feature_maps_and_gradients():
    torch = pytest.importorskip("torch")
    from connect_four.agents.alphazero import AlphaZeroAgent
    from connect_four.agents.neural import NeuralLevel
    from connect_four.explain.saliency import gradient_saliency
    from connect_four.nn_torch.models import PolicyValueNet

    torch.manual_seed(0)
    model = PolicyValueNet(channels=8, blocks=1)
    agent = AlphaZeroAgent(model, NeuralLevel(simulations=4), seed=0)
    layers = agent_activations(agent, BitBoard.from_moves([3]))
    assert layers and layers[0].is_spatial
    assert len(strongest_channels(layers[0], 3)) == 3
    heat = gradient_saliency(model, BitBoard.from_moves([3, 2]))
    assert heat.shape == (6, 7) and heat.max() <= 1.0
