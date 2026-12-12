import numpy as np
import pytest

torch = pytest.importorskip("torch")

from connect_four.agents.alphazero import AlphaZeroAgent, NetworkEvaluator
from connect_four.agents.mcts import MCTS, visits_to_policy
from connect_four.agents.neural import NeuralLevel
from connect_four.agents.torch_agents import TorchNetworkAgent
from connect_four.bitboard import BitBoard
from connect_four.nn_torch.models import (
    CNNNet,
    MLPNet,
    PolicyValueNet,
    get_device,
    load_model,
    save_model,
)
from connect_four.training.alphazero import AlphaZeroConfig, train_alphazero
from connect_four.training.dqn import DQNConfig
from connect_four.training.dqn_torch import train_torch_dqn
from connect_four.training.labels import build_labels
from connect_four.training.supervised_torch import (
    TorchSupervisedConfig,
    train_torch_net,
)


def test_shapes() -> None:
    x = torch.zeros(3, 2, 6, 7)
    assert MLPNet()(x).shape == (3, 7)
    assert CNNNet()(x).shape == (3, 7)
    logits, value = PolicyValueNet(channels=8, blocks=1)(x)
    assert logits.shape == (3, 7)
    assert value.shape == (3,)


def test_device_is_cpu_or_cuda() -> None:
    assert get_device().type in ("cpu", "cuda")


def test_save_load_weights_only(tmp_path) -> None:
    model = CNNNet(channels=8, layers=1)
    path = tmp_path / "cnn.pt"
    save_model(model, path, "cnn", {"channels": 8, "layers": 1}, kind="column_values")
    loaded, info = load_model(path, torch.device("cpu"))
    assert info["kind"] == "column_values"
    x = torch.rand(2, 2, 6, 7)
    model.eval()
    assert torch.allclose(model(x), loaded(x))


def test_supervised_torch_tiny(tmp_path) -> None:
    labels = build_labels(20, min_moves=16, max_moves=24, solver_nodes=10_000, fallback_depth=2)
    for architecture in ("mlp", "cnn"):
        config = TorchSupervisedConfig(
            architecture=architecture, epochs=2, batch_size=8, channels=8, conv_layers=1
        )
        path = tmp_path / f"{architecture}.pt"
        result = train_torch_net(config, labels, output=path, run_dir=tmp_path, verbose=False)
        assert result["epoch"] == 2
        agent = TorchNetworkAgent.load(path, f"torch_{architecture}")
        assert agent.select_move(BitBoard()) in range(7)


def test_torch_dqn_tiny(tmp_path) -> None:
    config = DQNConfig(episodes=20, hidden=[16], warmup_transitions=40, eval_every=20, eval_games=2)
    result = train_torch_dqn(config, "mlp", tmp_path / "dqn.pt", tmp_path / "run", verbose=False)
    assert result["episode"] == 20


def test_mcts_finds_immediate_win() -> None:
    def uniform(board: BitBoard) -> tuple[np.ndarray, float]:
        return np.full(7, 1 / 7), 0.0

    board = BitBoard.from_string("010101")
    counts = MCTS(uniform).run(board, 200)
    assert int(np.argmax(counts)) == 0
    assert visits_to_policy(counts, 0.0)[0] == 1.0


def test_alphazero_tiny_training(tmp_path) -> None:
    config = AlphaZeroConfig(
        generations=1,
        games_per_generation=2,
        simulations=8,
        channels=8,
        blocks=1,
        epochs_per_generation=1,
        eval_games=2,
        eval_simulations=4,
    )
    lineage = train_alphazero(
        config, tmp_path / "az", tmp_path / "alphazero.pt", tmp_path / "run", verbose=False
    )
    assert [e["generation"] for e in lineage] == [0, 1]
    agent = AlphaZeroAgent.from_file(tmp_path / "alphazero.pt", NeuralLevel(simulations=8))
    assert agent.select_move(BitBoard()) in range(7)
    assert set(agent.evaluate_columns(BitBoard())) == set(range(7))
    assert isinstance(NetworkEvaluator(agent.evaluator.model)(BitBoard())[1], float)
