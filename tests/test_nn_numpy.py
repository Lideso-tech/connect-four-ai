import numpy as np
import pytest

from connect_four.agents.numpy_agents import NumpyNetworkAgent
from connect_four.bitboard import BitBoard
from connect_four.nn_numpy.activations import softmax
from connect_four.nn_numpy.gradcheck import gradient_check
from connect_four.nn_numpy.losses import huber, mse, softmax_cross_entropy
from connect_four.nn_numpy.model import Sequential, mlp
from connect_four.nn_numpy.optimizers import SGD, Adam
from connect_four.nn_numpy.xor import train_xor, xor_predictions
from connect_four.training.dqn import DQNConfig, train_numpy_dqn
from connect_four.training.labels import build_labels, to_arrays
from connect_four.training.supervised_numpy import SupervisedConfig, train_numpy_mlp


def test_xor_is_learned() -> None:
    model, history = train_xor(epochs=1500)
    predictions = xor_predictions(model)
    assert history[-1] < 0.05
    assert np.array_equal(predictions > 0.5, np.array([False, True, True, False]))


@pytest.mark.parametrize("activation", ["relu", "tanh"])
def test_gradient_check_mse(activation: str) -> None:
    rng = np.random.default_rng(0)
    model = mlp([5, 6, 3], hidden_activation=activation, output_activation="tanh", seed=1)
    x = rng.standard_normal((4, 5))
    y = rng.standard_normal((4, 3))
    assert gradient_check(model, x, y, mse) < 1e-5


def test_gradient_check_cross_entropy_and_huber() -> None:
    rng = np.random.default_rng(1)
    model = mlp([4, 5, 3], hidden_activation="tanh", seed=2)
    x = rng.standard_normal((6, 4))
    target = softmax(rng.standard_normal((6, 3)))
    assert gradient_check(model, x, target, softmax_cross_entropy) < 1e-5
    assert gradient_check(model, x, target * 3, huber) < 1e-5


def test_optimizers_reduce_loss() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((32, 3))
    y = x @ np.array([[1.0], [-2.0], [0.5]])
    for optimizer in (SGD(0.05, momentum=0.9), Adam(0.05)):
        model = mlp([3, 1], seed=0)
        first = mse(model.predict(x), y)[0]
        for _ in range(200):
            loss, grad = mse(model.forward(x), y)
            model.backward(grad)
            optimizer.step(model.parameters(), model.gradients())
        assert loss < first * 0.05


def test_save_and_load_without_pickle(tmp_path) -> None:
    model = mlp([84, 16, 7], output_activation="tanh", seed=3)
    path = tmp_path / "model.npz"
    model.save(path, {"kind": "column_values"})
    loaded, metadata = Sequential.load(path)
    x = np.random.default_rng(0).standard_normal((2, 84))
    assert np.allclose(model.predict(x), loaded.predict(x))
    assert metadata["kind"] == "column_values"
    with np.load(path, allow_pickle=False) as data:
        assert all(data[key].dtype != object for key in data.files)


def test_supervised_training_tiny(tmp_path) -> None:
    labels = build_labels(30, min_moves=14, max_moves=24, solver_nodes=20_000, fallback_depth=2)
    arrays = to_arrays(labels)
    assert arrays.planes.shape == (60, 2, 6, 7)
    config = SupervisedConfig(hidden=[32], epochs=3, batch_size=16)
    result = train_numpy_mlp(
        config, labels=labels, output=tmp_path / "m.npz", run_dir=tmp_path / "run", verbose=False
    )
    assert result["epoch"] == 3
    agent = NumpyNetworkAgent.load(tmp_path / "m.npz", "numpy_mlp")
    assert agent.select_move(BitBoard()) in range(7)
    assert (tmp_path / "run" / "metrics.csv").exists()


def test_dqn_training_tiny(tmp_path) -> None:
    config = DQNConfig(
        episodes=40,
        hidden=[32],
        warmup_transitions=50,
        eval_every=40,
        eval_games=2,
        target_sync_steps=10,
    )
    result = train_numpy_dqn(config, tmp_path / "dqn.npz", tmp_path / "run", verbose=False)
    assert result["episode"] == 40
    agent = NumpyNetworkAgent.load(tmp_path / "dqn.npz", "numpy_dqn")
    assert agent.select_move(BitBoard.from_string("33")) in range(7)
