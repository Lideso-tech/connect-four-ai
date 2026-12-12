import json

import numpy as np

from connect_four.agents.base import RandomAgent
from connect_four.agents.minimax import MinimaxAgent
from connect_four.bitboard import BitBoard
from connect_four.evaluation.arena import play_game
from connect_four.game import GameRecord
from connect_four.nn_numpy.model import mlp
from connect_four.training.experiments import grid_points, load_experiment
from connect_four.training.game_filter import filter_games, game_quality, is_tactical_blunder
from connect_four.training.human_finetune import learn_from_human_games
from connect_four.training.human_games import game_samples, load_human_games
from connect_four.training.metrics import MetricsLogger, read_metrics
from connect_four.training.replay import ReplayBuffer


def test_replay_buffer_wraps_around():
    buffer = ReplayBuffer(capacity=3, state_size=2, seed=0)
    for index in range(5):
        state = np.full(2, index, dtype=np.float32)
        buffer.add(state, index % 7, 1.0, state, np.ones(7, dtype=bool), False)
    assert len(buffer) == 3
    batch = buffer.sample(2)
    assert batch.states.shape == (2, 2)
    assert set(buffer.actions.tolist()) == {2, 3, 4}


def test_metrics_logger_roundtrip(tmp_path):
    live = tmp_path / "live.jsonl"
    logger = MetricsLogger(tmp_path / "run" / "metrics.csv", live)
    logger.log(epoch=1, loss=0.5)
    logger.log(epoch=2, loss=0.25, accuracy=0.9)
    rows = read_metrics(tmp_path / "run" / "metrics.csv")
    assert rows[1]["accuracy"] == 0.9
    assert json.loads(live.read_text().splitlines()[0])["run"] == "run"


def test_experiment_grid(tmp_path):
    config = {"name": "x", "trainer": "numpy_mlp", "base": {}, "grid": {"a": [1, 2], "b": [3]}}
    path = tmp_path / "x.json"
    path.write_text(json.dumps(config))
    assert load_experiment(path)["name"] == "x"
    assert grid_points(config["grid"]) == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]


def test_tactical_blunder_detection():
    board = BitBoard.from_moves([3, 0, 3, 0, 3])
    assert is_tactical_blunder(board, 6)
    assert not is_tactical_blunder(board, 3)


def test_filter_drops_illegal_and_blunder_games():
    good = [
        play_game(MinimaxAgent(depth=3, seed=i), MinimaxAgent(depth=3, seed=i + 9))
        for i in range(4)
    ]
    bad = [play_game(RandomAgent(i), RandomAgent(i + 50)) for i in range(4)]
    illegal = GameRecord([0] * 7, "x", "y", 1)
    report = filter_games([*good, *bad, illegal])
    assert illegal in report.dropped
    assert all(g in report.kept for g in good)
    assert game_quality(good[0]).worst_rate <= 0.2


def test_human_games_to_samples_and_finetune(tmp_path):
    games_dir = tmp_path / "human_games"
    for index in range(3):
        record = play_game(MinimaxAgent(depth=2, seed=index), RandomAgent(index))
        record.player_one = "human"
        record.save(games_dir / f"game_{index}.json")
    records = load_human_games(games_dir)
    assert len(records) == 3
    samples = game_samples(records, only_player="human")
    assert samples.inputs.shape[1] == 84 and len(samples.inputs) % 2 == 0
    model_path = tmp_path / "model.npz"
    mlp([84, 16, 7], output_activation="tanh", seed=0).save(model_path)
    report = learn_from_human_games(model_path, games_dir=games_dir, epochs=1, use_filter=False)
    assert report.games_kept == 3 and report.samples > 0 and report.output == model_path


def test_finetune_without_games(tmp_path):
    report = learn_from_human_games(tmp_path / "missing.npz", games_dir=tmp_path / "none")
    assert report.samples == 0 and report.output is None
