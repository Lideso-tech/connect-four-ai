import json

import pytest

from connect_four.agents.base import RandomAgent
from connect_four.agents.minimax import MinimaxAgent
from connect_four.evaluation.arena import all_openings, play_game, play_match
from connect_four.evaluation.elo import EloTable, expected_score, performance_rating, update
from connect_four.evaluation.lineage import format_lineage
from connect_four.evaluation.openings import analyze_openings, format_openings
from connect_four.evaluation.solver_accuracy import measure_accuracy, solved_positions
from connect_four.evaluation.tournament import run_tournament
from connect_four.game import GameRecord


def test_elo_math():
    assert expected_score(1000, 1000) == pytest.approx(0.5)
    a, b = update(1000, 1000, 1.0)
    assert a > 1000 > b and a + b == pytest.approx(2000)
    assert performance_rating(1000, 0.5, 10) == pytest.approx(1000)
    assert performance_rating(1000, 1.0, 10) > 1000


def test_elo_table_roundtrip(tmp_path):
    table = EloTable()
    table.record("a", "b", 1.0)
    table.snapshot("one")
    path = tmp_path / "elo.json"
    table.save(path)
    loaded = EloTable.load(path)
    assert loaded.rating("a") == table.rating("a")
    assert loaded.leaderboard()[0][0] == "a"
    assert "a" in loaded.format()


def test_arena_games_are_valid():
    record = play_game(RandomAgent(1), RandomAgent(2), opening=[3, 3])
    assert record.moves[:2] == [3, 3]
    assert record.verify()
    result = play_match(MinimaxAgent(depth=3), RandomAgent(0), games=4)
    assert result.games == 4 and result.score > 0.5
    assert len(all_openings(2)) == 49


def test_tournament_standings(tmp_path):
    agents = [RandomAgent(1), MinimaxAgent(depth=2, name="mm2")]
    agents[0].name = "rnd"
    result = run_tournament(agents, games_per_pair=4)
    assert result.standings["mm2"].score > result.standings["rnd"].score
    assert "mm2" in result.table()
    result.save(tmp_path)
    assert len(json.loads((tmp_path / "games.json").read_text())) == 4
    with pytest.raises(ValueError):
        run_tournament([RandomAgent(1), RandomAgent(2)])


def test_openings_statistics():
    records = [
        GameRecord([3, 3, 3, 3, 3, 3], "a", "b", None),
        GameRecord([3, 2, 0, 0], "a", "b", None),
        GameRecord([0, 1], "a", "b", None),
    ]
    records[0].winner = 1
    records[1].winner = 2
    records[2].winner = 0
    stats = analyze_openings(records, depth=1)
    by_sequence = {s.sequence: s for s in stats}
    assert by_sequence["3"].games == 2
    assert "3" in format_openings(stats)


def test_lineage_format():
    lineage = [
        {"generation": 0, "parent": None, "elo": 1000.0},
        {"generation": 1, "parent": 0, "elo": 1100.0, "score_vs_parent": 0.6},
    ]
    assert "gen   1" in format_lineage(lineage)


def test_solver_accuracy_of_minimax():
    dataset = solved_positions(4, seed=5, min_moves=26, max_moves=30, node_limit=50_000)
    report = measure_accuracy(MinimaxAgent(depth=4), dataset=dataset)
    assert report.positions + report.skipped == len(dataset)
    assert 0 <= report.perfect <= report.positions


def test_render_board_and_gif(tmp_path):
    pytest.importorskip("PIL")
    from connect_four.bitboard import BitBoard
    from connect_four.evaluation.render import draw_board, game_frames, save_gif, side_by_side

    image = draw_board(BitBoard.from_moves([3, 3]), "title", "sub")
    assert image.width > 100
    frames = game_frames([3, 3, 2], "demo")
    assert len(frames) == 4
    path = save_gif([side_by_side([f, f]) for f in frames], tmp_path / "demo.gif")
    assert path.exists() and path.stat().st_size > 0


def test_training_plot(tmp_path):
    pytest.importorskip("matplotlib")
    from connect_four.evaluation.plots import plot_training
    from connect_four.training.metrics import MetricsLogger

    logger = MetricsLogger(tmp_path / "run" / "metrics.csv")
    for epoch in range(3):
        logger.log(epoch=epoch, loss=1.0 / (epoch + 1))
    output = plot_training(tmp_path / "run" / "metrics.csv", tmp_path / "plot.png", "test")
    assert output.exists()
