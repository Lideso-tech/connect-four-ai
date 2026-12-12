import os
import time

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
pygame = pytest.importorskip("pygame")

from connect_four.gui.app import App, GuiConfig
from connect_four.gui.profile import GameSummary, Profile


@pytest.fixture
def app(tmp_path):
    config = GuiConfig(
        p1="human", p2="random", chat_mode="template", profile_path=tmp_path / "p.json"
    )
    application = App(config, headless=True)
    yield application
    pygame.quit()


def test_app_draws_frames(app):
    for _ in range(3):
        app.step([])
    image = app.capture()
    assert image.shape[2] == 3 and image.mean() > 0


def test_human_move_and_undo(app):
    app.human_move(3)
    for _ in range(300):
        app.step([])
        time.sleep(0.02)
        if len(app.game.moves) >= 2 and app.falling is None:
            break
    assert app.game.moves[0] == 3
    app.undo()
    for _ in range(5):
        app.step([])
    assert len(app.game.moves) < 2


def test_toggles_and_speed(app):
    before = app.speed
    app.faster()
    assert app.speed >= before
    app.slower()
    app.toggle_heatmap()
    app.toggle_neurons()
    app.toggle_thoughts()
    app.step([])


def test_profile_achievements(tmp_path):
    profile = Profile()
    summary = GameSummary(
        human_won=True,
        draw=False,
        opponent="minimax",
        level="hard",
        total_moves=13,
        min_eval_for_human=-0.8,
        human_opened_center=True,
    )
    unlocked = {a.key for a in profile.record_game(summary)}
    assert {"first_win", "beat_hard", "comeback", "speedrun"} <= unlocked
    path = tmp_path / "profile.json"
    profile.save(path)
    assert Profile.load(path).wins == 1
