import io

import pytest

from connect_four.cli import build_parser, main


def test_parser_knows_every_command():
    parser = build_parser()
    commands = parser._subparsers._group_actions[0].choices
    expected = {
        "play",
        "watch",
        "gui",
        "chat",
        "solve",
        "explain",
        "benchmark",
        "train",
        "experiment",
        "poisoning",
        "tournament",
        "elo",
        "openings",
        "lineage",
        "timelapse",
        "plots",
        "export-onnx",
        "serve",
        "connect",
        "bot",
        "worker",
        "dashboard",
        "leaderboard",
        "vision",
    }
    assert expected <= set(commands)


def test_solve_endgame(capsys):
    assert main(["solve", "3030303"]) == 1
    assert main(["solve", "33333322222244", "--time-limit", "10"]) == 0
    output = capsys.readouterr().out
    assert "column 5: score" in output and "win" in output


def test_watch_two_ais(capsys):
    assert (
        main(
            [
                "watch",
                "--p1",
                "random",
                "--p2",
                "minimax",
                "--level",
                "easy",
                "--delay",
                "0",
                "--no-color",
                "--seed",
                "1",
                "--no-thoughts",
            ]
        )
        == 0
    )
    assert "wins" in capsys.readouterr().out.lower()


def test_play_with_scripted_human(monkeypatch, capsys, tmp_path):
    script = "\n".join(["hallo", "3", "3", "3", "3", "3", "3", *["q"] * 20]) + "\n"
    monkeypatch.setattr("sys.stdin", io.StringIO(script))
    code = main(
        [
            "play",
            "--p2",
            "random",
            "--seed",
            "0",
            "--no-color",
            "--no-save",
            "--chat-mode",
            "template",
        ]
    )
    assert code == 0


def test_chat_command(monkeypatch, capsys):
    lines = iter(["hallo", "du bist schlecht", "quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert main(["chat", "--chat-mode", "template", "--seed", "1"]) == 0
    assert capsys.readouterr().out.count("AI") >= 3


def test_explain_command(capsys):
    assert main(["explain", "3342", "--agent", "minimax", "--level", "easy", "--no-color"]) == 0
    output = capsys.readouterr().out
    assert "eval bar" in output and "saliency" in output


def test_tournament_command(capsys, tmp_path):
    assert (
        main(
            [
                "tournament",
                "--agents",
                "random,minimax:easy",
                "--games",
                "2",
                "--save",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert (tmp_path / "standings.csv").exists()


def test_vision_demo(monkeypatch, capsys):
    answers = iter(["9", "3", "q"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert main(["vision", "--demo", "--agent", "minimax", "--level", "easy", "--seed", "0"]) == 0
    output = capsys.readouterr().out
    assert "AI plays column" in output and "not possible" in output


def test_unknown_agent_fails():
    with pytest.raises(SystemExit):
        main(["play", "--p2", "skynet"])
