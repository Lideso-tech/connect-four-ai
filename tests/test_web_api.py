import pytest

from connect_four.web_api.dashboard import read_new_lines
from connect_four.web_api.leaderboard import (
    LeaderboardStore,
    Rejected,
    Submission,
    verify_submission,
)

WIN = [3, 0, 3, 0, 3, 0, 3]


def submission(**changes) -> Submission:
    values = {
        "name": "Ada",
        "moves": WIN,
        "opponent": "minimax",
        "level": "easy",
        "human_player": 1,
    }
    values.update(changes)
    return Submission(**values)


def test_valid_win_scores_points():
    verdict = verify_submission(submission())
    assert verdict.winner == 1 and verdict.points == 1.0


def test_loss_scores_nothing():
    assert verify_submission(submission(human_player=2)).points == 0.0


@pytest.mark.parametrize(
    "changes",
    [
        {"moves": [3, 3, 3, 3, 3, 3, 3]},
        {"moves": [3, 0, 3, 0, 3, 0]},
        {"moves": [*WIN, 1]},
        {"moves": [3, 0, 3, 0, 3, 0, 9]},
        {"name": "x"},
        {"name": "<img src=x>"},
        {"level": "godlike"},
        {"opponent": "stockfish"},
        {"human_player": 3},
    ],
)
def test_invalid_submissions_are_rejected(changes):
    with pytest.raises(Rejected):
        verify_submission(submission(**changes))


def test_ai_that_ignores_its_own_win_is_detected():
    moves = [0, 3, 0, 3, 1, 3, 6, 4, 1, 4, 1, 4, 5, 2]
    fake = submission(moves=moves, level="medium", human_player=1)
    with pytest.raises(Rejected, match="win"):
        verify_submission(fake)


def test_ai_that_does_not_block_on_hard_is_detected():
    with pytest.raises(Rejected, match="block"):
        verify_submission(submission(level="hard"))


def test_store_rejects_duplicates_and_ranks(tmp_path):
    store = LeaderboardStore(tmp_path / "board.sqlite3")
    first = submission()
    store.add(first, verify_submission(first))
    with pytest.raises(Rejected):
        store.add(first, verify_submission(first))
    other = submission(name="Bob", level="medium", moves=[0, 1, 0, 1, 0, 1, 0])
    store.add(other, verify_submission(other))
    assert [row["name"] for row in store.top()] == ["Bob", "Ada"]


def test_api_end_to_end(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from connect_four.web_api.leaderboard import create_app

    client = TestClient(create_app(tmp_path / "api.sqlite3"))
    body = {"name": "Ada", "moves": WIN, "opponent": "minimax", "level": "easy", "human_player": 1}
    assert client.post("/api/games", json=body).json()["points"] == 1.0
    assert client.post("/api/games", json=body).status_code == 422
    assert client.post("/api/games", json={**body, "moves": "3030303"}).status_code == 422
    huge = client.post(
        "/api/games",
        content=b"{" + b" " * 5000 + b"}",
        headers={"content-type": "application/json"},
    )
    assert huge.status_code == 413
    assert client.get("/api/leaderboard").json()[0]["name"] == "Ada"


def test_api_rate_limit(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from connect_four.web_api.leaderboard import create_app

    client = TestClient(create_app(tmp_path / "rate.sqlite3"))
    codes = []
    for index in range(8):
        body = {
            "name": f"Spam {index}",
            "moves": [index % 7, *WIN] if index % 7 not in (0, 3) else WIN,
            "opponent": "minimax",
            "level": "easy",
            "human_player": 1,
        }
        codes.append(client.post("/api/games", json=body).status_code)
    assert 429 in codes


def test_dashboard_reads_only_complete_lines(tmp_path):
    log = tmp_path / "live.jsonl"
    log.write_text('{"run": "a", "loss": 1}\n{"run": "a", "lo', encoding="utf-8")
    rows, offset = read_new_lines(log, 0)
    assert rows == [{"run": "a", "loss": 1}]
    with log.open("a", encoding="utf-8") as handle:
        handle.write('ss": 0.5}\nnot json\n')
    rows, _ = read_new_lines(log, offset)
    assert rows == [{"run": "a", "loss": 0.5}]


def test_dashboard_websocket_sends_history(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from connect_four.web_api.dashboard import create_dashboard_app

    log = tmp_path / "live.jsonl"
    log.write_text('{"run": "dqn", "episode": 1, "loss": 0.3}\n', encoding="utf-8")
    client = TestClient(create_dashboard_app(log))
    assert "Live training" in client.get("/").text
    with client.websocket_connect("/ws") as socket:
        message = socket.receive_json()
    assert message["type"] == "history" and message["rows"][0]["run"] == "dqn"
