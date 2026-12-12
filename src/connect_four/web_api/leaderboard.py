import hashlib
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from connect_four.bitboard import BitBoard
from connect_four.game import DRAW, result_of
from connect_four.net.security import RateLimiter
from connect_four.paths import DATA_DIR

POINTS = {"easy": 1.0, "medium": 3.0, "hard": 10.0, "impossible": 25.0}
OPPONENTS = ("minimax", "alphazero", "torch_cnn")
NAME_PATTERN = re.compile(r"^[A-Za-z0-9 _\-äöüÄÖÜß]{2,24}$")
DEFAULT_DATABASE = DATA_DIR / "leaderboard.sqlite3"


class Rejected(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Submission:
    name: str
    moves: list[int]
    opponent: str
    level: str
    human_player: int


@dataclass(frozen=True)
class Verdict:
    winner: int
    points: float
    digest: str


def opponent_wins_next(board: BitBoard) -> set[int]:
    opponent_view = board.copy()
    opponent_view.current ^= opponent_view.mask
    return {c for c in board.legal_moves() if opponent_view.is_winning_move(c)}


def check_ai_move(board: BitBoard, column: int, submission: Submission) -> None:
    if submission.opponent != "minimax":
        return
    if submission.level == "easy":
        return
    wins = board.winning_moves()
    if wins and column not in wins:
        raise Rejected("the AI never misses an immediate win at this level")
    if submission.level in ("hard", "impossible") and not wins:
        blocks = opponent_wins_next(board)
        if blocks and column not in blocks and len(blocks) == 1:
            raise Rejected("the AI always blocks a single immediate threat at this level")


def verify_submission(submission: Submission) -> Verdict:
    if not NAME_PATTERN.fullmatch(submission.name.strip()):
        raise Rejected("names need 2-24 letters, digits, spaces, '-' or '_'")
    if submission.level not in POINTS:
        raise Rejected("unknown level")
    if submission.opponent not in OPPONENTS:
        raise Rejected("unknown opponent")
    if submission.human_player not in (1, 2):
        raise Rejected("human_player must be 1 or 2")
    if not 7 <= len(submission.moves) <= 42:
        raise Rejected("a finished game has between 7 and 42 moves")
    board = BitBoard()
    for index, column in enumerate(submission.moves):
        if isinstance(column, bool) or not isinstance(column, int) or not 0 <= column <= 6:
            raise Rejected("moves must be columns 0-6")
        if board.is_terminal():
            raise Rejected("moves continue after the game ended")
        if not board.can_play(column):
            raise Rejected(f"move {index + 1} is illegal")
        if board.player_to_move != submission.human_player:
            check_ai_move(board, column, submission)
        board.play(column)
    winner = result_of(board)
    if winner is None:
        raise Rejected("the game is not finished")
    if winner == DRAW:
        points = POINTS[submission.level] / 2
    elif winner == submission.human_player:
        points = POINTS[submission.level]
    else:
        points = 0.0
    raw = f"{submission.opponent}|{submission.level}|{submission.human_player}|{submission.moves}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return Verdict(winner, points, digest)


class LeaderboardStore:
    def __init__(self, path: Path = DEFAULT_DATABASE) -> None:
        self.path = path
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.connection = sqlite3.connect(str(path), check_same_thread=False)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS games ("
            "digest TEXT PRIMARY KEY, name TEXT NOT NULL, opponent TEXT NOT NULL, "
            "level TEXT NOT NULL, winner INTEGER NOT NULL, points REAL NOT NULL, "
            "moves TEXT NOT NULL, created REAL NOT NULL)"
        )
        self.connection.commit()

    def add(self, submission: Submission, verdict: Verdict) -> None:
        with self.lock:
            try:
                self.connection.execute(
                    "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        verdict.digest,
                        submission.name.strip(),
                        submission.opponent,
                        submission.level,
                        verdict.winner,
                        verdict.points,
                        "".join(str(m) for m in submission.moves),
                        time.time(),
                    ),
                )
                self.connection.commit()
            except sqlite3.IntegrityError as error:
                raise Rejected("this exact game was already submitted") from error

    def top(self, limit: int = 10) -> list[dict]:
        with self.lock:
            rows = self.connection.execute(
                "SELECT name, SUM(points), COUNT(*) FROM games GROUP BY name "
                "ORDER BY SUM(points) DESC, COUNT(*) ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"name": n, "points": round(p, 1), "games": g} for n, p, g in rows]


def create_app(database: Path = DEFAULT_DATABASE, allowed_origins: list[str] | None = None):
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field

    class GameIn(BaseModel):
        name: str = Field(min_length=2, max_length=24)
        moves: list[int] = Field(min_length=7, max_length=42)
        opponent: str = Field(max_length=20)
        level: str = Field(max_length=12)
        human_player: int = Field(ge=1, le=2)

    store = LeaderboardStore(database)
    limiter = RateLimiter(rate=0.2, capacity=5)
    app = FastAPI(title="connect-four-ai leaderboard")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins or ["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.state.store = store

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        length = request.headers.get("content-length")
        if length is not None and length.isdigit() and int(length) > 4096:
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "request too large"}, status_code=413)
        return await call_next(request)

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True}

    @app.get("/api/leaderboard")
    def leaderboard() -> list[dict]:
        return store.top()

    @app.post("/api/games")
    def submit(game: GameIn, request: Request) -> dict:
        address = request.client.host if request.client else "unknown"
        if not limiter.allow(address):
            raise HTTPException(status_code=429, detail="too many submissions, slow down")
        submission = Submission(game.name, game.moves, game.opponent, game.level, game.human_player)
        try:
            verdict = verify_submission(submission)
            store.add(submission, verdict)
        except Rejected as error:
            raise HTTPException(status_code=422, detail=error.reason) from error
        return {"ok": True, "points": verdict.points, "winner": verdict.winner}

    return app
