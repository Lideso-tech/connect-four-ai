import asyncio
import json
from pathlib import Path

from connect_four.paths import RUNS_DIR

LIVE_LOG = RUNS_DIR / "live.jsonl"
PAGE = Path(__file__).with_name("dashboard.html")
HISTORY_LINES = 2000


def read_new_lines(path: Path, offset: int) -> tuple[list[dict], int]:
    if not path.exists():
        return [], 0
    size = path.stat().st_size
    if size < offset:
        offset = 0
    rows = []
    with path.open("rb") as handle:
        handle.seek(offset)
        for raw in handle:
            if not raw.endswith(b"\n"):
                break
            offset += len(raw)
            try:
                row = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows, offset


def create_dashboard_app(live_log: Path = LIVE_LOG, poll_seconds: float = 1.0):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse

    app = FastAPI(title="connect-four-ai training dashboard")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE.read_text(encoding="utf-8")

    @app.get("/api/history")
    def history() -> list[dict]:
        rows, _ = read_new_lines(live_log, 0)
        return rows[-HISTORY_LINES:]

    @app.websocket("/ws")
    async def stream(socket: WebSocket) -> None:
        await socket.accept()
        rows, offset = read_new_lines(live_log, 0)
        try:
            await socket.send_json({"type": "history", "rows": rows[-HISTORY_LINES:]})
            while True:
                await asyncio.sleep(poll_seconds)
                rows, offset = read_new_lines(live_log, offset)
                if rows:
                    await socket.send_json({"type": "rows", "rows": rows})
        except (WebSocketDisconnect, RuntimeError):
            return

    return app
