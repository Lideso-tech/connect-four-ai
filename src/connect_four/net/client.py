from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import dataclass, field

from connect_four.agents.base import Agent
from connect_four.bitboard import BitBoard
from connect_four.net.protocol import MAX_MESSAGE_BYTES, PROTOCOL_VERSION, encode


@dataclass
class Connection:
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    client_id: int = 0
    log: list[dict] = field(default_factory=list)

    async def send(self, message: dict) -> None:
        self.writer.write(encode(message))
        await self.writer.drain()

    async def receive(self, timeout: float = 30.0) -> dict:
        line = await asyncio.wait_for(self.reader.readline(), timeout)
        if not line:
            raise ConnectionResetError("server closed the connection")
        if len(line) > MAX_MESSAGE_BYTES:
            raise ValueError("server message too large")
        message = json.loads(line.decode("utf-8"))
        if not isinstance(message, dict):
            raise ValueError("server sent a non-object message")
        self.log.append(message)
        return message

    async def close(self) -> None:
        self.writer.close()
        with contextlib.suppress(ConnectionError):
            await self.writer.wait_closed()


async def connect(host: str, port: int, name: str, role: str = "player") -> Connection:
    reader, writer = await asyncio.open_connection(host, port, limit=MAX_MESSAGE_BYTES)
    connection = Connection(reader, writer)
    await connection.send(
        {"type": "hello", "name": name, "role": role, "version": PROTOCOL_VERSION}
    )
    welcome = await connection.receive()
    if welcome.get("type") != "welcome":
        raise ConnectionError(f"handshake failed: {welcome}")
    connection.client_id = int(welcome["client_id"])
    return connection


async def play_bot_games(
    host: str, port: int, agent: Agent, name: str, games: int = 1, verbose: bool = True
) -> list[dict]:
    connection = await connect(host, port, name, role="bot")
    results = []
    try:
        for _ in range(games):
            await connection.send({"type": "queue"})
            while True:
                message = await connection.receive(timeout=300)
                kind = message.get("type")
                if kind == "your_turn":
                    board = BitBoard.from_moves(message["moves"])
                    column = await asyncio.to_thread(agent.select_move, board)
                    await connection.send(
                        {"type": "move", "game_id": message["game_id"], "column": int(column)}
                    )
                elif kind == "end":
                    results.append(message)
                    if verbose:
                        print(f"game {message['game_id']} finished: winner {message['winner']}")
                elif kind == "rating":
                    if verbose:
                        print(f"rating: {message['elo']}")
                    break
                elif kind == "error" and verbose:
                    print(f"server error: {message['code']} {message['message']}")
    finally:
        await connection.close()
    return results


async def play_lan_human(host: str, port: int, name: str) -> None:
    from connect_four.terminal import render

    connection = await connect(host, port, name, role="player")
    await connection.send({"type": "queue"})
    board = BitBoard()
    game_id = ""
    try:
        while True:
            message = await connection.receive(timeout=3600)
            kind = message.get("type")
            if kind == "waiting":
                print("waiting for an opponent...")
            elif kind == "start":
                game_id = message["game_id"]
                board = BitBoard()
                print(f"game {game_id} vs {message['opponent']}, you are player {message['you']}")
            elif kind == "moved":
                board.play(int(message["column"]))
                print(render(board))
            elif kind == "your_turn":
                while True:
                    raw = (await asyncio.to_thread(input, "column 0-6 or text to chat: ")).strip()
                    if raw.isdigit() and board.can_play(int(raw)):
                        await connection.send(
                            {"type": "move", "game_id": game_id, "column": int(raw)}
                        )
                        break
                    if raw:
                        await connection.send({"type": "chat", "text": raw[:200]})
            elif kind == "chat":
                print(f"{message['from']}: {message['text']}")
            elif kind == "end":
                print(f"game over, winner: {message['winner']} ({message['reason']})")
            elif kind == "rating":
                print(f"your rating: {message['elo']}")
                break
            elif kind == "error":
                print(f"server: {message['message']}")
    finally:
        await connection.close()
