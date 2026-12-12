from __future__ import annotations

import asyncio
import contextlib
import itertools
import time
from dataclasses import dataclass, field

from connect_four.agents.base import Agent
from connect_four.bitboard import BitBoard
from connect_four.evaluation.elo import EloTable
from connect_four.game import result_of
from connect_four.net.protocol import (
    MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    ProtocolError,
    decode,
    encode,
    error_message,
)
from connect_four.net.security import ConnectionLimiter, TokenBucket, sanitize_text


@dataclass
class ServerSettings:
    host: str = "127.0.0.1"
    port: int = 4004
    mode: str = "lan"
    hello_timeout: float = 5.0
    idle_timeout: float = 300.0
    human_move_timeout: float = 120.0
    bot_move_timeout: float = 10.0
    house_bot_after: float = 3.0
    message_rate: float = 10.0
    message_burst: float = 20.0
    max_violations: int = 5
    per_address: int = 8


@dataclass
class Client:
    client_id: int
    name: str
    role: str
    address: str
    writer: asyncio.StreamWriter | None
    bucket: TokenBucket
    violations: int = 0
    game: Match | None = None
    player: int = 0
    queued_at: float = 0.0
    alive: bool = True
    outbox: list[dict] = field(default_factory=list)

    async def send(self, message: dict) -> None:
        if self.writer is None:
            self.outbox.append(message)
            return
        if self.writer.is_closing():
            self.alive = False
            return
        try:
            self.writer.write(encode(message))
            await self.writer.drain()
        except (ConnectionError, RuntimeError):
            self.alive = False


@dataclass
class HouseBot:
    agent: Agent
    name: str


@dataclass
class Match:
    game_id: str
    players: dict[int, Client | HouseBot]
    board: BitBoard = field(default_factory=BitBoard)
    deadline: float = 0.0
    finished: bool = False


class GameServer:
    def __init__(
        self, settings: ServerSettings | None = None, house_agent: Agent | None = None
    ) -> None:
        self.settings = settings or ServerSettings()
        self.connections = ConnectionLimiter(per_address=self.settings.per_address)
        self.clients: dict[int, Client] = {}
        self.queue: list[Client] = []
        self.matches: dict[str, Match] = {}
        self.ids = itertools.count(1)
        self.game_ids = itertools.count(1)
        self.elo = EloTable()
        self.house_agent = house_agent
        self.server: asyncio.base_events.Server | None = None
        self.results: list[tuple[str, str, int | None]] = []
        self.ticker: asyncio.Task | None = None

    async def start(self) -> None:
        self.server = await asyncio.start_server(
            self.handle_connection,
            self.settings.host,
            self.settings.port,
            limit=MAX_MESSAGE_BYTES,
        )
        self.ticker = asyncio.create_task(self.tick_loop())

    @property
    def port(self) -> int:
        assert self.server is not None
        return self.server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self.ticker:
            self.ticker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.ticker
        if self.server:
            self.server.close()
        for client in list(self.clients.values()):
            if client.writer is not None:
                client.writer.close()
        if self.server:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.server.wait_closed(), 5)

    async def serve_forever(self) -> None:
        await self.start()
        assert self.server is not None
        async with self.server:
            await self.server.serve_forever()

    async def read_message(self, reader: asyncio.StreamReader, timeout: float) -> dict:
        try:
            line = await asyncio.wait_for(reader.readline(), timeout)
        except (asyncio.LimitOverrunError, ValueError) as error:
            raise ProtocolError("too_large", "message exceeds the size limit") from error
        if not line:
            raise ConnectionResetError
        return decode(line)

    async def handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        peer = writer.get_extra_info("peername")
        address = str(peer[0]) if peer else "unknown"
        if not self.connections.acquire(address):
            writer.write(encode(error_message("too_many_connections", "connection limit reached")))
            writer.close()
            return
        client: Client | None = None
        try:
            hello = await self.read_message(reader, self.settings.hello_timeout)
            if hello["type"] != "hello":
                raise ProtocolError("handshake", "first message must be hello")
            if hello["version"] != PROTOCOL_VERSION:
                raise ProtocolError("version", "unsupported protocol version")
            client = Client(
                next(self.ids),
                sanitize_text(hello["name"], 24),
                hello["role"],
                address,
                writer,
                TokenBucket(self.settings.message_rate, self.settings.message_burst),
            )
            self.clients[client.client_id] = client
            await client.send(
                {"type": "welcome", "client_id": client.client_id, "mode": self.settings.mode}
            )
            await self.client_loop(client, reader)
        except ProtocolError as error:
            await self.safe_send(writer, error_message(error.code, error.message))
        except TimeoutError:
            await self.safe_send(writer, error_message("timeout", "connection timed out"))
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            if client is not None:
                await self.disconnect(client)
            self.connections.release(address)
            writer.close()

    async def safe_send(self, writer: asyncio.StreamWriter, message: dict) -> None:
        with contextlib.suppress(ConnectionError, RuntimeError):
            writer.write(encode(message))
            await writer.drain()

    async def client_loop(self, client: Client, reader: asyncio.StreamReader) -> None:
        while client.alive:
            try:
                message = await self.read_message(reader, self.settings.idle_timeout)
            except ProtocolError as error:
                if error.code == "too_large":
                    raise
                await self.violation(client, error.code, error.message)
                continue
            if not client.bucket.allow():
                await self.violation(client, "rate_limited", "slow down")
                continue
            await self.dispatch(client, message)

    async def violation(self, client: Client, code: str, text: str) -> None:
        client.violations += 1
        await client.send(error_message(code, text))
        if client.violations >= self.settings.max_violations:
            await client.send(error_message("kicked", "too many protocol violations"))
            client.alive = False

    async def dispatch(self, client: Client, message: dict) -> None:
        kind = message["type"]
        if kind == "ping":
            await client.send({"type": "pong", "nonce": message.get("nonce", 0)})
        elif kind == "queue":
            await self.enqueue(client)
        elif kind == "move":
            await self.handle_move(client, message["game_id"], message["column"])
        elif kind == "chat":
            await self.handle_chat(client, message["text"])
        elif kind == "resign":
            match = client.game
            if match and match.game_id == message["game_id"] and not match.finished:
                await self.finish(match, 3 - client.player, reason="resign")
        else:
            await self.violation(client, "unsupported", f"{kind} is not supported by this server")

    async def enqueue(self, client: Client) -> None:
        if client.game is not None and not client.game.finished:
            await client.send(error_message("busy", "already in a game"))
            return
        if client.role == "spectator":
            await client.send(error_message("forbidden", "spectators cannot play"))
            return
        if client not in self.queue:
            client.queued_at = time.monotonic()
            self.queue.append(client)
        await client.send({"type": "waiting", "players_waiting": len(self.queue)})
        await self.pair()

    async def pair(self) -> None:
        while len(self.queue) >= 2:
            first = self.queue.pop(0)
            second = self.queue.pop(0)
            await self.start_match(first, second)

    async def start_match(self, first: Client | HouseBot, second: Client | HouseBot) -> None:
        game_id = f"g{next(self.game_ids)}"
        match = Match(game_id, {1: first, 2: second})
        self.matches[game_id] = match
        for player, participant in match.players.items():
            if isinstance(participant, Client):
                participant.game = match
                participant.player = player
                opponent = match.players[3 - player]
                await participant.send(
                    {
                        "type": "start",
                        "game_id": game_id,
                        "you": player,
                        "opponent": opponent.name,
                    }
                )
        await self.next_turn(match)

    def move_timeout(self, participant: Client) -> float:
        if participant.role == "bot":
            return self.settings.bot_move_timeout
        return self.settings.human_move_timeout

    async def next_turn(self, match: Match) -> None:
        if match.finished:
            return
        participant = match.players[match.board.player_to_move]
        if isinstance(participant, HouseBot):
            column = await asyncio.to_thread(participant.agent.select_move, match.board.copy())
            await self.apply_move(match, column)
            return
        match.deadline = time.monotonic() + self.move_timeout(participant)
        await participant.send(
            {
                "type": "your_turn",
                "game_id": match.game_id,
                "moves": match.board.moves[:],
                "deadline_seconds": self.move_timeout(participant),
            }
        )

    async def handle_move(self, client: Client, game_id: str, column: int) -> None:
        match = client.game
        if match is None or match.game_id != game_id or match.finished:
            await self.violation(client, "no_game", "you are not in this game")
            return
        if match.board.player_to_move != client.player:
            await self.violation(client, "not_your_turn", "wait for your turn")
            return
        if not match.board.can_play(column):
            await self.violation(client, "illegal_move", "column is full")
            return
        await self.apply_move(match, column)

    async def apply_move(self, match: Match, column: int) -> None:
        player = match.board.player_to_move
        match.board.play(column)
        for participant in match.players.values():
            if isinstance(participant, Client):
                await participant.send(
                    {"type": "moved", "game_id": match.game_id, "column": column, "player": player}
                )
        result = result_of(match.board)
        if result is not None:
            await self.finish(match, result, reason="board")
        else:
            await self.next_turn(match)

    async def finish(self, match: Match, winner: int | None, reason: str) -> None:
        if match.finished:
            return
        match.finished = True
        one, two = match.players[1], match.players[2]
        score = 0.5 if winner == 0 else (1.0 if winner == 1 else 0.0)
        self.elo.record(one.name, two.name, score)
        self.results.append((one.name, two.name, winner))
        for participant in match.players.values():
            if isinstance(participant, Client):
                await participant.send(
                    {
                        "type": "end",
                        "game_id": match.game_id,
                        "winner": winner,
                        "reason": reason,
                        "moves": match.board.moves[:],
                    }
                )
                await participant.send(
                    {
                        "type": "rating",
                        "name": participant.name,
                        "elo": round(self.elo.rating(participant.name), 1),
                    }
                )
                participant.game = None
        self.matches.pop(match.game_id, None)

    async def handle_chat(self, client: Client, text: str) -> None:
        clean = sanitize_text(text)
        if not clean:
            return
        match = client.game
        if match is None:
            await client.send(error_message("no_game", "chat is only available in a game"))
            return
        for participant in match.players.values():
            if isinstance(participant, Client) and participant is not client:
                await participant.send({"type": "chat", "from": client.name, "text": clean})

    async def disconnect(self, client: Client) -> None:
        client.alive = False
        self.clients.pop(client.client_id, None)
        if client in self.queue:
            self.queue.remove(client)
        match = client.game
        if match is not None and not match.finished:
            await self.finish(match, 3 - client.player, reason="disconnect")

    async def tick(self) -> None:
        now = time.monotonic()
        for match in list(self.matches.values()):
            participant = match.players[match.board.player_to_move]
            if isinstance(participant, Client) and match.deadline and now > match.deadline:
                await participant.send(error_message("timeout", "move timeout, you forfeit"))
                await self.finish(match, 3 - match.board.player_to_move, reason="timeout")
        if self.settings.mode == "arena" and self.house_agent is not None:
            for client in list(self.queue):
                if now - client.queued_at >= self.settings.house_bot_after:
                    self.queue.remove(client)
                    house = HouseBot(self.house_agent, f"house-{self.house_agent.name}")
                    pair = (client, house) if len(self.results) % 2 == 0 else (house, client)
                    await self.start_match(*pair)

    async def tick_loop(self) -> None:
        while True:
            await asyncio.sleep(0.2)
            await self.tick()


def run_server(settings: ServerSettings, house_agent: Agent | None = None) -> None:
    server = GameServer(settings, house_agent)
    print(f"{settings.mode} server listening on {settings.host}:{settings.port}")
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        print("server stopped")
