import asyncio
import json

import pytest

from connect_four.agents.base import RandomAgent
from connect_four.net.client import connect, play_bot_games
from connect_four.net.protocol import (
    MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    ProtocolError,
    decode,
    encode,
    validate,
)
from connect_four.net.security import ConnectionLimiter, RateLimiter, TokenBucket, sanitize_text
from connect_four.net.server import GameServer, ServerSettings


def line(message) -> bytes:
    return (json.dumps(message) + "\n").encode()


@pytest.mark.parametrize(
    "raw",
    [
        b"not json\n",
        b"[1, 2, 3]\n",
        b'{"type": "launch_missiles"}\n',
        b'{"type": "move", "game_id": "g1", "column": 9}\n',
        b'{"type": "move", "game_id": "g1", "column": true}\n',
        b'{"type": "move", "game_id": "g1", "column": "3"}\n',
        b'{"type": "move", "game_id": "g1"}\n',
        b'{"type": "move", "game_id": "g1", "column": 3, "admin": true}\n',
        b'{"type": "ping", "nonce": NaN}\n',
        b'{"type": "hello", "name": "<script>", "role": "player", "version": 1}\n',
        b'{"type": "hello", "name": "bob", "role": "root", "version": 1}\n',
        b"\xff\xfe\n",
        b"\n",
    ],
)
def test_decode_rejects_malformed_messages(raw):
    with pytest.raises(ProtocolError):
        decode(raw)


def test_decode_rejects_oversized_messages():
    with pytest.raises(ProtocolError) as error:
        decode(b"{" + b" " * MAX_MESSAGE_BYTES + b"}\n")
    assert error.value.code == "too_large"


def test_game_payload_is_checked():
    good = {"type": "game", "model_version": 0, "moves": [3], "visits": [[0, 0, 0, 5, 0, 0, 0]]}
    assert validate(good)["moves"] == [3]
    with pytest.raises(ProtocolError):
        validate({**good, "visits": [[1, 2, 3]]})
    with pytest.raises(ProtocolError):
        validate({**good, "moves": [3, 3]})
    with pytest.raises(ProtocolError):
        validate({**good, "visits": [[0, 0, 0, 500, 0, 0, 0]]})


def test_encode_refuses_huge_outgoing_messages():
    with pytest.raises(ProtocolError):
        encode({"type": "chat", "text": "x" * MAX_MESSAGE_BYTES})


def test_token_bucket_and_limiters():
    bucket = TokenBucket(rate=1.0, capacity=2.0)
    bucket.updated = 0.0
    bucket.tokens = 2.0
    assert bucket.allow(now=0.0)
    assert bucket.allow(now=0.0)
    assert not bucket.allow(now=0.0)
    assert bucket.allow(now=1.5)
    limiter = RateLimiter(rate=0.0, capacity=1.0)
    assert limiter.allow("a", now=0.0)
    assert not limiter.allow("a", now=0.0)
    assert limiter.allow("b", now=0.0)
    connections = ConnectionLimiter(per_address=1)
    assert connections.acquire("x")
    assert not connections.acquire("x")
    connections.release("x")
    assert connections.acquire("x")


def test_sanitize_text_strips_control_characters():
    assert sanitize_text("hi\x00\x1b[31m there") == "hi[31m there"
    assert len(sanitize_text("a" * 500)) == 200


def run(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, timeout=30))


async def started_server(**settings) -> GameServer:
    server = GameServer(ServerSettings(port=0, **settings))
    await server.start()
    return server


async def raw_client(server: GameServer):
    reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
    return reader, writer


async def send_and_read(writer, reader, data: bytes) -> dict:
    writer.write(data)
    await writer.drain()
    return json.loads(await reader.readline())


def test_handshake_must_start_with_hello():
    async def scenario():
        server = await started_server()
        reader, writer = await raw_client(server)
        reply = await send_and_read(writer, reader, line({"type": "queue"}))
        writer.close()
        await server.stop()
        return reply

    reply = run(scenario())
    assert reply["type"] == "error" and reply["code"] == "handshake"


def test_wrong_protocol_version_is_rejected():
    async def scenario():
        server = await started_server()
        reader, writer = await raw_client(server)
        hello = {"type": "hello", "name": "old", "role": "player", "version": PROTOCOL_VERSION + 1}
        reply = await send_and_read(writer, reader, line(hello))
        writer.close()
        await server.stop()
        return reply

    assert run(scenario())["code"] == "version"


def test_hello_timeout():
    async def scenario():
        server = await started_server(hello_timeout=0.2)
        reader, writer = await raw_client(server)
        reply = json.loads(await reader.readline())
        writer.close()
        await server.stop()
        return reply

    assert run(scenario())["code"] == "timeout"


def test_oversized_line_disconnects():
    async def scenario():
        server = await started_server()
        reader, writer = await raw_client(server)
        writer.write(b"a" * (MAX_MESSAGE_BYTES * 3) + b"\n")
        await writer.drain()
        reply = json.loads(await reader.readline())
        rest = await reader.read()
        writer.close()
        await server.stop()
        return reply, rest

    reply, rest = run(scenario())
    assert reply["code"] == "too_large"
    assert rest == b""


def test_garbage_after_handshake_gets_kicked():
    async def scenario():
        server = await started_server(max_violations=3)
        connection = await connect("127.0.0.1", server.port, "spammer")
        codes = []
        for _ in range(3):
            connection.writer.write(b"{broken\n")
        await connection.writer.drain()
        while True:
            message = await connection.receive(timeout=5)
            codes.append(message["code"])
            if message["code"] == "kicked":
                break
        await connection.close()
        await server.stop()
        return codes

    codes = run(scenario())
    assert codes.count("bad_json") == 3 and codes[-1] == "kicked"


def test_rate_limit():
    async def scenario():
        server = await started_server(message_rate=0.0, message_burst=2.0, max_violations=100)
        connection = await connect("127.0.0.1", server.port, "fast")
        for nonce in range(4):
            await connection.send({"type": "ping", "nonce": nonce})
        replies = [await connection.receive(timeout=5) for _ in range(4)]
        await connection.close()
        await server.stop()
        return replies

    replies = run(scenario())
    assert [r["type"] for r in replies[:2]] == ["pong", "pong"]
    assert replies[2]["code"] == "rate_limited"


def test_lan_game_is_server_authoritative():
    async def scenario():
        server = await started_server()
        alice = await connect("127.0.0.1", server.port, "alice")
        bob = await connect("127.0.0.1", server.port, "bob")
        await alice.send({"type": "queue"})
        await bob.send({"type": "queue"})

        async def until(connection, kind, **fields):
            while True:
                message = await connection.receive(timeout=5)
                if message["type"] == kind and all(message.get(k) == v for k, v in fields.items()):
                    return message

        start = await until(alice, "start")
        first, second = (alice, bob) if start["you"] == 1 else (bob, alice)
        game_id = start["game_id"]
        await second.send({"type": "move", "game_id": game_id, "column": 0})
        not_your_turn = await until(second, "error")
        await second.send({"type": "move", "game_id": "g999", "column": 0})
        wrong_game = await until(second, "error")
        for column in (3, 0, 3, 0, 3, 0):
            mover = first if column == 3 else second
            await mover.send({"type": "move", "game_id": game_id, "column": column})
            await until(first, "moved", column=column)
            await until(second, "moved", column=column)
        await first.send({"type": "chat", "text": "gg "})
        chat = await until(second, "chat")
        await first.send({"type": "move", "game_id": game_id, "column": 3})
        end = await until(second, "end")
        rating = await until(second, "rating")
        for connection in (alice, bob):
            await connection.close()
        await server.stop()
        return not_your_turn, wrong_game, chat, end, rating

    not_your_turn, wrong_game, chat, end, rating = run(scenario())
    assert not_your_turn["code"] == "not_your_turn"
    assert wrong_game["code"] == "no_game"
    assert chat["text"] == "gg"
    assert end["winner"] == 1 and end["moves"] == [3, 0, 3, 0, 3, 0, 3]
    assert rating["elo"] < 1000


def test_full_column_is_rejected():
    async def scenario():
        server = await started_server()
        one = await connect("127.0.0.1", server.port, "one")
        two = await connect("127.0.0.1", server.port, "two")
        await one.send({"type": "queue"})
        await two.send({"type": "queue"})
        start = None
        while start is None:
            message = await one.receive(timeout=5)
            if message["type"] == "start":
                start = message
        players = {start["you"]: one, 3 - start["you"]: two}
        game_id = start["game_id"]
        for index in range(6):
            await players[1 + index % 2].send({"type": "move", "game_id": game_id, "column": 0})
            await asyncio.sleep(0.02)
        await players[1].send({"type": "move", "game_id": game_id, "column": 0})
        error = None
        while error is None:
            message = await players[1].receive(timeout=5)
            if message["type"] == "error":
                error = message
        await one.close()
        await two.close()
        await server.stop()
        return error

    assert run(scenario())["code"] == "illegal_move"


def test_spectators_cannot_play():
    async def scenario():
        server = await started_server()
        watcher = await connect("127.0.0.1", server.port, "watcher", role="spectator")
        await watcher.send({"type": "queue"})
        reply = await watcher.receive(timeout=5)
        await watcher.close()
        await server.stop()
        return reply

    assert run(scenario())["code"] == "forbidden"


def test_arena_bot_plays_house_bot():
    async def scenario():
        server = GameServer(
            ServerSettings(port=0, mode="arena", house_bot_after=0.1), RandomAgent(1)
        )
        await server.start()
        results = await play_bot_games(
            "127.0.0.1", server.port, RandomAgent(2), "visitor", games=2, verbose=False
        )
        await server.stop()
        return results, server

    results, server = run(scenario())
    assert len(results) == 2
    assert all(r["type"] == "end" for r in results)
    assert "visitor" in server.elo.ratings
