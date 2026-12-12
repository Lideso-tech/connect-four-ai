import asyncio

import pytest

pytest.importorskip("torch")

from connect_four.net.distributed import (
    DistributedSettings,
    SelfPlayServer,
    check_selfplay_game,
    game_samples,
    run_worker,
)
from connect_four.net.protocol import ProtocolError
from connect_four.net.server import ServerSettings
from connect_four.training.alphazero import AlphaZeroConfig

WIN = [3, 0, 3, 0, 3, 0, 3]
VISITS = [[0, 0, 0, 1, 0, 0, 0] if m == 3 else [1, 0, 0, 0, 0, 0, 0] for m in WIN]


def test_valid_game_produces_mirrored_samples():
    check_selfplay_game(WIN, VISITS)
    samples = game_samples(WIN, VISITS)
    assert len(samples) == 2 * len(WIN)
    assert samples[0].value == 1.0 and samples[1].policy[3] == 1.0


@pytest.mark.parametrize(
    ("moves", "visits"),
    [
        (WIN[:-1], VISITS[:-1]),
        ([*WIN, 1], [*VISITS, [0, 1, 0, 0, 0, 0, 0]]),
        (WIN, [[0, 0, 0, 0, 0, 0, 1], *VISITS[1:]]),
        ([0] * 7, [[1, 0, 0, 0, 0, 0, 0]] * 7),
    ],
)
def test_bad_games_are_rejected(moves, visits):
    with pytest.raises(ProtocolError):
        check_selfplay_game(moves, visits)


def test_worker_and_trainer_end_to_end(tmp_path):
    async def scenario():
        settings = DistributedSettings(
            games_per_update=2,
            simulations=4,
            output_dir=tmp_path,
            run_dir=tmp_path / "run",
            training=AlphaZeroConfig(channels=8, blocks=1, epochs_per_generation=1),
        )
        server = SelfPlayServer(ServerSettings(port=0), settings)
        await server.start()
        sent = await run_worker("127.0.0.1", server.port, "w", games=3, verbose=False)
        for _ in range(50):
            if server.training_task is None:
                break
            await asyncio.sleep(0.1)
        await server.stop()
        return sent, server

    sent, server = asyncio.run(asyncio.wait_for(scenario(), 120))
    assert sent == 3
    assert server.games_received == 3
    assert server.version >= 1
    assert (tmp_path / "version_001.pt").exists()


def test_players_cannot_request_tasks(tmp_path):
    from connect_four.net.client import connect

    async def scenario():
        settings = DistributedSettings(
            output_dir=tmp_path,
            run_dir=tmp_path / "run",
            training=AlphaZeroConfig(channels=8, blocks=1),
        )
        server = SelfPlayServer(ServerSettings(port=0), settings)
        await server.start()
        player = await connect("127.0.0.1", server.port, "sneaky", role="player")
        await player.send({"type": "task", "have_version": -1})
        reply = await player.receive(timeout=5)
        await player.close()
        await server.stop()
        return reply

    assert asyncio.run(scenario())["code"] == "forbidden"
