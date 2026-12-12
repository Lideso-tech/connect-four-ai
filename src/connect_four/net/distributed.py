from __future__ import annotations

import asyncio
import base64
import hashlib
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from connect_four.agents.mcts import MCTS, visits_to_policy
from connect_four.bitboard import BitBoard
from connect_four.game import GameRecord, result_of
from connect_four.net.client import Connection, connect
from connect_four.net.protocol import ProtocolError, error_message
from connect_four.net.server import Client, GameServer, ServerSettings
from connect_four.nn_torch.models import PolicyValueNet, get_device, load_model, save_model
from connect_four.paths import MODELS_DIR, RUNS_DIR
from connect_four.training.alphazero import (
    LIVE_LOG,
    AlphaZeroConfig,
    Sample,
    samples_from_record,
    train_on_samples,
)
from connect_four.training.metrics import MetricsLogger

CHUNK_BYTES = 2700
MAX_DOWNLOADS_PER_VERSION = 3
MAX_SIMULATIONS = 100


@dataclass
class DistributedSettings:
    games_per_update: int = 20
    simulations: int = 40
    window_updates: int = 4
    output_dir: Path = MODELS_DIR / "distributed"
    run_dir: Path = RUNS_DIR / "distributed"
    initial_model: Path | None = None
    max_version_lag: int = 1
    training: AlphaZeroConfig = field(default_factory=AlphaZeroConfig)


@dataclass
class ModelPackage:
    version: int
    data: bytes
    sha256: str

    @property
    def chunks(self) -> int:
        return (len(self.data) + CHUNK_BYTES - 1) // CHUNK_BYTES

    def chunk(self, index: int) -> str:
        start = index * CHUNK_BYTES
        return base64.b64encode(self.data[start : start + CHUNK_BYTES]).decode("ascii")


def check_selfplay_game(moves: list[int], visits: list[list[int]]) -> None:
    try:
        final = BitBoard.from_moves(moves)
    except ValueError as error:
        raise ProtocolError("illegal_game", "the game contains illegal moves") from error
    result = result_of(final)
    if result is None:
        raise ProtocolError("unfinished_game", "the game is not finished")
    if not GameRecord(list(moves), "worker", "worker", result).verify():
        raise ProtocolError("illegal_game", "the game contains illegal moves")
    board = BitBoard()
    for column, row in zip(moves, visits, strict=True):
        if row[column] <= 0:
            raise ProtocolError("bad_visits", "the played column has no visits")
        if any(count > 0 and not board.can_play(c) for c, count in enumerate(row)):
            raise ProtocolError("bad_visits", "visits on a full column")
        board.play(column)


def game_samples(moves: list[int], visits: list[list[int]]) -> list[Sample]:
    policies = []
    for row in visits:
        counts = np.asarray(row, dtype=np.float32)
        policies.append((counts / counts.sum()).tolist())
    return samples_from_record({"moves": moves, "policies": policies})


class SelfPlayServer(GameServer):
    def __init__(
        self,
        settings: ServerSettings | None = None,
        distributed: DistributedSettings | None = None,
    ) -> None:
        settings = settings or ServerSettings(mode="selfplay")
        settings.mode = "selfplay"
        super().__init__(settings)
        self.distributed = distributed or DistributedSettings()
        self.device = get_device(self.distributed.training.device)
        config = self.distributed.training
        if self.distributed.initial_model and self.distributed.initial_model.exists():
            self.model, _ = load_model(self.distributed.initial_model, self.device)
        else:
            self.model = PolicyValueNet(channels=config.channels, blocks=config.blocks)
            self.model.to(self.device).eval()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        self.version = 0
        self.package = self.build_package()
        self.pending: list[Sample] = []
        self.pending_games = 0
        self.window: deque[list[Sample]] = deque(maxlen=self.distributed.window_updates)
        self.downloads: dict[tuple[int, int], int] = {}
        self.games_received = 0
        self.games_rejected = 0
        self.training_task: asyncio.Task | None = None
        self.logger = MetricsLogger(self.distributed.run_dir / "metrics.csv", LIVE_LOG)

    def model_kwargs(self) -> dict[str, int]:
        return {"channels": self.model.stem[0].out_channels, "blocks": len(self.model.blocks)}

    def build_package(self) -> ModelPackage:
        directory = self.distributed.output_dir
        path = directory / "latest.pt"
        save_model(self.model, path, "policy_value", self.model_kwargs(), version=self.version)
        data = path.read_bytes()
        return ModelPackage(self.version, data, hashlib.sha256(data).hexdigest())

    async def dispatch(self, client: Client, message: dict) -> None:
        kind = message["type"]
        if kind not in ("task", "game"):
            await super().dispatch(client, message)
            return
        if client.role != "worker":
            await self.violation(client, "forbidden", "only workers can do self-play tasks")
            return
        if kind == "task":
            await self.send_task(client, message["have_version"])
        else:
            await self.receive_game(client, message)

    async def send_task(self, client: Client, have_version: int) -> None:
        package = self.package
        send_model = have_version != package.version
        if send_model:
            key = (client.client_id, package.version)
            self.downloads[key] = self.downloads.get(key, 0) + 1
            if self.downloads[key] > MAX_DOWNLOADS_PER_VERSION:
                await self.violation(client, "download_limit", "model already downloaded")
                return
        await client.send(
            {
                "type": "task",
                "model_version": package.version,
                "simulations": min(self.distributed.simulations, MAX_SIMULATIONS),
                "send_model": send_model,
                "size": len(package.data),
                "chunks": package.chunks,
                "sha256": package.sha256,
            }
        )
        if send_model:
            for index in range(package.chunks):
                await client.send(
                    {"type": "model_chunk", "index": index, "data": package.chunk(index)}
                )

    async def receive_game(self, client: Client, message: dict) -> None:
        if self.version - message["model_version"] > self.distributed.max_version_lag:
            self.games_rejected += 1
            await client.send(error_message("stale_model", "download the newest model first"))
            return
        try:
            check_selfplay_game(message["moves"], message["visits"])
        except ProtocolError as error:
            self.games_rejected += 1
            await self.violation(client, error.code, error.message)
            return
        self.games_received += 1
        self.pending.extend(game_samples(message["moves"], message["visits"]))
        self.pending_games += 1
        await client.send(
            {
                "type": "ack",
                "accepted": True,
                "games_collected": self.pending_games,
                "model_version": self.version,
            }
        )
        if self.pending_games >= self.distributed.games_per_update and self.training_task is None:
            self.training_task = asyncio.create_task(self.update_model())

    async def update_model(self) -> None:
        try:
            self.window.append(self.pending)
            games = self.pending_games
            self.pending = []
            self.pending_games = 0
            samples = [s for chunk in self.window for s in chunk]
            started = time.perf_counter()
            policy_loss, value_loss = await asyncio.to_thread(
                train_on_samples,
                self.model,
                samples,
                self.distributed.training,
                self.optimizer,
                self.device,
            )
            self.version += 1
            self.package = await asyncio.to_thread(self.build_package)
            save_model(
                self.model,
                self.distributed.output_dir / f"version_{self.version:03d}.pt",
                "policy_value",
                self.model_kwargs(),
                version=self.version,
            )
            self.logger.log(
                version=self.version,
                games=games,
                samples=len(samples),
                policy_loss=round(policy_loss, 4),
                value_loss=round(value_loss, 4),
                workers=sum(1 for c in self.clients.values() if c.role == "worker"),
                rejected=self.games_rejected,
                seconds=round(time.perf_counter() - started, 2),
            )
            print(
                f"model version {self.version}: {games} games, policy {policy_loss:.3f} "
                f"value {value_loss:.3f}"
            )
        finally:
            self.training_task = None


def worker_game(model: torch.nn.Module, simulations: int, rng: np.random.Generator):
    from connect_four.agents.alphazero import NetworkEvaluator

    mcts = MCTS(NetworkEvaluator(model), rng=rng)
    board = BitBoard()
    visits: list[list[int]] = []
    while not board.is_terminal():
        counts = mcts.run(board, simulations, noise=True)
        row = [int(min(MAX_SIMULATIONS, round(c))) for c in counts]
        if sum(row) == 0:
            row = [1 if board.can_play(c) else 0 for c in range(7)]
        temperature = 1.0 if board.move_count < 8 else 0.0
        policy = visits_to_policy(np.asarray(row, dtype=np.float32), temperature)
        column = int(rng.choice(7, p=policy / policy.sum()))
        if row[column] == 0:
            row[column] = 1
        visits.append(row)
        board.play(column)
    return board.moves[:], visits


async def download_model(connection: Connection, task: dict, folder: Path) -> Path:
    parts: list[bytes] = []
    for expected in range(int(task["chunks"])):
        message = await connection.receive(timeout=60)
        if message.get("type") != "model_chunk" or message.get("index") != expected:
            raise ConnectionError("unexpected message while downloading the model")
        parts.append(base64.b64decode(message["data"], validate=True))
    data = b"".join(parts)
    if len(data) != task["size"] or hashlib.sha256(data).hexdigest() != task["sha256"]:
        raise ConnectionError("model download is corrupted")
    path = folder / f"model_{task['model_version']}.pt"
    path.write_bytes(data)
    return path


async def run_worker(
    host: str, port: int, name: str = "worker", games: int = 10, seed: int = 0, verbose: bool = True
) -> int:
    connection = await connect(host, port, name, role="worker")
    rng = np.random.default_rng(seed)
    device = torch.device("cpu")
    model = None
    version = -1
    sent = 0
    try:
        with tempfile.TemporaryDirectory() as folder:
            while sent < games:
                await connection.send({"type": "task", "have_version": version})
                task = await connection.receive(timeout=60)
                if task.get("type") != "task":
                    raise ConnectionError(f"expected a task, got {task}")
                if task["send_model"]:
                    path = await download_model(connection, task, Path(folder))
                    model, _ = load_model(path, device)
                    version = int(task["model_version"])
                    if verbose:
                        print(f"downloaded model version {version}")
                assert model is not None
                moves, visits = await asyncio.to_thread(
                    worker_game, model, int(task["simulations"]), rng
                )
                await connection.send(
                    {"type": "game", "model_version": version, "moves": moves, "visits": visits}
                )
                reply = await connection.receive(timeout=60)
                if reply.get("type") == "ack":
                    sent += 1
                    if verbose:
                        print(f"game {sent}/{games} accepted ({len(moves)} moves)")
                elif verbose:
                    print(f"server: {reply.get('message')}")
    finally:
        await connection.close()
    return sent


def run_selfplay_server(settings: ServerSettings, distributed: DistributedSettings) -> None:
    server = SelfPlayServer(settings, distributed)
    print(f"self-play trainer listening on {settings.host}:{settings.port}")
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        print("trainer stopped")
