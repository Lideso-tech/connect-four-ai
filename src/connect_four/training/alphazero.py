from __future__ import annotations

import copy
import json
import shutil
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from connect_four.agents.alphazero import LINEAGE_DIR, AlphaZeroAgent, NetworkEvaluator
from connect_four.agents.mcts import MCTS, visits_to_policy
from connect_four.agents.minimax import MinimaxAgent
from connect_four.agents.neural import NeuralLevel
from connect_four.bitboard import BitBoard
from connect_four.encoding import encode_planes
from connect_four.evaluation.arena import all_openings, play_match
from connect_four.evaluation.elo import performance_rating
from connect_four.game import GameRecord
from connect_four.nn_torch.models import PolicyValueNet, get_device, load_model, save_model
from connect_four.paths import MODELS_DIR, RUNS_DIR
from connect_four.training.metrics import MetricsLogger

LIVE_LOG = RUNS_DIR / "live.jsonl"


@dataclass
class AlphaZeroConfig:
    generations: int = 6
    games_per_generation: int = 30
    simulations: int = 50
    channels: int = 64
    blocks: int = 4
    batch_size: int = 128
    epochs_per_generation: int = 4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    window_generations: int = 4
    temperature_moves: int = 8
    c_puct: float = 1.5
    dirichlet_alpha: float = 1.0
    dirichlet_epsilon: float = 0.25
    eval_games: int = 14
    eval_simulations: int = 32
    seed: int = 0
    device: str | None = None


@dataclass
class Sample:
    planes: np.ndarray
    policy: np.ndarray
    value: float


def self_play_game(
    model: nn.Module, config: AlphaZeroConfig, rng: np.random.Generator
) -> tuple[list[Sample], GameRecord]:
    evaluator = NetworkEvaluator(model)
    mcts = MCTS(
        evaluator,
        c_puct=config.c_puct,
        dirichlet_alpha=config.dirichlet_alpha,
        dirichlet_epsilon=config.dirichlet_epsilon,
        rng=rng,
    )
    board = BitBoard()
    history: list[tuple[np.ndarray, np.ndarray, int]] = []
    while not board.is_terminal():
        counts = mcts.run(board, config.simulations, noise=True)
        temperature = 1.0 if board.move_count < config.temperature_moves else 0.0
        policy_target = visits_to_policy(counts, 1.0)
        history.append((encode_planes(board), policy_target, board.player_to_move))
        play_policy = visits_to_policy(counts, temperature)
        column = int(rng.choice(7, p=play_policy / play_policy.sum()))
        board.play(column)
    winner = board.winner()
    samples = []
    for planes, policy, player in history:
        value = 0.0 if winner is None else (1.0 if winner == player else -1.0)
        samples.append(Sample(planes, policy, value))
        samples.append(Sample(planes[..., ::-1].copy(), policy[::-1].copy(), value))
    record = GameRecord(board.moves[:], "alphazero", "alphazero", winner or 0)
    return samples, record


def samples_from_record(record: dict) -> list[Sample]:
    board = BitBoard()
    moves = [int(m) for m in record["moves"]]
    policies = record.get("policies") or [None] * len(moves)
    history = []
    for column, policy in zip(moves, policies, strict=True):
        target = np.zeros(7, dtype=np.float32)
        if policy is None:
            target[column] = 1.0
        else:
            target[:] = np.asarray(policy, dtype=np.float32)
        history.append((encode_planes(board), target, board.player_to_move))
        board.play(column)
    winner = board.winner()
    samples = []
    for planes, policy, player in history:
        value = 0.0 if winner is None else (1.0 if winner == player else -1.0)
        samples.append(Sample(planes, policy, value))
        samples.append(Sample(planes[..., ::-1].copy(), policy[::-1].copy(), value))
    return samples


def train_on_samples(
    model: nn.Module,
    samples: list[Sample],
    config: AlphaZeroConfig,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    planes = torch.from_numpy(np.stack([s.planes for s in samples])).to(device)
    policies = torch.from_numpy(np.stack([s.policy for s in samples])).to(device)
    values = torch.tensor([s.value for s in samples], dtype=torch.float32, device=device)
    model.train()
    policy_losses = []
    value_losses = []
    for _ in range(config.epochs_per_generation):
        order = torch.randperm(len(samples), device=device)
        for start in range(0, len(samples), config.batch_size):
            batch = order[start : start + config.batch_size]
            if len(batch) < 2:
                continue
            logits, predicted = model(planes[batch])
            policy_loss = -(policies[batch] * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
            value_loss = torch.nn.functional.mse_loss(predicted, values[batch])
            loss = policy_loss + value_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())
    model.eval()
    return float(np.mean(policy_losses)), float(np.mean(value_losses))


def model_kwargs(config: AlphaZeroConfig) -> dict[str, int]:
    return {"channels": config.channels, "blocks": config.blocks}


def save_generation(
    model: nn.Module, config: AlphaZeroConfig, generation: int, output_dir: Path
) -> Path:
    path = output_dir / f"gen_{generation:03d}.pt"
    kwargs = {"channels": model.stem[0].out_channels, "blocks": len(model.blocks)}
    save_model(model, path, "policy_value", kwargs, generation=generation)
    return path


def eval_agent(model: nn.Module, simulations: int, name: str, seed: int) -> AlphaZeroAgent:
    level = NeuralLevel(temperature=0.0, tactics=False, simulations=simulations)
    return AlphaZeroAgent(copy.deepcopy(model).eval(), level, seed, name)


def train_alphazero(
    config: AlphaZeroConfig | None = None,
    output_dir: Path = LINEAGE_DIR,
    final_model: Path = MODELS_DIR / "alphazero.pt",
    run_dir: Path = RUNS_DIR / "alphazero",
    resume: bool = False,
    extra_games: list[dict] | None = None,
    verbose: bool = True,
) -> list[dict]:
    config = config or AlphaZeroConfig()
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    device = get_device(config.device)
    output_dir.mkdir(parents=True, exist_ok=True)
    lineage_path = output_dir / "lineage.json"
    lineage: list[dict] = []
    if resume and lineage_path.exists():
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        model, _ = load_model(output_dir / lineage[-1]["file"], device)
    else:
        model = PolicyValueNet(**model_kwargs(config)).to(device).eval()
        path = save_generation(model, config, 0, output_dir)
        lineage = [
            {
                "generation": 0,
                "parent": None,
                "file": path.name,
                "elo": 1000.0,
                "games": 0,
                "samples": 0,
                "score_vs_parent": None,
                "score_vs_minimax": None,
            }
        ]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    window: deque[list[Sample]] = deque(maxlen=config.window_generations)
    if extra_games:
        window.append([s for g in extra_games for s in samples_from_record(g)])
    logger = MetricsLogger(run_dir / "metrics.csv", LIVE_LOG)
    minimax = MinimaxAgent(depth=2, noise=5, seed=config.seed)
    start_generation = lineage[-1]["generation"] + 1
    for generation in range(start_generation, start_generation + config.generations):
        started = time.perf_counter()
        parent = copy.deepcopy(model).eval()
        new_samples: list[Sample] = []
        for _ in range(config.games_per_generation):
            samples, _ = self_play_game(model, config, rng)
            new_samples.extend(samples)
        window.append(new_samples)
        all_samples = [s for chunk in window for s in chunk]
        policy_loss, value_loss = train_on_samples(model, all_samples, config, optimizer, device)
        challenger = eval_agent(model, config.eval_simulations, f"gen{generation}", generation)
        previous = eval_agent(parent, config.eval_simulations, f"gen{generation - 1}", generation)
        openings = all_openings(1)
        versus_parent = play_match(challenger, previous, config.eval_games, openings)
        versus_minimax = play_match(challenger, minimax, config.eval_games, openings)
        parent_elo = lineage[-1]["elo"]
        elo = performance_rating(parent_elo, versus_parent.score, versus_parent.games)
        path = save_generation(model, config, generation, output_dir)
        entry = {
            "generation": generation,
            "parent": generation - 1,
            "file": path.name,
            "elo": round(elo, 1),
            "games": config.games_per_generation,
            "samples": len(new_samples),
            "score_vs_parent": versus_parent.score,
            "score_vs_minimax": versus_minimax.score,
            "policy_loss": round(policy_loss, 4),
            "value_loss": round(value_loss, 4),
            "seconds": round(time.perf_counter() - started, 1),
        }
        lineage.append(entry)
        lineage_path.write_text(json.dumps(lineage, indent=2), encoding="utf-8")
        logger.log(**{k: v for k, v in entry.items() if k not in ("file", "parent")})
        if verbose:
            print(
                f"gen {generation:3d} policy {policy_loss:.3f} value {value_loss:.3f} "
                f"vs parent {versus_parent.score:.2f} vs minimax2 {versus_minimax.score:.2f} "
                f"elo {elo:.0f} ({entry['seconds']}s)"
            )
    final_model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(output_dir / lineage[-1]["file"], final_model)
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    return lineage
