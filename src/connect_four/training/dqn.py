from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from connect_four.agents.base import Agent, RandomAgent
from connect_four.agents.minimax import MinimaxAgent
from connect_four.bitboard import BitBoard
from connect_four.encoding import encode_flat, legal_mask
from connect_four.evaluation.arena import play_match
from connect_four.nn_numpy.losses import mse
from connect_four.nn_numpy.model import Sequential, mlp
from connect_four.nn_numpy.optimizers import Adam, clip_gradients
from connect_four.paths import MODELS_DIR, RUNS_DIR
from connect_four.training.metrics import MetricsLogger
from connect_four.training.replay import ReplayBuffer

LIVE_LOG = RUNS_DIR / "live.jsonl"
MIRROR_INDEX = np.arange(84).reshape(2, 6, 7)[..., ::-1].reshape(84)


@dataclass
class DQNConfig:
    episodes: int = 4000
    hidden: list[int] = field(default_factory=lambda: [256, 128])
    batch_size: int = 64
    buffer_size: int = 50_000
    learning_rate: float = 5e-4
    gamma: float = 0.98
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.6
    target_sync_steps: int = 400
    train_steps_per_episode: int = 4
    warmup_transitions: int = 1000
    self_play_fraction: float = 0.5
    random_opponent_fraction: float = 0.25
    eval_every: int = 500
    eval_games: int = 20
    seed: int = 0


class QLearner(Protocol):
    def q_values(self, states: np.ndarray) -> np.ndarray: ...

    def target_q_values(self, states: np.ndarray) -> np.ndarray: ...

    def train_step(self, states: np.ndarray, actions: np.ndarray, targets: np.ndarray) -> float: ...

    def sync_target(self) -> None: ...

    def save(self, path: Path, metadata: dict[str, Any]) -> None: ...

    def greedy_agent(self, name: str) -> Agent: ...


class NumpyQLearner:
    def __init__(self, hidden: list[int], learning_rate: float, seed: int) -> None:
        self.model = mlp([84, *hidden, 7], output_activation="tanh", seed=seed)
        self.target = self.model.clone()
        self.optimizer = Adam(learning_rate)

    def q_values(self, states: np.ndarray) -> np.ndarray:
        return self.model.predict(states.astype(np.float64))

    def target_q_values(self, states: np.ndarray) -> np.ndarray:
        return self.target.predict(states.astype(np.float64))

    def train_step(self, states: np.ndarray, actions: np.ndarray, targets: np.ndarray) -> float:
        prediction = self.model.forward(states.astype(np.float64))
        full_target = prediction.copy()
        rows = np.arange(len(actions))
        full_target[rows, actions] = targets
        mask = np.zeros_like(prediction, dtype=bool)
        mask[rows, actions] = True
        loss, grad = mse(prediction, full_target, mask)
        self.model.backward(grad)
        gradients = self.model.gradients()
        clip_gradients(gradients, 5.0)
        self.optimizer.step(self.model.parameters(), gradients)
        return loss

    def sync_target(self) -> None:
        self.target.set_weights(self.model.get_weights())

    def save(self, path: Path, metadata: dict[str, Any]) -> None:
        self.model.save(path, metadata)

    def greedy_agent(self, name: str) -> Agent:
        from connect_four.agents.numpy_agents import NumpyNetworkAgent

        return NumpyNetworkAgent(self.model, name)


def epsilon_at(config: DQNConfig, episode: int) -> float:
    decay_episodes = max(1, int(config.episodes * config.epsilon_decay_fraction))
    progress = min(1.0, episode / decay_episodes)
    return config.epsilon_start + progress * (config.epsilon_end - config.epsilon_start)


def epsilon_greedy(learner: QLearner, board: BitBoard, epsilon: float, rng: random.Random) -> int:
    legal = board.legal_moves()
    if rng.random() < epsilon:
        return rng.choice(legal)
    q = learner.q_values(encode_flat(board)[None, :])[0]
    return max(legal, key=lambda c: q[c])


def compute_targets(learner: QLearner, batch_rewards, batch_next, next_legal, dones, gamma):
    next_q = learner.target_q_values(batch_next)
    next_q = np.where(next_legal, next_q, -np.inf)
    best_next = next_q.max(axis=1)
    best_next = np.where(np.isfinite(best_next), best_next, 0.0)
    return batch_rewards + (1.0 - dones) * (-gamma * best_next)


def run_dqn(
    learner: QLearner,
    config: DQNConfig,
    output: Path,
    run_dir: Path,
    name: str,
    verbose: bool = True,
) -> dict[str, float]:
    rng = random.Random(config.seed)
    buffer = ReplayBuffer(config.buffer_size, seed=config.seed)
    logger = MetricsLogger(run_dir / "metrics.csv", LIVE_LOG)
    opponents: list[Agent] = [RandomAgent(config.seed), MinimaxAgent(depth=1, noise=20, seed=1)]
    steps = 0
    losses: list[float] = []
    started = time.perf_counter()
    last: dict[str, float] = {}
    for episode in range(1, config.episodes + 1):
        epsilon = epsilon_at(config, episode)
        roll = rng.random()
        opponent: Agent | None = None
        if roll >= config.self_play_fraction:
            share = config.random_opponent_fraction / max(1e-9, 1 - config.self_play_fraction)
            opponent = opponents[0] if rng.random() < share else opponents[1]
        learner_player = rng.choice((1, 2))
        board = BitBoard()
        while not board.is_terminal():
            state = encode_flat(board)
            if opponent is None or board.player_to_move == learner_player:
                action = epsilon_greedy(learner, board, epsilon, rng)
            else:
                action = opponent.select_move(board.copy())
            board.play(action)
            done = board.is_terminal()
            reward = 1.0 if board.last_move_won() else 0.0
            next_state = encode_flat(board)
            next_legal = legal_mask(board) if not done else np.zeros(7, dtype=bool)
            buffer.add(state, action, reward, next_state, next_legal, done)
            buffer.add(
                state[MIRROR_INDEX],
                6 - action,
                reward,
                next_state[MIRROR_INDEX],
                next_legal[::-1],
                done,
            )
        if len(buffer) >= config.warmup_transitions:
            for _ in range(config.train_steps_per_episode):
                batch = buffer.sample(config.batch_size)
                targets = compute_targets(
                    learner,
                    batch.rewards,
                    batch.next_states,
                    batch.next_legal,
                    batch.dones,
                    config.gamma,
                )
                losses.append(learner.train_step(batch.states, batch.actions, targets))
                steps += 1
                if steps % config.target_sync_steps == 0:
                    learner.sync_target()
        if episode % config.eval_every == 0 or episode == config.episodes:
            greedy = learner.greedy_agent(name)
            versus_random = play_match(greedy, RandomAgent(episode), config.eval_games)
            versus_minimax = play_match(
                greedy, MinimaxAgent(depth=2, noise=10, seed=episode), config.eval_games
            )
            last = {
                "episode": episode,
                "epsilon": round(epsilon, 4),
                "loss": float(np.mean(losses[-200:])) if losses else 0.0,
                "win_rate_random": versus_random.score,
                "score_minimax2": versus_minimax.score,
                "seconds": round(time.perf_counter() - started, 1),
            }
            logger.log(**last)
            if verbose:
                print(
                    f"episode {episode:6d} eps {epsilon:.2f} loss {last['loss']:.4f} "
                    f"vs random {versus_random.score:.2f} vs minimax2 {versus_minimax.score:.2f}"
                )
    learner.save(output, {"kind": "q_values", "config": asdict(config)})
    return last


def train_numpy_dqn(
    config: DQNConfig | None = None,
    output: Path = MODELS_DIR / "numpy_dqn.npz",
    run_dir: Path = RUNS_DIR / "numpy_dqn",
    verbose: bool = True,
) -> dict[str, float]:
    config = config or DQNConfig()
    learner = NumpyQLearner(config.hidden, config.learning_rate, config.seed)
    return run_dqn(learner, config, output, run_dir, "numpy_dqn", verbose)


def load_numpy_dqn(path: Path = MODELS_DIR / "numpy_dqn.npz") -> Sequential:
    return Sequential.load(path)[0]
