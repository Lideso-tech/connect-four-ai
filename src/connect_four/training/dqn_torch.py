from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch

from connect_four.agents.base import Agent
from connect_four.nn_torch.models import build_model, get_device, save_model
from connect_four.paths import MODELS_DIR, RUNS_DIR
from connect_four.training.dqn import DQNConfig, run_dqn


class TorchQLearner:
    def __init__(
        self,
        architecture: str,
        learning_rate: float,
        seed: int,
        device: torch.device | None = None,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        torch.manual_seed(seed)
        self.device = device or get_device()
        self.architecture = architecture
        self.model_kwargs = model_kwargs or {}
        self.model = build_model(architecture, **self.model_kwargs).to(self.device)
        self.target = copy.deepcopy(self.model).eval()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

    def tensor(self, states: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(states, dtype=np.float32)).to(self.device)

    def q_values(self, states: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            return self.model(self.tensor(states)).cpu().numpy()

    def target_q_values(self, states: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.target(self.tensor(states)).cpu().numpy()

    def train_step(self, states: np.ndarray, actions: np.ndarray, targets: np.ndarray) -> float:
        self.model.train()
        prediction = self.model(self.tensor(states))
        chosen = prediction.gather(1, torch.from_numpy(actions).to(self.device)[:, None])[:, 0]
        loss = torch.nn.functional.smooth_l1_loss(chosen, self.tensor(targets))
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.optimizer.step()
        return float(loss.item())

    def sync_target(self) -> None:
        self.target.load_state_dict(self.model.state_dict())

    def save(self, path: Path, metadata: dict[str, Any]) -> None:
        save_model(self.model, path, self.architecture, self.model_kwargs, **metadata)

    def greedy_agent(self, name: str) -> Agent:
        from connect_four.agents.torch_agents import TorchNetworkAgent

        clone = copy.deepcopy(self.model).eval()
        return TorchNetworkAgent(clone, name, device=self.device)


def train_torch_dqn(
    config: DQNConfig | None = None,
    architecture: str = "cnn",
    output: Path = MODELS_DIR / "torch_dqn.pt",
    run_dir: Path = RUNS_DIR / "torch_dqn",
    verbose: bool = True,
) -> dict[str, float]:
    config = config or DQNConfig(episodes=3000)
    kwargs: dict[str, Any] = {"channels": 32, "layers": 2} if architecture == "cnn" else {}
    learner = TorchQLearner(architecture, config.learning_rate, config.seed, model_kwargs=kwargs)
    return run_dqn(learner, config, output, run_dir, "torch_dqn", verbose)
