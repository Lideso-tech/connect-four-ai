from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import torch
from torch import nn


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class MLPNet(nn.Module):
    def __init__(self, hidden: list[int] | None = None) -> None:
        super().__init__()
        sizes = [84, *(hidden or [256, 128])]
        layers: list[nn.Module] = [nn.Flatten()]
        for a, b in itertools.pairwise(sizes):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers += [nn.Linear(sizes[-1], 7), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNNet(nn.Module):
    def __init__(self, channels: int = 64, layers: int = 3, hidden: int = 128) -> None:
        super().__init__()
        convs: list[nn.Module] = []
        in_channels = 2
        for _ in range(layers):
            convs.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, channels, 3, padding=1),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(),
                )
            )
            in_channels = channels
        self.convs = nn.ModuleList(convs)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * 42, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 7),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, 2, 6, 7)
        for conv in self.convs:
            x = conv(x)
        return self.head(x)

    def feature_maps(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = x.view(-1, 2, 6, 7)
        maps = []
        for conv in self.convs:
            x = conv(x)
            maps.append(x)
        return maps


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + x)


class PolicyValueNet(nn.Module):
    def __init__(self, channels: int = 64, blocks: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList([ResidualBlock(channels) for _ in range(blocks)])
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 4, 1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(4 * 42, 7),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 2, 1),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * 42, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x.view(-1, 2, 6, 7))
        for block in self.blocks:
            x = block(x)
        return self.policy_head(x), self.value_head(x).squeeze(-1)

    def feature_maps(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x.view(-1, 2, 6, 7))
        maps = [x]
        for block in self.blocks:
            x = block(x)
            maps.append(x)
        return maps


ARCHITECTURES: dict[str, type[nn.Module]] = {
    "mlp": MLPNet,
    "cnn": CNNNet,
    "policy_value": PolicyValueNet,
}


def build_model(architecture: str, **kwargs: Any) -> nn.Module:
    return ARCHITECTURES[architecture](**kwargs)


def save_model(
    model: nn.Module, path: Path, architecture: str, kwargs: dict[str, Any], **metadata: Any
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "state_dict": state,
            "architecture": architecture,
            "kwargs": kwargs,
            "metadata": metadata,
        },
        path,
    )


def load_model(path: Path, device: torch.device | None = None) -> tuple[nn.Module, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["architecture"], **checkpoint["kwargs"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device or get_device())
    model.eval()
    info = {
        "architecture": checkpoint["architecture"],
        "kwargs": checkpoint["kwargs"],
        **checkpoint.get("metadata", {}),
    }
    return model, info


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
