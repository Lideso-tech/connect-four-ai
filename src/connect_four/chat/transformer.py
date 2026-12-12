from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from connect_four.nn_torch.models import get_device


class MiniTransformer(nn.Module):
    def __init__(
        self,
        vocabulary_size: int,
        context: int = 128,
        dim: int = 128,
        heads: int = 4,
        layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.context = context
        self.token = nn.Embedding(vocabulary_size, dim)
        self.position = nn.Embedding(context, dim)
        block = nn.TransformerEncoderLayer(
            dim, heads, dim * 4, dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocabulary_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device)
        x = self.token(tokens) + self.position(positions)[None]
        mask = nn.Transformer.generate_square_subsequent_mask(length, device=tokens.device)
        x = self.blocks(x, mask=mask, is_causal=True)
        return self.head(self.norm(x))


class CharTransformer:
    def __init__(self, vocabulary: str, model: MiniTransformer, device: torch.device) -> None:
        self.vocabulary = vocabulary
        self.index = {ch: i for i, ch in enumerate(vocabulary)}
        self.model = model.to(device)
        self.device = device

    def encode(self, text: str) -> list[int]:
        unknown = self.index.get(" ", 0)
        return [self.index.get(ch, unknown) for ch in text]

    @classmethod
    def create(cls, vocabulary: str, **kwargs) -> CharTransformer:
        device = get_device()
        return cls(vocabulary, MiniTransformer(len(vocabulary), **kwargs), device)

    def train(
        self,
        text: str,
        steps: int = 1500,
        batch: int = 32,
        learning_rate: float = 2e-3,
        seed: int = 0,
        verbose: bool = True,
    ) -> list[float]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        data = torch.tensor(self.encode(text), dtype=torch.long)
        context = self.model.context
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
        history = []
        started = time.perf_counter()
        self.model.train()
        for step in range(1, steps + 1):
            starts = rng.integers(0, len(data) - context - 1, size=batch)
            x = torch.stack([data[s : s + context] for s in starts]).to(self.device)
            y = torch.stack([data[s + 1 : s + context + 1] for s in starts]).to(self.device)
            logits = self.model(x)
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if step % 100 == 0:
                history.append(loss.item())
            if verbose and step % 250 == 0:
                elapsed = time.perf_counter() - started
                print(f"transformer step {step} loss {loss.item():.3f} ({elapsed:.0f}s)")
        self.model.eval()
        return history

    def generate(
        self,
        prompt: str,
        length: int = 120,
        temperature: float = 0.7,
        rng: np.random.Generator | None = None,
        stop: str = "\n",
    ) -> str:
        rng = rng or np.random.default_rng()
        tokens = self.encode(prompt)
        output = []
        self.model.eval()
        with torch.no_grad():
            for _ in range(length):
                window = torch.tensor([tokens[-self.model.context :]], device=self.device)
                logits = self.model(window)[0, -1].float().cpu().numpy() / max(temperature, 1e-3)
                logits -= logits.max()
                p = np.exp(logits)
                p /= p.sum()
                index = int(rng.choice(len(p), p=p))
                char = self.vocabulary[index]
                if char == stop:
                    break
                output.append(char)
                tokens.append(index)
        return "".join(output)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        model = self.model
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "vocabulary": self.vocabulary,
                "config": {
                    "context": model.context,
                    "dim": model.token.embedding_dim,
                    "layers": len(model.blocks.layers),
                    "heads": model.blocks.layers[0].self_attn.num_heads,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> CharTransformer:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        vocabulary = checkpoint["vocabulary"]
        model = MiniTransformer(len(vocabulary), **checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return cls(vocabulary, model, get_device())


def train_transformer(
    text: str, output: Path, steps: int = 1500, verbose: bool = True
) -> CharTransformer:
    vocabulary = "".join(sorted(set(text)))
    model = CharTransformer.create(vocabulary)
    model.train(text, steps=steps, verbose=verbose)
    model.save(output)
    return model
