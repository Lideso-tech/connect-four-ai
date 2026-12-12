from __future__ import annotations

import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class TokenBucket:
    rate: float
    capacity: float
    tokens: float = -1.0
    updated: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if self.tokens < 0:
            self.tokens = self.capacity

    def allow(self, cost: float = 1.0, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


class RateLimiter:
    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = rate
        self.capacity = capacity
        self.buckets: dict[str, TokenBucket] = {}

    def allow(self, key: str, cost: float = 1.0, now: float | None = None) -> bool:
        bucket = self.buckets.get(key)
        if bucket is None:
            bucket = TokenBucket(self.rate, self.capacity)
            if now is not None:
                bucket.updated = now
            self.buckets[key] = bucket
        if len(self.buckets) > 10_000:
            self.buckets.clear()
        return bucket.allow(cost, now)


class ConnectionLimiter:
    def __init__(self, per_address: int = 8, total: int = 512) -> None:
        self.per_address = per_address
        self.total = total
        self.counts: dict[str, int] = defaultdict(int)

    def acquire(self, address: str) -> bool:
        if sum(self.counts.values()) >= self.total or self.counts[address] >= self.per_address:
            return False
        self.counts[address] += 1
        return True

    def release(self, address: str) -> None:
        self.counts[address] = max(0, self.counts[address] - 1)
        if self.counts[address] == 0:
            del self.counts[address]


def sanitize_text(text: str, limit: int = 200) -> str:
    cleaned = "".join(
        ch for ch in unicodedata.normalize("NFKC", text) if unicodedata.category(ch)[0] != "C"
    )
    return cleaned.strip()[:limit]
