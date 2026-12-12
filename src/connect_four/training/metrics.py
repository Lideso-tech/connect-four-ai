from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any


class MetricsLogger:
    def __init__(self, path: Path, live_path: Path | None = None) -> None:
        self.path = path
        self.live_path = live_path
        self.rows: list[dict[str, Any]] = []
        path.parent.mkdir(parents=True, exist_ok=True)
        if live_path is not None:
            live_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, **values: Any) -> None:
        row = {"time": round(time.time(), 3), **values}
        self.rows.append(row)
        self.write()
        if self.live_path is not None:
            with self.live_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"run": self.path.parent.name, **row}) + "\n")

    def write(self) -> None:
        if not self.rows:
            return
        fields: list[str] = []
        for row in self.rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
        with self.path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)


def read_metrics(path: Path) -> list[dict[str, float]]:
    with path.open(encoding="utf-8") as handle:
        rows = []
        for row in csv.DictReader(handle):
            parsed: dict[str, float] = {}
            for key, value in row.items():
                try:
                    parsed[key] = float(value)
                except (TypeError, ValueError):
                    continue
            rows.append(parsed)
        return rows
