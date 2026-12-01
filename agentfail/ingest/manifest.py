"""Append-only ingestion manifest (JSON lines): one record per processed shard.

Each record carries the dataset revision, file, expected and actual SHA-256,
sizes, row counts and timings, so the corpus that produced every result is
auditable and an interrupted ingestion resumes where it stopped.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


class Manifest:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        # A torn line (two writers, power loss) only loses that record: the
                        # shard counts as not done and is processed again.
                        continue
        return out

    def latest(self) -> dict[tuple[str, str], dict]:
        """Latest record per (dataset, file)."""
        last: dict[tuple[str, str], dict] = {}
        for rec in self.records():
            last[(rec["dataset"], rec["file"])] = rec
        return last

    def done(self, dataset: str, source: str | None = None) -> set[str]:
        return {f for (d, f), rec in self.latest().items()
                if d == dataset and rec.get("status") == "done" and (source is None or rec.get("source") == source)}

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
