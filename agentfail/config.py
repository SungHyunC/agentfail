"""Configuration: configs/pipeline.yaml merged with optional overrides, plus path layout."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, override: dict | None) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """Default config, then an optional YAML file, then in-code overrides (highest wins)."""
    cfg = load_yaml(CONFIG_DIR / "pipeline.yaml")
    extra = path or os.environ.get("AGENTFAIL_CONFIG")
    if extra:
        cfg = deep_merge(cfg, load_yaml(extra))
    if os.environ.get("AGENTFAIL_DATA"):
        cfg = deep_merge(cfg, {"paths": {"data": os.environ["AGENTFAIL_DATA"]}})
    return deep_merge(cfg, overrides)


def _resolve(p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)


def fs(p: str | Path) -> Path:
    """Path for Python file APIs that also works past Windows' 260-character MAX_PATH.

    Spark (Java) writes deep part-file paths without trouble, but Python's stat/open
    fail on them unless long paths are enabled system-wide; the \\\\?\\ prefix lifts
    the limit. A no-op on other systems.
    """
    if os.name != "nt":
        return Path(p)
    s = os.path.abspath(str(p))
    if s.startswith("\\\\?\\"):
        return Path(s)
    if s.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + s[2:])
    return Path("\\\\?\\" + s)


def unfs(p: str | Path) -> str:
    """Inverse of fs(): the plain absolute path string."""
    s = str(p)
    if s.startswith("\\\\?\\UNC\\"):
        return "\\\\" + s[8:]
    if s.startswith("\\\\?\\"):
        return s[4:]
    return os.path.abspath(s)


@dataclass(frozen=True)
class Paths:
    """Every on-disk location used by the pipeline."""

    data: Path
    results: Path

    @classmethod
    def from_config(cls, cfg: dict) -> "Paths":
        return cls(data=_resolve(cfg["paths"]["data"]), results=_resolve(cfg["paths"]["results"]))

    # --- data (large, not versioned)
    @property
    def raw(self) -> Path:          # transient shard downloads
        return self.data / "raw"

    @property
    def compact(self) -> Path:      # stage 1: unified nested runs, one folder per shard
        return self.data / "compact"

    @property
    def steps(self) -> Path:        # stage 2: step-level table
        return self.data / "steps"

    @property
    def runs(self) -> Path:         # stage 2: run-level table
        return self.data / "runs"

    @property
    def features(self) -> Path:     # stage 3: prefix features per (run, cut)
        return self.data / "features"

    @property
    def predictions(self) -> Path:  # out-of-fold monitor scores and decisions
        return self.data / "predictions"

    @property
    def mast(self) -> Path:
        return self.data / "mast"

    @property
    def synth(self) -> Path:        # synthetic raw shards for tests and demos
        return self.data / "synth"

    @property
    def tmp(self) -> Path:
        return self.data / "tmp"

    @property
    def manifest(self) -> Path:     # ingestion log: checksums, sizes, timings
        return self.data / "manifest.jsonl"

    # --- results (small, versioned)
    @property
    def figures(self) -> Path:
        return self.results / "figures"

    def result(self, *parts: str) -> Path:
        p = self.results.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
