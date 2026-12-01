"""Dataset registry (configs/datasets.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .config import CONFIG_DIR, load_yaml

LABEL_KINDS = ("labeled", "success_only", "unlabeled")


@dataclass(frozen=True)
class DatasetEntry:
    name: str
    hf_id: str
    revision: str
    files: tuple[str, ...]
    adapter: str
    framework: str
    label: str
    model: str | None = None
    rows: int | None = None
    execution: bool = True
    extra: dict = field(default_factory=dict, compare=False)

    @property
    def is_labeled(self) -> bool:
        return self.label == "labeled"


@dataclass(frozen=True)
class MastEntry:
    hf_id: str
    revision: str
    files: tuple[str, ...]
    rows: int | None = None
    human_labelled_file: str | None = None


def load_registry(path: str | Path | None = None) -> dict[str, DatasetEntry]:
    raw = load_yaml(path or CONFIG_DIR / "datasets.yaml")
    out: dict[str, DatasetEntry] = {}
    known = {"hf_id", "revision", "files", "adapter", "framework", "label", "model", "rows", "execution"}
    for name, d in raw["datasets"].items():
        if d["label"] not in LABEL_KINDS:
            raise ValueError(f"{name}: label must be one of {LABEL_KINDS}")
        out[name] = DatasetEntry(
            name=name,
            hf_id=d["hf_id"],
            revision=d["revision"],
            files=tuple(d["files"]),
            adapter=d["adapter"],
            framework=d["framework"],
            label=d["label"],
            model=d.get("model"),
            rows=d.get("rows"),
            execution=bool(d.get("execution", True)),
            extra={k: v for k, v in d.items() if k not in known},
        )
    return out


def load_mast_entry(path: str | Path | None = None) -> MastEntry:
    m = load_yaml(path or CONFIG_DIR / "datasets.yaml")["mast"]
    return MastEntry(hf_id=m["hf_id"], revision=m["revision"], files=tuple(m["files"]),
                     rows=m.get("rows"), human_labelled_file=m.get("human_labelled_file"))


def resolve_names(requested: list[str] | None, registry: dict[str, DatasetEntry]) -> list[str]:
    """Expands None/'all'/'labeled' and validates names."""
    if not requested or requested == ["all"]:
        return list(registry)
    if requested == ["labeled"]:
        return [n for n, e in registry.items() if e.is_labeled]
    unknown = [n for n in requested if n not in registry]
    if unknown:
        raise SystemExit(f"Unknown dataset(s): {', '.join(unknown)}. Known: {', '.join(registry)}")
    return requested
