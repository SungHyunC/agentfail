"""Hugging Face Hub access: list a dataset's shards at a pinned revision, download one."""

from __future__ import annotations

import fnmatch
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

# The Xet transfer backend keeps a local chunk cache (several GB by default).
# Streaming ingestion exists to bound disk use, so turn that cache off.
os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")


@dataclass(frozen=True)
class Shard:
    path: str              # repo-relative path, e.g. data/train-00000-of-00012.parquet
    size: int | None       # bytes
    sha256: str | None     # from LFS metadata, when published

    @property
    def name(self) -> str:
        return PurePosixPath(self.path).name

    @property
    def stem(self) -> str:
        return PurePosixPath(self.path).stem


def _lfs_sha(entry) -> str | None:
    lfs = getattr(entry, "lfs", None)
    if lfs is None:
        return None
    if isinstance(lfs, dict):
        return lfs.get("sha256")
    return getattr(lfs, "sha256", None)


def matches(path: str, patterns: tuple[str, ...] | list[str]) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in patterns)


def list_hub_shards(hf_id: str, revision: str, patterns: tuple[str, ...]) -> list[Shard]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_tree(hf_id, repo_type="dataset", revision=revision, recursive=True)
    shards = [Shard(f.path, getattr(f, "size", None), _lfs_sha(f))
              for f in files if hasattr(f, "size") and matches(f.path, patterns)]
    return sorted(shards, key=lambda s: s.path)


def list_local_shards(root: Path, patterns: tuple[str, ...]) -> list[Shard]:
    """Shards laid out as on the Hub under `root` (used for synthetic data)."""
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if matches(rel, patterns):
                out.append(Shard(rel, p.stat().st_size, None))
    return out


def download_shard(hf_id: str, revision: str, shard: Shard, dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    local = hf_hub_download(repo_id=hf_id, filename=shard.path, repo_type="dataset", revision=revision,
                            local_dir=str(dest))
    return Path(local)


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def remove_download(path: Path, dest: Path) -> None:
    """Deletes a downloaded shard and the small metadata files hf_hub_download leaves."""
    path.unlink(missing_ok=True)
    try:
        rel = path.relative_to(dest).as_posix()
    except ValueError:
        return
    meta = dest / ".cache" / "huggingface" / "download"
    for suffix in (".metadata", ".lock"):
        (meta / (rel + suffix)).unlink(missing_ok=True)
