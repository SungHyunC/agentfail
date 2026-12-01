"""Streaming ingestion loop.

For every shard of every requested dataset:

    download (pinned revision) -> verify SHA-256 -> Spark adapter -> compact Parquet
    -> delete the raw shard -> append a manifest record

At most one raw shard is on disk at a time, so the corpus (~23 GB of Parquet
files, ~77 GB once decoded) never has to fit on the machine; only the compact
output accumulates. Finished shards are skipped on the next run (resume).
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Callable

from ..adapters import AdapterContext, to_compact
from ..config import Paths, fs
from ..registry import DatasetEntry, load_registry
from ..spark import get_spark, spark_path
from .hub import Shard, download_shard, list_hub_shards, list_local_shards, matches, remove_download, sha256_file
from .manifest import Manifest


def compact_dir(paths: Paths, dataset: str, shard_stem: str) -> Path:
    return paths.compact / dataset / shard_stem


def compact_shard(spark, entry: DatasetEntry, raw_path: Path, shard: Shard, cfg: dict, paths: Paths) -> dict:
    ctx = AdapterContext.from_config(entry, shard.name, cfg)
    runs = to_compact(spark.read.parquet(spark_path(raw_path)), ctx)
    out = compact_dir(paths, entry.name, shard.stem)
    runs.write.mode("overwrite").parquet(spark_path(out))
    n_runs = spark.read.parquet(spark_path(out)).count()   # footer-only read
    out_bytes = sum(p.stat().st_size for p in fs(out).rglob("*.parquet"))
    return {"runs": n_runs, "compact_bytes": out_bytes}


def ingest(cfg: dict, datasets: list[str], *, source: str = "hub", max_shards: int | None = None,
           keep_raw: bool = False, only: list[str] | None = None, force: bool = False, spark=None,
           log: Callable[[str], None] = print) -> list[dict]:
    """Ingests the given datasets; returns the manifest records written in this call.

    only: shard path globs to restrict to (e.g. ["data/tool-*"]); force: process shards
    again even if the manifest lists them as done (e.g. after an adapter fix).
    """
    paths = Paths.from_config(cfg)
    paths.data.mkdir(parents=True, exist_ok=True)
    registry = load_registry()
    manifest = Manifest(paths.manifest)
    spark = spark or get_spark("agentfail-ingest", cfg=cfg)
    min_free = float(cfg["ingest"]["min_free_gb"]) * 1e9
    delete_raw = bool(cfg["ingest"]["delete_raw"]) and not keep_raw and source == "hub"
    written: list[dict] = []

    for name in datasets:
        entry = registry[name]
        if source == "hub":
            shards = list_hub_shards(entry.hf_id, entry.revision, entry.files)
        else:
            shards = list_local_shards(paths.synth / name, entry.files)
        if only:
            shards = [s for s in shards if matches(s.path, only)]
        if not shards:
            log(f"[ingest] {name}: no shards found ({source})")
            continue
        finished = set() if force else manifest.done(name, source)
        todo = [s for s in shards if s.path not in finished]
        if max_shards is not None:
            todo = todo[:max_shards]
        log(f"[ingest] {name}: {len(shards)} shards, {len(shards) - len(todo) if max_shards is None else len(finished)} "
            f"already done, {len(todo)} to process")

        for i, shard in enumerate(todo, 1):
            rec = {"dataset": name, "file": shard.path, "source": source,
                   "revision": entry.revision if source == "hub" else None,
                   "size": shard.size, "sha256_expected": shard.sha256}
            t0 = time.time()
            try:
                if source == "hub":
                    free = shutil.disk_usage(paths.data).free
                    need = (shard.size or 0) + min_free
                    if free < need:
                        raise RuntimeError(f"only {free / 1e9:.1f} GB free, need {need / 1e9:.1f} GB")
                    raw_path = download_shard(entry.hf_id, entry.revision, shard, paths.raw / name)
                else:
                    raw_path = paths.synth / name / shard.path
                t1 = time.time()
                actual = sha256_file(raw_path)
                if shard.sha256 and actual != shard.sha256:
                    raise RuntimeError(f"SHA-256 mismatch: expected {shard.sha256}, got {actual}")
                stats = compact_shard(spark, entry, raw_path, shard, cfg, paths)
                t2 = time.time()
                if delete_raw:
                    remove_download(raw_path, paths.raw / name)
                rec.update(status="done", sha256=actual, download_s=round(t1 - t0, 2), compact_s=round(t2 - t1, 2),
                           raw_deleted=delete_raw, **stats)
                ratio = (shard.size or 0) / max(1, stats["compact_bytes"])
                log(f"[ingest] {name} {i}/{len(todo)} {shard.name}: {stats['runs']:,} runs, "
                    f"{(shard.size or 0) / 1e6:,.1f} MB -> {stats['compact_bytes'] / 1e6:,.1f} MB "
                    f"(x{ratio:.1f}) in {t2 - t0:.1f}s")
            except Exception as exc:  # record and continue with the next shard
                rec.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                log(f"[ingest] {name} {shard.name}: FAILED {rec['error']}")
            manifest.append(rec)
            written.append(rec)
    return written
