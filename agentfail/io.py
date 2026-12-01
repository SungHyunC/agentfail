"""Reading and writing the pipeline's tables."""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from .config import Paths, fs
from .spark import spark_path


def compact_dirs(paths: Paths, datasets: list[str] | None = None) -> list[str]:
    """One Spark path per compacted shard (data/compact/<dataset>/<shard>)."""
    dirs: list[str] = []
    root = fs(paths.compact)
    if root.exists():
        for ds_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            if datasets and ds_dir.name not in datasets:
                continue
            dirs += [spark_path(d) for d in sorted(ds_dir.iterdir()) if d.is_dir() and any(d.glob("*.parquet"))]
    if not dirs:
        raise SystemExit(f"No compact data under {paths.compact} - run `ingest` first.")
    return dirs


def read_compact(spark, paths: Paths, datasets: list[str] | None = None) -> DataFrame:
    return spark.read.parquet(*compact_dirs(paths, datasets))


def read_table(spark, path: Path, datasets: list[str] | None = None) -> DataFrame:
    if not fs(path).exists():
        raise SystemExit(f"Missing table {path} - run the previous pipeline step first.")
    df = spark.read.parquet(spark_path(path))
    if datasets:
        df = df.filter(F.col("dataset").isin(datasets))
    return df


def write_partitioned(df: DataFrame, path: Path, *cols: str) -> None:
    """Overwrites only the partitions present in df (re-running one dataset keeps the others)."""
    (df.write.mode("overwrite").option("partitionOverwriteMode", "dynamic")
       .partitionBy(*cols).parquet(spark_path(path)))


def dataset_of(run_id_col: str = "run_id") -> F.Column:
    """run_id is '<dataset>:<shard>:<row>'."""
    return F.split(F.col(run_id_col), ":").getItem(0)
