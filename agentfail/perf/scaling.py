"""Strong / weak scaling with Spark local[n], Amdahl fit, shuffle-partition sweep, JSON vs Parquet.

Workload = the core of the pipeline on compact runs: explode + step grouping +
parsing (ETL), MinHash signatures and the windowed prefix features, forced to
completion with the `noop` sink so the timings measure computation, not output I/O.

Amdahl:  T(n) = T1 * (s + (1 - s) / n)   ->  speedup S(n) = 1 / (s + (1 - s) / n)
Karp-Flatt (experimentally determined serial fraction):  e(n) = (1/S(n) - 1/n) / (1 - 1/n)
"""

from __future__ import annotations

import shutil
import statistics
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from ..config import Paths, fs
from ..etl.steps import step_table
from ..features.prefix import extract_cuts, step_running_features
from ..io import compact_dirs as compact_paths
from ..spark import get_spark, spark_path


def workload(spark, cfg: dict, compact_dirs: list[str], fraction: float = 1.0, seed: int = 410) -> None:
    compact = spark.read.parquet(*compact_dirs)
    if fraction < 1.0:
        compact = compact.filter(F.pmod(F.xxhash64("run_id", F.lit(seed)), F.lit(100_000)) < int(fraction * 100_000))
    near_dup = bool(cfg["features"]["minhash"]["enabled"])
    feats = extract_cuts(step_running_features(step_table(compact, cfg), cfg, near_dup), cfg)
    feats.write.format("noop").mode("overwrite").save()


def _timed(fn: Callable[[], None], repeats: int, spark=None) -> list[float]:
    out = []
    for _ in range(repeats):
        if spark is not None:               # start every repetition from a collected heap (not timed)
            spark.sparkContext._jvm.System.gc()
            time.sleep(1.0)
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def _spread(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Median, fastest and slowest repetition per setting."""
    g = df.groupby(keys).seconds
    return pd.concat([g.median().rename("median_s"), g.min().rename("min_s"), g.max().rename("max_s")],
                     axis=1).reset_index()


def fit_amdahl(cores: np.ndarray, times: np.ndarray) -> dict:
    """Least-squares fit of T(n) = T1 * (s + (1 - s)/n) with 0 <= s <= 1."""
    from scipy.optimize import curve_fit

    cores = np.asarray(cores, dtype=float)
    times = np.asarray(times, dtype=float)
    model = lambda n, t1, s: t1 * (s + (1 - s) / n)  # noqa: E731
    t1_guess = float(times[np.argmin(cores)] * cores.min())
    (t1, s), _ = curve_fit(model, cores, times, p0=[t1_guess, 0.1], bounds=([0, 0], [np.inf, 1]))
    pred = model(cores, t1, s)
    ss_res = float(((times - pred) ** 2).sum())
    ss_tot = float(((times - times.mean()) ** 2).sum()) or 1.0
    return {"T1": float(t1), "serial_fraction": float(s), "max_speedup": float(1 / s) if s > 0 else float("inf"),
            "r2": 1 - ss_res / ss_tot}


def karp_flatt(cores: np.ndarray, speedup: np.ndarray) -> np.ndarray:
    cores = np.asarray(cores, dtype=float)
    speedup = np.asarray(speedup, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(cores > 1, (1 / speedup - 1 / cores) / (1 - 1 / cores), np.nan)


def strong_scaling(cfg: dict, paths: Paths, cores: list[int], repeats: int, datasets=None, sample: float = 1.0,
                   log=print) -> pd.DataFrame:
    """Fixed data (`sample` of the selected corpora's runs) on local[n] for each n."""
    dirs = compact_paths(paths, datasets)
    rows = []
    for n in cores:
        spark = get_spark(f"perf-strong-{n}", master=f"local[{n}]", cfg=cfg, fresh=True)
        workload(spark, cfg, dirs, sample)                           # warm-up (JIT, file cache)
        times = _timed(lambda: workload(spark, cfg, dirs, sample), repeats, spark)
        rows += [{"cores": n, "fraction": sample, "rep": i, "seconds": t} for i, t in enumerate(times)]
        log(f"[perf] strong local[{n}]: median {statistics.median(times):.2f}s "
            f"(min {min(times):.2f}, max {max(times):.2f})")
    df = pd.DataFrame(rows)
    df.to_csv(paths.result("perf", "strong_raw.csv"), index=False)
    return summarize_strong(df, paths, log)


def summarize_strong(df: pd.DataFrame, paths: Paths, log=print) -> pd.DataFrame:
    """strong.csv and amdahl_fit.csv from the repetitions (strong_raw.csv)."""
    summary = _spread(df, ["cores"])
    fit = fit_amdahl(summary.cores.to_numpy(), summary.median_s.to_numpy())
    t_base = summary.loc[summary.cores.idxmin(), "median_s"] * summary.cores.min()
    summary["speedup"] = t_base / summary.median_s
    summary["efficiency"] = summary.speedup / summary.cores
    summary["karp_flatt"] = karp_flatt(summary.cores.to_numpy(), summary.speedup.to_numpy())
    summary["amdahl_pred_s"] = fit["T1"] * (fit["serial_fraction"] + (1 - fit["serial_fraction"]) / summary.cores)
    summary["amdahl_speedup"] = 1 / (fit["serial_fraction"] + (1 - fit["serial_fraction"]) / summary.cores)
    summary.to_csv(paths.result("perf", "strong.csv"), index=False)
    pd.DataFrame([fit]).to_csv(paths.result("perf", "amdahl_fit.csv"), index=False)
    log(f"[perf] Amdahl serial fraction s={fit['serial_fraction']:.3f} (max speedup {fit['max_speedup']:.1f}x, "
        f"R^2={fit['r2']:.3f})")
    return summary


def weak_scaling(cfg: dict, paths: Paths, cores: list[int], repeats: int, datasets=None, sample: float = 1.0,
                 log=print) -> pd.DataFrame:
    """Data grows with the core count: local[n] processes n / max(cores) of the sample."""
    dirs = compact_paths(paths, datasets)
    top = max(cores)
    rows = []
    for n in cores:
        frac = sample * n / top
        spark = get_spark(f"perf-weak-{n}", master=f"local[{n}]", cfg=cfg, fresh=True)
        workload(spark, cfg, dirs, frac)
        times = _timed(lambda: workload(spark, cfg, dirs, frac), repeats, spark)
        rows += [{"cores": n, "fraction": frac, "rep": i, "seconds": t} for i, t in enumerate(times)]
        log(f"[perf] weak local[{n}] data x{frac:.3f}: median {statistics.median(times):.2f}s "
            f"(min {min(times):.2f}, max {max(times):.2f})")
    df = pd.DataFrame(rows)
    df.to_csv(paths.result("perf", "weak_raw.csv"), index=False)
    return summarize_weak(df, paths)


def summarize_weak(df: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    """weak.csv from the repetitions (weak_raw.csv)."""
    summary = _spread(df, ["cores", "fraction"])
    t1 = summary.loc[summary.cores.idxmin(), "median_s"]
    summary["weak_efficiency"] = t1 / summary.median_s
    summary.to_csv(paths.result("perf", "weak.csv"), index=False)
    return summary


def partition_sweep(cfg: dict, paths: Paths, partitions: list[int], repeats: int, datasets=None,
                    sample: float = 1.0, log=print) -> pd.DataFrame:
    dirs = compact_paths(paths, datasets)
    rows = []
    for p in partitions:
        spark = get_spark(f"perf-part-{p}", cfg=cfg, fresh=True, conf={"spark.sql.shuffle.partitions": p,
                                                                       "spark.sql.adaptive.enabled": "false"})
        workload(spark, cfg, dirs, sample)
        times = _timed(lambda: workload(spark, cfg, dirs, sample), repeats, spark)
        rows += [{"shuffle_partitions": p, "rep": i, "seconds": t} for i, t in enumerate(times)]
        log(f"[perf] shuffle.partitions={p}: median {statistics.median(times):.2f}s")
    df = pd.DataFrame(rows)
    df.to_csv(paths.result("perf", "partitions.csv"), index=False)
    return df.groupby("shuffle_partitions").seconds.median().reset_index()


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in fs(p).rglob("*") if f.is_file() and not f.name.startswith((".", "_")))


def format_comparison(cfg: dict, paths: Paths, repeats: int, datasets=None, log=print) -> pd.DataFrame:
    """Same step table stored as JSON lines vs Parquet: size, full-scan and column-pruned query time."""
    from ..io import read_table

    spark = get_spark("perf-formats", cfg=cfg, fresh=True)
    steps = read_table(spark, paths.steps, datasets)
    root = paths.tmp / "formats"
    shutil.rmtree(fs(root), ignore_errors=True)
    steps.write.mode("overwrite").json(spark_path(root / "json"))
    steps.write.mode("overwrite").option("compression", "gzip").json(spark_path(root / "json_gz"))
    steps.write.mode("overwrite").option("compression", "zstd").parquet(spark_path(root / "parquet_zstd"))
    steps.write.mode("overwrite").option("compression", "snappy").parquet(spark_path(root / "parquet_snappy"))
    schema = steps.schema

    def read(fmt: str) -> DataFrame:
        path = spark_path(root / fmt)
        return spark.read.schema(schema).json(path) if fmt.startswith("json") else spark.read.parquet(path)

    queries = {
        "full_scan_groupby": lambda df: df.groupBy("dataset", "action_type").agg(F.count("*"), F.avg("obs_chars")),
        "two_column_filter": lambda df: df.filter(F.col("action_type") == "test").agg(F.avg("obs_chars")),
    }
    rows, raw = [], []
    for fmt in ("json", "json_gz", "parquet_snappy", "parquet_zstd"):
        size = _dir_bytes(root / fmt)
        for qname, q in queries.items():
            q(read(fmt)).collect()            # warm-up: the first read of a format pays for JIT and file listing
            times = _timed(lambda: q(read(fmt)).collect(), repeats, spark)
            raw += [{"format": fmt, "query": qname, "rep": i, "seconds": t} for i, t in enumerate(times)]
            rows.append({"format": fmt, "bytes": size, "query": qname, "median_s": statistics.median(times),
                         "min_s": min(times), "max_s": max(times)})
            log(f"[perf] {fmt:<15} {size / 1e6:9.1f} MB  {qname:<18} {statistics.median(times):.2f}s "
                f"(min {min(times):.2f}, max {max(times):.2f})")
    shutil.rmtree(fs(root), ignore_errors=True)
    pd.DataFrame(raw).to_csv(paths.result("perf", "formats_raw.csv"), index=False)
    df = pd.DataFrame(rows)
    df.to_csv(paths.result("perf", "formats.csv"), index=False)
    return df
