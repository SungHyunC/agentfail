"""Prefix feature tensors in chunked, compressed HDF5.

Layout of prefix_features.h5:
    X        float32 [runs, cuts, features]   NaN where a cut does not exist (run ended before k)
    y        int8    [runs]                   1 fail, 0 resolved, -1 unknown
    run_id   str     [runs]
    dataset  str     [runs]
    attrs    features, cuts (JSON lists), chars_per_token, created

Spark writes a long table (run index, cut index, feature vector) sorted by run;
pyarrow streams it in record batches that are scattered into the HDF5 dataset,
so memory stays bounded by the batch size, not by the corpus.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from ..config import fs
from ..features.prefix import FEATURE_SETS
from ..spark import spark_path


def export_prefix_tensors(features: DataFrame, cfg: dict, out_file: Path, tmp_dir: Path,
                          feature_set: str = "behavior", chunk_runs: int = 2048) -> dict:
    spark = features.sparkSession
    cols = FEATURE_SETS[feature_set]
    cuts = sorted(((r["cut_type"], float(r["cut_value"])) for r in
                   features.select("cut_type", "cut_value").distinct().collect()),
                  key=lambda c: (c[0] != "frac", c[1]))           # frac cuts first, then k
    cut_df = spark.createDataFrame([(t, v, i) for i, (t, v) in enumerate(cuts)], "cut_type string, cut_value double, ci int")

    run_ids = features.select("run_id", "dataset", F.coalesce(F.col("fail"), F.lit(-1)).cast("int").alias("y")).distinct()
    run_ids = run_ids.withColumn("ri", (F.row_number().over(Window.orderBy("run_id")) - 1).cast("long"))
    long = (features.join(F.broadcast(cut_df), ["cut_type", "cut_value"])
            .join(run_ids.select("run_id", "ri"), "run_id")
            .select("ri", "ci", F.array(*[F.col(c).cast("float") for c in cols]).alias("x"))
            .orderBy("ri", "ci"))

    shutil.rmtree(fs(tmp_dir), ignore_errors=True)
    long.write.mode("overwrite").parquet(spark_path(tmp_dir / "long"))
    meta = run_ids.orderBy("ri").toPandas()
    n_runs, n_cuts, n_feat = len(meta), len(cuts), len(cols)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_file, "w") as h5:
        X = h5.create_dataset("X", shape=(n_runs, n_cuts, n_feat), dtype="float32", fillvalue=np.nan,
                              chunks=(min(chunk_runs, max(1, n_runs)), n_cuts, n_feat),
                              compression="gzip", compression_opts=4, shuffle=True)
        h5.create_dataset("y", data=meta["y"].to_numpy(dtype=np.int8), compression="gzip")
        h5.create_dataset("run_id", data=meta["run_id"].astype(str).to_numpy(dtype=object),
                          dtype=h5py.string_dtype(), compression="gzip")
        h5.create_dataset("dataset", data=meta["dataset"].astype(str).to_numpy(dtype=object),
                          dtype=h5py.string_dtype(), compression="gzip")
        files = sorted(fs(tmp_dir / "long").glob("*.parquet"))
        for f in files:
            with open(f, "rb") as fh:  # Python file object: long-path safe on Windows
                for batch in pq.ParquetFile(fh).iter_batches(batch_size=65_536):
                    ri = batch.column("ri").to_numpy()
                    ci = batch.column("ci").to_numpy()
                    x = batch.column("x").flatten().to_numpy(zero_copy_only=False).reshape(-1, n_feat)
                    lo, hi = int(ri.min()), int(ri.max()) + 1
                    block = X[lo:hi]
                    block[ri - lo, ci] = x
                    X[lo:hi] = block
        h5.attrs["features"] = json.dumps(cols)
        h5.attrs["cuts"] = json.dumps([f"{t}={v:g}" for t, v in cuts])
        h5.attrs["feature_set"] = feature_set
        h5.attrs["chars_per_token"] = float(cfg["tokens"]["chars_per_token"])
        h5.attrs["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    shutil.rmtree(fs(tmp_dir), ignore_errors=True)
    return {"file": str(out_file), "runs": n_runs, "cuts": n_cuts, "features": n_feat,
            "bytes": out_file.stat().st_size, "raw_bytes": n_runs * n_cuts * n_feat * 4}
