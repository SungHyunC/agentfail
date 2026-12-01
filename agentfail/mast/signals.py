"""Do the cheap behavioral signals line up with MAST failure modes?

MAST-Data (mcemri/MAST-Data) has 1,642 multi-agent traces annotated with 14
failure modes. NOTE (dataset card): those annotations come from an LLM judge;
only MAD_human_labelled_dataset.json (19 traces) is human-labelled.

Traces are free-form logs, so the coding-agent features are re-expressed at the
text level with Spark SQL: repetition (duplicate lines, MinHash near-duplicate
chunks), error density, verification mentions, termination markers, length.
For every (signal, failure mode) pair the AUC of the raw signal is reported:
0.5 = unrelated, >0.5 = higher signal goes with the failure mode.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from ..config import Paths
from ..features.minhash import near_duplicate_steps
from ..spark import spark_path

CODES = ["1.1", "1.2", "1.3", "1.4", "1.5", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "3.1", "3.2", "3.3"]
NAMES = {
    "1.1": "Disobey task specification", "1.2": "Disobey role specification", "1.3": "Step repetition",
    "1.4": "Loss of conversation history", "1.5": "Unaware of termination conditions",
    "2.1": "Conversation reset", "2.2": "Fail to ask for clarification", "2.3": "Task derailment",
    "2.4": "Information withholding", "2.5": "Ignored other agent's input", "2.6": "Reasoning-action mismatch",
    "3.1": "Premature termination", "3.2": "No or incomplete verification", "3.3": "Incorrect verification",
}
SIGNALS = ["log_chars", "dup_line_ratio", "near_dup_chunk_ratio", "error_per_10k", "verify_per_10k",
           "test_per_10k", "has_termination"]


def read_mast(spark, path: Path) -> DataFrame:
    with open(path, "rb") as f:
        head = f.read(4096).lstrip()
    multiline = head[:1] == b"["          # one JSON array (vs JSON lines)
    return spark.read.option("multiLine", multiline).json(spark_path(path))


def trace_signals(df: DataFrame, cfg: dict, chunk_chars: int = 400) -> DataFrame:
    t = F.coalesce(F.col("trace.trajectory"), F.lit(""))
    n = F.greatest(F.length(t), F.lit(1)).cast("double")
    lines = F.filter(F.transform(F.split(t, "\n"), lambda l: F.trim(l)), lambda l: F.length(l) >= 20)
    base = df.select(
        F.concat_ws(":", F.col("mas_name"), F.col("benchmark_name"), F.col("trace_id").cast("string")).alias("run_id"),
        "mas_name", "llm_name", "benchmark_name",
        *[F.col("mast_annotation").getField(c).cast("int").alias("fm_" + c.replace(".", "_")) for c in CODES],
        F.log1p(n).alias("log_chars"),
        (1 - F.size(F.array_distinct(lines)) / F.greatest(F.size(lines), F.lit(1))).alias("dup_line_ratio"),
        (F.size(F.regexp_extract_all(t, F.lit(r"(Traceback|Error|Exception)"), 0)) * 1e4 / n).alias("error_per_10k"),
        (F.size(F.regexp_extract_all(t, F.lit(r"(?i)\b(verif\w*|check(ed|ing)?|review(ed|ing)?)\b"), 0)) * 1e4 / n)
        .alias("verify_per_10k"),
        (F.size(F.regexp_extract_all(t, F.lit(r"(?i)\b(tests?|pytest|unittest|assert\w*)\b"), 0)) * 1e4 / n)
        .alias("test_per_10k"),
        t.rlike(r"(?i)(terminate|task (is )?completed|<info> finished|all done)").cast("double").alias("has_termination"),
        t.alias("text"),
    )
    # Near-duplicate chunks: reuse the step-level MinHash with chunks as "steps".
    pieces = F.regexp_extract_all(F.col("text"), F.lit(r"[\s\S]{1,%d}" % chunk_chars), 0)
    chunks = base.select("run_id", F.posexplode(pieces).alias("step_idx", "cmd"))
    nd = near_duplicate_steps(chunks, cfg, text_col="cmd")
    ratio = (chunks.join(nd, ["run_id", "step_idx"], "left")
             .groupBy("run_id").agg(F.avg(F.coalesce(F.col("near_dup").cast("double"), F.lit(0.0))).alias("near_dup_chunk_ratio")))
    return base.drop("text").join(ratio, "run_id", "left").fillna({"near_dup_chunk_ratio": 0.0})


def signal_auc(pdf: pd.DataFrame) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score

    rows = []
    for code in CODES:
        col = "fm_" + code.replace(".", "_")
        sub = pdf[pdf[col].notna()]
        y = sub[col].astype(int).to_numpy()
        prevalence = float(y.mean()) if len(y) else float("nan")
        for sig in SIGNALS:
            x = sub[sig].astype(float).to_numpy()
            auc = roc_auc_score(y, x) if 0 < y.sum() < len(y) else float("nan")
            rows.append(dict(code=code, failure_mode=NAMES[code], signal=sig, auc=auc, prevalence=prevalence,
                             n=int(len(y))))
    return pd.DataFrame(rows)


def run_mast(spark, cfg: dict, paths: Paths, json_path: Path, log=print) -> pd.DataFrame:
    sig = trace_signals(read_mast(spark, json_path), cfg).toPandas()
    sig.to_csv(paths.result("mast", "trace_signals.csv"), index=False)
    out = signal_auc(sig)
    out.to_csv(paths.result("mast", "signal_auc.csv"), index=False)
    best = out.dropna().assign(dist=lambda d: (d.auc - 0.5).abs()).sort_values("dist", ascending=False).head(5)
    for r in best.itertuples():
        log(f"[mast] {r.code} {r.failure_mode:<36} ~ {r.signal:<22} AUC {r.auc:.3f} (prevalence {r.prevalence:.1%})")
    return out
