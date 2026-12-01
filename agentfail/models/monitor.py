"""Online monitor: calibrate stop thresholds at a target false-positive rate, measure token savings.

The monitor checks a run at the checkpoints k in features.monitor_checkpoints
and stops it at the first k where the out-of-fold failure probability p_k
exceeds a threshold tau_k. A *false positive* is stopping a run that would
have resolved.

Calibration: tau_k is the (1 - alpha) quantile of p_k among resolved runs that
reach k, with one alpha shared by all checkpoints; alpha is found by bisection
so that the overall FPR (resolved runs stopped at any checkpoint) equals the
target. Thresholds are calibrated on one repository-disjoint half and evaluated
on the other, then the halves swap (cross-fitting), so no run is scored with a
threshold tuned on itself.

Token savings = 1 - (tokens used with the monitor) / (tokens used without),
where a stopped run costs what it spent up to and including step k.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from ..config import Paths
from ..spark import spark_path


def load_frames(spark, paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(checkpoints, runs) as pandas: one row per (run, checkpoint) with p_fail and cost so far."""
    preds = spark.read.parquet(spark_path(paths.predictions / "oof")).filter(F.col("cut_type") == "k")
    steps = spark.read.parquet(spark_path(paths.steps)).select("run_id", "step_idx", "cum_cost_chars")
    runs = (spark.read.parquet(spark_path(paths.runs))
            .filter((F.col("label_kind") == "labeled") & F.col("fail").isNotNull())
            .select("run_id", "dataset", "framework", "repo", "instance_id", "fail", "n_steps", "total_cost_chars"))
    ck = (preds.withColumn("step_idx", (F.col("cut_value") - 1).cast("int"))
          .join(steps, ["run_id", "step_idx"])
          .select("run_id", F.col("cut_value").cast("int").alias("k"), "p_fail",
                  F.col("cum_cost_chars").alias("cost_at_k")))
    runs = runs.withColumn("half", F.pmod(F.xxhash64(F.coalesce(F.col("repo"), F.lit("")), F.lit(1)), F.lit(2)).cast("int"))
    return ck.toPandas(), runs.toPandas()


def thresholds(ck: pd.DataFrame, runs: pd.DataFrame, alpha: float) -> dict[int, float]:
    resolved_ids = runs.loc[runs.fail == 0, "run_id"]
    res = ck[ck.run_id.isin(resolved_ids)]
    if res.empty:
        return {}
    return res.groupby("k").p_fail.quantile(1.0 - alpha).to_dict()


def first_flags(ck: pd.DataFrame, tau: dict[int, float]) -> pd.DataFrame:
    """Earliest checkpoint per run where p_fail > tau_k: columns run_id, flag_k, stop_cost."""
    t = ck.k.map(tau).fillna(np.inf)
    hit = ck[ck.p_fail.to_numpy() > t.to_numpy()]
    if hit.empty:
        return pd.DataFrame(columns=["run_id", "flag_k", "stop_cost"])
    first = hit.sort_values(["run_id", "k"]).groupby("run_id", as_index=False).first()
    return first.rename(columns={"k": "flag_k", "cost_at_k": "stop_cost"})[["run_id", "flag_k", "stop_cost"]]


def fpr_of(ck: pd.DataFrame, runs: pd.DataFrame, alpha: float) -> float:
    flags = first_flags(ck, thresholds(ck, runs, alpha))
    resolved = runs.loc[runs.fail == 0, "run_id"]
    return float(resolved.isin(flags.run_id).mean()) if len(resolved) else 0.0


def calibrate(ck: pd.DataFrame, runs: pd.DataFrame, target_fpr: float, iters: int = 40) -> tuple[float, dict]:
    """Largest per-checkpoint alpha whose overall FPR stays <= target (bisection)."""
    lo, hi = 0.0, min(1.0, target_fpr)  # overall FPR >= per-checkpoint alpha
    for _ in range(iters):
        mid = (lo + hi) / 2
        if fpr_of(ck, runs, mid) <= target_fpr:
            lo = mid
        else:
            hi = mid
    return lo, thresholds(ck, runs, lo)


def apply_policy(ck: pd.DataFrame, runs: pd.DataFrame, tau: dict) -> pd.DataFrame:
    flags = first_flags(ck, tau)
    out = runs.merge(flags, on="run_id", how="left")
    out["stopped"] = out.flag_k.notna()
    out["used_cost"] = np.where(out.stopped, out.stop_cost, out.total_cost_chars)
    return out


def summarize(dec: pd.DataFrame) -> dict:
    total = float(dec.total_cost_chars.sum())
    failed = dec[dec.fail == 1]
    resolved = dec[dec.fail == 0]
    return {
        "runs": int(len(dec)),
        "fpr": float(resolved.stopped.mean()) if len(resolved) else float("nan"),
        "tpr": float(failed.stopped.mean()) if len(failed) else float("nan"),
        "token_savings": 1.0 - float(dec.used_cost.sum()) / total if total else float("nan"),
        "savings_on_failed": (1.0 - float(failed.used_cost.sum()) / float(failed.total_cost_chars.sum())
                              if len(failed) and failed.total_cost_chars.sum() else float("nan")),
        "resolved_lost_share": float((dec.stopped & (dec.fail == 0)).mean()),
        "median_stop_k": float(dec.loc[dec.stopped, "flag_k"].median()) if dec.stopped.any() else float("nan"),
    }


def cross_fit(ck: pd.DataFrame, runs: pd.DataFrame, target_fpr: float) -> tuple[pd.DataFrame, list[dict]]:
    """Calibrate on one half, apply to the other; returns decisions for every run plus per-half info."""
    decisions, info = [], []
    for cal_half in (0, 1):
        cal_runs, ev_runs = runs[runs.half == cal_half], runs[runs.half != cal_half]
        alpha, tau = calibrate(ck[ck.run_id.isin(cal_runs.run_id)], cal_runs, target_fpr)
        dec = apply_policy(ck[ck.run_id.isin(ev_runs.run_id)], ev_runs, tau)
        decisions.append(dec)
        info.append({"calibrated_on_half": cal_half, "alpha": alpha, "thresholds": tau})
    return pd.concat(decisions, ignore_index=True), info


def token_savings(spark, cfg: dict, paths: Paths, log=print) -> pd.DataFrame:
    """Savings table over the FPR grid; saves monitor decisions at the target FPR for the restart replay.

    model.monitor_calibration = per_dataset (default): thresholds are calibrated within each
    corpus, so every corpus is held to the target FPR. A pooled calibration lets the corpus
    with the highest failure rate (nebius, 83%) absorb the stops: in our data it reached a
    22% false-positive rate there while SWE-rebench runs were almost never stopped.
    """
    ck, runs = load_frames(spark, paths)
    target = float(cfg["model"]["target_fpr"])
    grid = sorted(set(float(x) for x in cfg["model"]["fpr_grid"]) | {target})
    mode = cfg["model"].get("monitor_calibration", "per_dataset")
    if mode == "per_dataset":
        groups = [(d, runs[runs.dataset == d]) for d in sorted(runs.dataset.unique())]
    elif mode == "pooled":
        groups = [("all", runs)]
    else:
        raise ValueError(f"unknown model.monitor_calibration {mode!r} (per_dataset|pooled)")
    rows = []
    for fpr in grid:
        decs, infos = [], {}
        for name, part_runs in groups:
            dec_g, info = cross_fit(ck[ck.run_id.isin(part_runs.run_id)], part_runs, fpr)
            decs.append(dec_g)
            infos[name] = info
        dec = pd.concat(decs, ignore_index=True)
        for scope, part in [("all", dec)] + [(f"dataset={d}", g) for d, g in dec.groupby("dataset")] \
                + [(f"framework={f}", g) for f, g in dec.groupby("framework")]:
            rows.append({"target_fpr": fpr, "scope": scope, **summarize(part)})
        if fpr == target:
            keep = dec[["run_id", "flag_k", "stop_cost", "stopped"]].copy()
            spark.createDataFrame(keep.astype({"flag_k": "float64", "stop_cost": "float64"})) \
                .write.mode("overwrite").parquet(spark_path(paths.predictions / "monitor_decisions"))
            # Thresholds per calibration group (corpus), checkpoint and half (runs of half h are
            # judged with the thresholds calibrated on the other half); used by `agentfail replay`.
            paths.result("monitor", "thresholds.json").write_text(json.dumps(
                {"target_fpr": fpr, "calibration": mode,
                 "half_formula": "pmod(xxhash64(coalesce(repo, ''), 1), 2)",
                 "groups": {name: [{"calibrated_on_half": i["calibrated_on_half"], "alpha": i["alpha"],
                                    "thresholds": {str(int(k)): float(v) for k, v in i["thresholds"].items()}}
                                   for i in info] for name, info in infos.items()}}, indent=2), encoding="utf-8")
        overall = next(r for r in rows if r["target_fpr"] == fpr and r["scope"] == "all")
        log(f"[monitor] target FPR {fpr:.0%}: realized FPR {overall['fpr']:.1%}, TPR {overall['tpr']:.1%}, "
            f"token savings {overall['token_savings']:.1%}")
    out = pd.DataFrame(rows)
    out.to_csv(paths.result("monitor", "token_savings.csv"), index=False)
    return out
