"""Offline replay of restart policies under an equal token budget.

The labeled corpora log several runs per issue. A policy works through an
issue's runs in a random order with a token budget B:

    none          every attempt runs to its end
    cap_S         an attempt still running after S steps is stopped (step-cap baseline)
    monitor       an attempt is stopped when the calibrated monitor flags it
    monitor_nofa  reference: the monitor's stops of failing runs only (no false alarms)
    oracle        reference: a perfect monitor that stops every failing run at the
                  first checkpoint (features.monitor_checkpoints) and no resolved run

The two reference policies are not deployable; they bound what a better monitor
could gain (policy/issues.py looks at the same question from the data side).

A stopped attempt costs the tokens it spent and cannot succeed; then the next
logged run of the same issue starts. The issue counts as resolved if an attempt
succeeds before the budget runs out (an attempt that does not fit in the
remaining budget is cut off and fails).

Distributed part: issues are grouped and replayed in parallel with
applyInPandas; inside each group the replay over R random orders and every
budget is vectorized with numpy (cumulative sums over permutations).
Confidence intervals: bootstrap over issues on the per-issue success rates.
"""

from __future__ import annotations

import zlib
from functools import partial

import numpy as np
import pandas as pd
from pyspark.sql import Window
from pyspark.sql import functions as F

from ..config import Paths, fs
from ..spark import spark_path

OUT_SCHEMA = ("dataset string, instance_id string, policy string, budget_x double, p_success double, "
              "mean_tokens double, n_runs int")
REFERENCE_POLICIES = ("monitor_nofa", "oracle")


def replay_issue(pdf: pd.DataFrame, budgets: list[float], caps: list[int], permutations: int,
                 seed: int) -> pd.DataFrame:
    """All policies and budgets for one issue (pdf = its logged runs)."""
    n = len(pdf)
    total = pdf["total_cost_chars"].to_numpy(dtype=float)
    ok = pdf["resolved"].to_numpy(dtype=bool)
    unit = float(pdf["unit"].iloc[0])
    key = f"{pdf['dataset'].iloc[0]}|{pdf['instance_id'].iloc[0]}"
    rng = np.random.default_rng(seed + zlib.crc32(key.encode()))
    orders = np.array([rng.permutation(n) for _ in range(permutations)])           # R x n

    policies: dict[str, np.ndarray] = {"none": np.full(n, np.nan)}
    if "stop_cost" in pdf:
        policies["monitor"] = pdf["stop_cost"].to_numpy(dtype=float)
    for s in caps:
        col = f"cap_{s}"
        if col in pdf:
            policies[col] = pdf[col].to_numpy(dtype=float)
    for col in REFERENCE_POLICIES:
        if col in pdf:
            policies[col] = pdf[col].to_numpy(dtype=float)

    rows = []
    for name, stop in policies.items():
        stopped = ~np.isnan(stop)
        cost = np.where(stopped, stop, total)[orders]                                 # R x n
        succ = np.where(stopped, False, ok)[orders]
        cum = np.cumsum(cost, axis=1)
        for bx in budgets:
            b = bx * unit
            within = cum <= b
            win = succ & within
            success = win.any(axis=1)
            first = np.argmax(win, axis=1)
            used = np.where(success, cum[np.arange(len(cum)), first], np.minimum(b, cum[:, -1]))
            rows.append((pdf["dataset"].iloc[0], pdf["instance_id"].iloc[0], name, float(bx),
                         float(success.mean()), float(used.mean()), n))
    return pd.DataFrame(rows, columns=["dataset", "instance_id", "policy", "budget_x", "p_success", "mean_tokens",
                                       "n_runs"])


def bootstrap_ci(values: np.ndarray, reps: int, rng: np.random.Generator, chunk: int = 100) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    means = []
    for start in range(0, reps, chunk):
        idx = rng.integers(0, n, size=(min(chunk, reps - start), n))
        means.append(values[idx].mean(axis=1))
    m = np.concatenate(means)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def simulate(spark, cfg: dict, paths: Paths, log=print) -> pd.DataFrame:
    pc = cfg["policy"]
    budgets = [float(b) for b in pc["budgets_x_median"]]
    caps = [int(s) for s in pc["step_caps"]]
    key = list(pc["issue_key"])

    runs = (spark.read.parquet(spark_path(paths.runs))
            .filter((F.col("label_kind") == "labeled") & F.col("resolved").isNotNull())
            .select("run_id", "dataset", "instance_id", "resolved", "n_steps", "total_cost_chars"))
    dec_path = paths.predictions / "monitor_decisions"
    if fs(dec_path).exists():
        dec = spark.read.parquet(spark_path(dec_path)).select("run_id", "stop_cost")
        runs = (runs.join(dec, "run_id", "left")
                .withColumn("monitor_nofa", F.when(~F.col("resolved"), F.col("stop_cost"))))
    else:
        log("[restart] no monitor decisions found - run `monitor` first; replaying baselines only")

    # Cost so far at every step cap and at the first monitor checkpoint (the oracle's stop).
    first_ck = int(min(int(k) for k in cfg["features"]["monitor_checkpoints"]))
    at = sorted(set(caps) | {first_ck})
    steps = spark.read.parquet(spark_path(paths.steps)).select("run_id", "step_idx", "cum_cost_chars")
    costs_at = (steps.filter(F.col("step_idx").isin([s - 1 for s in at]))
                .groupBy("run_id").pivot("step_idx", [s - 1 for s in at]).agg(F.first("cum_cost_chars")))
    for s in at:
        costs_at = costs_at.withColumnRenamed(str(s - 1), f"at_{s}")
    runs = runs.join(costs_at, "run_id", "left")
    for s in caps:  # a run that ends within S steps is never cut by the cap
        runs = runs.withColumn(f"cap_{s}", F.when(F.col("n_steps") > s, F.col(f"at_{s}")))
    runs = runs.withColumn("oracle", F.when(~F.col("resolved") & (F.col("n_steps") > first_ck),
                                            F.col(f"at_{first_ck}")))
    runs = runs.drop(*[f"at_{s}" for s in at])

    w = Window.partitionBy(*key)
    runs = runs.withColumn("n_runs", F.count(F.lit(1)).over(w)).filter(F.col("n_runs") >= int(pc["min_runs_per_issue"]))
    unit = runs.groupBy("dataset").agg(F.percentile_approx("total_cost_chars", 0.5).cast("double").alias("unit"))
    runs = runs.join(F.broadcast(unit), "dataset")

    fn = partial(replay_issue, budgets=budgets, caps=caps, permutations=int(pc["permutations"]),
                 seed=int(cfg["model"]["seed"]))
    per_issue = runs.groupBy(*key).applyInPandas(fn, OUT_SCHEMA).toPandas()
    # One row per (issue, policy, budget): hundreds of thousands on the real corpus, so it
    # goes to the data directory (not versioned) rather than results/.
    out_path = paths.data / "restart" / "per_issue.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(fs(out_path), "wb") as fh:
        per_issue.to_parquet(fh, index=False)

    rng = np.random.default_rng(int(cfg["model"]["seed"]))
    rows = []
    scopes = [("all", per_issue)] + [(f"dataset={d}", g) for d, g in per_issue.groupby("dataset")]
    for scope, part in scopes:
        base = part[part.policy == "none"].set_index(["dataset", "instance_id", "budget_x"]).p_success
        for (policy, bx), g in part.groupby(["policy", "budget_x"]):
            vals = g.p_success.to_numpy()
            lo, hi = bootstrap_ci(vals, int(pc["bootstrap"]), rng)
            b = base.reindex(pd.MultiIndex.from_frame(g[["dataset", "instance_id", "budget_x"]])).to_numpy()
            rows.append(dict(scope=scope, policy=policy, budget_x=bx, issues=len(g), resolve_rate=float(vals.mean()),
                             ci_low=lo, ci_high=hi, mean_tokens=float(g.mean_tokens.mean()),
                             gain_vs_none=float(vals.mean() / np.nanmean(b) - 1) if np.nanmean(b) else float("nan")))
    out = pd.DataFrame(rows).sort_values(["scope", "budget_x", "policy"])
    out.to_csv(paths.result("restart", "restart.csv"), index=False)
    for bx in budgets:
        sel = out[(out.scope == "all") & (out.budget_x == bx)]
        log(f"[restart] budget {bx:g}x median: " + ", ".join(
            f"{r.policy} {r.resolve_rate:.1%}" for r in sel.itertuples()))
    return out
