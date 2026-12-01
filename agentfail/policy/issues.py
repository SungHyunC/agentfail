"""Why restarts do not pay off: outcomes cluster by issue, and scores mostly rank issues.

A restart helps only if another attempt at the same issue can succeed where the
stopped one would have failed. Two measurements:

1. Outcome clustering (runs table, issues with at least policy.min_runs_per_issue
   logged runs): per corpus, the share of issues that no run resolves, that every
   run resolves, and that some run resolves (the ceiling of any restart policy);
   the chance that another attempt at the same issue succeeds after a failed and
   after a resolved run; and the share of outcome variance explained by the issue
   (one-way ANOVA R^2 of the 0/1 outcome on the issue).
2. Pair AUCs of the out-of-fold monitor scores at analysis.cuts: the AUC over
   all (failed, resolved) pairs of a corpus split into pairs of runs at the same
   issue and pairs from different issues (and pairs at the same issue by the same
   model). A score that mostly recognizes hard issues ranks between-issue pairs
   well and within-issue pairs barely better than chance; only the within-issue
   ranking can tell which attempt at an issue is worth continuing.

The restart replay (policy/restart.py) adds two reference policies for the same
question: the monitor without its false alarms, and a perfect monitor that stops
every failing run at the first checkpoint.

Distributed part: per-issue counts with a Spark groupBy; the pair AUCs as one
applyInPandas task per (corpus, cut), ranks computed per issue inside the task.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from ..config import Paths
from ..spark import spark_path

PAIR_SCHEMA = ("dataset string, k int, runs double, auc_all double, auc_within_issue double, "
               "auc_between_issues double, auc_within_issue_model double, pairs_all double, pairs_within_issue double, "
               "pairs_within_issue_model double, mixed_issues double")
PAIR_COLUMNS = [c.split()[0] for c in PAIR_SCHEMA.split(", ")]


def issue_outcomes(per_issue: pd.DataFrame) -> pd.DataFrame:
    """per_issue: one row per issue with dataset, n (logged runs) and s (resolved runs); one row per scope."""
    rows = []
    per_issue = per_issue[per_issue.n >= 2]               # "another attempt" needs a second run
    for scope, g in [("all", per_issue)] + [(f"dataset={d}", x) for d, x in per_issue.groupby("dataset")]:
        n = g.n.to_numpy(dtype=float)
        s = g.s.to_numpy(dtype=float)
        f = n - s
        total_n, total_s = n.sum(), s.sum()
        p = total_s / total_n if total_n else math.nan
        within = float((s * (n - s) / n).sum())            # sum over issues of n_i p_i (1 - p_i)
        total = total_n * p * (1 - p)
        rows.append(dict(
            scope=scope, issues=int(len(g)), runs=int(total_n), median_runs_per_issue=float(np.median(n)),
            resolve_rate=p, share_never=float((s == 0).mean()), share_always=float((s == n).mean()),
            share_mixed=float(((s > 0) & (s < n)).mean()), any_success=float((s > 0).mean()),
            # another, randomly chosen logged run of the same issue succeeds
            p_other_after_fail=float((f * s / (n - 1)).sum() / f.sum()) if f.sum() else math.nan,
            p_other_after_success=float((s * (s - 1) / (n - 1)).sum() / total_s) if total_s else math.nan,
            issue_r2=float(1 - within / total) if total else math.nan))
    return pd.DataFrame(rows)


def _u_by(df: pd.DataFrame, keys: list[str]) -> tuple[float, float, int]:
    """Mann-Whitney U over (failed, resolved) pairs inside each key group: (sum U, pairs, groups with pairs)."""
    r = df.groupby(keys, sort=False).p_fail.rank(method="average")
    g = df.assign(r=r, rf=r * df.label).groupby(keys, sort=False)
    nf = g.label.sum()
    nr = g.size() - nf
    u = g.rf.sum() - nf * (nf + 1) / 2
    pairs = nf * nr
    return float(u.sum()), float(pairs.sum()), int((pairs > 0).sum())


def pair_aucs(pdf: pd.DataFrame) -> pd.DataFrame:
    """One corpus at one cut (columns instance_id, model, label = 1 if failed, p_fail): pair AUCs."""
    d, k = str(pdf.dataset.iloc[0]), int(pdf.k.iloc[0])
    y = pdf.label.to_numpy()
    nf = float(y.sum())
    nr = float(len(y) - nf)
    if nf == 0 or nr == 0:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    r = pdf.p_fail.rank(method="average").to_numpy()
    u_all = float(r[y == 1].sum() - nf * (nf + 1) / 2)
    p_all = nf * nr
    u_i, p_i, mixed = _u_by(pdf, ["instance_id"])
    u_im, p_im, _ = _u_by(pdf, ["instance_id", "model"])

    def ratio(a: float, b: float) -> float:
        return a / b if b else math.nan

    return pd.DataFrame([(d, k, float(len(y)), u_all / p_all, ratio(u_i, p_i), ratio(u_all - u_i, p_all - p_i),
                          ratio(u_im, p_im), p_all, p_i, p_im, float(mixed))], columns=PAIR_COLUMNS)


def issue_analysis(spark, cfg: dict, paths: Paths, log: Callable[[str], None] = print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Writes results/issues/outcomes.csv and results/issues/pair_auc.csv."""
    key = list(cfg["policy"]["issue_key"])
    runs = (spark.read.parquet(spark_path(paths.runs))
            .filter((F.col("label_kind") == "labeled") & F.col("resolved").isNotNull()))
    per_issue = (runs.groupBy(*key).agg(F.count(F.lit(1)).alias("n"), F.sum(F.col("resolved").cast("int")).alias("s"))
                 .filter(F.col("n") >= int(cfg["policy"]["min_runs_per_issue"])).toPandas())
    outcomes = issue_outcomes(per_issue)
    outcomes.to_csv(paths.result("issues", "outcomes.csv"), index=False)
    for r in outcomes.itertuples():
        log(f"[issues] {r.scope:<30} {r.issues:>6,} issues: never resolved {r.share_never:.1%}, always {r.share_always:.1%}; "
            f"another attempt succeeds {r.p_other_after_fail:.1%} after a failure vs {r.p_other_after_success:.1%} "
            f"after a success (resolve rate {r.resolve_rate:.1%}); issue explains {r.issue_r2:.0%} of the variance")

    ks = sorted({int(k) for k in cfg["analysis"]["cuts"]} & {int(k) for k in cfg["features"]["monitor_checkpoints"]})
    oof = paths.predictions / "oof"
    preds = (spark.read.parquet(spark_path(oof))
             .filter((F.col("cut_type") == "k") & F.col("cut_value").isin([float(k) for k in ks]))
             .select("run_id", F.col("cut_value").cast("int").alias("k"), "p_fail"))
    rows = (preds.join(runs.select("run_id", "dataset", "instance_id", "model", F.col("fail").cast("int").alias("label")),
                       "run_id")
            .withColumn("model", F.coalesce(F.col("model"), F.lit(""))))
    pairs = rows.groupBy("dataset", "k").applyInPandas(pair_aucs, PAIR_SCHEMA).toPandas()
    pairs = pairs.sort_values(["dataset", "k"]).reset_index(drop=True)
    pairs.to_csv(paths.result("issues", "pair_auc.csv"), index=False)
    for r in pairs.itertuples():
        log(f"[issues] k={r.k:<3} {r.dataset:<22} AUC all pairs {r.auc_all:.3f}, same issue {r.auc_within_issue:.3f} "
            f"({r.pairs_within_issue:,.0f} pairs in {r.mixed_issues:,.0f} issues), different issues "
            f"{r.auc_between_issues:.3f}, same issue and model {r.auc_within_issue_model:.3f}")
    return outcomes, pairs
