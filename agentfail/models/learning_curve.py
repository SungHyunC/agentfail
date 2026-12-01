"""Learning curve: does more training data still improve failure prediction?

For the prefix cuts in analysis.cuts (k steps), the monitor's feature set is
refitted on growing random subsets of the training folds and always scored on
the whole held-out fold, so every point of a curve is measured on the same test
runs. The subsets are nested: each run gets a fixed pseudo-random number u in
[0, 1), and the subset for fraction f holds the training runs with u < f, so a
run in the 1 % subset is also in the 2 % subset. Folds are the
repository-disjoint folds of `train`; AUC is reported pooled and within each
corpus.

Distributed part: each cut's feature rows are replicated once per fraction (a
cross join with a broadcast list of fractions) and grouped by (cut, fraction);
every group is one Spark task that fits all folds and algorithms with
scikit-learn on one core, so the (cut, fraction) fits run side by side.
"""

from __future__ import annotations

import math
import time
from functools import partial
from typing import Callable

import pandas as pd
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from ..config import Paths
from ..features.prefix import FEATURE_SETS

SCHEMA = ("cut_value double, fraction double, algo string, fold int, scope string, auc double, pr_auc double, "
          "n_train double, n_test double, seconds double")
COLUMNS = [c.split()[0] for c in SCHEMA.split(", ")]


def subset_key(run_id: Column) -> Column:
    """A fixed pseudo-random number in [0, 1) per run; the subset for fraction f keeps runs with u < f."""
    return F.pmod(F.xxhash64(run_id, F.lit("learning-curve")), F.lit(1_000_000)) / F.lit(1_000_000.0)


def fit_fraction(pdf: pd.DataFrame, cols: list[str], algos: list[str], cfg: dict) -> pd.DataFrame:
    """All folds and algorithms of one (cut, fraction) group (runs inside a Python worker, one core)."""
    from threadpoolctl import threadpool_limits

    from .tasks import _fit_predict, _valid_folds
    from .train import metrics_by_scope

    cv, frac = float(pdf.cut_value.iloc[0]), float(pdf.fraction.iloc[0])
    rows: list[dict] = []
    with threadpool_limits(1):        # one core per task: the groups already fill the machine
        for f in _valid_folds(pdf):
            test = pdf[pdf.fold == f]
            train = pdf[(pdf.fold != f) & (pdf.u < frac)]
            if train.label.nunique() < 2:
                continue
            for algo in algos:
                t0 = time.time()
                p = _fit_predict(train, test, cols, algo, cfg)
                secs = time.time() - t0
                scored = pd.DataFrame({"dataset": test.dataset.to_numpy(), "label": test.label.to_numpy(),
                                       "p_fail": p})
                for m in metrics_by_scope(scored):
                    rows.append(dict(cut_value=cv, fraction=frac, algo=algo, fold=int(f), scope=m["scope"],
                                     auc=m["auc"], pr_auc=m["pr_auc"], n_train=float(len(train)),
                                     n_test=float(m["n_test"]), seconds=secs))
    return pd.DataFrame(rows, columns=COLUMNS)


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean over folds per (scope, cut, algorithm, fraction), with the gap to the full-data AUC."""
    if folds.empty:
        return folds
    keys = ["scope", "cut_value", "algo"]
    out = (folds.groupby(keys + ["fraction"])
           .agg(auc=("auc", "mean"), auc_sd=("auc", "std"), pr_auc=("pr_auc", "mean"), n_train=("n_train", "mean"),
                seconds=("seconds", "mean"), folds=("fold", "nunique"))
           .reset_index())
    full = out.loc[out.groupby(keys).fraction.idxmax(), keys + ["auc"]].rename(columns={"auc": "auc_full"})
    out = out.merge(full, on=keys, how="left")
    out["gap_to_full"] = out.auc_full - out.auc
    return out


def plateau(summary: pd.DataFrame, tolerance: float = 0.01) -> pd.DataFrame:
    """Per (scope, cut, algorithm): the smallest fraction whose AUC is within `tolerance` of the full-data AUC."""
    rows = []
    for (scope, cv, algo), g in summary.groupby(["scope", "cut_value", "algo"]):
        g = g.sort_values("fraction")
        ok = g[g.gap_to_full <= tolerance]
        first = ok.iloc[0] if len(ok) else g.iloc[-1]
        rows.append(dict(scope=scope, cut_value=cv, algo=algo, tolerance=tolerance,
                         auc_smallest=float(g.auc.iloc[0]), n_train_smallest=float(g.n_train.iloc[0]),
                         auc_full=float(g.auc.iloc[-1]), n_train_full=float(g.n_train.iloc[-1]),
                         plateau_fraction=float(first.fraction), plateau_n_train=float(first.n_train)))
    return pd.DataFrame(rows)


def learning_curve(features: DataFrame, cfg: dict, paths: Paths, log: Callable[[str], None] = print) -> pd.DataFrame:
    """Fits every (cut, fraction, fold, algorithm); writes results/learning_curve/*.csv."""
    from .train import labeled_frame

    a = cfg["analysis"]
    ks = sorted(float(k) for k in a["cuts"])
    fracs = sorted(float(f) for f in a["learning_fractions"])
    algos = [str(x) for x in (a.get("learning_algos") or [cfg["model"]["monitor_algo"]])]
    cols = FEATURE_SETS[cfg["model"]["monitor_feature_set"]]
    df = (labeled_frame(features, cfg)
          .filter((F.col("cut_type") == "k") & F.col("cut_value").isin(ks))
          .select("run_id", "dataset", "cut_value", "fold", "label", subset_key(F.col("run_id")).alias("u"), *cols))
    fractions = df.sparkSession.createDataFrame([(f,) for f in fracs], "fraction double")
    fn = partial(fit_fraction, cols=cols, algos=algos, cfg=cfg)
    t0 = time.time()
    folds = df.crossJoin(F.broadcast(fractions)).groupBy("cut_value", "fraction").applyInPandas(fn, SCHEMA).toPandas()
    log(f"[learning-curve] {len(ks)} cuts x {len(fracs)} fractions x {len(algos)} algorithms fitted as Spark tasks "
        f"in {time.time() - t0:.0f}s")
    folds.to_csv(paths.result("learning_curve", "folds.csv"), index=False)
    summary = summarize(folds)
    summary.to_csv(paths.result("learning_curve", "summary.csv"), index=False)
    if summary.empty:
        log("[learning-curve] no fits (too little data per fold)")
        return summary
    flat = plateau(summary)
    flat.to_csv(paths.result("learning_curve", "plateau.csv"), index=False)
    for r in flat[flat.scope != "all"].itertuples():
        log(f"[learning-curve] k={r.cut_value:g} {r.algo:<3} {r.scope.split('=', 1)[1]:<22} AUC {r.auc_smallest:.3f} "
            f"with {r.n_train_smallest:,.0f} training runs -> {r.auc_full:.3f} with {r.n_train_full:,.0f}; within "
            f"0.01 of full from {r.plateau_n_train:,.0f} runs ({r.plateau_fraction:.1%})"
            if not math.isnan(r.auc_full) else f"[learning-curve] k={r.cut_value:g} {r.algo} {r.scope}: no AUC")
    return summary
