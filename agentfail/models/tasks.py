"""Task-parallel model fitting: one Spark task per prefix cut fits all of that cut's models.

Each cut's training set is small (at most 223K runs x ~60 features), but there are
~23 cuts x 5 folds x up to 4 models. Spark ML fits one model as many small
distributed jobs (a gradient-boosted tree runs one per tree level), which on a
single machine is mostly scheduling overhead: 14 minutes for one cut's five GBT
folds in our run. Here Spark distributes the *fits* instead: feature rows are
grouped by cut, `groupBy(cut).applyInPandas` hands each group to a Python worker,
and scikit-learn fits every fold and model of that cut on one core. The cuts run
side by side on all cores (the pattern of MLlib's parallel cross-validation, with
the whole training set of a fit inside one task).

Models: logistic regression (standardized features) and histogram gradient
boosting (scikit-learn's HistGradientBoostingClassifier, LightGBM-style).
"""

from __future__ import annotations

import math
import shutil
import time
from functools import partial
from typing import Callable

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from ..config import Paths, fs
from ..features.prefix import ALL_FEATURES, FEATURE_SETS
from ..spark import spark_path

RESULT_SCHEMA = ("kind string, cut_type string, cut_value double, feature_set string, algo string, fold int, "
                 "scope string, auc double, pr_auc double, n_test double, pos_rate double, seconds double, "
                 "run_id string, p_fail double")
RESULT_COLUMNS = [c.split()[0] for c in RESULT_SCHEMA.split(", ")]
TRANSFER_SCHEMA = ("cut_type string, cut_value double, feature_set string, algo string, train string, test string, "
                   "auc double, pr_auc double, in_domain_auc double, n_train double, n_test double")


def make_model(algo: str, cfg: dict):
    """A scikit-learn classifier for `algo` (lr | gbt) with the settings in model.lr / model.hgb."""
    m = cfg["model"]
    if algo == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        p = m["lr"]
        return make_pipeline(StandardScaler(), LogisticRegression(C=float(p.get("C", 1.0)),
                                                                  max_iter=int(p["max_iter"])))
    if algo == "gbt":
        from sklearn.ensemble import HistGradientBoostingClassifier

        p = m["hgb"]
        return HistGradientBoostingClassifier(
            max_iter=int(p["max_iter"]), learning_rate=float(p["learning_rate"]),
            max_leaf_nodes=int(p["max_leaf_nodes"]), min_samples_leaf=int(p["min_samples_leaf"]),
            l2_regularization=float(p["l2_regularization"]), early_stopping=False, random_state=int(m["seed"]))
    raise ValueError(f"unknown algo {algo!r} (lr|gbt)")


def _valid_folds(pdf: pd.DataFrame) -> list[int]:
    """Folds whose test side and training side both contain both classes."""
    tot_n, tot_p = len(pdf), float(pdf.label.sum())
    out = []
    for f, g in pdf.groupby("fold"):
        n, p = len(g), float(g.label.sum())
        if 0 < p < n and 0 < tot_p - p < tot_n - n:
            out.append(int(f))
    return sorted(out)


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], algo: str, cfg: dict) -> np.ndarray:
    model = make_model(algo, cfg)
    model.fit(train[cols].to_numpy(dtype=np.float64), train.label.to_numpy(dtype=np.int64))
    return model.predict_proba(test[cols].to_numpy(dtype=np.float64))[:, 1]


def fit_cut(pdf: pd.DataFrame, jobs_by_cut: dict, cfg: dict, monitor: tuple, monitor_ks: set) -> pd.DataFrame:
    """All folds x models of one cut (runs inside a Python worker, single-threaded)."""
    from threadpoolctl import threadpool_limits

    from .train import metrics_by_scope

    ct, cv = str(pdf.cut_type.iloc[0]), float(pdf.cut_value.iloc[0])
    jobs = jobs_by_cut.get((ct, cv), [])
    folds = _valid_folds(pdf)
    parts: list[pd.DataFrame] = []
    if len(folds) < 2 or not jobs:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    with threadpool_limits(1):        # one core per task: the cuts already fill the machine
        for fset, algo in jobs:
            cols = FEATURE_SETS[fset]
            for f in folds:
                train, test = pdf[pdf.fold != f], pdf[pdf.fold == f]
                t0 = time.time()
                p = _fit_predict(train, test, cols, algo, cfg)
                secs = time.time() - t0
                scored = pd.DataFrame({"dataset": test.dataset.to_numpy(), "label": test.label.to_numpy(),
                                       "p_fail": p})
                met = pd.DataFrame(metrics_by_scope(scored))
                met = met.assign(kind="metric", cut_type=ct, cut_value=cv, feature_set=fset, algo=algo, fold=f,
                                 seconds=secs, run_id=None, p_fail=np.nan)
                parts.append(met)
                if ct == "k" and cv in monitor_ks and (fset, algo) == monitor:
                    parts.append(pd.DataFrame({
                        "kind": "oof", "cut_type": ct, "cut_value": cv, "feature_set": fset, "algo": algo, "fold": f,
                        "scope": None, "auc": np.nan, "pr_auc": np.nan, "n_test": np.nan, "pos_rate": np.nan,
                        "seconds": np.nan, "run_id": test.run_id.to_numpy(), "p_fail": p}))
    out = pd.concat(parts, ignore_index=True)[RESULT_COLUMNS]
    return out.astype({"fold": "int32", "n_test": "float64"})


def _feature_rows(df: DataFrame, cuts: list[tuple[str, float]], extra: tuple[str, ...] = ()) -> DataFrame:
    spark = df.sparkSession
    keep = spark.createDataFrame([(t, float(v)) for t, v in cuts], "cut_type string, cut_value double")
    return (df.join(F.broadcast(keep), ["cut_type", "cut_value"])
              .select("run_id", "dataset", *extra, "cut_type", "cut_value", "fold", "label", *ALL_FEATURES))


def train_curves_tasks(df: DataFrame, cfg: dict, paths: Paths, jobs_by_cut: dict, monitor: tuple,
                       log: Callable[[str], None] = print) -> pd.DataFrame:
    """Fits every (cut, feature set, algorithm, fold) as Spark tasks; returns the per-fold metric rows."""
    monitor_ks = {float(k) for k in cfg["features"]["monitor_checkpoints"]}
    data = _feature_rows(df, list(jobs_by_cut))
    fn = partial(fit_cut, jobs_by_cut=jobs_by_cut, cfg=cfg, monitor=monitor, monitor_ks=monitor_ks)
    t0 = time.time()
    res = data.groupBy("cut_type", "cut_value").applyInPandas(fn, RESULT_SCHEMA).cache()
    metrics = res.filter(F.col("kind") == "metric").drop("kind", "run_id", "p_fail").toPandas()
    log(f"[train] {len(jobs_by_cut)} cuts fitted as parallel Spark tasks in {time.time() - t0:.0f}s")
    oof_path = paths.predictions / "oof"
    shutil.rmtree(fs(oof_path), ignore_errors=True)
    (res.filter(F.col("kind") == "oof").select("run_id", "cut_type", "cut_value", "fold", "p_fail")
        .write.mode("overwrite").parquet(spark_path(oof_path)))
    res.unpersist()
    metrics["fold"] = metrics["fold"].astype(int)
    metrics["n_test"] = metrics["n_test"].astype(int)
    for (ct, cv, fset, algo), g in metrics.groupby(["cut_type", "cut_value", "feature_set", "algo"], sort=True):
        pooled = g[g.scope == "all"].auc.mean()
        within = ", ".join(f"{s.split('=', 1)[1]} {x.auc.mean():.3f}" for s, x in g[g.scope != "all"].groupby("scope"))
        log(f"[train] {ct}={cv:g} {fset:<14} {algo:<3} AUC {pooled:.3f} (within: {within}; "
            f"{g[g.scope == 'all'].fold.nunique()} folds, fit {g.seconds.sum():.0f}s)")
    return metrics[["cut_type", "cut_value", "feature_set", "algo", "fold", "scope", "auc", "pr_auc", "n_test",
                    "pos_rate", "seconds"]]


def transfer_cut(pdf: pd.DataFrame, cfg: dict, algo: str, fset_of: dict) -> pd.DataFrame:
    """Cross-framework transfer for one cut: train on one framework, test on another."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from threadpoolctl import threadpool_limits

    ct, cv = str(pdf.cut_type.iloc[0]), float(pdf.cut_value.iloc[0])
    fset = fset_of[ct]
    cols = FEATURE_SETS[fset]
    rows = []
    frameworks = sorted(pdf.framework.unique())
    with threadpool_limits(1):
        for dst in frameworks:
            target = pdf[pdf.framework == dst]
            if target.label.nunique() < 2:
                continue
            ref = []
            for f in _valid_folds(target):            # in-domain, repository-disjoint reference
                p = _fit_predict(target[target.fold != f], target[target.fold == f], cols, algo, cfg)
                ref.append(roc_auc_score(target[target.fold == f].label, p))
            for src in frameworks:
                train = pdf[pdf.framework == src]
                if src == dst or train.label.nunique() < 2:
                    continue
                p = _fit_predict(train, target, cols, algo, cfg)
                rows.append(dict(cut_type=ct, cut_value=cv, feature_set=fset, algo=algo, train=src, test=dst,
                                 auc=roc_auc_score(target.label, p), pr_auc=average_precision_score(target.label, p),
                                 in_domain_auc=float(np.mean(ref)) if ref else math.nan,
                                 n_train=float(len(train)), n_test=float(len(target))))
    return pd.DataFrame(rows, columns=[c.split()[0] for c in TRANSFER_SCHEMA.split(", ")])


def transfer_tasks(df: DataFrame, cfg: dict, cuts: list[tuple[str, float]], algo: str) -> pd.DataFrame:
    fset_of = {"k": "behavior", "frac": "behavior_rates"}
    data = _feature_rows(df, cuts, extra=("framework",))
    fn = partial(transfer_cut, cfg=cfg, algo=algo, fset_of=fset_of)
    return data.groupBy("cut_type", "cut_value").applyInPandas(fn, TRANSFER_SCHEMA).toPandas()
