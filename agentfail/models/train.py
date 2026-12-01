"""Predictability curves and cross-framework transfer (Spark ML).

For every prefix cut, logistic regression and gradient-boosted trees are
trained on repository-disjoint folds (fold = pmod(xxhash64(repo), K)): no
repository appears in both the training and the test side, so a model cannot
win by memorizing repositories. Metrics: ROC AUC and average precision
(positive class = failure), over all test runs (scope "all") and within each
dataset (scope "dataset=<name>"). The pooled number also rewards telling the
corpora apart (their failure rates differ: 83% vs 52%); the within-dataset
numbers do not. Out-of-fold probabilities of the monitor model at the monitor
checkpoints are saved for the token-savings and restart analyses.
"""

from __future__ import annotations

import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from ..config import Paths, fs
from ..features.prefix import ALL_FEATURES, FEATURE_SETS


def labeled_frame(features: DataFrame, cfg: dict, sample: float | None = None) -> DataFrame:
    k = int(cfg["model"]["folds"])
    df = (features.filter((F.col("label_kind") == "labeled") & F.col("fail").isNotNull())
          .fillna(0.0, subset=ALL_FEATURES)
          .withColumn("label", F.col("fail").cast("double"))
          .withColumn("fold", F.pmod(F.xxhash64(F.coalesce(F.col("repo"), F.lit(""))), F.lit(k)).cast("int")))
    if sample:
        df = df.filter(F.pmod(F.xxhash64("run_id"), F.lit(10_000)) < F.lit(int(sample * 10_000)))  # whole runs
    return df


def make_estimator(algo: str, cfg: dict):
    m = cfg["model"]
    if algo == "lr":
        p = m["lr"]
        return LogisticRegression(featuresCol="features", labelCol="label", regParam=float(p["reg_param"]),
                                  elasticNetParam=float(p["elastic_net"]), maxIter=int(p["max_iter"]))
    if algo == "gbt":
        p = m["gbt"]
        return GBTClassifier(featuresCol="features", labelCol="label", maxDepth=int(p["max_depth"]),
                             maxIter=int(p["max_iter"]), stepSize=float(p["step_size"]),
                             subsamplingRate=float(p["subsampling_rate"]), seed=int(m["seed"]))
    raise ValueError(f"unknown algo {algo!r} (lr|gbt)")


def fit_predict(train: DataFrame, test: DataFrame, cols: list[str], algo: str, cfg: dict) -> DataFrame:
    pipe = Pipeline(stages=[VectorAssembler(inputCols=cols, outputCol="features", handleInvalid="keep"),
                            make_estimator(algo, cfg)])
    return pipe.fit(train).transform(test)


def evaluate(pred: DataFrame) -> tuple[float, float]:
    """ROC AUC and PR AUC of a prediction DataFrame, computed by Spark."""
    roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
    return roc.evaluate(pred), pr.evaluate(pred)


def scores(pred: DataFrame) -> pd.DataFrame:
    """Test-side scores as pandas (one fold of one cut: tens of thousands of rows)."""
    return pred.select("run_id", "dataset", "cut_type", "cut_value", "fold", "label",
                       vector_to_array("probability")[1].alias("p_fail")).toPandas()


def metrics_by_scope(pdf: pd.DataFrame) -> list[dict]:
    """ROC AUC and average precision over all rows and within each dataset."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    out = []
    for scope, g in [("all", pdf)] + [(f"dataset={d}", x) for d, x in pdf.groupby("dataset")]:
        y, p = g.label.to_numpy(), g.p_fail.to_numpy()
        ok = 0 < y.sum() < len(y)
        out.append(dict(scope=scope, auc=float(roc_auc_score(y, p)) if ok else math.nan,
                        pr_auc=float(average_precision_score(y, p)) if ok else math.nan,
                        n_test=int(len(y)), pos_rate=float(y.mean()) if len(y) else math.nan))
    return out


def cross_validate(sub: DataFrame, folds: list[int], cols: list[str], algo: str, cfg: dict,
                   workers: int = 1) -> list[tuple]:
    """Fits one model per held-out fold; folds run concurrently on a thread pool.

    Spark schedules jobs submitted from several threads side by side (as Spark ML's
    CrossValidator does with `parallelism`), which keeps the cores busy when single
    fits are dominated by per-job overhead. Returns (fold, metrics_by_scope, seconds, scores).
    """
    def one(f: int):
        t0 = time.time()
        pdf = scores(fit_predict(sub.filter(F.col("fold") != f), sub.filter(F.col("fold") == f), cols, algo, cfg))
        return f, metrics_by_scope(pdf), time.time() - t0, pdf

    if workers <= 1 or len(folds) <= 1:
        return [one(f) for f in folds]
    with ThreadPoolExecutor(max_workers=min(workers, len(folds))) as pool:
        return list(pool.map(one, folds))


def _mean_auc(results: list[tuple], scope: str = "all") -> float:
    vals = [m["auc"] for _, ms, _, _ in results for m in ms if m["scope"] == scope and not math.isnan(m["auc"])]
    return float(np.mean(vals)) if vals else math.nan


def _write_oof(pdf: pd.DataFrame, path) -> None:
    """One Parquet file per cut, read later by Spark (monitor) as a directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pdf[["run_id", "cut_type", "cut_value", "fold", "p_fail"]].astype(
        {"cut_value": "float64", "fold": "int32", "p_fail": "float64"})
    with open(fs(path), "wb") as fh:      # Python handle: works past MAX_PATH on Windows
        out.to_parquet(fh, index=False)


def _fold_stats(sub: DataFrame) -> dict[int, tuple[int, float]]:
    return {r["fold"]: (int(r["n"]), float(r["pos"] or 0))
            for r in sub.groupBy("fold").agg(F.count("*").alias("n"), F.sum("label").alias("pos")).collect()}


def _valid_folds(stats: dict[int, tuple[int, float]]) -> list[int]:
    tot_n = sum(n for n, _ in stats.values())
    tot_p = sum(p for _, p in stats.values())
    return sorted(f for f, (n, p) in stats.items() if 0 < p < n and 0 < tot_p - p < tot_n - n)


def _jobs(cut_type: str, cut_value: float, cfg: dict, algos: list[str]) -> list[tuple[str, str]]:
    m, f = cfg["model"], cfg["features"]
    monitor = (m["monitor_feature_set"], m["monitor_algo"])
    if cut_type == "frac":
        # `behavior` (with counts) at frac cuts only illustrates the length leak: LR is enough.
        return [("steps", "lr")] + [("behavior_rates", a) for a in algos] + [("behavior", "lr")]
    jobs: list[tuple[str, str]] = []
    if cut_value in {float(k) for k in f["step_cuts"]}:
        jobs = [("steps", "lr")] + [("behavior", a) for a in algos]
    if cut_value in {float(k) for k in f["monitor_checkpoints"]} and monitor not in jobs:
        jobs.append(monitor)
    return jobs


def train_curves(features: DataFrame, cfg: dict, paths: Paths, algos: list[str] | None = None,
                 sample: float | None = None, log: Callable[[str], None] = print,
                 engine: str | None = None) -> pd.DataFrame:
    """Fits every (cut, feature set, algorithm, fold); writes results/curves/*.csv and OOF scores.

    engine "tasks" (default): scikit-learn fits distributed as Spark tasks, one per cut
    (models/tasks.py); "spark-ml": every fit is a Spark ML job over the cut's rows.
    """
    m = cfg["model"]
    algos = algos or list(m["algos"])
    monitor = (m["monitor_feature_set"], m["monitor_algo"])   # added at every checkpoint by _jobs
    engine = engine or m.get("engine", "tasks")
    df = labeled_frame(features, cfg, sample).cache()
    cuts = sorted(((r["cut_type"], float(r["cut_value"])) for r in df.select("cut_type", "cut_value").distinct().collect()),
                  key=lambda x: (x[0], x[1]))
    if engine == "tasks":
        from .tasks import train_curves_tasks

        jobs_by_cut = {(ct, cv): j for ct, cv in cuts if (j := _jobs(ct, cv, cfg, algos))}
        folds_df = train_curves_tasks(df, cfg, paths, jobs_by_cut, monitor, log)
        df.unpersist()
        return _write_curves(folds_df.to_dict("records"), paths)
    if engine != "spark-ml":
        raise ValueError(f"unknown model.engine {engine!r} (tasks|spark-ml)")
    oof_path = paths.predictions / "oof"
    shutil.rmtree(fs(oof_path), ignore_errors=True)
    monitor_ks = {float(k) for k in cfg["features"]["monitor_checkpoints"]}
    rows: list[dict] = []
    t_all = time.time()

    for cut_type, cut_value in cuts:
        jobs = _jobs(cut_type, cut_value, cfg, algos)
        if not jobs:
            continue
        sub = df.filter((F.col("cut_type") == cut_type) & (F.col("cut_value") == cut_value)).cache()
        stats = _fold_stats(sub)
        folds = _valid_folds(stats)
        if len(folds) < 2:
            log(f"[train] {cut_type}={cut_value:g}: skipped (fewer than two usable folds)")
            sub.unpersist()
            continue
        for fset, algo in jobs:
            results = cross_validate(sub, folds, FEATURE_SETS[fset], algo, cfg,
                                     workers=int(m.get("parallel_folds", len(folds))))
            for f, metrics, secs, _ in results:
                for met in metrics:
                    rows.append(dict(cut_type=cut_type, cut_value=cut_value, feature_set=fset, algo=algo, fold=f,
                                     **met, seconds=round(secs, 2)))
            if cut_type == "k" and cut_value in monitor_ks and (fset, algo) == monitor:
                _write_oof(pd.concat([p for *_, p in results], ignore_index=True),
                           oof_path / f"k{int(cut_value):04d}.parquet")
            within = [_mean_auc(results, s) for s in sorted({m["scope"] for _, ms, _, _ in results for m in ms})
                      if s != "all"]
            log(f"[train] {cut_type}={cut_value:g} {fset:<14} {algo:<3} AUC {_mean_auc(results):.3f} "
                f"(within datasets: {', '.join(f'{a:.3f}' for a in within)}; {len(folds)} folds, "
                f"n={sum(stats[f][0] for f in folds):,}, {time.time() - t_all:.0f}s elapsed)")
        sub.unpersist()
        # Results so far survive an interruption of a long run.
        _write_curves(rows, paths)
    df.unpersist()
    return _write_curves(rows, paths)


def _write_curves(rows: list[dict], paths: Paths) -> pd.DataFrame:
    folds_df = pd.DataFrame(rows)
    folds_df.to_csv(paths.result("curves", "folds.csv"), index=False)
    summary = summarize(folds_df)
    summary.to_csv(paths.result("curves", "summary.csv"), index=False)
    return summary


def summarize(folds_df: pd.DataFrame) -> pd.DataFrame:
    if folds_df.empty:
        return folds_df
    g = folds_df.groupby(["scope", "cut_type", "cut_value", "feature_set", "algo"])
    return g.agg(auc=("auc", "mean"), auc_sd=("auc", "std"), pr_auc=("pr_auc", "mean"),
                 pos_rate=("pos_rate", "mean"), n=("n_test", "sum"), folds=("fold", "count")).reset_index()


def earliest_reliable(summary: pd.DataFrame, threshold: float = 0.75, feature_set: str = "behavior",
                      cut_type: str = "k", scope: str = "all") -> dict:
    """First cut whose best AUC reaches `threshold` (the 'earliest reliable point')."""
    s = summary[(summary.scope == scope) & (summary.cut_type == cut_type) & (summary.feature_set == feature_set)]
    best = s.groupby("cut_value").auc.max().sort_index()
    hit = best[best >= threshold]
    return {"threshold": threshold, "cut_type": cut_type, "scope": scope,
            "cut_value": None if hit.empty else float(hit.index[0]),
            "auc": None if hit.empty else float(hit.iloc[0])}


def transfer(features: DataFrame, cfg: dict, paths: Paths, algo: str | None = None,
             log: Callable[[str], None] = print, engine: str | None = None) -> pd.DataFrame:
    """Train on one framework, test on another (and the reverse); in-domain CV as reference."""
    algo = algo or cfg["model"]["monitor_algo"]
    engine = engine or cfg["model"].get("engine", "tasks")
    cuts = [("k", float(k)) for k in cfg["features"]["step_cuts"]] + [("frac", p) for p in (0.3, 0.5, 0.7)]
    if engine == "tasks":
        from .tasks import transfer_tasks

        out = transfer_tasks(labeled_frame(features, cfg), cfg, cuts, algo)
        out = out.sort_values(["cut_type", "cut_value", "test", "train"]).reset_index(drop=True)
        for r in out.itertuples():
            log(f"[transfer] {r.cut_type}={r.cut_value:g} {r.train} -> {r.test}: AUC {r.auc:.3f} "
                f"(in-domain {r.in_domain_auc:.3f})")
        out.to_csv(paths.result("transfer", "transfer.csv"), index=False)
        return out
    df = labeled_frame(features, cfg).cache()
    frameworks = sorted(r["framework"] for r in df.select("framework").distinct().collect())
    rows = []
    for cut_type, cut_value in cuts:
        fset = "behavior" if cut_type == "k" else "behavior_rates"
        sub = df.filter((F.col("cut_type") == cut_type) & (F.col("cut_value") == cut_value)).cache()
        for dst in frameworks:
            target = sub.filter(F.col("framework") == dst)
            folds = _valid_folds(_fold_stats(target))
            ref = _mean_auc(cross_validate(target, folds, FEATURE_SETS[fset], algo, cfg,
                                           workers=int(cfg["model"].get("parallel_folds", 1))))
            for src in frameworks:
                if src == dst:
                    continue
                train = sub.filter(F.col("framework") == src)
                labels = {r["label"] for r in train.select("label").distinct().collect()}
                tlabels = {r["label"] for r in target.select("label").distinct().collect()}
                if len(labels) < 2 or len(tlabels) < 2:
                    continue
                met = metrics_by_scope(scores(fit_predict(train, target, FEATURE_SETS[fset], algo, cfg)))[0]
                rows.append(dict(cut_type=cut_type, cut_value=cut_value, feature_set=fset, algo=algo, train=src,
                                 test=dst, auc=met["auc"], pr_auc=met["pr_auc"], in_domain_auc=ref))
                log(f"[transfer] {cut_type}={cut_value:g} {src} -> {dst}: AUC {met['auc']:.3f} "
                    f"(in-domain {ref:.3f})")
        sub.unpersist()
    df.unpersist()
    out = pd.DataFrame(rows)
    out.to_csv(paths.result("transfer", "transfer.csv"), index=False)
    return out
