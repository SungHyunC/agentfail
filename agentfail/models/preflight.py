"""Pre-flight check: what the task statement predicts before the agent's first step.

The issue explains 77 % of the outcome variance (`agentfail issues`), and on SWE-rebench the
monitor's score says nothing about which attempt at an issue succeeds. This stage asks the
direct question: how much of the outcome can be read from the task before a token is spent,
and what does watching the agent add?

Step-0 information per run: the first user message as the agent received it (ingestion kept
its first ingest.text_head_chars characters and its full length) and the LLM (`model_key`).
The framework's scaffold up to the first issue marker (analysis.preflight.markers: `ISSUE:`,
`<issue_description>`, `<pr_description>`) is cut off, so the text features see the issue,
not the template.

1. Step-0 AUC within each corpus: logistic regression on TF-IDF-weighted hashed word n-grams
   of the issue text (`issue_text`), on the log length of the task message (`length`), on the
   LLM (`model`) and on all three (`step0`), on the repository-disjoint folds of `train`
   (fold = pmod(xxhash64(repo), K)). One model per corpus: a pooled model would also learn
   which corpus a template belongs to.
2. Issue + behavior: at every checkpoint k, the monitor model (model.monitor_algo on
   model.monitor_feature_set) is fitted per corpus with and without the step-0 score as one
   more feature, on the runs that reach k; the step-0 score alone is scored on the same runs.
   The step-0 score is nested, so no model sees the labels of the fold it is scored on: for
   test fold f, the training rows' scores come from an inner cross-validation over the other
   folds, the test rows' from a model fitted on all folds but f.
3. Two-stage policy at the target false-positive rate. `skip` drops a run before it starts
   when its step-0 score is above a threshold; `skip+monitor` runs the monitor on the rest.
   `monitor` alone reproduces `agentfail monitor` (a built-in check); `monitor_pc`,
   `monitor+issue` and `skip+monitor+issue` use the per-corpus scores of (2) without and with
   the issue. A skipped resolved run counts as a false positive like a stopped one, and the
   two stages share one budget: the share spent on skipping (analysis.preflight.skip_shares)
   is chosen on one repository half, where it saves the most, and applied to the other half,
   then the halves swap (the monitor's cross-fitting). A skipped run costs nothing.
4. What the issue says: the word n-grams whose weights point most strongly to failure or to
   success in a vocabulary-based model of each corpus, among n-grams found in at least
   analysis.preflight.term_min_repos repositories (so repository names drop out), with the
   failure rate of the runs whose issue contains them.

Distributed parts: the issue text is cut out of the nested compact messages with Spark
higher-order functions (`filter` on the role, `element_at`, `regexp_replace`); the step-0
fits run as one Spark task per (corpus, outer fold), the issue + behavior fits as one per
(corpus, checkpoint), each task fitting its models with scikit-learn on one core (as `train`).
"""

from __future__ import annotations

import math
import re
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
from ..io import read_compact
from ..spark import spark_path
from . import monitor as mon
from .tasks import _fit_predict, _valid_folds

STEP0_SETS = {"issue_text": ("text",), "length": ("length",), "model": ("model",),
              "step0": ("text", "length", "model")}
SCORE_SCHEMA = "dataset string, outer_fold int, run_id string, side string, feature_set string, p double"
SCORE_COLUMNS = [c.split()[0] for c in SCORE_SCHEMA.split(", ")]
CURVE_SCHEMA = ("kind string, dataset string, k int, fold int, variant string, auc double, n_test double, "
                "pos_rate double, run_id string, p_fail double")
CURVE_COLUMNS = [c.split()[0] for c in CURVE_SCHEMA.split(", ")]
TOKEN_PATTERN = r"(?u)\b\w\w+\b"


# ----------------------------------------------------------------------------- step-0 information
def issue_columns(compact: DataFrame, markers: list[str]) -> DataFrame:
    """run_id, task_chars (full length of the first user message) and issue (its kept head, cut after
    the first marker; unchanged when no marker is found)."""
    first_user = F.element_at(F.filter("messages", lambda m: m["role"] == "user"), 1)
    cut = "(?s)^.*?(" + "|".join(re.escape(m) for m in markers) + ")"
    head = F.regexp_replace(F.coalesce(F.col("u.text_head"), F.lit("")), cut, "")
    return (compact.select("run_id", first_user.alias("u"))
            .select("run_id",
                    F.coalesce(F.col("u.text_len"), F.lit(0)).cast("long").alias("task_chars"),
                    F.regexp_replace(head, r"^\s+|\s+$", "").alias("issue")))   # trim() keeps newlines


def issue_frame(spark, cfg: dict, paths: Paths, datasets: list[str] | None = None) -> DataFrame:
    """One row per labeled run with an outcome: ids, fold, label (1 = failed), cost, LLM and issue text."""
    k = int(cfg["model"]["folds"])
    runs = (spark.read.parquet(spark_path(paths.runs))
            .filter((F.col("label_kind") == "labeled") & F.col("fail").isNotNull()))
    if datasets:
        runs = runs.filter(F.col("dataset").isin(datasets))
    present = sorted(r["dataset"] for r in runs.select("dataset").distinct().collect())
    runs = runs.select("run_id", "dataset", "repo", "instance_id",
                       F.coalesce(F.col("model_key"), F.lit("")).alias("model_key"),
                       F.col("fail").cast("int").alias("label"), "total_cost_chars",
                       F.pmod(F.xxhash64(F.coalesce(F.col("repo"), F.lit(""))), F.lit(k)).cast("int").alias("fold"))
    texts = issue_columns(read_compact(spark, paths, present).select("run_id", "messages"),
                          list(cfg["analysis"]["preflight"]["markers"]))
    return runs.join(texts, "run_id", "left").fillna({"task_chars": 0, "issue": ""})


# ----------------------------------------------------------------------------- step-0 models
def _design(train: pd.DataFrame, test: pd.DataFrame, parts: tuple[str, ...], pre: dict):
    """Sparse design matrices for the step-0 feature parts, fitted on the training rows only."""
    from scipy import sparse
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
    from sklearn.preprocessing import OneHotEncoder

    tr, te = [], []
    if "text" in parts:
        hv = HashingVectorizer(n_features=int(pre["hash_features"]), ngram_range=(1, int(pre["ngram_max"])),
                               alternate_sign=False, norm=None, token_pattern=TOKEN_PATTERN)
        tfidf = TfidfTransformer(sublinear_tf=True)
        tr.append(tfidf.fit_transform(hv.transform(train.issue.fillna(""))))
        te.append(tfidf.transform(hv.transform(test.issue.fillna(""))))
    if "length" in parts:
        a = np.log1p(train.task_chars.to_numpy(dtype=float))[:, None]
        b = np.log1p(test.task_chars.to_numpy(dtype=float))[:, None]
        mu, sd = float(a.mean()), float(a.std()) or 1.0
        tr.append(sparse.csr_matrix((a - mu) / sd))
        te.append(sparse.csr_matrix((b - mu) / sd))
    if "model" in parts:
        enc = OneHotEncoder(handle_unknown="ignore")
        tr.append(enc.fit_transform(train[["model_key"]].astype(str)))
        te.append(enc.transform(test[["model_key"]].astype(str)))
    return sparse.hstack(tr).tocsr(), sparse.hstack(te).tocsr()


def fit_predict_step0(train: pd.DataFrame, test: pd.DataFrame, parts: tuple[str, ...], pre: dict) -> np.ndarray:
    """Failure probability of the test rows from a logistic regression on step-0 features."""
    from sklearn.linear_model import LogisticRegression

    y = train.label.to_numpy(dtype=np.int64)
    if len(test) == 0:
        return np.zeros(0)
    if y.min() == y.max():                       # one class: no information beyond the base rate
        return np.full(len(test), float(y.mean()))
    x_tr, x_te = _design(train, test, parts, pre)
    clf = LogisticRegression(C=float(pre["C"]), max_iter=int(pre.get("max_iter", 2000)))
    clf.fit(x_tr, y)
    return clf.predict_proba(x_te)[:, 1]


def step0_task(pdf: pd.DataFrame, pre: dict) -> pd.DataFrame:
    """One corpus, one outer fold f: scores of every step-0 feature set on fold f ('test' side) and the
    nested `step0` scores of the other folds' runs ('train' side: inner folds over those folds only)."""
    from threadpoolctl import threadpool_limits

    d, f = str(pdf.dataset.iloc[0]), int(pdf.outer_fold.iloc[0])
    test, train = pdf[pdf.fold == f], pdf[pdf.fold != f]
    if test.empty or train.empty:
        return pd.DataFrame(columns=SCORE_COLUMNS)
    parts = []

    def rows(sub: pd.DataFrame, side: str, fset: str, p: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame({"dataset": d, "outer_fold": f, "run_id": sub.run_id.to_numpy(), "side": side,
                             "feature_set": fset, "p": p.astype(float)})

    with threadpool_limits(1):
        for fset, use in STEP0_SETS.items():
            parts.append(rows(test, "test", fset, fit_predict_step0(train, test, use, pre)))
        for g in sorted(train.fold.unique()):
            inner_tr, inner_te = train[train.fold != g], train[train.fold == g]
            if inner_tr.empty:                    # only one training fold: no inner split possible
                p = np.full(len(inner_te), float(train.label.mean()))
            else:
                p = fit_predict_step0(inner_tr, inner_te, STEP0_SETS["step0"], pre)
            parts.append(rows(inner_te, "train", "step0", p))
    return pd.concat(parts, ignore_index=True)[SCORE_COLUMNS]


def step0_scores(issues: DataFrame, cfg: dict) -> DataFrame:
    """Every (corpus, outer fold) as one Spark task: the corpus's rows are cross-joined with the fold ids."""
    k = int(cfg["model"]["folds"])
    spark = issues.sparkSession
    outer = spark.createDataFrame([(i,) for i in range(k)], "outer_fold int")
    rows = issues.select("run_id", "dataset", "fold", "label", "model_key", "task_chars", "issue") \
        .crossJoin(F.broadcast(outer))
    return rows.groupBy("dataset", "outer_fold").applyInPandas(
        partial(step0_task, pre=dict(cfg["analysis"]["preflight"])), SCORE_SCHEMA)


def auc_table(scores: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-fold and summary AUC of the test-side step-0 scores within each corpus."""
    from sklearn.metrics import roc_auc_score

    test = scores[scores.side == "test"].merge(labels[["run_id", "label"]], on="run_id")
    rows = []
    for (d, fset, f), g in test.groupby(["dataset", "feature_set", "outer_fold"]):
        y = g.label.to_numpy()
        ok = 0 < y.sum() < len(y)
        rows.append(dict(dataset=d, feature_set=fset, fold=int(f), n_test=int(len(g)),
                         pos_rate=float(y.mean()), auc=float(roc_auc_score(y, g.p)) if ok else math.nan))
    folds = pd.DataFrame(rows, columns=["dataset", "feature_set", "fold", "n_test", "pos_rate", "auc"])
    summary = (folds.groupby(["dataset", "feature_set"])
               .agg(auc=("auc", "mean"), auc_sd=("auc", "std"), n=("n_test", "sum"), folds=("fold", "count"))
               .reset_index())
    return folds, summary


# ----------------------------------------------------------------------------- issue + behavior
def curve_task(pdf: pd.DataFrame, cfg: dict, cols: list[str], algo: str, k_folds: int) -> pd.DataFrame:
    """One corpus at one checkpoint: behavior model without and with the nested step-0 score, and the
    step-0 score alone, per repository-disjoint fold; out-of-fold scores of both behavior models."""
    from sklearn.metrics import roc_auc_score
    from threadpoolctl import threadpool_limits

    d, k = str(pdf.dataset.iloc[0]), int(pdf.k.iloc[0])
    folds = _valid_folds(pdf)
    if len(folds) < 2:
        return pd.DataFrame(columns=CURVE_COLUMNS)
    parts = []
    with threadpool_limits(1):
        for f in folds:
            train, test = pdf[pdf.fold != f], pdf[pdf.fold == f]
            col = f"s0_{f}"
            fill = float(train[col].mean()) if train[col].notna().any() else float(train.label.mean())
            tr = train.assign(s0=train[col].fillna(fill))
            te = test.assign(s0=test[col].fillna(fill))
            y = te.label.to_numpy()
            scores = {"behavior": _fit_predict(tr, te, cols, algo, cfg),
                      "behavior+issue": _fit_predict(tr, te, cols + ["s0"], algo, cfg),
                      "issue": te.s0.to_numpy(dtype=float)}
            for variant, p in scores.items():
                parts.append(pd.DataFrame([dict(kind="metric", dataset=d, k=k, fold=f, variant=variant,
                                                auc=float(roc_auc_score(y, p)), n_test=float(len(te)),
                                                pos_rate=float(y.mean()), run_id=None, p_fail=math.nan)]))
                if variant != "issue":
                    parts.append(pd.DataFrame({"kind": "oof", "dataset": d, "k": k, "fold": f, "variant": variant,
                                               "auc": math.nan, "n_test": math.nan, "pos_rate": math.nan,
                                               "run_id": te.run_id.to_numpy(), "p_fail": p.astype(float)}))
    return pd.concat(parts, ignore_index=True)[CURVE_COLUMNS]


def issue_behavior_curves(features: DataFrame, nested: DataFrame, cfg: dict, cuts: list[int]) -> DataFrame:
    """Feature rows at the checkpoints joined with the nested step-0 scores (one column per outer fold)."""
    k_folds = int(cfg["model"]["folds"])
    m = cfg["model"]
    cols = FEATURE_SETS[m["monitor_feature_set"]]
    wide = (nested.groupBy("run_id").pivot("outer_fold", list(range(k_folds))).agg(F.first("p")))
    for i in range(k_folds):
        wide = wide.withColumnRenamed(str(i), f"s0_{i}")
    rows = (features.filter((F.col("label_kind") == "labeled") & F.col("fail").isNotNull()
                            & (F.col("cut_type") == "k") & F.col("cut_value").isin([float(c) for c in cuts]))
            .fillna(0.0, subset=ALL_FEATURES)
            .select("run_id", "dataset", F.col("cut_value").cast("int").alias("k"),
                    F.pmod(F.xxhash64(F.coalesce(F.col("repo"), F.lit(""))), F.lit(k_folds)).cast("int").alias("fold"),
                    F.col("fail").cast("double").alias("label"), *ALL_FEATURES)
            .join(wide, "run_id", "left"))
    fn = partial(curve_task, cfg=cfg, cols=list(cols), algo=str(m["monitor_algo"]), k_folds=k_folds)
    return rows.groupBy("dataset", "k").applyInPandas(fn, CURVE_SCHEMA)


# ----------------------------------------------------------------------------- two-stage policy
def skip_threshold(s0_resolved: np.ndarray, share: float) -> float:
    """Skip runs whose step-0 score is above the (1 - share) quantile of the resolved runs' scores."""
    if share <= 0 or len(s0_resolved) == 0:
        return math.inf
    if share >= 1:
        return -math.inf
    return float(np.quantile(s0_resolved, 1.0 - share))


def calibrate_two_stage(ck: pd.DataFrame | None, runs: pd.DataFrame, target: float,
                        share: float) -> tuple[float, dict]:
    """Skip threshold spending `share` of the false-positive budget, then monitor thresholds for the rest
    of the budget on the runs that are not skipped (ck None: no monitor stage)."""
    resolved = runs.fail.to_numpy() == 0
    t0 = skip_threshold(runs.s0.to_numpy()[resolved], share * target)
    skipped = runs.s0.to_numpy() > t0
    if ck is None:
        return t0, {}
    skip_fpr = float(skipped[resolved].mean()) if resolved.any() else 0.0
    rest = runs[~skipped]
    budget = max(0.0, (target - skip_fpr) / (1.0 - skip_fpr)) if skip_fpr < 1 else 0.0
    _, tau = mon.calibrate(ck[ck.run_id.isin(rest.run_id)], rest, budget)
    return t0, tau


def apply_two_stage(ck: pd.DataFrame | None, runs: pd.DataFrame, t0: float, tau: dict) -> pd.DataFrame:
    """Per run: skipped (score above t0: costs nothing), else stopped at the first flagged checkpoint."""
    out = runs.copy()
    out["skipped"] = out.s0.to_numpy() > t0
    if ck is None or not tau:
        out["flag_k"] = np.nan
        out["stop_cost"] = np.nan
    else:
        flags = mon.first_flags(ck[ck.run_id.isin(out.run_id[~out.skipped])], tau)
        out = out.merge(flags, on="run_id", how="left")
    out["flag_k"] = out.flag_k.astype(float)           # first_flags' empty frame is object-typed
    out["stop_cost"] = out.stop_cost.astype(float)
    out["stopped"] = out.flag_k.notna() & ~out.skipped
    out["used_cost"] = np.where(out.skipped, 0.0, np.where(out.stopped, out.stop_cost, out.total_cost_chars))
    return out


def policy_summary(dec: pd.DataFrame) -> dict:
    total = float(dec.total_cost_chars.sum())
    failed, resolved = dec[dec.fail == 1], dec[dec.fail == 0]
    acted = dec.skipped | dec.stopped
    return {"runs": int(len(dec)),
            "fpr": float(acted[dec.fail == 0].mean()) if len(resolved) else math.nan,
            "tpr": float(acted[dec.fail == 1].mean()) if len(failed) else math.nan,
            "token_savings": 1.0 - float(dec.used_cost.sum()) / total if total else math.nan,
            "skipped_share": float(dec.skipped.mean()),
            "skip_fpr": float(dec.skipped[dec.fail == 0].mean()) if len(resolved) else math.nan,
            "stopped_share": float(dec.stopped.mean()),
            "savings_from_skips": float(dec.total_cost_chars[dec.skipped].sum()) / total if total else math.nan}


def cross_fit_two_stage(ck: pd.DataFrame | None, runs: pd.DataFrame, target: float,
                        shares: list[float]) -> tuple[pd.DataFrame, list[dict]]:
    """For each repository half: pick the skip share that saves the most on that half, apply it to the
    other half. Returns the decisions for every run and the choice made on each half."""
    decisions, info = [], []
    for cal_half in (0, 1):
        cal, ev = runs[runs.half == cal_half], runs[runs.half != cal_half]
        if cal.empty or ev.empty:
            continue
        ck_cal = None if ck is None else ck[ck.run_id.isin(cal.run_id)]
        best = None
        for share in shares:
            t0, tau = calibrate_two_stage(ck_cal, cal, target, share)
            saved = policy_summary(apply_two_stage(ck_cal, cal, t0, tau))["token_savings"]
            if best is None or saved > best[0] + 1e-12:
                best = (saved, share, t0, tau)
        _, share, t0, tau = best
        ck_ev = None if ck is None else ck[ck.run_id.isin(ev.run_id)]
        decisions.append(apply_two_stage(ck_ev, ev, t0, tau))
        info.append({"calibrated_on_half": cal_half, "skip_share": share, "skip_threshold": t0,
                     "thresholds": {int(k): float(v) for k, v in tau.items()}})
    if not decisions:                             # all runs in one repository half: nothing to cross-fit
        return apply_two_stage(None, runs.iloc[0:0], math.inf, {}), info
    return pd.concat(decisions, ignore_index=True), info


POLICIES = {
    # name: (checkpoint score source or None, skip shares searched)
    "monitor": ("monitor", [0.0]),
    "skip": (None, [1.0]),
    "skip+monitor": ("monitor", None),
    "monitor_pc": ("behavior", [0.0]),
    "monitor+issue": ("behavior+issue", [0.0]),
    "skip+monitor+issue": ("behavior+issue", None),
}


def policy_table(ck_by_source: dict[str, pd.DataFrame], runs: pd.DataFrame, target: float,
                 shares: list[float], log: Callable[[str], None] = print) -> tuple[pd.DataFrame, list[dict]]:
    """All policies, calibrated within each corpus, summarized pooled and per corpus."""
    rows, choices = [], []
    for name, (source, own_shares) in POLICIES.items():
        ck_all = None if source is None else ck_by_source.get(source)
        if source is not None and ck_all is None:
            continue
        decs = []
        for d, part in runs.groupby("dataset"):
            ck = None if ck_all is None else ck_all[ck_all.run_id.isin(part.run_id)]
            dec, info = cross_fit_two_stage(ck, part, target, own_shares or shares)
            decs.append(dec)
            choices += [{"policy": name, "dataset": d, **i} for i in info]
        dec = pd.concat(decs, ignore_index=True)
        if dec.empty:
            continue
        for scope, g in [("all", dec)] + [(f"dataset={d}", x) for d, x in dec.groupby("dataset")]:
            rows.append({"policy": name, "target_fpr": target, "scope": scope, **policy_summary(g)})
        r = rows[-len(dec.dataset.unique()) - 1]
        log(f"[preflight] policy {name:<19} FPR {r['fpr']:.1%}, failures caught {r['tpr']:.1%}, tokens saved "
            f"{r['token_savings']:.1%} (skipped {r['skipped_share']:.1%} of runs)")
    return pd.DataFrame(rows), choices


# ----------------------------------------------------------------------------- what the issue says
def top_terms(issues: pd.DataFrame, pre: dict) -> pd.DataFrame:
    """Per corpus: n-grams (found in >= term_min_repos repositories) with the largest failure and success
    weights in a TF-IDF logistic regression on all runs, with the failure rate of the runs containing them."""
    from scipy import sparse
    from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
    from sklearn.linear_model import LogisticRegression

    top, min_repos = int(pre["top_terms"]), int(pre["term_min_repos"])
    out = []
    for d, g in issues.groupby("dataset"):
        if g.label.nunique() < 2:
            continue
        uniq = g.drop_duplicates("instance_id")
        cv = CountVectorizer(ngram_range=(1, int(pre["ngram_max"])), min_df=min(min_repos, len(uniq)), binary=True,
                             token_pattern=TOKEN_PATTERN, lowercase=True)
        try:
            x_issue = cv.fit_transform(uniq.issue.fillna(""))
        except ValueError:                        # empty vocabulary (tiny corpora)
            continue
        codes, _ = pd.factorize(uniq.repo.fillna(""))
        repo_of = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
        n_repos = np.asarray(((repo_of @ x_issue) > 0).sum(axis=0)).ravel()
        keep = np.flatnonzero(n_repos >= min_repos)
        if keep.size == 0:
            continue
        vocab = np.array(cv.get_feature_names_out())[keep]
        cv2 = CountVectorizer(ngram_range=(1, int(pre["ngram_max"])), vocabulary=list(vocab), binary=True,
                              token_pattern=TOKEN_PATTERN, lowercase=True)
        x_runs = cv2.transform(g.issue.fillna(""))
        clf = LogisticRegression(C=float(pre["C"]), max_iter=int(pre.get("max_iter", 2000)))
        clf.fit(TfidfTransformer(sublinear_tf=True).fit_transform(x_runs), g.label.to_numpy(dtype=np.int64))
        coef = clf.coef_.ravel()
        has = x_runs.tocsc()
        y = g.label.to_numpy(dtype=float)
        x_uniq = cv2.transform(uniq.issue.fillna("")).tocsc()
        for direction, idx in (("failure", np.argsort(-coef)[:top]), ("success", np.argsort(coef)[:top])):
            for rank, j in enumerate(idx, 1):
                rows_j = has[:, j].nonzero()[0]
                out.append(dict(dataset=d, direction=direction, rank=rank, term=vocab[j], weight=float(coef[j]),
                                issues=int(x_uniq[:, j].nnz), repos=int(n_repos[keep][j]), runs=int(len(rows_j)),
                                fail_rate=float(y[rows_j].mean()) if len(rows_j) else math.nan,
                                base_fail_rate=float(y.mean())))
    return pd.DataFrame(out, columns=["dataset", "direction", "rank", "term", "weight", "issues", "repos", "runs",
                                      "fail_rate", "base_fail_rate"])


# ----------------------------------------------------------------------------- stage
def _checkpoints(spark, paths: Paths, preds: DataFrame) -> pd.DataFrame:
    """(run_id, k, p_fail) -> adds the cost the run had spent by step k (as `monitor` does)."""
    steps = spark.read.parquet(spark_path(paths.steps)).select("run_id", "step_idx", "cum_cost_chars")
    return (preds.withColumn("step_idx", (F.col("k") - 1).cast("int"))
            .join(steps, ["run_id", "step_idx"])
            .select("run_id", "k", "p_fail", F.col("cum_cost_chars").alias("cost_at_k"))
            .toPandas())


def preflight(spark, cfg: dict, paths: Paths, features: DataFrame, datasets: list[str] | None = None,
              log: Callable[[str], None] = print) -> dict[str, pd.DataFrame]:
    """Writes results/preflight/*.csv and the nested step-0 / issue + behavior scores under data/predictions/."""
    pre = dict(cfg["analysis"]["preflight"])
    cuts = [int(c) for c in (pre.get("cuts") or cfg["features"]["monitor_checkpoints"])]
    t_all = time.time()

    issues = issue_frame(spark, cfg, paths, datasets).cache()
    ipdf = issues.select("run_id", "dataset", "repo", "instance_id", "label", "issue", "task_chars").toPandas()
    no_issue = ipdf.groupby("dataset").issue.apply(lambda s: float((s.str.len() == 0).mean()))
    for d, share in no_issue.items():
        log(f"[preflight] {d:<22} {int((ipdf.dataset == d).sum()):>7,} runs, issue text found in {1 - share:.1%}, "
            f"median {ipdf[ipdf.dataset == d].issue.str.len().median():.0f} characters kept")

    # 1. step-0 scores (one Spark task per corpus and outer fold)
    t0 = time.time()
    score_path = paths.predictions / "preflight_step0"
    shutil.rmtree(fs(score_path), ignore_errors=True)
    step0_scores(issues, cfg).write.mode("overwrite").parquet(spark_path(score_path))
    scores = spark.read.parquet(spark_path(score_path))
    spdf = scores.toPandas()
    folds, summary = auc_table(spdf, ipdf)
    folds.to_csv(paths.result("preflight", "step0_folds.csv"), index=False)
    summary.to_csv(paths.result("preflight", "step0_auc.csv"), index=False)
    log(f"[preflight] step-0 models fitted as Spark tasks in {time.time() - t0:.0f}s")
    for d, g in summary.groupby("dataset"):
        log(f"[preflight] {d:<22} step-0 AUC: " + ", ".join(f"{r.feature_set} {r.auc:.3f}" for r in g.itertuples()))

    # 2. issue + behavior at every checkpoint (one Spark task per corpus and checkpoint)
    t0 = time.time()
    nested = scores.filter(F.col("feature_set") == "step0").select("run_id", "outer_fold", "p")
    res = issue_behavior_curves(features, nested, cfg, cuts).cache()
    metrics = res.filter(F.col("kind") == "metric").drop("kind", "run_id", "p_fail").toPandas()
    oof_path = paths.predictions / "preflight_oof"
    shutil.rmtree(fs(oof_path), ignore_errors=True)
    res.filter(F.col("kind") == "oof").select("run_id", "dataset", "k", "variant", "p_fail") \
        .write.mode("overwrite").parquet(spark_path(oof_path))
    res.unpersist()
    curves = (metrics.groupby(["dataset", "k", "variant"])
              .agg(auc=("auc", "mean"), auc_sd=("auc", "std"), n=("n_test", "sum"), folds=("fold", "count"))
              .reset_index().sort_values(["dataset", "variant", "k"]))
    metrics.to_csv(paths.result("preflight", "curve_folds.csv"), index=False)
    curves.to_csv(paths.result("preflight", "curves.csv"), index=False)
    log(f"[preflight] issue + behavior models fitted as Spark tasks in {time.time() - t0:.0f}s")
    for (d, k), g in curves.groupby(["dataset", "k"]):
        a = g.set_index("variant").auc
        log(f"[preflight] {d:<22} k={k:<3} AUC behavior {a.get('behavior', math.nan):.3f}, behavior + issue "
            f"{a.get('behavior+issue', math.nan):.3f}, issue alone {a.get('issue', math.nan):.3f}")

    # 3. policies at the target false-positive rate
    t0 = time.time()
    target = float(cfg["model"]["target_fpr"])
    ck_monitor, runs = mon.load_frames(spark, paths)
    s0 = spdf[(spdf.side == "test") & (spdf.feature_set == "step0")][["run_id", "p"]].rename(columns={"p": "s0"})
    runs = runs.merge(s0, on="run_id", how="inner")
    oof = spark.read.parquet(spark_path(oof_path))
    ck_by_source = {"monitor": ck_monitor}
    for variant in ("behavior", "behavior+issue"):
        ck_by_source[variant] = _checkpoints(spark, paths, oof.filter(F.col("variant") == variant)
                                             .select("run_id", "k", "p_fail"))
    shares = [float(x) for x in pre["skip_shares"]]
    table, choices = policy_table(ck_by_source, runs, target, shares, log)
    table.to_csv(paths.result("preflight", "policy.csv"), index=False)
    chosen = pd.DataFrame(choices, columns=["policy", "dataset", "calibrated_on_half", "skip_share", "skip_threshold",
                                            "thresholds"])
    chosen["thresholds"] = chosen.thresholds.astype(str)
    chosen.to_csv(paths.result("preflight", "policy_choices.csv"), index=False)
    log(f"[preflight] policies evaluated in {time.time() - t0:.0f}s")

    # 4. what the issue text says
    terms = top_terms(ipdf, pre)
    terms.to_csv(paths.result("preflight", "top_terms.csv"), index=False)
    for (d, direction), g in terms.groupby(["dataset", "direction"]):
        log(f"[preflight] {d:<22} {direction:<7} terms: " + ", ".join(g.sort_values("rank").term.head(8)))
    issues.unpersist()
    log(f"[preflight] done in {time.time() - t_all:.0f}s")
    return {"step0": summary, "curves": curves, "policy": table, "terms": terms}
