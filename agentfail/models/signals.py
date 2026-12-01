"""Which behaviors predict failure: grouped permutation importance and single-signal AUCs.

Permutation importance: the monitor model (model.monitor_feature_set,
model.monitor_algo) is refitted on each repository-disjoint training side. On
the held-out fold, within each corpus, the columns of one feature group (or one
feature) are shuffled together with one permutation of the rows, and the drop
in AUC is recorded (mean of analysis.permutation_repeats shuffles). Shuffling a
group together keeps the relations inside it and removes what it says about
the run. Correlated groups share credit: a small drop means the model can do
without the group, not necessarily that the group is unrelated to failure.

Single-signal AUC: every feature on its own as a failure score, within each
corpus. Above 0.5 the feature is higher in failing runs, below 0.5 higher in
resolved runs. It is model-free and shows the direction, which a permutation
drop does not.

Distributed part: the rows of each cut are replicated once per test fold and
grouped by (cut, test fold); each group is one Spark task (one fit and all of
its shuffles). The single-signal AUCs are one task per (cut, corpus).
"""

from __future__ import annotations

import time
from functools import partial
from typing import Callable

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from ..config import Paths
from ..features.prefix import ALL_FEATURES, FEATURE_SETS

# Every feature in exactly one group (tests/test_analysis.py checks this). The first four
# follow the signals named in the proposal: action loops, repeated failing commands,
# edit-test churn and context growth.
FEATURE_GROUPS: dict[str, list[str]] = {
    "Loops (repeated actions)": ["rate_near_dup", "rate_repeat", "rate_consec_repeat", "distinct_cmd_ratio",
                                 "repeat_last5", "cnt_near_dup", "max_streak"],
    "Repeated failing commands": ["rate_repeat_fail", "cnt_repeat_fail"],
    "Tests and edit-test churn": ["rate_test_fail", "rate_test_pass", "test_fail_last5", "has_tested",
                                  "last_test_failed", "since_test_frac", "rate_edit_then_test", "rate_fix_after_fail",
                                  "cnt_test_fail", "cnt_test_pass"],
    "Context growth": ["ctx_slope_last5", "ctx_tokens", "log_ctx_tokens", "cost_tokens"],
    "Errors": ["rate_err", "rate_traceback", "rate_edit_fail", "rate_fmt_err", "rate_timeout", "rate_exit_nz",
               "err_last5", "cnt_err", "cnt_edit_fail", "cnt_fmt_err"],
    "Action mix": ["rate_edit", "rate_create", "rate_view", "rate_search", "rate_test", "rate_run", "rate_submit",
                   "rate_think", "rate_git", "rate_install", "rate_cleanup", "rate_other", "rate_noaction",
                   "noaction_last5"],
    "Editing progress": ["since_edit_frac", "cnt_edit", "cnt_files_edited"],
    "Observation size": ["obs_mean_chars", "obs_max_chars", "rate_trunc", "rate_empty"],
    "Agent output size": ["thought_mean_chars", "action_mean_chars"],
    "Steps so far": ["n_seen"],
}
GROUP_OF = {f: g for g, members in FEATURE_GROUPS.items() for f in members}

PERM_SCHEMA = ("cut_value double, fold int, dataset string, kind string, name string, base_auc double, "
               "perm_auc double, n_test double")
PERM_COLUMNS = [c.split()[0] for c in PERM_SCHEMA.split(", ")]
UNI_SCHEMA = ("cut_value double, dataset string, feature string, auc double, mean_fail double, "
              "mean_resolved double, n double")
UNI_COLUMNS = [c.split()[0] for c in UNI_SCHEMA.split(", ")]


def permutation_task(pdf: pd.DataFrame, cols: list[str], algo: str, cfg: dict, repeats: int,
                     seed: int) -> pd.DataFrame:
    """One (cut, test fold): fit on the other folds, then shuffle each group / feature on the test fold."""
    from sklearn.metrics import roc_auc_score
    from threadpoolctl import threadpool_limits

    from .tasks import _valid_folds, make_model

    cv, f = float(pdf.cut_value.iloc[0]), int(pdf.test_fold.iloc[0])
    if f not in _valid_folds(pdf):
        return pd.DataFrame(columns=PERM_COLUMNS)
    train, test = pdf[pdf.fold != f], pdf[pdf.fold == f]
    items = ([("group", g, [c for c in members if c in cols]) for g, members in FEATURE_GROUPS.items()]
             + [("feature", c, [c]) for c in cols])
    rows = []
    with threadpool_limits(1):
        model = make_model(algo, cfg)
        model.fit(train[cols].to_numpy(dtype=np.float64), train.label.to_numpy(dtype=np.int64))
        rng = np.random.default_rng(seed + 1000 * int(cv) + f)
        for d, g in test.groupby("dataset"):
            y = g.label.to_numpy()
            if y.min() == y.max():
                continue
            X = g[cols].to_numpy(dtype=np.float64)
            base = float(roc_auc_score(y, model.predict_proba(X)[:, 1]))
            rows.append((cv, f, d, "model", "all features", base, base, float(len(g))))
            for kind, name, members in items:
                idx = [cols.index(c) for c in members]
                if not idx or np.all(X[:, idx] == X[0, idx]):     # constant here (e.g. n_seen at a k cut)
                    continue
                aucs = []
                for _ in range(repeats):
                    Xp = X.copy()
                    Xp[:, idx] = X[np.ix_(rng.permutation(len(X)), idx)]
                    aucs.append(roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
                rows.append((cv, f, d, kind, name, base, float(np.mean(aucs)), float(len(g))))
    return pd.DataFrame(rows, columns=PERM_COLUMNS)


def univariate_task(pdf: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """One (cut, corpus): every feature alone as a failure score."""
    from sklearn.metrics import roc_auc_score

    cv, d = float(pdf.cut_value.iloc[0]), str(pdf.dataset.iloc[0])
    y = pdf.label.to_numpy()
    if y.min() == y.max():
        return pd.DataFrame(columns=UNI_COLUMNS)
    rows = []
    for c in cols:
        x = pdf[c].to_numpy(dtype=np.float64)
        if np.all(x == x[0]):
            continue
        rows.append((cv, d, c, float(roc_auc_score(y, x)), float(x[y == 1].mean()), float(x[y == 0].mean()),
                     float(len(x))))
    return pd.DataFrame(rows, columns=UNI_COLUMNS)


def summarize_permutation(perm: pd.DataFrame) -> pd.DataFrame:
    if perm.empty:
        return perm
    out = (perm.assign(drop=perm.base_auc - perm.perm_auc)
           .groupby(["cut_value", "dataset", "kind", "name"])
           .agg(base_auc=("base_auc", "mean"), perm_auc=("perm_auc", "mean"), drop=("drop", "mean"),
                drop_sd=("drop", "std"), folds=("fold", "nunique"))
           .reset_index())
    out["group"] = np.where(out["kind"] == "feature", out["name"].map(GROUP_OF), out["name"])
    out["rank"] = out.groupby(["cut_value", "dataset", "kind"]).drop.rank(ascending=False, method="first")
    return out.sort_values(["cut_value", "dataset", "kind", "rank"]).reset_index(drop=True)


def failure_signals(features: DataFrame, cfg: dict, paths: Paths,
                    log: Callable[[str], None] = print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Writes results/signals/permutation.csv (+ per-fold rows) and single_signal_auc.csv."""
    from .train import labeled_frame

    a, m = cfg["analysis"], cfg["model"]
    ks = sorted(float(k) for k in a["cuts"])
    cols = FEATURE_SETS[m["monitor_feature_set"]]
    df = (labeled_frame(features, cfg)
          .filter((F.col("cut_type") == "k") & F.col("cut_value").isin(ks))
          .select("run_id", "dataset", "cut_value", "fold", "label", *cols))
    folds = df.sparkSession.createDataFrame([(i,) for i in range(int(m["folds"]))], "test_fold int")
    fn = partial(permutation_task, cols=cols, algo=str(m["monitor_algo"]), cfg=cfg,
                 repeats=int(a.get("permutation_repeats", 3)), seed=int(m["seed"]))
    t0 = time.time()
    perm = df.crossJoin(F.broadcast(folds)).groupBy("cut_value", "test_fold").applyInPandas(fn, PERM_SCHEMA).toPandas()
    log(f"[signals] permutation importance: {len(ks)} cuts x {int(m['folds'])} folds as Spark tasks in "
        f"{time.time() - t0:.0f}s")
    perm.to_csv(paths.result("signals", "permutation_folds.csv"), index=False)
    summary = summarize_permutation(perm)
    summary.to_csv(paths.result("signals", "permutation.csv"), index=False)

    uni = df.groupBy("cut_value", "dataset").applyInPandas(partial(univariate_task, cols=cols), UNI_SCHEMA).toPandas()
    if not uni.empty:
        uni["group"] = uni.feature.map(GROUP_OF)
        uni["strength"] = (uni.auc - 0.5).abs()
        uni = uni.sort_values(["cut_value", "dataset", "strength"], ascending=[True, True, False])
    uni.to_csv(paths.result("signals", "single_signal_auc.csv"), index=False)

    if not summary.empty:
        k_mid = ks[len(ks) // 2]
        for d in sorted(summary.dataset.unique()):
            g = summary[(summary.cut_value == k_mid) & (summary.dataset == d) & (summary.kind == "group")].head(3)
            u = uni[(uni.cut_value == k_mid) & (uni.dataset == d)].head(3) if not uni.empty else uni
            log(f"[signals] k={k_mid:g} {d}: groups " + ", ".join(f"{r.name} -{r.drop:.3f}" for r in g.itertuples())
                + "; single signals " + ", ".join(f"{r.feature} {r.auc:.2f}" for r in u.itertuples()))
    return summary, uni
