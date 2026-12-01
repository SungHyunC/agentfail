"""Whole pipeline on a small synthetic corpus (slow: ~2-4 minutes)."""

import argparse

import h5py
import pandas as pd
import pytest

from agentfail import cli
from agentfail.config import Paths


@pytest.mark.slow
def test_pipeline_end_to_end(cfg, spark):
    paths = Paths.from_config(cfg)
    ns = argparse.Namespace
    steps = [
        (cli.cmd_synth, ns(issues=12)),
        (cli.cmd_ingest, ns(datasets=None, source="synth", max_shards=None, keep_raw=True)),
        (cli.cmd_etl, ns(datasets=None)),
        (cli.cmd_features, ns(datasets=None, no_minhash=False)),
        (cli.cmd_train, ns(algos="lr,gbt", sample=None, reliable_auc=0.75)),
        (cli.cmd_transfer, ns(algo="gbt")),
        (cli.cmd_monitor, ns()),
        (cli.cmd_restart, ns()),
        (cli.cmd_learning_curve, ns()),
        (cli.cmd_signals, ns()),
        (cli.cmd_issues, ns()),
        (cli.cmd_savings_check, ns()),
        (cli.cmd_preflight, ns()),
        (cli.cmd_export, ns(out=None)),
        (cli.cmd_mast, ns(source="synth")),
        (cli.cmd_plots, ns()),
        (cli.cmd_replay, ns(run_id=None, pick="any", dataset=None, seed=0, delay=0.0, no_color=True)),
    ]
    for fn, args in steps:
        assert fn(args, cfg, paths) == 0, fn.__name__

    quality = (paths.results / "quality" / "quality.json").read_text(encoding="utf-8")
    assert "duplicate run_id" not in quality

    curves = pd.read_csv(paths.results / "curves" / "summary.csv")
    full = curves[(curves.cut_type == "frac") & (curves.cut_value == 1.0) & (curves.feature_set == "behavior")]
    assert full.auc.max() > 0.6                              # planted signal is learnable

    savings = pd.read_csv(paths.results / "monitor" / "token_savings.csv")
    overall = savings[savings.scope == "all"].iloc[0]
    # ~50 synthetic runs per corpus: the per-corpus thresholds are cross-fitted on halves holding a handful
    # of resolved runs, so the realized FPR here is far from the target (0.3-0.6). The calibration itself is
    # tested in test_policy.py; this only checks that the monitor ran, stopped failures and saved tokens.
    assert 0 <= overall.fpr <= 1 and overall.tpr > 0 and overall.token_savings >= 0

    restart = pd.read_csv(paths.results / "restart" / "restart.csv")
    assert {"none", "monitor", "cap_10", "monitor_nofa", "oracle"} <= set(restart.policy)
    best = restart[restart.scope == "all"].groupby("policy").resolve_rate.mean()
    assert best["oracle"] >= best["none"] - 1e-9            # a perfect monitor never loses a success

    for f in ("learning_curve/summary.csv", "signals/permutation.csv", "signals/single_signal_auc.csv",
              "issues/outcomes.csv", "issues/pair_auc.csv", "monitor/billing.csv", "monitor/lead_time.csv",
              "preflight/step0_auc.csv", "preflight/curves.csv", "preflight/policy.csv", "preflight/top_terms.csv"):
        assert (paths.results / f).exists(), f
    billing = pd.read_csv(paths.results / "monitor" / "billing.csv").set_index(["scope", "billing"]).savings
    proxy = savings[(savings.scope == "all") & (savings.target_fpr == cfg["model"]["target_fpr"])].token_savings
    if len(proxy):                                         # the proxy bill reproduces the monitor's savings
        assert billing[("all", "proxy")] == pytest.approx(float(proxy.iloc[0]), abs=1e-9)
        # ... and so does the pre-flight stage's `monitor` policy (same scores, same cross-fitting)
        policy = pd.read_csv(paths.results / "preflight" / "policy.csv").set_index(["policy", "scope"])
        assert policy.loc[("monitor", "all"), "token_savings"] == pytest.approx(float(proxy.iloc[0]), abs=1e-9)
    step0 = pd.read_csv(paths.results / "preflight" / "step0_auc.csv")
    assert set(step0.feature_set) == {"issue_text", "length", "model", "step0"}

    with h5py.File(paths.data / "prefix_features.h5") as h5:
        assert h5["X"].ndim == 3 and h5["X"].shape[0] == h5["y"].shape[0] == h5["run_id"].shape[0]

    assert (paths.results / "mast" / "signal_auc.csv").exists()
    assert (paths.figures / "predictability_curve.png").exists()
