"""Follow-up analyses: learning curve, failure signals, issue clustering, billing check, pre-flight check."""

import numpy as np
import pandas as pd
import pytest

from agentfail.features.prefix import ALL_FEATURES
from agentfail.models.learning_curve import fit_fraction, plateau, summarize
from agentfail.models.preflight import (STEP0_SETS, apply_two_stage, auc_table, calibrate_two_stage,
                                        cross_fit_two_stage, fit_predict_step0, issue_columns, policy_summary,
                                        skip_threshold, step0_task, top_terms)
from agentfail.models.savings_check import billing_savings, call_costs, lead_times
from agentfail.models.signals import FEATURE_GROUPS, permutation_task, univariate_task
from agentfail.policy.issues import issue_outcomes, pair_aucs
from agentfail.policy.restart import replay_issue


def _frame(n=600, seed=0, signal="rate_err"):
    """Feature rows at one k cut: label = failure, driven by one feature plus noise."""
    rng = np.random.default_rng(seed)
    pdf = pd.DataFrame(rng.normal(size=(n, len(ALL_FEATURES))), columns=ALL_FEATURES)
    pdf["n_seen"] = 20.0                                   # constant at a k cut
    pdf["label"] = (pdf[signal] + rng.normal(scale=0.5, size=n) > 0).astype(float)
    pdf["dataset"] = np.where(np.arange(n) % 2 == 0, "a", "b")
    pdf["fold"] = np.arange(n) % 3
    pdf["run_id"] = [f"r{i}" for i in range(n)]
    pdf["cut_value"] = 20.0
    return pdf


def test_feature_groups_cover_every_feature_once():
    members = [f for g in FEATURE_GROUPS.values() for f in g]
    assert sorted(members) == sorted(ALL_FEATURES)


def test_learning_curve_uses_nested_training_subsets(cfg):
    pdf = _frame()
    pdf["u"] = np.random.default_rng(1).uniform(size=len(pdf))
    folds = pd.concat([fit_fraction(pdf.assign(fraction=f), cols=ALL_FEATURES, algos=["lr"], cfg=cfg)
                       for f in (0.1, 0.5, 1.0)])
    s = summarize(folds)
    pooled = s[s.scope == "all"].sort_values("fraction")
    assert (np.diff(pooled.n_train.to_numpy()) > 0).all()
    assert pooled.auc.iloc[-1] > 0.8 and pooled.gap_to_full.iloc[-1] == 0
    assert set(plateau(s).scope) == {"all", "dataset=a", "dataset=b"}


def test_permutation_importance_finds_planted_signal(cfg):
    pdf = _frame(n=900, signal="rate_repeat_fail").assign(test_fold=0)
    out = permutation_task(pdf, cols=ALL_FEATURES, algo="lr", cfg=cfg, repeats=2, seed=0)
    out = out.assign(drop=out.base_auc - out.perm_auc)
    groups = out[out["kind"] == "group"].groupby("name")["drop"].mean()
    feats = out[out["kind"] == "feature"].groupby("name")["drop"].mean()
    assert groups.idxmax() == "Repeated failing commands"
    assert feats.idxmax() == "rate_repeat_fail"
    assert "n_seen" not in set(out["name"])                # constant at a k cut: nothing to shuffle


def test_single_signal_auc_shows_direction():
    pdf = _frame(n=400, signal="rate_err")
    out = univariate_task(pdf[pdf.dataset == "a"], cols=["rate_err", "rate_view", "n_seen"]).set_index("feature")
    assert out.loc["rate_err", "auc"] > 0.75                # higher in failing runs
    assert abs(out.loc["rate_view", "auc"] - 0.5) < 0.15
    assert "n_seen" not in out.index


def test_issue_outcomes_arithmetic():
    per_issue = pd.DataFrame({"dataset": ["d"] * 3, "instance_id": ["A", "B", "C"], "n": [4, 4, 4], "s": [0, 4, 2]})
    r = issue_outcomes(per_issue).set_index("scope").loc["dataset=d"]
    assert r.share_never == pytest.approx(1 / 3) and r.share_always == pytest.approx(1 / 3)
    assert r.any_success == pytest.approx(2 / 3)
    assert r.p_other_after_fail == pytest.approx((2 * 2 / 3) / 6)          # only issue C has a second chance
    assert r.p_other_after_success == pytest.approx((4 * 3 / 3 + 2 * 1 / 3) / 6)
    assert r.issue_r2 == pytest.approx(1 - 1 / 3)


def test_pair_aucs_split_within_and_between_issues():
    # Issue A is hard (high scores), B easy (low); inside each issue the resolved run scores higher.
    pdf = pd.DataFrame({"dataset": "d", "k": 10, "instance_id": ["A", "A", "B", "B"], "model": "m",
                        "label": [1, 0, 1, 0], "p_fail": [0.80, 0.85, 0.10, 0.15]})
    r = pair_aucs(pdf).iloc[0]
    assert r.auc_within_issue == 0.0 and r.auc_within_issue_model == 0.0
    assert r.auc_between_issues == 0.5
    assert r.auc_all == pytest.approx(0.25)
    assert r.pairs_within_issue == 2 and r.mixed_issues == 2


def test_replay_reference_policies():
    # Run A resolves for 10 units; run B fails after 10 units. Budget 1.2x: only a cheap stop of B helps.
    df = pd.DataFrame({"dataset": ["d", "d"], "instance_id": ["i", "i"], "total_cost_chars": [10.0, 10.0],
                       "resolved": [True, False], "unit": [10.0, 10.0], "stop_cost": [3.0, 2.0],
                       "monitor_nofa": [np.nan, 2.0], "oracle": [np.nan, 1.0]})
    out = replay_issue(df, budgets=[1.2], caps=[], permutations=200, seed=1).set_index("policy").p_success
    assert out["monitor"] == 0.0                           # its false alarm kills the only success
    assert out["monitor_nofa"] == 1.0 and out["oracle"] == 1.0
    assert out["none"] == pytest.approx(0.5, abs=0.15)


def test_billing_savings_and_lead_times():
    per_run = pd.DataFrame({"dataset": ["d", "d"], "stopped": [True, False],
                            "total_proxy": [100.0, 50.0], "stop_proxy": [20.0, np.nan],
                            "total_cached": [40.0, 20.0], "stop_cached": [15.0, np.nan]})
    out = billing_savings(per_run, ["proxy", "cached"]).set_index(["scope", "billing"]).savings
    assert out[("all", "proxy")] == pytest.approx(1 - 70 / 150)
    assert out[("all", "cached")] == pytest.approx(1 - 35 / 60)
    dec = pd.DataFrame({"dataset": ["d", "d"], "fail": [1, 0], "n_steps": [50, 30], "flag_k": [10.0, 20.0],
                        "stop_cost": [10.0, 40.0], "total_cost_chars": [100.0, 50.0]})
    lead = lead_times(dec).set_index(["scope", "outcome"])
    assert lead.loc[("all", "caught failure"), "median_steps_left"] == 40
    assert lead.loc[("all", "false alarm"), "median_saved_share"] == pytest.approx(0.2)


def test_call_costs_proxy_and_cache(spark):
    steps = spark.createDataFrame(
        [("r", 0, 100, 10), ("r", 1, 150, 10), ("r", 2, 200, 20)],
        "run_id string, step_idx int, in_chars long, action_chars long")
    billing = {"proxy": {"cache_read": 1.0, "output": 1.0}, "cached": {"cache_read": 0.1, "output": 1.0}}
    rows = {r.step_idx: r for r in call_costs(steps, billing).collect()}
    assert [rows[i].cum_proxy for i in range(3)] == [110, 270, 490]      # in + out, summed
    # Step 1: 110 of the 150 input chars were the previous prompt + answer (cached at 0.1).
    assert rows[1].cost_cached == pytest.approx(0.1 * 110 + 40 + 10)
    assert rows[2].cum_cached < rows[2].cum_proxy


# ----------------------------------------------------------------------------- pre-flight check
MARKERS = ["ISSUE:", "<issue_description>", "<pr_description>"]


def test_issue_columns_cut_the_scaffold(spark):
    rows = [
        ("a", [("system", 50, "You are an agent"), ("user", 900, "We're solving this. ISSUE:\nParser crashes on ''")]),
        ("b", [("user", 400, "<uploaded_files>\n/w\n</uploaded_files>\n<issue_description>\nSlash in names")]),
        ("c", [("user", 30, "No marker here")]),
        ("d", [("system", 10, "only a system prompt")]),
    ]
    df = spark.createDataFrame(rows, "run_id string, messages array<struct<role:string,text_len:int,text_head:string>>")
    out = {r.run_id: r for r in issue_columns(df, MARKERS).collect()}
    assert out["a"].issue == "Parser crashes on ''" and out["a"].task_chars == 900
    assert out["b"].issue == "Slash in names"
    assert out["c"].issue == "No marker here"                # no marker: the head is kept as it is
    assert out["d"].issue == "" and out["d"].task_chars == 0  # no user message


def _issue_runs(n_issues=240, runs_per_issue=3, seed=0):
    """Hard issues carry a planted phrase; the LLM and the message length are unrelated to the outcome."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_issues):
        hard = rng.random() < 0.5
        words = " ".join(rng.choice(["parser", "crash", "input", "value", "error", "module"], size=6))
        text = f"{words} {'refactor the architecture' if hard else 'a small typo fix in docs'}"
        for r in range(runs_per_issue):
            rows.append(dict(run_id=f"r{i}_{r}", dataset="d", instance_id=f"i{i}", repo=f"o/repo{i % 12}",
                             fold=(i % 12) % 4, label=int(rng.random() < (0.85 if hard else 0.2)),
                             model_key=f"m{r % 2}", task_chars=int(rng.integers(500, 5000)), issue=text))
    return pd.DataFrame(rows)


def test_step0_scores_find_the_issue_signal_and_are_nested(cfg):
    pdf = _issue_runs()
    pre = dict(cfg["analysis"]["preflight"])
    out = pd.concat([step0_task(pdf.assign(outer_fold=f), pre) for f in range(4)], ignore_index=True)
    test, train = out[out.side == "test"], out[out.side == "train"]
    assert set(test.feature_set) == set(STEP0_SETS)
    assert (test.groupby(["run_id", "feature_set"]).size() == 1).all()        # each run once, on its own fold
    assert (train.groupby("run_id").outer_fold.nunique() == 3).all()        # and once per other outer fold
    auc = auc_table(out, pdf)[1].set_index("feature_set").auc
    assert auc["issue_text"] > 0.75 and auc["step0"] > 0.75
    assert abs(auc["length"] - 0.5) < 0.12 and abs(auc["model"] - 0.5) < 0.12
    # Nesting: the training-side score of a fold-1 run under outer fold 0 comes from a model that saw
    # neither fold 0 nor fold 1.
    expect = fit_predict_step0(pdf[~pdf.fold.isin([0, 1])], pdf[pdf.fold == 1], STEP0_SETS["step0"], pre)
    got = train[train.outer_fold == 0].set_index("run_id").p.loc[pdf[pdf.fold == 1].run_id]
    assert np.allclose(got.to_numpy(), expect)


def _policy_runs():
    runs = pd.DataFrame({"run_id": [f"r{i}" for i in range(6)], "dataset": "d", "fail": [0, 0, 0, 0, 1, 1],
                         "s0": [0.1, 0.2, 0.3, 0.9, 0.95, 0.5], "total_cost_chars": 10.0, "half": 0})
    ck = pd.DataFrame({"run_id": ["r0", "r1", "r2"], "k": 5, "p_fail": [0.2, 0.5, 0.8], "cost_at_k": 3.0})
    return runs, ck


def test_two_stage_policy_shares_one_budget():
    runs, ck = _policy_runs()
    # Half of a 50 % budget goes to skipping: the 0.75 quantile of the resolved runs' scores (0.1, 0.2, 0.3, 0.9).
    assert skip_threshold(np.array([0.1, 0.2, 0.3, 0.9]), 0.25) == pytest.approx(0.45)
    t0, tau = calibrate_two_stage(ck, runs, target=0.52, share=0.5)   # skip budget 0.26: r3-r5 are above
    dec = apply_two_stage(ck, runs, t0, tau).set_index("run_id")
    assert dec.skipped.tolist() == [False, False, False, True, True, True]
    # The monitor gets the rest of the budget on the runs left, (0.52 - 0.25) / (1 - 0.25) = 0.36 of r0-r2:
    # one false alarm (r2), not two.
    assert dec.stopped.tolist() == [False, False, True, False, False, False]
    assert dec.used_cost.tolist() == [10.0, 10.0, 3.0, 0.0, 0.0, 0.0]          # a skipped run costs nothing
    s = policy_summary(dec.reset_index())
    assert s["fpr"] == pytest.approx(0.5) and s["skip_fpr"] == pytest.approx(0.25) and s["tpr"] == 1.0
    assert s["token_savings"] == pytest.approx(1 - 23 / 60)
    assert s["savings_from_skips"] == pytest.approx(30 / 60)


def test_cross_fit_picks_the_share_that_saves_most():
    rng = np.random.default_rng(3)
    n = 400
    fail = (np.arange(n) % 2).astype(int)
    runs = pd.DataFrame({"run_id": [f"r{i}" for i in range(n)], "dataset": "d", "fail": fail,
                         "s0": np.where(fail == 1, 0.8, 0.2) + rng.normal(scale=0.05, size=n),
                         "total_cost_chars": 100.0, "half": (np.arange(n) // 2) % 2})
    ck = pd.DataFrame({"run_id": runs.run_id, "k": 5, "p_fail": rng.uniform(size=n), "cost_at_k": 20.0})
    dec, info = cross_fit_two_stage(ck, runs, target=0.05, shares=[0.0, 0.5, 1.0])
    assert [i["skip_share"] for i in info] == [1.0, 1.0]     # the issue score separates, the monitor is noise
    s = policy_summary(dec)
    assert s["fpr"] <= 0.1 and s["token_savings"] > 0.4 and len(dec) == n


def test_top_terms_name_the_planted_phrase(cfg):
    pdf = _issue_runs(n_issues=300)
    pre = {**cfg["analysis"]["preflight"], "term_min_repos": 3, "top_terms": 5}
    terms = top_terms(pdf, pre)
    # The planted phrases' n-grams have identical columns, so which of them rank first is arbitrary.
    hard = {"refactor", "the", "architecture", "refactor the", "the architecture"}
    easy = {"small", "typo", "fix", "in", "docs", "small typo", "typo fix", "fix in", "in docs"}
    assert set(terms[terms.direction == "failure"].term) <= hard
    assert set(terms[terms.direction == "success"].term) <= easy
    assert len(terms) == 10 and (terms.repos >= 3).all()
