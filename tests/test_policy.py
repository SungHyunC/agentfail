"""Restart replay, monitor calibration and the Amdahl fit (pure numpy/pandas)."""

import numpy as np
import pandas as pd
import pytest

from agentfail.models.monitor import apply_policy, calibrate, fpr_of
from agentfail.perf.scaling import fit_amdahl, karp_flatt
from agentfail.policy.restart import bootstrap_ci, replay_issue


def _issue(stop_b=np.nan):
    # Run A resolves for 10 units; run B fails after 10 units (or is stopped at stop_b by the monitor).
    return pd.DataFrame({"dataset": ["d", "d"], "instance_id": ["i", "i"], "total_cost_chars": [10.0, 10.0],
                         "resolved": [True, False], "unit": [10.0, 10.0], "stop_cost": [np.nan, stop_b]})


def _p(out, policy, bx):
    return float(out[(out.policy == policy) & (out.budget_x == bx)].p_success.iloc[0])


def test_replay_budget_logic():
    out = replay_issue(_issue(stop_b=2.0), budgets=[1.0, 1.2, 2.0], caps=[], permutations=400, seed=1)
    # Budget 1x: success only when A comes first (~50%), for both policies.
    assert _p(out, "none", 1.0) == pytest.approx(0.5, abs=0.1)
    # Budget 1.2x: without a monitor, B-first burns 10 and A no longer fits; stopping B at 2 leaves room.
    assert _p(out, "none", 1.2) == pytest.approx(0.5, abs=0.1)
    assert _p(out, "monitor", 1.2) == 1.0
    assert _p(out, "none", 2.0) == 1.0


def test_false_positive_loses_success():
    df = _issue()
    df.loc[0, "stop_cost"] = 3.0          # the monitor wrongly stops the run that would resolve
    out = replay_issue(df, budgets=[5.0], caps=[], permutations=50, seed=1)
    assert _p(out, "monitor", 5.0) == 0.0
    assert _p(out, "none", 5.0) == 1.0


def test_bootstrap_ci_brackets_mean():
    rng = np.random.default_rng(0)
    vals = rng.uniform(0, 1, 500)
    lo, hi = bootstrap_ci(vals, 300, rng)
    assert lo < vals.mean() < hi and hi - lo < 0.1


def test_monitor_calibration_hits_target():
    rng = np.random.default_rng(3)
    n = 400
    runs = pd.DataFrame({"run_id": [f"r{i}" for i in range(n)], "fail": rng.integers(0, 2, n),
                         "total_cost_chars": rng.uniform(100, 200, n), "dataset": "d", "framework": "f"})
    ck = []
    for r in runs.itertuples():
        for k in (5, 10, 20):
            p = np.clip(rng.normal(0.65 if r.fail else 0.35, 0.15), 0, 1)
            ck.append((r.run_id, k, p, k * 5.0))
    ck = pd.DataFrame(ck, columns=["run_id", "k", "p_fail", "cost_at_k"])
    alpha, tau = calibrate(ck, runs, 0.10)
    assert fpr_of(ck, runs, alpha) <= 0.10 + 1e-9
    assert fpr_of(ck, runs, alpha) > 0.05                      # not trivially conservative
    dec = apply_policy(ck, runs, tau)
    assert dec.loc[dec.fail == 1, "stopped"].mean() > 0.5      # most failures are caught
    stopped = dec[dec.stopped]
    assert (stopped.used_cost <= stopped.total_cost_chars).all()


def test_amdahl_fit_recovers_serial_fraction():
    cores = np.array([1, 2, 4, 6, 8])
    times = 100 * (0.2 + 0.8 / cores)
    fit = fit_amdahl(cores, times)
    assert fit["serial_fraction"] == pytest.approx(0.2, abs=1e-3)
    assert fit["r2"] == pytest.approx(1.0)
    kf = karp_flatt(cores, times[0] / times)
    assert np.allclose(kf[1:], 0.2)
