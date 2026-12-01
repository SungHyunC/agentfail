"""Window-function prefix features and prefix cuts on hand-made steps."""

import pytest

from agentfail.features.prefix import extract_cuts, step_running_features

COLS = ("run_id string, step_idx int, n_steps int, action_type string, cmd string, edit_path string, exit_code int, "
        "is_error boolean, has_traceback boolean, edit_failed boolean, format_error boolean, is_timeout boolean, "
        "obs_truncated boolean, obs_empty boolean, test_failed boolean, test_passed boolean, action_chars int, "
        "thought_chars int, obs_chars long, ctx_chars long, cum_cost_chars long")


def _steps(run_id, spec):
    """spec: list of (action_type, cmd, failed)."""
    n = len(spec)
    rows = []
    for i, (at, cmd, failed) in enumerate(spec):
        is_test = at == "test"
        rows.append((run_id, i, n, at, cmd, "a.py" if at == "edit" else None, 1 if failed else 0, failed, False, False,
                     False, False, False, False, is_test and failed, is_test and not failed, 40, 20, 100,
                     1000 * (i + 1), 500 * (i + 1) * (i + 2) // 2))
    return rows


@pytest.fixture(scope="module")
def feats(spark, cfg):
    r1 = _steps("r1", [("search", "ls", False), ("search", "ls", False), ("search", "ls", False),
                       ("test", "pytest", True), ("edit", "edit a", False), ("test", "pytest", True)])
    r2 = _steps("r2", [("view", "cat a.py", False)] * 5)
    r3 = _steps("r3", [("view", f"cat f{i}.py", False) for i in range(10)])
    df = spark.createDataFrame(r1 + r2 + r3, COLS)
    sf = step_running_features(df, cfg)
    return {(r["run_id"], r["step_idx"]): r for r in sf.collect()}, extract_cuts(sf, cfg).collect()


def test_running_features(feats):
    rows, _ = feats
    last = rows[("r1", 5)]
    assert last["n_seen"] == 6
    assert last["rate_repeat"] == pytest.approx(3 / 6)          # ls, ls, pytest repeated
    assert last["rate_consec_repeat"] == pytest.approx(2 / 6)
    assert last["max_streak"] == 3
    assert last["distinct_cmd_ratio"] == pytest.approx(3 / 6)
    assert last["cnt_test_fail"] == 2
    assert last["cnt_repeat_fail"] == 1                          # pytest failed again
    assert last["rate_edit_then_test"] == pytest.approx(1 / 6)
    assert last["rate_fix_after_fail"] == pytest.approx(1 / 6)
    assert last["last_test_failed"] == 1
    assert last["since_edit_frac"] == pytest.approx(1 / 6)
    assert last["cnt_files_edited"] == 1
    assert rows[("r1", 2)]["rate_test"] == 0                     # no future leakage
    assert rows[("r2", 4)]["max_streak"] == 5


def test_near_duplicates(spark, cfg):
    from agentfail.features.minhash import near_duplicate_steps

    spec = [("edit", "edit 41:43 return self.value + offset", False),
            ("view", "cat setup.py", False),
            ("edit", "edit 45:47 return self.value + offset", False),     # same edit, other line numbers
            ("search", "grep -rn 'def compute_total' src/", False),
            ("run", "ls", False)]                                         # too short to sign
    df = spark.createDataFrame(_steps("r9", spec) + _steps("r8", spec[2:3]), COLS)
    nd = {(r["run_id"], r["step_idx"]): r for r in near_duplicate_steps(df, cfg).collect()}
    assert nd[("r9", 2)]["near_dup"] and nd[("r9", 2)]["near_dup_sim"] == pytest.approx(1.0)
    assert ("r9", 0) not in nd                                    # nothing earlier to match
    assert not any(r["near_dup"] for k, r in nd.items() if k != ("r9", 2))
    assert ("r8", 0) not in nd                                    # matches never cross runs

    sf = {r["step_idx"]: r for r in step_running_features(df, cfg, near_dup=True).collect()
          if r["run_id"] == "r9"}
    assert sf[1]["cnt_near_dup"] == 0 and sf[2]["cnt_near_dup"] == 1 and sf[4]["cnt_near_dup"] == 1


def test_cuts(feats):
    _, cuts = feats
    got = {(r["run_id"], r["cut_type"], r["cut_value"]): int(r["n_seen"]) for r in cuts}
    assert got[("r1", "frac", 0.5)] == 3
    assert got[("r1", "frac", 1.0)] == 6
    assert got[("r3", "frac", 0.3)] == 3                         # 0.3 * 10 must not round up to 4
    assert got[("r1", "k", 5.0)] == 5                            # r1 still running after 5 steps
    assert ("r2", "k", 5.0) not in got                           # r2 ended at step 5: not monitored
    assert got[("r3", "k", 5.0)] == 5
    assert ("r3", "k", 10.0) not in got
