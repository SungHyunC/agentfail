"""Each adapter must recover the same actions from its own raw format."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyspark.sql import functions as F

from agentfail import synth
from agentfail.adapters import AdapterContext, to_compact
from agentfail.adapters.base import derive_repo
from agentfail.registry import load_registry
from agentfail.spark import spark_path


def _run() -> synth.Run:
    steps = [
        synth.Step("search", 'grep -rn "def f" src/', 'search_dir "def f" src', obs="src/a.py:1:def f():"),
        synth.Step("edit", "sed -i 's/a/b/' src/a.py", "edit 1:2\n    return 1\nend_of_edit",
                   editor={"command": "str_replace", "path": "/repo/src/a.py", "old_str": "a", "new_str": "b"},
                   obs="edited"),
        synth.Step("test", "python -m pytest -q", "python -m pytest -q", obs="1 failed, 2 passed", exit_code=1),
        synth.Step("submit", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached",
                   "submit"),
    ]
    for s in steps:
        s.thought = "Reasoning about the next step."
    return synth.Run("acme__widgets-1", "acme/widgets", True, "m1", "issue text", steps)


def _compact(spark, tmp_path, name: str, row: dict, schema, shard: str):
    path = tmp_path / name / shard
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([row], schema=schema), path)
    ctx = AdapterContext(load_registry()[name], shard)
    return to_compact(spark.read.parquet(spark_path(path)), ctx).collect()[0]


def _actions(row):
    return [(m["tool"], m["action"]) for m in row["messages"] if m["role"] == "assistant"]


def test_nebius_ticks(spark, tmp_path):
    row = _compact(spark, tmp_path, "nebius_sweagent", synth.render_nebius(_run()), synth.SCHEMAS["nebius_sweagent"],
                   "train-00000-of-00001.parquet")
    acts = _actions(row)
    assert acts[0] == ("search_dir", 'search_dir "def f" src')
    assert acts[1][0] == "edit" and acts[1][1].startswith("edit 1:2") and acts[1][1].endswith("end_of_edit")
    assert acts[2] == ("bash", "python -m pytest -q")
    assert acts[3] == ("submit", "submit")
    assert row["run_id"] == "nebius_sweagent:train-00000-of-00001:0"
    assert (row["resolved"], row["repo"], row["model"], row["framework"]) == (True, "acme/widgets", "m1", "swe-agent")
    assert row["messages"][0]["role"] == "system" and row["messages"][0]["text_len"] > 0  # system_prompt used


@pytest.mark.parametrize("fmt", ["tool", "xml", "ticks"])
def test_swesmith_formats(spark, tmp_path, fmt):
    row = _compact(spark, tmp_path, "swesmith", synth.render_swesmith(_run(), fmt, 0), synth.SCHEMAS["swesmith"],
                   f"{fmt}-00000-of-00001.parquet")
    assert row["action_format"] == fmt
    acts = _actions(row)
    assert acts[0][1] == 'grep -rn "def f" src/'
    assert acts[1][1].startswith("str_replace_editor str_replace /repo/src/a.py")
    assert acts[2][1] == "python -m pytest -q"
    assert acts[3] == ("submit", "submit")
    tool_obs = [m for m in row["messages"] if m["role"] in ("tool", "user")]
    assert any("OBSERVATION" in (m["text_head"] or "") for m in tool_obs)   # block-list content flattened


def test_swesmith_tool_split_with_text_calls(spark, tmp_path):
    """Most assistant messages of the real `tool` split carry the call as text, not tool_calls."""
    import json

    msgs = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Fix the bug."},
            {"role": "assistant", "content": "Let's look.\n\n<function=bash>\n<parameter=command>cd /testbed && "
             "python reproduce.py</parameter>\n</function>", "thought": "", "action": "", "tool_calls": None},
            {"role": "tool", "content": "OBSERVATION:\nok"},
            {"role": "assistant", "content": "Edit it.", "thought": "Edit it.",
             "action": "str_replace_editor view /testbed/a.py",
             "tool_calls": [{"function": {"name": "str_replace_editor",
                                          "arguments": json.dumps({"command": "view", "path": "/testbed/a.py"})}}]}]
    row = dict(synth.render_swesmith(_run(), "tool", 0), messages=json.dumps(msgs))
    got = _compact(spark, tmp_path, "swesmith", row, synth.SCHEMAS["swesmith"], "tool-00000-of-00001.parquet")
    acts = _actions(got)
    assert acts[0] == ("bash", "cd /testbed && python reproduce.py")
    assert acts[1] == ("str_replace_editor", "str_replace_editor view /testbed/a.py")


def test_openhands(spark, tmp_path):
    row = _compact(spark, tmp_path, "swerebench_openhands", synth.render_rebench(_run(), 0),
                   synth.SCHEMAS["swerebench_openhands"], "trajectories.parquet")
    acts = _actions(row)
    assert acts[0] == ("execute_bash", 'grep -rn "def f" src/')
    assert acts[1] == ("str_replace_editor", "str_replace_editor str_replace /repo/src/a.py a")
    assert acts[2] == ("execute_bash", "python -m pytest -q")
    assert acts[3][0] == "finish" and acts[3][1].startswith("finish ")
    assert row["model"] == "Qwen3-Coder-480B-A35B-Instruct" and row["resolved"] is True
    obs = [m["text_head"] for m in row["messages"] if m["role"] == "tool"]
    assert any("exit code 1" in o for o in obs)


def test_minisweagent(spark, tmp_path):
    row = _compact(spark, tmp_path, "minisweagent", synth.render_mini(_run()), synth.SCHEMAS["minisweagent"],
                   "train-00000-of-00001.parquet")
    acts = _actions(row)
    assert acts[0] == ("bash", 'grep -rn "def f" src/')
    assert acts[1] == ("bash", "sed -i 's/a/b/' src/a.py")
    assert acts[3][1].startswith("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
    assert row["resolved"] is True and row["label_kind"] == "success_only"


def test_truncation_keeps_head_and_tail(spark, tmp_path):
    run = _run()
    run.steps[2].obs = "x" * 5000 + "\n=== 3 failed, 1 passed in 0.1s ==="
    row = _compact(spark, tmp_path, "minisweagent", synth.render_mini(run), synth.SCHEMAS["minisweagent"],
                   "train-00000-of-00001.parquet")
    long_obs = max((m for m in row["messages"] if m["role"] == "user"), key=lambda m: m["text_len"])
    assert long_obs["text_len"] > 5000
    assert len(long_obs["text_head"]) == 512 and len(long_obs["text_tail"]) == 512
    assert "3 failed" in long_obs["text_tail"]


def test_derive_repo(spark):
    cases = {
        "django__django-12345": "django/django",
        "AnalogJ__lexicon-336": "AnalogJ/lexicon",
        "django-money__django-money.835c1ab8.func_pm_ctrl_shuffle__viqnyl9u": "django-money/django-money",
        "oauthlib__oauthlib.1fd52536.combine_file__otc4vogi": "oauthlib/oauthlib",
        "pandas-dev__pandas-dbf8aaf4a3f3b41e5c1a402473df5da43813948f": "pandas-dev/pandas",
        "no-separator": "no-separator",
    }
    df = spark.createDataFrame([(k,) for k in cases], "iid string")
    got = {r["iid"]: r["repo"] for r in df.select("iid", derive_repo(F.col("iid")).alias("repo")).collect()}
    assert got == cases
