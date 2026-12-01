"""Framework-agnostic parsing of actions and observations."""

import pytest

from agentfail.etl.parse import add_parsed_columns


def _parse(spark, rows):
    df = spark.createDataFrame(rows, "tool string, action string, obs_text string, obs_chars long")
    return add_parsed_columns(df).collect()


@pytest.mark.parametrize("tool,action,expected", [
    (None, None, "none"),
    ("think", "think", "think"),
    ("submit", "submit", "submit"),
    ("finish", "finish done", "submit"),
    ("bash", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A", "submit"),
    ("edit", "edit 1:2\nx = 1\nend_of_edit", "edit"),
    ("str_replace_editor", "str_replace_editor str_replace /r/a.py old", "edit"),
    ("bash", "sed -i 's/a/b/' src/a.py", "edit"),
    ("bash", "echo 'x = 1' > src/a.py", "edit"),
    ("str_replace_editor", "str_replace_editor create /r/new.py", "create"),
    ("bash", "python -m pytest tests/ -q", "test"),
    ("bash", "pytest tests > out.txt", "test"),             # redirect of a test run is still a test
    ("bash", "python test_issue.py", "test"),
    ("bash", "python /testbed/detailed_test.py", "test"),
    ("bash", "python /testbed/reproduce_issue.py", "run"),    # 'test' in a directory name does not count
    ("bash", "cd /testbed && python reproduce.py", "run"),     # leading cd is dropped
    ("str_replace_editor", "str_replace_editor view /r/a.py", "view"),
    ("open", "open src/a.py 40", "view"),
    ("bash", "cat src/a.py", "view"),
    ("bash", "cd /repo && grep -rn foo .", "search"),
    ("find_file", 'find_file "a.py"', "search"),
    ("bash", "pip install -e .", "install"),
    ("bash", "git diff", "git"),
    ("bash", "make", "other"),
    ("bash", "PYTHONPATH=. python reproduce.py", "run"),     # env assignment prefix
    ("execute_bash", "timeout 60 python debug.py", "run"),
    ("bash", "cd /testbed && rm -f reproduce.py test_edge.py", "cleanup"),
    ("bash", "PYTHONPATH=src timeout 30 python -m pytest -x", "test"),
])
def test_action_types(spark, tool, action, expected):
    assert _parse(spark, [(tool, action, "", 0)])[0]["action_type"] == expected


def test_exit_codes_and_errors(spark):
    rows = _parse(spark, [
        ("execute_bash", "python x.py", "boom\n[The command completed with exit code 2.]", 30),
        ("bash", "ls", "<returncode>0</returncode>\n<output>\na.py\n</output>", 40),
        ("bash", "python x.py", 'Traceback (most recent call last):\n  File "x.py"\nValueError: bad', 50),
        ("bash", "pyhton x.py", "bash: pyhton: command not found", 30),
        ("edit", "edit 1:2", "Your proposed edit has introduced new syntax error(s).", 40),
        ("bash", "ls", "Your output was not formatted correctly. You must always include one command.", 60),
        ("execute_bash", "cd /repo && grep -rn foo .", "\n[The command completed with exit code 1.]", 40),
        ("execute_bash", "grep -rn foo src/", "grep: src/: No such file or directory\n"
                                              "[The command completed with exit code 2.]", 60),
    ])
    assert (rows[0]["exit_code"], rows[0]["is_error"]) == (2, True)
    assert (rows[1]["exit_code"], rows[1]["is_error"]) == (0, False)
    assert rows[2]["has_traceback"] and rows[2]["is_error"] and rows[2]["exit_code"] is None
    assert rows[3]["is_error"]
    assert rows[4]["edit_failed"] and rows[4]["is_error"]
    assert rows[5]["format_error"]
    assert (rows[6]["exit_code"], rows[6]["is_error"]) == (1, False)    # grep found nothing
    assert rows[7]["is_error"]


def test_test_outcomes(spark):
    rows = _parse(spark, [
        ("bash", "python -m pytest -q", "..F\n===== 1 failed, 2 passed in 0.12s =====", 50),
        ("bash", "python -m pytest -q", "...\n===== 3 passed in 0.10s =====\n[The command completed with exit code 0.]", 60),
        ("bash", "python -m unittest", "F.\nFAILED (failures=1)", 20),
        ("bash", "ls", "1 failed", 8),                                   # not a test command
    ])
    assert rows[0]["is_test"] and rows[0]["test_failed"] and rows[0]["tests_failed"] == 1 and rows[0]["tests_passed"] == 2
    assert rows[1]["test_passed"] and not rows[1]["test_failed"]
    assert rows[2]["test_failed"]
    assert not rows[3]["is_test"] and not rows[3]["test_failed"]


def test_cmd_normalization(spark):
    row = _parse(spark, [("bash", "cd /testbed  &&   python   reproduce.py ", "", 0)])[0]
    assert row["cmd"] == "python reproduce.py"
    assert row["cmd_head"] == "python"
