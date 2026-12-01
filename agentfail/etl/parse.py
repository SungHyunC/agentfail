"""Framework-agnostic parsing of actions and observations, as Spark SQL expressions.

Input columns: tool, action (from the adapters) and obs_text (head and tail of the
observation messages). Every rule is a regular expression evaluated by Spark, so
parsing runs inside the JVM on all cores without Python UDFs.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

# --- actions -----------------------------------------------------------------
TEST_RE = (r"(^|[\s;&|(/])(pytest|py\.test|nosetests|tox|unittest|runtests(\.py)?|ctest|rspec|phpunit|jest|mocha)\b"
           r"|manage\.py\s+test\b|\bgo\s+test\b|\bcargo\s+test\b|\b(npm|yarn|pnpm)\s+(run\s+)?test\b"
           r"|\bmvn\s+test\b|\bgradlew?\s+test\b|\bmake\s+(test|check)\b"
           # `python test_x.py` / `python /testbed/detailed_test.py` - "test" in the file name,
           # not in a directory (SWE-smith repositories live in /testbed)
           r"|\bpython[\d.]*\s+(-\S+\s+)*(\S*/)?[^/\s]*test[^/\s]*\.py\b")
EDIT_STRONG_RE = (r"\bsed\s+-i\b|\bapply_patch\b|\bpatch\s+-p\d|\bgit\s+apply\b|\bcat\s*>{1,2}\s*\S+"
                  r"|\bcat\s*<<|\bperl\s+-pi\b")
EDIT_REDIRECT_RE = (r">{1,2}\s*\S+\.(py|pyi|pyx|cfg|toml|ini|json|ya?ml|js|jsx|ts|tsx|c|cc|cpp|h|hpp|go|rs|java"
                    r"|rb|php|scala|kt)\b|\btee\s+\S+\.\w+")
SOURCE_FILE_RE = (r"([\w./-]+\.(?:py|pyi|pyx|cfg|toml|ini|json|ya?ml|js|jsx|ts|tsx|c|cc|cpp|h|hpp|go|rs|java"
                  r"|rb|php|scala|kt|md|rst|txt))\b")

# --- observations --------------------------------------------------------------
EXIT_PATTERNS = (
    r"\[The command completed with exit code (-?\d+)\.?\]",   # OpenHands
    r"\[Command finished with exit code (-?\d+)\]",           # older OpenHands
    r"<returncode>\s*(-?\d+)\s*</returncode>",                # mini-swe-agent
    r"(?i)\bexit(?:ed with)? code:? (-?\d+)\b",                 # generic
)
TRACEBACK_RE = r"Traceback \(most recent call last\)"
ERROR_LINE_RE = r"(?m)^\s*(?:[A-Za-z_][\w.]*)?(?:Error|Exception)(?::|$)|^\s*ERROR\b"
SHELL_ERROR_RE = (r"(?im)(command not found|no such file or directory|^fatal:|segmentation fault|permission denied"
                  r"|cannot access|syntax error near unexpected token)")
EDIT_FAIL_RE = (r"(?i)(proposed edit has introduced new syntax error|no replacement was performed"
                r"|did not appear verbatim|is not a valid (file|path)|the path \S+ does not exist"
                r"|invalid `?view_range|could not find the (string|text)|unable to apply)")
FORMAT_ERROR_RE = (r"(?i)(was not formatted correctly|exactly one action|exactly _?one_? function call"
                   r"|did not use any tool calls|please continue working on the task"
                   r"|you must use one of the (tools|commands)|did not include a valid (command|action))")
TIMEOUT_RE = (r"(?i)(timed out|timeout expired|has no new output after \d+ seconds|command took too long"
              r"|exit code 124\b|<returncode>-1</returncode>)")
TRUNC_RE = (r"(?i)(output was too long|observations should not include more than|output truncated"
            r"|observation truncated|<response clipped>|too long[,.] please)")
EMPTY_RE = r"(?i)(did not produce any output|ran successfully and did not produce)"


def normalize_cmd(action: Column) -> Column:
    """Whitespace-collapsed command without leading `cd <dir> &&`, <=256 chars."""
    a = F.regexp_replace(action, r"\s+", " ")
    a = F.regexp_replace(a, r"^\s+|\s+$", "")
    a = F.regexp_replace(a, r"^(cd [^&;|]+?\s*(&&|;)\s*)+", "")
    return F.when(a != "", F.substring(a, 1, 256))


# Leading `VAR=value`, `sudo`, `env`, `time`, `timeout 30`, `nohup` do not change what a command does.
CMD_PREFIX_RE = r"^(?:\w+=\S*\s+)*(?:(?:sudo|time|env|nohup|timeout\s+\S+)\s+(?:\w+=\S*\s+)*)*"


def cmd_head(cmd: Column) -> Column:
    return F.lower(F.regexp_extract(F.regexp_replace(cmd, CMD_PREFIX_RE, ""), r"^(\S+)", 1))


def action_type(tool: Column, cmd: Column) -> Column:
    t = F.lower(F.coalesce(tool, F.lit("")))
    a = F.regexp_replace(F.lower(F.coalesce(cmd, F.lit(""))), CMD_PREFIX_RE, "")
    sub = F.regexp_extract(a, r"^str_replace_editor\s+(\w+)", 1)
    return (
        F.when((t == "") & (a == ""), F.lit("none"))
        # think + OpenHands' planning tool (task_tracker): reasoning steps without an effect
        .when(t.isin("think", "task_tracker") | a.startswith("think"), F.lit("think"))
        .when(t.isin("finish", "submit") | a.rlike(r"^(submit|finish)\b")
              | a.rlike(r"complete_task_and_submit_final_output|mini_swe_agent_final_output"), F.lit("submit"))
        .when(sub.isin("str_replace", "insert", "undo_edit", "edit") | (t == "edit") | a.rlike(r"^edit\s+\d+")
              | a.rlike(EDIT_STRONG_RE), F.lit("edit"))
        .when((sub == "create") | (t == "create") | a.rlike(r"^(create|touch)\s+\S+"), F.lit("create"))
        .when(a.rlike(TEST_RE), F.lit("test"))
        .when(a.rlike(EDIT_REDIRECT_RE), F.lit("edit"))
        .when((sub == "view") | t.isin("open", "goto", "scroll_up", "scroll_down", "filemap")
              | a.rlike(r"^(open|goto|scroll_up|scroll_down|cat|head|tail|less|more|nl|bat)\b|^sed -n"), F.lit("view"))
        .when(t.isin("find_file", "search_dir", "search_file")
              | a.rlike(r"^(find_file|search_dir|search_file|grep|egrep|rg|ag|find|ls|tree|locate|git grep)\b"),
              F.lit("search"))
        .when(a.rlike(r"^(pip3?|conda|apt(-get)?|poetry|uv|npm install|yarn add)\b|^python[\d.]* -m pip\b"),
              F.lit("install"))
        .when(a.rlike(r"^git\b"), F.lit("git"))
        # deleting files - mostly the agent's own reproduction scripts once it is done with them
        .when(a.rlike(r"^(rm|unlink)\b"), F.lit("cleanup"))
        .when(a.rlike(r"^(python[\d.]*|node|bash|sh|ruby|perl|java|go run|ipython|\./)"), F.lit("run"))
        .otherwise(F.lit("other"))
    )


def edit_path(cmd: Column, atype: Column) -> Column:
    editor = F.regexp_extract(cmd, r"^str_replace_editor\s+\w+\s+(\S+)", 1)
    generic = F.regexp_extract(cmd, SOURCE_FILE_RE, 1)
    p = F.when(editor != "", editor).when(generic != "", generic)
    return F.when(atype.isin("edit", "create"), p)


def exit_code(obs: Column) -> Column:
    vals = [F.regexp_extract(obs, p, 1) for p in EXIT_PATTERNS]
    return F.coalesce(*[F.when(v != "", v) for v in vals]).cast("int")


def _int(obs: Column, pattern: str) -> Column:
    v = F.regexp_extract(obs, pattern, 1)
    return F.when(v != "", v.cast("int"))


def add_parsed_columns(df: DataFrame) -> DataFrame:
    """Adds cmd, action_type, exit_code, error/test flags. Needs tool, action, obs_text, obs_chars."""
    obs = F.coalesce(F.col("obs_text"), F.lit(""))
    df = df.withColumn("cmd", normalize_cmd(F.col("action")))
    df = df.withColumn("action_type", action_type(F.col("tool"), F.col("cmd")))
    code = exit_code(obs)
    traceback = obs.rlike(TRACEBACK_RE)
    edit_failed = obs.rlike(EDIT_FAIL_RE)
    is_test = F.col("action_type") == "test"
    n_failed = F.coalesce(_int(obs, r"(\d+) failed"), F.lit(0)) + F.coalesce(_int(obs, r"(\d+) errors?\b"), F.lit(0)) \
        + F.coalesce(_int(obs, r"FAILED \((?:failures|errors)=(\d+)"), F.lit(0))
    n_passed = F.coalesce(_int(obs, r"(\d+) passed"), F.lit(0))
    nonzero = code.isNotNull() & (code != 0)
    # grep / find exit with 1 when nothing matched: an answer, not a failure (real errors
    # such as a missing path are still caught by SHELL_ERROR_RE).
    no_match = (F.col("action_type") == "search") & (code == 1)
    failed_exit = nonzero & ~F.coalesce(no_match, F.lit(False))
    test_failed = is_test & ((n_failed > 0) | nonzero | traceback)
    test_passed = is_test & ~test_failed & ((n_passed > 0) | (code == 0) | obs.rlike(r"(?m)^OK\b"))
    return df.select(
        "*",
        cmd_head(F.col("cmd")).alias("cmd_head"),
        edit_path(F.col("cmd"), F.col("action_type")).alias("edit_path"),
        code.alias("exit_code"),
        (failed_exit | traceback | obs.rlike(ERROR_LINE_RE) | obs.rlike(SHELL_ERROR_RE) | edit_failed)
        .alias("is_error"),
        traceback.alias("has_traceback"),
        edit_failed.alias("edit_failed"),
        obs.rlike(FORMAT_ERROR_RE).alias("format_error"),
        obs.rlike(TIMEOUT_RE).alias("is_timeout"),
        obs.rlike(TRUNC_RE).alias("obs_truncated"),
        ((F.coalesce(F.col("obs_chars"), F.lit(0)) == 0) | obs.rlike(EMPTY_RE)).alias("obs_empty"),
        is_test.alias("is_test"),
        F.when(is_test, n_failed).alias("tests_failed"),
        F.when(is_test, n_passed).alias("tests_passed"),
        F.coalesce(test_failed, F.lit(False)).alias("test_failed"),
        F.coalesce(test_passed, F.lit(False)).alias("test_passed"),
    )
