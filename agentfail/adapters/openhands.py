"""OpenHands corpora: SWE-rebench (nebius), SWE-Zero and SWE-Hero (NVIDIA).

trajectory: array<struct<role, content, tool_calls: array<struct<function: struct<name, arguments>, id, type>>,
            [name, tool_call_id]>>  - OpenAI chat format.
Assistant actions are tool calls (execute_bash, str_replace_editor, think, finish, ...);
observations are 'tool' messages. execute_bash output ends with
"[The command completed with exit code N.]".
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from .base import NULL_STR, AdapterContext, first_tool_call, message, norm_role, run_frame, success_label, tool_args_len

SHELL_TOOLS = ("execute_bash", "bash", "execute_command", "run")
EDITOR_TOOLS = ("str_replace_editor", "edit_file", "file_editor")


def compact_openhands(df: DataFrame, ctx: AdapterContext) -> DataFrame:
    def msg(m: Column, i: Column) -> Column:
        role = norm_role(m["role"])
        is_a = role == "assistant"
        text = F.coalesce(m["content"], F.lit(""))
        calls = m["tool_calls"]
        first = first_tool_call(calls)
        name = first["function"]["name"]
        args = first["function"]["arguments"]

        def arg(key: str) -> Column:
            return F.get_json_object(args, "$." + key)

        edit = F.concat_ws(" ", F.lit("str_replace_editor"), arg("command"), arg("path"),
                           F.substring(F.coalesce(arg("old_str"), arg("file_text"), arg("new_str"), F.lit("")), 1, 400))
        action = (F.when(~is_a | name.isNull(), NULL_STR())
                  .when(name.isin(*SHELL_TOOLS), arg("command"))
                  .when(name.isin(*EDITOR_TOOLS), edit)
                  .when(name == "think", F.lit("think"))
                  .when(name == "finish", F.concat_ws(" ", F.lit("finish"),
                                                      F.substring(F.coalesce(arg("message"), F.lit("")), 1, 200)))
                  .when(name == "execute_ipython_cell", F.concat_ws(" ", F.lit("ipython"), arg("code")))
                  .otherwise(F.concat_ws(" ", name, F.substring(args, 1, 400))))
        text_len = F.length(text) + F.when(is_a, tool_args_len(calls)).otherwise(F.lit(0))
        thought = F.when(is_a, F.length(text) + F.when(name == "think", F.coalesce(F.length(arg("thought")), F.lit(0)))
                         .otherwise(F.lit(0)))
        return message(ctx, i, role, text, text_len=text_len, tool=F.when(is_a, name), action=action,
                       thought_len=thought)

    cols = set(df.columns)
    resolved = (F.col("resolved").cast("int") == 1) if "resolved" in cols else success_label(ctx)
    return run_frame(
        df, ctx, F.transform("trajectory", msg), instance=F.col("instance_id"),
        repo=F.col("repo") if "repo" in cols else None,
        resolved=resolved,
        exit_status=F.col("exit_status") if "exit_status" in cols else None,
        source_id=F.col("trajectory_id") if "trajectory_id" in cols else None,
        patch=F.col("model_patch") if "model_patch" in cols else None,
    )
