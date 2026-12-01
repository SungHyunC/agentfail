"""SWE-agent corpora: nebius/SWE-agent-trajectories and SWE-bench/SWE-smith-trajectories.

nebius   trajectory: array<struct<role ('system'|'user'|'ai'), text, system_prompt, mask, cutoff_date>>
         the action is the last ``` block of each 'ai' message; observations are 'user' messages.
SWE-smith messages: JSON string. Three splits share the runs but differ in action format:
         tool  - assistant has `action`, `thought` and OpenAI-style `tool_calls`; in about
                 two thirds of its messages the call is instead written in the text in the
                 xml syntax below (found on the full split), so that is the fallback
         xml   - <function=NAME><parameter=KEY>VALUE</parameter>...</function> in the text
         ticks - last ``` block, like nebius
         content is either a string or a list of {"type": "text", "text": ...} blocks.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from .base import (AdapterContext, first_tool_call, last_fenced_block, message, norm_role, run_frame,
                   strip, sweagent_tool, tool_args_len)

SMITH_SCHEMA = ("array<struct<role:string,content:string,thought:string,action:string,"
                "tool_calls:array<struct<function:struct<name:string,arguments:string>>>>>")
BLOCKS_SCHEMA = "array<struct<type:string,text:string>>"


def _ticks_fields(text: Column, is_a: Column) -> tuple[Column, Column, Column]:
    action = F.when(is_a, last_fenced_block(text))
    tool = F.when(is_a, sweagent_tool(action))
    thought = F.when(is_a, F.greatest(F.lit(0), F.length(text) - F.coalesce(F.length(action), F.lit(0)) - F.lit(6)))
    return tool, action, thought


def _xml_fields(text: Column, is_a: Column) -> tuple[Column, Column, Column]:
    """<function=NAME><parameter=KEY>VALUE</parameter>...</function> written in the text."""
    fname = F.regexp_extract(text, r"<function=([^>\s]+)>", 1)
    params = F.regexp_extract_all(text, F.lit(r"<parameter=[^>]*>([\s\S]*?)</parameter>"), 1)
    joined = F.array_join(F.transform(params, strip), " ")
    has_call = is_a & (fname != "")
    action = F.when(has_call, F.when(fname.isin("bash", "execute_bash"), joined)
                    .otherwise(F.concat_ws(" ", fname, joined)))
    pos = F.instr(text, "<function=")
    thought = F.when(is_a, F.when(pos > 0, pos - 1).otherwise(F.length(text)))
    return F.when(has_call, fname), action, thought


def content_text(content: Column) -> Column:
    """Plain text of a content field that is a string or a JSON list of text blocks.

    from_json() with a string-typed field returns nested JSON as raw text, so a
    block list arrives here as '[{"type": "text", ...}]'.
    """
    blocks = F.from_json(content, BLOCKS_SCHEMA)
    joined = F.array_join(F.transform(blocks, lambda b: F.coalesce(b["text"], F.lit(""))), "\n")
    return F.coalesce(F.when(F.ltrim(content).startswith("[{"), joined), content)


def compact_nebius(df: DataFrame, ctx: AdapterContext) -> DataFrame:
    def msg(m: Column, i: Column) -> Column:
        role = norm_role(m["role"])
        is_a = role == "assistant"
        text = F.coalesce(F.when(role == "system", F.coalesce(m["text"], m["system_prompt"])).otherwise(m["text"]),
                          F.lit(""))
        tool, action, thought = _ticks_fields(text, is_a)
        return message(ctx, i, role, text, tool=tool, action=action, thought_len=thought)

    return run_frame(df, ctx, F.transform("trajectory", msg), instance=F.col("instance_id"),
                     model=F.col("model_name"), resolved=F.col("target"), exit_status=F.col("exit_status"),
                     patch=F.col("generated_patch"))


def compact_smith(df: DataFrame, ctx: AdapterContext) -> DataFrame:
    fmt = ctx.action_format

    def msg(m: Column, i: Column) -> Column:
        role = norm_role(m["role"])
        is_a = role == "assistant"
        text = F.coalesce(content_text(m["content"]), F.lit(""))
        if fmt == "tool":
            first = first_tool_call(m["tool_calls"])
            args = first["function"]["arguments"]
            given = F.when(F.trim(m["action"]) != "", m["action"])
            structured = F.coalesce(given, F.get_json_object(args, "$.command"))
            x_tool, x_action, x_thought = _xml_fields(text, is_a)
            action = F.when(is_a, F.coalesce(structured, x_action))
            tool = F.when(is_a, F.coalesce(first["function"]["name"], x_tool, sweagent_tool(action)))
            text_len = F.length(text) + F.when(is_a, tool_args_len(m["tool_calls"])).otherwise(F.lit(0))
            thought = F.when(is_a, F.when(structured.isNotNull(), F.length(F.coalesce(m["thought"], text)))
                             .otherwise(x_thought))
            return message(ctx, i, role, text, text_len=text_len, tool=tool, action=action, thought_len=thought)
        if fmt == "xml":
            tool, action, thought = _xml_fields(text, is_a)
            return message(ctx, i, role, text, tool=tool, action=action, thought_len=thought)
        tool, action, thought = _ticks_fields(text, is_a)
        return message(ctx, i, role, text, tool=tool, action=action, thought_len=thought)

    msgs = F.transform(F.from_json(F.col("messages"), SMITH_SCHEMA), msg)
    return run_frame(df, ctx, msgs, instance=F.col("instance_id"), model=F.col("model"),
                     resolved=F.col("resolved"), source_id=F.col("traj_id"), patch=F.col("patch"))
