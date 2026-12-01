"""mini-swe-agent corpus: Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k.

messages: array<struct<role, content>>. Assistant: "THOUGHT: ... ```bash\\n<cmd>\\n```";
observations are 'user' messages "<returncode>N</returncode><output>...</output>".
Only successful trajectories were published.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from .base import AdapterContext, last_fenced_block, message, norm_role, run_frame, success_label


def compact_minisweagent(df: DataFrame, ctx: AdapterContext) -> DataFrame:
    def msg(m: Column, i: Column) -> Column:
        role = norm_role(m["role"])
        is_a = role == "assistant"
        text = F.coalesce(m["content"], F.lit(""))
        action = F.when(is_a, last_fenced_block(text))
        thought = F.when(is_a, F.greatest(F.lit(0), F.length(text) - F.coalesce(F.length(action), F.lit(0)) - F.lit(10)))
        return message(ctx, i, role, text, tool=F.when(is_a & action.isNotNull(), F.lit("bash")), action=action,
                       thought_len=thought)

    return run_frame(df, ctx, F.transform("messages", msg), instance=F.col("instance_id"),
                     resolved=success_label(ctx))
