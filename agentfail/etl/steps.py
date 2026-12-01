"""Compact runs -> step-level table (tens of millions of rows) and run-level table.

A *step* is one LLM call: an assistant message plus every non-assistant message
until the next assistant message (its observation). Messages before the first
assistant message (system prompt, task) form the run's prompt.

    explode(messages)                                     one row per message
    running count of assistant messages (window)          -> step_idx
    running sum of message sizes (window)                 -> context before each call
    group by (run_id, step_idx)                           -> one row per step
    parse.add_parsed_columns                              -> action type, exit code, flags
    running cost (window)                                 -> cum_cost_chars
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from .parse import add_parsed_columns

STEP_OUTPUT_COLUMNS = [
    "run_id", "framework", "model", "step_idx", "n_steps", "tool", "action_type", "cmd", "cmd_head", "edit_path",
    "action_chars", "thought_chars", "in_chars", "obs_chars", "n_obs_msgs", "exit_code", "is_error", "has_traceback",
    "edit_failed", "format_error", "is_timeout", "obs_truncated", "obs_empty", "is_test", "tests_failed",
    "tests_passed", "test_failed", "test_passed", "cost_chars", "cum_cost_chars", "ctx_chars", "dataset", "model_key",
]


def model_key(model) -> F.Column:
    """Filesystem-safe partition value for a model name."""
    return F.substring(F.regexp_replace(F.lower(F.coalesce(model, F.lit("unknown"))), r"[^a-z0-9._-]+", "_"), 1, 60)


def explode_messages(compact: DataFrame) -> DataFrame:
    """One row per message, carrying only what the step grouping reads: an assistant
    message's action (its own text is never parsed) and an observation's text. This is
    the data that crosses the step table's single shuffle."""
    m = (compact.select("run_id", "dataset", "framework", "model", F.explode("messages").alias("m"))
         .select("run_id", "dataset", "framework", "model", "m.*"))
    is_a = F.col("role") == "assistant"
    return m.select("run_id", "dataset", "framework", "model", "idx", "role", "text_len", "thought_len",
                    F.when(is_a, F.col("tool")).alias("tool"), F.when(is_a, F.col("action")).alias("action"),
                    F.when(~is_a, F.col("text_head")).alias("text_head"),
                    F.when(~is_a, F.col("text_tail")).alias("text_tail"))


def prompt_chars(messages) -> F.Column:
    """Characters before the first assistant message (system prompt, task statement)."""
    first = F.array_position(F.transform(messages, lambda x: x["role"] == "assistant"), True)
    before = F.when(first > 0, F.slice(messages, F.lit(1), (first - 1).cast("int"))).otherwise(messages)
    return F.aggregate(before, F.lit(0).cast("long"),
                       lambda acc, x: acc + F.coalesce(x["text_len"].cast("long"), F.lit(0).cast("long")))


def build_steps(compact: DataFrame, cfg: dict) -> tuple[DataFrame, DataFrame]:
    """Returns (steps, runs). For large inputs write the steps first and pass the written
    table to run_table(), so the step table is not computed twice."""
    steps = step_table(compact, cfg)
    return steps, run_table(compact, steps, cfg)


def step_table(compact: DataFrame, cfg: dict) -> DataFrame:
    m = explode_messages(compact)
    w_msg = Window.partitionBy("run_id").orderBy("idx")
    m = m.select(
        "*",
        (F.sum((F.col("role") == "assistant").cast("int")).over(
            w_msg.rowsBetween(Window.unboundedPreceding, Window.currentRow)) - 1).alias("step_idx"),
        F.coalesce(F.sum("text_len").over(w_msg.rowsBetween(Window.unboundedPreceding, -1)), F.lit(0))
        .alias("chars_before"),
    )
    is_a = F.col("role") == "assistant"
    is_o = ~is_a
    obs_idx = F.when(is_o, F.col("idx"))
    g = m.groupBy("run_id", "dataset", "framework", "model", "step_idx").agg(
        F.max(F.when(is_a, F.col("tool"))).alias("tool"),
        F.max(F.when(is_a, F.col("action"))).alias("action"),
        F.max(F.when(is_a, F.col("text_len"))).alias("action_chars"),
        F.max(F.when(is_a, F.col("thought_len"))).alias("thought_chars"),
        F.max(F.when(is_a, F.col("chars_before"))).alias("in_chars"),
        F.sum(F.when(is_o, F.col("text_len")).otherwise(F.lit(0))).alias("obs_chars"),
        F.sum(is_o.cast("int")).alias("n_obs_msgs"),
        F.min_by(F.when(is_o, F.col("text_head")), obs_idx).alias("obs_first_head"),
        F.max_by(F.when(is_o, F.col("text_head")), obs_idx).alias("obs_last_head"),
        F.max_by(F.when(is_o, F.col("text_tail")), obs_idx).alias("obs_last_tail"),
    )

    s = g.filter(F.col("step_idx") >= 0).withColumn(
        "obs_text",
        F.concat_ws("\n", F.col("obs_first_head"), F.when(F.col("n_obs_msgs") > 1, F.col("obs_last_head")),
                    F.col("obs_last_tail")))
    s = add_parsed_columns(s)

    w_step = Window.partitionBy("run_id").orderBy("step_idx")
    s = (s.withColumn("in_chars", F.coalesce(F.col("in_chars"), F.lit(0)).cast("long"))
          .withColumn("action_chars", F.coalesce(F.col("action_chars"), F.lit(0)).cast("int"))
          .withColumn("obs_chars", F.col("obs_chars").cast("long"))
          .withColumn("cost_chars", F.col("in_chars") + F.col("action_chars"))
          .withColumn("cum_cost_chars", F.sum("cost_chars").over(w_step.rowsBetween(Window.unboundedPreceding, 0)))
          .withColumn("ctx_chars", F.col("in_chars") + F.col("action_chars") + F.col("obs_chars"))
          .withColumn("n_steps", F.count(F.lit(1)).over(Window.partitionBy("run_id")).cast("int"))
          .withColumn("step_idx", F.col("step_idx").cast("int"))
          .withColumn("model_key", model_key(F.col("model"))))
    return s.select(*STEP_OUTPUT_COLUMNS)


def run_table(compact: DataFrame, steps: DataFrame, cfg: dict) -> DataFrame:
    """One row per run: compact run attributes + step totals + label."""
    cpt = float(cfg["tokens"]["chars_per_token"])
    per_run = steps.groupBy("run_id").agg(
        F.max("n_steps").alias("n_steps"),
        F.sum("cost_chars").alias("total_cost_chars"),
        F.max("ctx_chars").alias("final_ctx_chars"),
    )
    runs = (compact.withColumn("prompt_chars", prompt_chars(F.col("messages"))).drop("messages")
            .join(per_run, "run_id", "left")
            .withColumn("n_steps", F.coalesce(F.col("n_steps"), F.lit(0)).cast("int"))
            .withColumn("total_cost_chars", F.coalesce(F.col("total_cost_chars"), F.lit(0)).cast("long"))
            .withColumn("prompt_chars", F.coalesce(F.col("prompt_chars"), F.lit(0)).cast("long"))
            .withColumn("total_tokens_est", F.col("total_cost_chars") / F.lit(cpt))
            .withColumn("fail", F.when(F.col("resolved").isNotNull(), 1 - F.col("resolved").cast("int")))
            .withColumn("model_key", model_key(F.col("model"))))
    return runs


def write_tables(steps: DataFrame, runs: DataFrame, steps_path: str, runs_path: str) -> None:
    (steps.sortWithinPartitions("dataset", "model_key", "run_id", "step_idx")
          .write.mode("overwrite").partitionBy("dataset", "model_key").parquet(steps_path))
    runs.write.mode("overwrite").partitionBy("dataset").parquet(runs_path)
