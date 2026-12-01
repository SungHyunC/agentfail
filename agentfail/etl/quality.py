"""Data-quality checks on the step and run tables (results/quality/)."""

from __future__ import annotations

import json
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def quality_report(steps: DataFrame, runs: DataFrame) -> dict:
    run_stats = runs.groupBy("dataset").agg(
        F.count("*").alias("runs"),
        F.countDistinct("run_id").alias("distinct_run_ids"),
        F.countDistinct("instance_id").alias("issues"),
        F.countDistinct("repo").alias("repos"),
        F.countDistinct("model").alias("models"),
        F.avg(F.col("resolved").cast("double")).alias("resolve_rate"),
        F.avg(F.col("resolved").isNull().cast("double")).alias("label_missing_rate"),
        F.avg((F.col("n_steps") == 0).cast("double")).alias("zero_step_rate"),
        F.expr("percentile_approx(n_steps, array(0.5, 0.9, 0.99))").alias("n_steps_p50_p90_p99"),
        F.max("n_steps").alias("n_steps_max"),
        F.avg("total_tokens_est").alias("mean_tokens_est"),
        F.avg(F.col("instance_id").isNull().cast("double")).alias("null_instance_rate"),
    )
    step_stats = steps.groupBy("dataset").agg(
        F.count("*").alias("steps"),
        F.avg(F.col("cmd").isNull().cast("double")).alias("no_action_rate"),
        F.avg(F.col("exit_code").isNotNull().cast("double")).alias("exit_code_coverage"),
        F.avg(F.col("is_error").cast("double")).alias("error_rate"),
        F.avg(F.col("is_test").cast("double")).alias("test_rate"),
        F.avg(F.col("format_error").cast("double")).alias("format_error_rate"),
    )
    by_outcome = (steps.join(runs.select("run_id", "resolved"), "run_id").filter(F.col("resolved").isNotNull())
                  .groupBy("dataset", "resolved").agg(F.avg("n_steps").alias("mean_steps"),
                                                      F.avg(F.col("is_error").cast("double")).alias("error_rate")))
    action_mix = steps.groupBy("dataset", "action_type").count()

    report: dict = {"datasets": {}}
    for row in run_stats.join(step_stats, "dataset", "left").collect():
        d = row.asDict()
        report["datasets"][d.pop("dataset")] = d
    for row in by_outcome.collect():
        key = "resolved" if row["resolved"] else "unresolved"
        report["datasets"].setdefault(row["dataset"], {})[f"{key}_mean_steps"] = row["mean_steps"]
        report["datasets"][row["dataset"]][f"{key}_error_rate"] = row["error_rate"]
    for row in action_mix.collect():
        report["datasets"].setdefault(row["dataset"], {}).setdefault("action_mix", {})[row["action_type"]] = row["count"]
    problems = []
    for name, d in report["datasets"].items():
        if d.get("runs") != d.get("distinct_run_ids"):
            problems.append(f"{name}: duplicate run_id values")
        if (d.get("zero_step_rate") or 0) > 0.01:
            problems.append(f"{name}: {d['zero_step_rate']:.1%} of runs have no assistant step")
        if (d.get("no_action_rate") or 0) > 0.2:
            problems.append(f"{name}: {d['no_action_rate']:.1%} of steps have no parsable action")
    report["problems"] = problems
    return report


def write_report(report: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "quality.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    lines = ["# Data-quality report", "",
             "| dataset | runs | issues | resolve rate | steps p50/p90/p99 | steps | exit-code coverage | error rate |",
             "|---|---:|---:|---:|---|---:|---:|---:|"]
    for name, d in sorted(report["datasets"].items()):
        pct = d.get("n_steps_p50_p90_p99") or []
        rr = d.get("resolve_rate")
        lines.append(f"| {name} | {d.get('runs', 0):,} | {d.get('issues', 0):,} | "
                     f"{'-' if rr is None else f'{rr:.1%}'} | {'/'.join(str(x) for x in pct)} | {d.get('steps', 0):,} | "
                     f"{(d.get('exit_code_coverage') or 0):.1%} | {(d.get('error_rate') or 0):.1%} |")
    lines += ["", "## Problems", ""] + ([f"- {p}" for p in report["problems"]] or ["- none"])
    (out_dir / "quality.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
