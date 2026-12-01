"""How early the monitor stops runs, and whether its token savings survive other billing models.

Lead time (monitor decisions at model.target_fpr): for every stopped run, the
steps it would still have taken (n_steps - k) and the share of its tokens the
stop saved, separately for caught failures and for false alarms.

Billing models: the cost proxy bills every input and output character of every
call, as if nothing were cached. Real APIs bill a prompt prefix that is read
from a cache far below new input, and output above it. For each model in
analysis.billing (cache_read: price of a cached input character, output: price
of an output character, both relative to an uncached input character) the cost
of call i is

    cache_read * cached_i + (in_i - cached_i) + output * out_i,
    cached_i = min(in_i, in_{i-1} + out_{i-1}),

i.e. the previous call's prompt and answer are a cached prefix of the next
prompt. SWE-agent's history truncation breaks that prefix, so this is the most
favourable case for caching. The monitor's decisions stay the same, only the
bill changes; the `proxy` model (1, 1) reproduces the savings of `monitor`.

Distributed part: the per-call costs and their running totals are window
functions over the step table (one shuffle by run); the decisions are a
broadcast join; one groupBy per run picks the total and the cost at the stop.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from ..config import Paths
from ..io import read_table
from ..spark import spark_path


def call_costs(steps: DataFrame, billing: dict[str, dict]) -> DataFrame:
    """Adds cost_<model> and cum_<model> (running total within the run) for every billing model."""
    w = Window.partitionBy("run_id").orderBy("step_idx")
    prev = F.lag(F.col("in_chars") + F.col("action_chars")).over(w)
    s = steps.withColumn("cached", F.least(F.col("in_chars"), F.coalesce(prev, F.lit(0))).cast("double"))
    for name, p in billing.items():
        c, o = float(p.get("cache_read", 1.0)), float(p.get("output", 1.0))
        s = s.withColumn(f"cost_{name}", F.lit(c) * F.col("cached") + (F.col("in_chars") - F.col("cached"))
                         + F.lit(o) * F.col("action_chars"))
    running = w.rowsBetween(Window.unboundedPreceding, Window.currentRow)
    return s.select("*", *[F.sum(f"cost_{name}").over(running).alias(f"cum_{name}") for name in billing])


def billing_savings(per_run: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """per_run: dataset, stopped, total_<m>, stop_<m> per run. Savings by scope and billing model."""
    rows = []
    for scope, g in [("all", per_run)] + [(f"dataset={d}", x) for d, x in per_run.groupby("dataset")]:
        for name in names:
            total = g[f"total_{name}"].to_numpy(dtype=float)
            used = np.where(g.stopped.to_numpy(dtype=bool), g[f"stop_{name}"].to_numpy(dtype=float), total)
            # A stopped run always has its cost at the stop (it reached step k), so no NaN is expected here;
            # a plain sum would show one as a NaN saving instead of hiding it.
            rows.append(dict(scope=scope, billing=name, runs=int(len(g)), total=float(total.sum()),
                             savings=1.0 - float(used.sum()) / float(total.sum()) if total.sum() else np.nan))
    return pd.DataFrame(rows)


def lead_times(dec: pd.DataFrame) -> pd.DataFrame:
    """dec: stopped runs with dataset, fail, n_steps, flag_k, stop_cost, total_cost_chars."""
    dec = dec.assign(steps_left=dec.n_steps - dec.flag_k, left_share=(dec.n_steps - dec.flag_k) / dec.n_steps,
                     saved_share=1.0 - dec.stop_cost / dec.total_cost_chars,
                     outcome=np.where(dec.fail == 1, "caught failure", "false alarm"))
    rows = []
    for scope, g in [("all", dec)] + [(f"dataset={d}", x) for d, x in dec.groupby("dataset")]:
        for outcome, x in g.groupby("outcome"):
            rows.append(dict(scope=scope, outcome=outcome, stops=int(len(x)), median_stop_k=float(x.flag_k.median()),
                             median_steps_left=float(x.steps_left.median()),
                             p25_steps_left=float(x.steps_left.quantile(0.25)),
                             p75_steps_left=float(x.steps_left.quantile(0.75)),
                             median_left_share=float(x.left_share.median()),
                             median_saved_share=float(x.saved_share.median())))
    return pd.DataFrame(rows)


def savings_check(spark, cfg: dict, paths: Paths, datasets: list[str] | None = None,
                  log: Callable[[str], None] = print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Writes results/monitor/lead_time.csv and results/monitor/billing.csv."""
    dec_path = paths.predictions / "monitor_decisions"
    dec = spark.read.parquet(spark_path(dec_path)).select("run_id", "flag_k", "stop_cost", "stopped")
    runs = (spark.read.parquet(spark_path(paths.runs))
            .filter((F.col("label_kind") == "labeled") & F.col("fail").isNotNull())
            .select("run_id", "dataset", "fail", "n_steps", "total_cost_chars"))

    stopped = runs.join(dec.filter(F.col("stopped")), "run_id").toPandas()
    lead = lead_times(stopped)
    lead.to_csv(paths.result("monitor", "lead_time.csv"), index=False)
    for r in lead[lead.scope != "all"].itertuples():
        log(f"[savings-check] {r.scope.split('=', 1)[1]:<22} {r.outcome:<15} {r.stops:>6,} stops at step "
            f"{r.median_stop_k:.0f} (median), {r.median_steps_left:.0f} steps before the end "
            f"(IQR {r.p25_steps_left:.0f}-{r.p75_steps_left:.0f}), {r.median_saved_share:.0%} of the run's tokens saved")

    billing = dict(cfg["analysis"]["billing"])
    names = list(billing)
    steps = read_table(spark, paths.steps, datasets).select("run_id", "dataset", "step_idx", "in_chars", "action_chars")
    s = call_costs(steps, billing).join(F.broadcast(dec.select("run_id", "flag_k", "stopped")), "run_id", "left")
    at_stop = F.col("stopped") & (F.col("step_idx") == F.col("flag_k").cast("int") - 1)
    per_run = (s.groupBy("run_id", "dataset")
               .agg(F.first("stopped", ignorenulls=True).alias("stopped"),
                    *[F.max(f"cum_{n}").alias(f"total_{n}") for n in names],
                    *[F.max(F.when(at_stop, F.col(f"cum_{n}"))).alias(f"stop_{n}") for n in names])
               .join(runs.select("run_id"), "run_id")          # labeled runs with an outcome only
               .toPandas())
    per_run["stopped"] = per_run.stopped.fillna(False).astype(bool)
    out = billing_savings(per_run, names)
    out.to_csv(paths.result("monitor", "billing.csv"), index=False)
    for scope, g in out.groupby("scope"):
        log(f"[savings-check] {scope:<30} tokens saved: " + ", ".join(f"{r.billing} {r.savings:.1%}" for r in g.itertuples()))
    return lead, out
