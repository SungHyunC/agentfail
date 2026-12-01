"""Live demo: replay one logged run step by step, with the monitor's decisions.

The scores shown are the out-of-fold failure probabilities written by `train`
(the run's repository was not in that model's training data) and the stop
thresholds are the ones `monitor` calibrated on the *other* half of the
repositories, so the replay shows exactly what the evaluation measured.

    python -m agentfail replay --pick caught        # a failing run the monitor stops early
    python -m agentfail replay --pick kept          # a resolved run it lets finish
    python -m agentfail replay --run-id "nebius_sweagent:train-00003-of-00012:417"
"""

from __future__ import annotations

import json
import os
import sys
import time

from pyspark.sql import functions as F

from .config import Paths, fs
from .io import read_table
from .spark import spark_path

# pick -> (fail label, stopped by the monitor)
PICKS = {"caught": (1, True), "missed": (1, False), "kept": (0, False), "false_alarm": (0, True)}


def _half():
    """Calibration half of a run's repository (same formula as models.monitor.load_frames)."""
    return F.pmod(F.xxhash64(F.coalesce(F.col("repo"), F.lit("")), F.lit(1)), F.lit(2))


class _Ink:
    def __init__(self, enabled: bool):
        if enabled and os.name == "nt":
            os.system("")  # turns on ANSI escape processing in the Windows console
        self.on = enabled

    def __call__(self, text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.on else text


def choose_run(spark, paths: Paths, pick: str = "caught", dataset: str | None = None, seed: int = 0,
               min_steps: int = 15, max_steps: int = 80) -> str:
    runs = read_table(spark, paths.runs, [dataset] if dataset else None) \
        .filter((F.col("label_kind") == "labeled") & F.col("fail").isNotNull())
    dec = spark.read.parquet(spark_path(paths.predictions / "monitor_decisions"))
    cand = runs.join(dec, "run_id").filter(F.col("n_steps").between(min_steps, max_steps))
    if pick != "any":
        fail, stopped = PICKS[pick]
        cand = cand.filter((F.col("fail") == fail) & (F.col("stopped") == stopped))
    row = cand.orderBy(F.xxhash64("run_id", F.lit(seed))).select("run_id").first()
    if row is None:
        raise SystemExit(f"no run matches pick={pick} dataset={dataset}")
    return row["run_id"]


def replay(spark, cfg: dict, paths: Paths, run_id: str, delay: float = 0.15, color: bool | None = None,
           out=print) -> dict:
    ink = _Ink(sys.stdout.isatty() if color is None else color)
    cpt = float(cfg["tokens"]["chars_per_token"])
    run = (spark.read.parquet(spark_path(paths.runs)).filter(F.col("run_id") == run_id)
           .withColumn("half", _half()).first())
    if run is None:
        raise SystemExit(f"unknown run_id {run_id}")
    steps = (spark.read.parquet(spark_path(paths.steps)).filter(F.col("run_id") == run_id)
             .select("step_idx", "action_type", "cmd", "is_error", "test_failed", "test_passed", "exit_code",
                     "cum_cost_chars").toPandas().sort_values("step_idx"))
    scores = {int(r["cut_value"]): float(r["p_fail"]) for r in
              spark.read.parquet(spark_path(paths.predictions / "oof")).filter(F.col("run_id") == run_id).collect()}
    info = json.loads(fs(paths.results / "monitor" / "thresholds.json").read_text(encoding="utf-8"))
    halves = info["groups"].get(run["dataset"]) or info["groups"].get("all") or []
    tau = next((h["thresholds"] for h in halves if h["calibrated_on_half"] != run["half"]), {})
    tau = {int(k): v for k, v in tau.items()}

    out(ink(f"Run {run_id}", "1"))
    out(f"  corpus {run['dataset']}  |  framework {run['framework']}  |  model {run['model']}")
    out(f"  issue {run['instance_id']}  |  {len(steps)} steps logged  |  outcome hidden until the end")
    out(f"  monitor: checkpoints {sorted(tau)}, stop when P(fail) > threshold "
        f"(target false-positive rate {info['target_fpr']:.0%})\n")

    stop_at = stop_cost = None
    for r in steps.itertuples():
        c = r.step_idx + 1
        flags = []
        if r.is_error:
            flags.append(ink("error", "31"))
        if r.test_failed:
            flags.append(ink("tests failed", "31"))
        if r.test_passed:
            flags.append(ink("tests passed", "32"))
        cmd = (r.cmd or "").replace("\n", " ")
        line = f"  {c:>3}  {r.action_type:<8} {cmd[:72]:<72} {' '.join(flags)}"
        out(ink(line, "2") if stop_at is not None else line)
        if c in scores and c in tau and stop_at is None:
            p, t = scores[c], tau[c]
            verdict = ink("STOP", "1;31") if p > t else ink("continue", "32")
            out(f"       {ink('monitor', '1;36')} after {c} steps: P(fail) = {p:.2f}  threshold {t:.2f}  -> {verdict}")
            if p > t:
                stop_at, stop_cost = c, float(r.cum_cost_chars)
                out(ink("       ... the monitor would stop the run here; what the agent did next:", "2"))
        if stop_at is None and delay:
            time.sleep(delay)

    total = float(steps.cum_cost_chars.iloc[-1]) if len(steps) else 0.0
    resolved = bool(run["resolved"])
    out("\n  " + ink("Outcome: RESOLVED", "1;32") if resolved else "\n  " + ink("Outcome: FAILED", "1;31"))
    out(f"  tokens (estimate): {total / cpt:,.0f} for the whole run")
    summary = {"run_id": run_id, "resolved": resolved, "stopped_at": stop_at, "total_tokens": total / cpt,
               "tokens_at_stop": None if stop_cost is None else stop_cost / cpt}
    if stop_at is not None:
        saved = 1 - stop_cost / total if total else 0.0
        kind = "a false alarm: this run would have succeeded" if resolved else f"{saved:.0%} of its tokens saved"
        out(f"  stopped after {stop_at} steps: {stop_cost / cpt:,.0f} tokens used - {kind}")
    else:
        out("  the monitor let the run finish" + ("" if resolved else " (a missed failure)"))
    return summary
