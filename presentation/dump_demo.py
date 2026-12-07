"""Write the demo slide's data: one run's steps, its monitor scores and its stop thresholds, as JSON.

By default it is the run `python -m agentfail replay --pick caught` shows, with the same numbers: out-of-fold
scores, and the thresholds of the calibration half the run's repository was not calibrated on. Needs the full
study's tables; the settings come from --config or AGENTFAIL_CONFIG, as for the CLI.

usage: python presentation/dump_demo.py [--pick caught] [--seed 0] [--run-id ID] [--config FILE] [--out FILE]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import pandas as pd  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from agentfail.config import Paths, fs, load_config  # noqa: E402
from agentfail.replay import PICKS, _half, choose_run, replay  # noqa: E402
from agentfail.spark import get_spark, spark_path  # noqa: E402


def flag(v) -> bool:
    return False if pd.isna(v) else bool(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pick", default="caught", choices=sorted(PICKS) + ["any"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset")
    ap.add_argument("--run-id", help="a run to use instead of picking one")
    ap.add_argument("--config", help="extra YAML merged over configs/pipeline.yaml")
    ap.add_argument("--out", type=Path, default=HERE / "src" / "demo_6504.json")
    args = ap.parse_args()

    cfg = load_config(args.config, {"paths": {}})
    paths = Paths.from_config(cfg)
    spark = get_spark("agentfail-demo-dump", cfg=cfg)
    run_id = args.run_id or choose_run(spark, paths, args.pick, args.dataset, args.seed)
    summary = replay(spark, cfg, paths, run_id, delay=0, color=False, out=lambda line: None)

    run = (spark.read.parquet(spark_path(paths.runs)).filter(F.col("run_id") == run_id)
           .withColumn("half", _half()).first())
    steps = (spark.read.parquet(spark_path(paths.steps)).filter(F.col("run_id") == run_id)
             .select("step_idx", "action_type", "cmd", "is_error", "test_failed", "test_passed", "cum_cost_chars")
             .toPandas().sort_values("step_idx"))
    scores = {int(r["cut_value"]): float(r["p_fail"]) for r in
              spark.read.parquet(spark_path(paths.predictions / "oof")).filter(F.col("run_id") == run_id).collect()}
    info = json.loads(fs(paths.results / "monitor" / "thresholds.json").read_text(encoding="utf-8"))
    halves = info["groups"].get(run["dataset"]) or info["groups"].get("all") or []
    tau = next((h["thresholds"] for h in halves if h["calibrated_on_half"] != run["half"]), {})
    tau = {int(k): float(v) for k, v in tau.items()}

    data = {
        "run_id": run_id,
        "dataset": run["dataset"],
        "framework": run["framework"],
        "model": run["model"],
        "instance_id": run["instance_id"],
        "resolved": bool(run["resolved"]),
        "chars_per_token": float(cfg["tokens"]["chars_per_token"]),
        "target_fpr": info["target_fpr"],
        "scores": {str(k): scores[k] for k in sorted(scores)},
        "thresholds": {str(k): tau[k] for k in sorted(tau)},
        "steps": [
            {
                "i": int(r.step_idx) + 1,
                "type": r.action_type,
                "cmd": (r.cmd or "").replace("\n", " ")[:160],
                "err": flag(r.is_error),
                "tf": flag(r.test_failed),
                "tp": flag(r.test_passed),
                "cum_chars": float(r.cum_cost_chars),
            }
            for r in steps.itertuples()
        ],
        "summary": summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False))
    spark.stop()


if __name__ == "__main__":
    main()
