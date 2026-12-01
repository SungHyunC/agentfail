"""Command line: python -m agentfail <command> [options]

Pipeline order:
    survey -> ingest -> etl -> features -> train -> transfer -> monitor -> restart
           -> learning-curve -> signals -> issues -> savings-check -> preflight
           -> export-hdf5 -> mast -> perf -> plots
`demo` runs all of it on synthetic data in a few minutes (data/demo, results/demo).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from .config import Paths, load_config
from .registry import load_mast_entry, load_registry, resolve_names


def _spark(cfg, app, conf=None):
    from .spark import get_spark

    return get_spark(app, cfg=cfg, conf=conf)


def cmd_survey(args, cfg, paths):
    from .survey import survey

    survey(paths)
    return 0


def cmd_synth(args, cfg, paths):
    from .synth import generate

    out = generate(cfg, issues_per_dataset=args.issues)
    print(f"[synth] wrote synthetic shards under {out}")
    return 0


def cmd_ingest(args, cfg, paths):
    from .ingest.pipeline import ingest

    names = resolve_names(args.datasets, load_registry())
    spark = _spark(cfg, "agentfail-ingest", conf=cfg["ingest"].get("spark_conf"))
    for key, value in (cfg["ingest"].get("spark_conf") or {}).items():
        spark.conf.set(key, str(value))  # also applies when a session already exists (demo, tests)
    recs = ingest(cfg, names, source=args.source, max_shards=args.max_shards, keep_raw=args.keep_raw,
                  only=getattr(args, "only", None), force=getattr(args, "force", False), spark=spark)
    failed = [r for r in recs if r["status"] != "done"]
    print(f"[ingest] {len(recs) - len(failed)} shards done, {len(failed)} failed (manifest: {paths.manifest})")
    return 1 if failed else 0


def cmd_etl(args, cfg, paths):
    from .etl.quality import quality_report, write_report
    from .etl.steps import run_table, step_table
    from .io import read_compact, read_table, write_partitioned

    spark = _spark(cfg, "agentfail-etl")
    names = resolve_names(args.datasets, load_registry()) if args.datasets else None
    t0 = time.time()
    compact = read_compact(spark, paths, names)
    write_partitioned(step_table(compact, cfg).sortWithinPartitions("dataset", "model_key", "run_id", "step_idx"),
                      paths.steps, "dataset", "model_key")
    print(f"[etl] wrote {paths.steps} in {time.time() - t0:.1f}s")
    # Run totals from the written step table: recomputing the steps would double the cost.
    write_partitioned(run_table(compact, read_table(spark, paths.steps, names), cfg), paths.runs, "dataset")
    print(f"[etl] wrote {paths.runs}; total {time.time() - t0:.1f}s")

    # The report covers every dataset in the tables, also when only some were rebuilt.
    report = quality_report(read_table(spark, paths.steps), read_table(spark, paths.runs))
    write_report(report, paths.results / "quality")
    for name, d in sorted(report["datasets"].items()):
        print(f"[etl] {name:<22} runs {d.get('runs', 0):>8,}  steps {d.get('steps', 0):>10,}")
    for p in report["problems"]:
        print(f"[etl] WARNING {p}")
    return 0


def cmd_features(args, cfg, paths):
    from pyspark.sql import functions as F

    from .features.prefix import build_features
    from .io import read_table, write_partitioned

    spark = _spark(cfg, "agentfail-features")
    names = resolve_names(args.datasets, load_registry()) if args.datasets else None
    steps = read_table(spark, paths.steps, names)
    runs = read_table(spark, paths.runs, names)
    near_dup = bool(cfg["features"]["minhash"]["enabled"]) and not args.no_minhash
    t0 = time.time()
    write_partitioned(build_features(steps, runs, cfg, near_dup), paths.features, "dataset", "cut_type")
    feats = read_table(spark, paths.features, names)
    counts = feats.groupBy("cut_type").count().collect()
    print(f"[features] wrote {paths.features} in {time.time() - t0:.1f}s (MinHash near-duplicates: "
          f"{'on' if near_dup else 'off'}): " + ", ".join(f"{r['cut_type']}={r['count']:,}" for r in counts))
    if near_dup:
        share = feats.filter((F.col("cut_type") == "frac") & (F.col("cut_value") == 1.0)).agg(
            (F.sum("cnt_near_dup") / F.sum("n_seen")).alias("s")).first()["s"]
        print(f"[features] near-duplicate steps: {100 * (share or 0):.1f}% of all steps")
    return 0


def cmd_train(args, cfg, paths):
    from .io import read_table
    from .models.train import earliest_reliable, train_curves

    spark = _spark(cfg, "agentfail-train")
    algos = args.algos.split(",") if args.algos else None
    t0 = time.time()
    summary = train_curves(_labeled_features(spark, paths), cfg, paths, algos=algos, sample=args.sample,
                           engine=getattr(args, "engine", None))
    points = [earliest_reliable(summary, args.reliable_auc, scope=s) for s in sorted(summary.scope.unique())]
    paths.result("curves", "earliest_reliable.json").write_text(json.dumps(points, indent=2), encoding="utf-8")
    for p in points:
        print(f"[train] earliest reliable point (AUC >= {args.reliable_auc}) {p['scope']}: k={p['cut_value']} "
              f"AUC={p['auc']}")
    print(f"[train] done in {time.time() - t0:.0f}s")
    return 0


def cmd_transfer(args, cfg, paths):
    from .models.train import transfer

    transfer(_labeled_features(_spark(cfg, "agentfail-transfer"), paths), cfg, paths, algo=args.algo,
             engine=getattr(args, "engine", None))
    return 0


def _labeled_features(spark, paths):
    """Feature rows of the labeled corpora only (partition pruning on `dataset`)."""
    from .io import read_table

    return read_table(spark, paths.features, resolve_names(["labeled"], load_registry()))


def cmd_monitor(args, cfg, paths):
    from .models.monitor import token_savings

    token_savings(_spark(cfg, "agentfail-monitor"), cfg, paths)
    return 0


def cmd_restart(args, cfg, paths):
    from .policy.restart import simulate

    simulate(_spark(cfg, "agentfail-restart"), cfg, paths)
    return 0


def cmd_learning_curve(args, cfg, paths):
    from .models.learning_curve import learning_curve

    learning_curve(_labeled_features(_spark(cfg, "agentfail-learning-curve"), paths), cfg, paths)
    return 0


def cmd_signals(args, cfg, paths):
    from .models.signals import failure_signals

    failure_signals(_labeled_features(_spark(cfg, "agentfail-signals"), paths), cfg, paths)
    return 0


def cmd_issues(args, cfg, paths):
    from .policy.issues import issue_analysis

    issue_analysis(_spark(cfg, "agentfail-issues"), cfg, paths)
    return 0


def cmd_savings_check(args, cfg, paths):
    from .models.savings_check import savings_check

    savings_check(_spark(cfg, "agentfail-savings-check"), cfg, paths,
                  datasets=resolve_names(["labeled"], load_registry()))
    return 0


def cmd_preflight(args, cfg, paths):
    from .models.preflight import preflight

    spark = _spark(cfg, "agentfail-preflight")
    preflight(spark, cfg, paths, _labeled_features(spark, paths),
              datasets=resolve_names(["labeled"], load_registry()))
    return 0


def cmd_export(args, cfg, paths):
    from pathlib import Path

    from .export.hdf5 import export_prefix_tensors
    from .io import read_table

    out = Path(args.out) if args.out else paths.data / "prefix_features.h5"
    info = export_prefix_tensors(read_table(_spark(cfg, "agentfail-export"), paths.features), cfg, out,
                                 paths.tmp / "hdf5")
    print(f"[export] {info['runs']:,} runs x {info['cuts']} cuts x {info['features']} features -> {out} "
          f"({info['bytes'] / 1e6:.1f} MB, raw {info['raw_bytes'] / 1e6:.1f} MB)")
    return 0


def cmd_mast(args, cfg, paths):
    from .mast.signals import run_mast

    if args.source == "synth":
        path = paths.synth / "mast" / "MAD_full_dataset.json"
    else:
        from huggingface_hub import hf_hub_download

        m = load_mast_entry()
        path = hf_hub_download(m.hf_id, m.files[0], repo_type="dataset", revision=m.revision,
                               local_dir=str(paths.mast))
    from pathlib import Path

    run_mast(_spark(cfg, "agentfail-mast"), cfg, paths, Path(path))
    return 0


def cmd_perf(args, cfg, paths):
    from .perf import scaling

    pc = cfg["perf"]
    cores = [int(c) for c in args.cores.split(",")] if args.cores else [int(c) for c in pc["cores"]]
    reps = args.repeats or int(pc["repeats"])
    names = resolve_names(args.datasets, load_registry()) if args.datasets else None
    sample = float(args.sample or pc.get("sample") or 1.0)
    what = ["strong", "weak", "partitions", "formats"] if args.what == "all" else [args.what]
    if "strong" in what:
        scaling.strong_scaling(cfg, paths, cores, reps, names, sample)
    if "weak" in what:
        scaling.weak_scaling(cfg, paths, cores, reps, names, sample)
    if "partitions" in what:
        scaling.partition_sweep(cfg, paths, [int(p) for p in pc["shuffle_partitions"]], reps, names, sample)
    if "formats" in what:
        scaling.format_comparison(cfg, paths, reps, names)
    return 0


def cmd_replay(args, cfg, paths):
    from .replay import choose_run, replay

    spark = _spark(cfg, "agentfail-replay")
    run_id = args.run_id or choose_run(spark, paths, args.pick, args.dataset, args.seed)
    replay(spark, cfg, paths, run_id, delay=args.delay, color=False if args.no_color else None)
    return 0


def cmd_dashboard_data(args, cfg, paths):
    from .dashboard import export

    for p in export(paths):
        print(f"[dashboard] {p}")
    return 0


def cmd_diagrams(args, cfg, paths):
    from .diagrams import make_all

    for p in make_all():
        print(f"[diagrams] {p}")
    return 0


def cmd_plots(args, cfg, paths):
    from .plots import make_all

    for p in make_all(paths):
        print(f"[plots] {p}")
    return 0


def cmd_demo(args, cfg, paths):
    """Everything on synthetic data, end to end."""
    steps = [
        ("synth", cmd_synth, argparse.Namespace(issues=args.issues)),
        ("ingest", cmd_ingest, argparse.Namespace(datasets=None, source="synth", max_shards=None, keep_raw=True)),
        ("etl", cmd_etl, argparse.Namespace(datasets=None)),
        ("features", cmd_features, argparse.Namespace(datasets=None, no_minhash=False)),
        ("train", cmd_train, argparse.Namespace(algos=None, sample=None, reliable_auc=0.75)),
        ("transfer", cmd_transfer, argparse.Namespace(algo=None)),
        ("monitor", cmd_monitor, argparse.Namespace()),
        ("restart", cmd_restart, argparse.Namespace()),
        ("learning-curve", cmd_learning_curve, argparse.Namespace()),
        ("signals", cmd_signals, argparse.Namespace()),
        ("issues", cmd_issues, argparse.Namespace()),
        ("savings-check", cmd_savings_check, argparse.Namespace()),
        ("preflight", cmd_preflight, argparse.Namespace()),
        ("export-hdf5", cmd_export, argparse.Namespace(out=None)),
        ("mast", cmd_mast, argparse.Namespace(source="synth")),
    ]
    if not args.skip_perf:
        steps.append(("perf", cmd_perf, argparse.Namespace(what="all", cores=None, repeats=None, datasets=None,
                                                           sample=None)))
    steps.append(("plots", cmd_plots, argparse.Namespace()))
    t_all = time.time()
    for name, fn, ns in steps:
        t0 = time.time()
        print(f"\n=== demo: {name} ===")
        rc = fn(ns, cfg, paths)
        print(f"=== demo: {name} finished in {time.time() - t0:.1f}s ===")
        if rc:
            return rc
    print(f"\n[demo] all steps done in {time.time() - t_all:.0f}s; results in {paths.results}")
    return 0


COMMANDS = {
    "survey": cmd_survey, "synth": cmd_synth, "ingest": cmd_ingest, "etl": cmd_etl, "features": cmd_features,
    "train": cmd_train, "transfer": cmd_transfer, "monitor": cmd_monitor, "restart": cmd_restart,
    "learning-curve": cmd_learning_curve, "signals": cmd_signals, "issues": cmd_issues,
    "savings-check": cmd_savings_check, "preflight": cmd_preflight, "export-hdf5": cmd_export, "mast": cmd_mast, "perf": cmd_perf, "plots": cmd_plots, "demo": cmd_demo,
    "replay": cmd_replay, "dashboard-data": cmd_dashboard_data, "diagrams": cmd_diagrams,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agentfail", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="extra YAML merged over configs/pipeline.yaml")
    p.add_argument("--data", help="data directory (default: data/, or data/demo for `demo`)")
    p.add_argument("--results", help="results directory (default: results/, or results/demo for `demo`)")
    p.add_argument("--master", help="Spark master, e.g. local[8]")
    sub = p.add_subparsers(dest="cmd", required=True)
    datasets_help = "dataset names, 'all' or 'labeled' (default: all)"

    sub.add_parser("survey", help="schema survey of all corpora from Hub metadata")
    s = sub.add_parser("synth", help="write synthetic raw shards for tests/demos")
    s.add_argument("--issues", type=int, help="issues per dataset (each has 2-6 runs)")
    s = sub.add_parser("ingest", help="streaming download + compaction")
    s.add_argument("--datasets", nargs="*", help=datasets_help)
    s.add_argument("--source", choices=["hub", "synth"], default="hub")
    s.add_argument("--max-shards", type=int, help="process at most N new shards per dataset")
    s.add_argument("--keep-raw", action="store_true", help="keep downloaded shards")
    s.add_argument("--only", nargs="*", help="only shards whose repository path matches these globs, "
                                             "e.g. 'data/tool-*'")
    s.add_argument("--force", action="store_true", help="process shards again even if already done "
                                                        "(e.g. after an adapter fix)")
    s = sub.add_parser("etl", help="compact runs -> steps + runs tables, quality report")
    s.add_argument("--datasets", nargs="*", help=datasets_help)
    s = sub.add_parser("features", help="prefix features (+ MinHash near-duplicates)")
    s.add_argument("--datasets", nargs="*", help=datasets_help)
    s.add_argument("--no-minhash", action="store_true")
    s = sub.add_parser("train", help="predictability curves (LR/GBT per prefix)")
    s.add_argument("--algos", help="comma list: lr,gbt")
    s.add_argument("--sample", type=float, help="fraction of runs to use (development)")
    s.add_argument("--reliable-auc", type=float, default=0.75, help="AUC defining the 'earliest reliable point'")
    s.add_argument("--engine", choices=["tasks", "spark-ml"], help="default: model.engine")
    s = sub.add_parser("transfer", help="cross-framework transfer")
    s.add_argument("--algo", help="lr or gbt (default: model.monitor_algo)")
    s.add_argument("--engine", choices=["tasks", "spark-ml"], help="default: model.engine")
    sub.add_parser("monitor", help="token savings at the target false-positive rate")
    sub.add_parser("restart", help="budget-matched restart-policy replay")
    sub.add_parser("learning-curve", help="AUC vs amount of training data (nested subsets of the training folds)")
    sub.add_parser("signals", help="which behaviors drive the prediction: permutation importance, single-signal AUC")
    sub.add_parser("issues", help="outcome clustering by issue; AUC within vs between issues")
    sub.add_parser("savings-check", help="lead time of the monitor's stops; savings under other billing models")
    sub.add_parser("preflight", help="what the task statement predicts before step 1; skip-before-start policies")
    s = sub.add_parser("export-hdf5", help="prefix feature tensors -> chunked, compressed HDF5")
    s.add_argument("--out", help="output .h5 path (default: <data>/prefix_features.h5)")
    s = sub.add_parser("mast", help="signals vs MAST failure modes")
    s.add_argument("--source", choices=["hub", "synth"], default="hub")
    s = sub.add_parser("perf", help="scaling, Amdahl fit, partition sweep, JSON vs Parquet")
    s.add_argument("what", choices=["strong", "weak", "partitions", "formats", "all"])
    s.add_argument("--cores", help="comma list, e.g. 1,2,4,8")
    s.add_argument("--repeats", type=int)
    s.add_argument("--datasets", nargs="*", help=datasets_help)
    s.add_argument("--sample", type=float, help="fraction of runs timed (default: perf.sample, else 1.0); "
                                                "a single-core pass over the whole corpus takes hours")
    sub.add_parser("plots", help="figures from results/*.csv")
    sub.add_parser("diagrams", help="architecture diagrams -> docs/figures/")
    sub.add_parser("dashboard-data", help="dashboard datasets (JSON rows) -> results/dashboard/")
    s = sub.add_parser("replay", help="live demo: one logged run step by step with the monitor's decisions")
    s.add_argument("--run-id")
    s.add_argument("--pick", choices=["caught", "missed", "kept", "false_alarm", "any"], default="caught",
                   help="which kind of run to pick when no --run-id is given")
    s.add_argument("--dataset", help="pick from this corpus only")
    s.add_argument("--seed", type=int, default=0, help="another seed picks another run")
    s.add_argument("--delay", type=float, default=0.15, help="seconds per step")
    s.add_argument("--no-color", action="store_true")
    s = sub.add_parser("demo", help="whole pipeline on synthetic data")
    s.add_argument("--issues", type=int, default=60)
    s.add_argument("--skip-perf", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    from .config import CONFIG_DIR

    args = build_parser().parse_args(argv)
    from .config import load_yaml

    config_path = args.config
    overrides: dict = {"paths": {}}
    if args.cmd == "demo" and not config_path:
        config_path = CONFIG_DIR / "demo.yaml"     # lighter settings for the synthetic demo
        # Synthetic shards share the real shard names: never let AGENTFAIL_DATA point the
        # demo at the real data folder.
        overrides["paths"].update(load_yaml(config_path).get("paths") or {})
    if args.data:
        overrides["paths"]["data"] = args.data
    if args.results:
        overrides["paths"]["results"] = args.results
    if args.master:
        overrides["spark"] = {"master": args.master}
    cfg = load_config(config_path, overrides)
    paths = Paths.from_config(cfg)
    return COMMANDS[args.cmd](args, cfg, paths)


if __name__ == "__main__":
    sys.exit(main())
