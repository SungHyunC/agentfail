"""Dashboard datasets: the pipeline's state and results as JSON files of rows.

    python -m agentfail dashboard-data          # -> results/dashboard/<id>.json

Every file is {"rows": [...], "meta": [...]}; meta carries this script's own source
and the inputs it read, so a reader can see how each number was derived. Values
are copied from the pipeline's outputs (manifest, quality report, results CSVs);
the only arithmetic here is summing shards and runs, grouping action types and
taking the median (and range) of repeated timings.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import Paths, fs
from .ingest.manifest import Manifest
from .registry import load_registry

NAMES = {"nebius_sweagent": "nebius SWE-agent", "swerebench_openhands": "SWE-rebench (OpenHands)",
         "swesmith": "SWE-smith (SWE-agent)", "swezero": "SWE-Zero (OpenHands)", "swehero": "SWE-Hero (OpenHands)",
         "minisweagent": "mini-swe-agent"}
ACTION_GROUP = {"view": "explore", "search": "explore", "edit": "edit", "create": "edit", "test": "test",
                "run": "run", "think": "think", "submit": "submit"}       # everything else: other
GROUP_ORDER = ["explore", "edit", "test", "run", "think", "submit", "other"]


def _clean(v):
    if v is None:
        return None
    if hasattr(v, "item"):          # numpy scalar
        v = v.item()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def _csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def _mtime(path: Path) -> str | None:
    p = fs(path)
    if not p.exists():
        return None
    return datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds")


def _ingested(paths: Paths) -> dict[str, dict]:
    """Latest manifest record per shard (a re-processed shard counts once)."""
    out: dict[str, dict] = {}
    for (dataset, _file), rec in Manifest(paths.manifest).latest().items():
        if rec.get("status") != "done" or rec.get("source") != "hub":
            continue
        d = out.setdefault(dataset, {"shards_done": 0, "runs_ingested": 0, "raw_mb": 0.0, "compact_mb": 0.0,
                                     "last_shard_at": None})
        d["shards_done"] += 1
        d["runs_ingested"] += int(rec.get("runs") or 0)
        d["raw_mb"] += (rec.get("size") or 0) / 1e6
        d["compact_mb"] += (rec.get("compact_bytes") or 0) / 1e6
        d["last_shard_at"] = max(filter(None, [d["last_shard_at"], rec.get("ts")]), default=None)
    return out


def corpora(paths: Paths) -> list[dict]:
    survey = json.loads((paths.results / "survey" / "survey.json").read_text(encoding="utf-8"))
    quality = _quality(paths)
    ing = _ingested(paths)
    rows = []
    for name, entry in load_registry().items():
        s, q, i = survey.get(name, {}), quality.get(name, {}), ing.get(name, {})
        p = q.get("n_steps_p50_p90_p99") or [None, None, None]
        rows.append({
            "dataset": name, "name": NAMES.get(name, name), "framework": entry.framework, "label": entry.label,
            "runs_published": s.get("rows"), "shards_total": s.get("shards"),
            "shards_done": i.get("shards_done", 0), "runs_ingested": i.get("runs_ingested", 0),
            "raw_mb": round(i.get("raw_mb", 0.0), 1), "compact_mb": round(i.get("compact_mb", 0.0), 1),
            "runs": q.get("runs"), "steps": q.get("steps"), "issues": q.get("issues"), "repos": q.get("repos"),
            "resolve_rate": q.get("resolve_rate") if entry.label == "labeled" else None,
            "steps_p50": p[0], "steps_p90": p[1], "steps_p99": p[2],
            "mean_steps_resolved": q.get("resolved_mean_steps"), "mean_steps_unresolved": q.get("unresolved_mean_steps"),
            "error_rate": q.get("error_rate"), "exit_code_coverage": q.get("exit_code_coverage"),
            "test_rate": q.get("test_rate"),
        })
    return [{k: _clean(v) for k, v in r.items()} for r in rows]


def _quality(paths: Paths) -> dict:
    f = paths.results / "quality" / "quality.json"
    return json.loads(f.read_text(encoding="utf-8"))["datasets"] if f.exists() else {}


def action_mix(paths: Paths) -> list[dict]:
    rows = []
    for name, q in _quality(paths).items():
        mix = q.get("action_mix") or {}
        total = sum(mix.values()) or 1
        grouped: dict[str, int] = {}
        for action, n in mix.items():
            g = ACTION_GROUP.get(action, "other")
            grouped[g] = grouped.get(g, 0) + int(n)
        for g in GROUP_ORDER:
            if g in grouped:
                rows.append({"dataset": name, "name": NAMES.get(name, name), "group": g, "steps": grouped[g],
                             "share": round(grouped[g] / total, 4)})
    return rows


def stages(paths: Paths, corp: list[dict]) -> list[dict]:
    r = paths.results
    n = len(corp)
    shards = sum(c["shards_done"] for c in corp), sum(c["shards_total"] or 0 for c in corp)
    etl = sum(1 for c in corp if c["steps"])
    feats = sorted(p.name.split("=", 1)[1] for p in fs(paths.features).glob("dataset=*")) \
        if fs(paths.features).exists() else []
    logs = Path.home() / ".agentfail" / "logs"
    ingest_live = (logs / "ingest.log").exists() and time.time() - (logs / "ingest.log").stat().st_mtime < 600

    def row(stage, done, detail, at=None, partial=False, running=False):
        status = "done" if done else ("running" if running else ("partial" if partial else "pending"))
        return {"stage": stage, "status": status, "detail": detail, "finished_at": at if done else None}

    figs = sorted(fs(paths.figures).glob("*.png")) if fs(paths.figures).exists() else []
    return [
        row("Schema survey", (r / "survey" / "survey.json").exists(), "Hub metadata of 7 datasets",
            _mtime(r / "survey" / "survey.json")),
        row("Ingestion", shards[0] >= shards[1] > 0, f"{shards[0]} of {shards[1]} shards", _mtime(paths.manifest),
            partial=shards[0] > 0, running=ingest_live and shards[0] < shards[1]),
        row("ETL: steps and runs", etl == n, f"{etl} of {n} corpora", _mtime(r / "quality" / "quality.json"),
            partial=etl > 0),
        row("Prefix features", len(feats) == n, f"{len(feats)} of {n} corpora", None, partial=bool(feats)),
        row("Model training", (r / "curves" / "summary.csv").exists(), "20 cuts x 5 folds, LR + boosting",
            _mtime(r / "curves" / "summary.csv")),
        row("Monitor calibration", (r / "monitor" / "token_savings.csv").exists(), "per corpus, FPR 1-20 %",
            _mtime(r / "monitor" / "token_savings.csv")),
        row("Restart replay", (r / "restart" / "restart.csv").exists(), "budget-matched, 64 orders, bootstrap",
            _mtime(r / "restart" / "restart.csv")),
        row("Cross-framework transfer", (r / "transfer" / "transfer.csv").exists(), "SWE-agent <-> OpenHands",
            _mtime(r / "transfer" / "transfer.csv")),
        row("MAST check", (r / "mast" / "signal_auc.csv").exists(), "text signals vs 14 failure modes",
            _mtime(r / "mast" / "signal_auc.csv")),
        row("HDF5 export", (paths.data / "prefix_features.h5").exists(), "prefix tensors",
            _mtime(paths.data / "prefix_features.h5")),
        row("Performance study", (r / "perf" / "strong.csv").exists(), "scaling, Amdahl, partitions, formats",
            _mtime(r / "perf" / "strong.csv")),
        row("Figures", bool(figs), f"{len(figs)} PNG", _mtime(figs[-1]) if figs else None),
    ]


def kpis(paths: Paths, corp: list[dict]) -> list[dict]:
    r = paths.results
    out = [
        {"kpi": "runs_published", "value": sum(c["runs_published"] or 0 for c in corp), "format": "int"},
        {"kpi": "runs_ingested", "value": sum(c["runs_ingested"] for c in corp), "format": "int"},
        {"kpi": "labeled_runs", "value": sum(c["runs"] or 0 for c in corp if c["label"] == "labeled"), "format": "int"},
        {"kpi": "steps_parsed", "value": sum(c["steps"] or 0 for c in corp), "format": "int"},
    ]
    curves = _csv(r / "curves" / "summary.csv")
    if curves is not None:
        for scope in ["all", "dataset=nebius_sweagent", "dataset=swerebench_openhands", "dataset=swesmith"]:
            row = curves[(curves.scope == scope) & (curves.cut_type == "k") & (curves.cut_value == 20)
                         & (curves.feature_set == "behavior") & (curves.algo == "gbt")]
            if len(row):
                key = "auc_k20" if scope == "all" else "auc_k20_" + scope.split("=", 1)[1]
                out.append({"kpi": key, "value": round(float(row.auc.iloc[0]), 3), "format": "auc"})
    sav = _csv(r / "monitor" / "token_savings.csv")
    if sav is not None:
        row = sav[(sav.scope == "all") & (sav.target_fpr.round(4) == 0.05)]
        if len(row):
            out += [{"kpi": "savings_5", "value": round(100 * float(row.token_savings.iloc[0]), 1), "format": "pct"},
                    {"kpi": "tpr_5", "value": round(100 * float(row.tpr.iloc[0]), 1), "format": "pct"},
                    {"kpi": "fpr_5", "value": round(100 * float(row.fpr.iloc[0]), 1), "format": "pct"}]
    er = r / "curves" / "earliest_reliable.json"
    if er.exists():
        for p in json.loads(er.read_text(encoding="utf-8")):
            if p.get("scope") == "dataset=nebius_sweagent" and p.get("cut_value") is not None:
                out.append({"kpi": "earliest_nebius", "value": int(p["cut_value"]), "format": "int"})
    rst = _csv(r / "restart" / "restart.csv")
    if rst is not None:
        row = rst[(rst.scope == "all") & (rst.policy == "monitor") & (rst.budget_x == 2.0)]
        if len(row):
            out.append({"kpi": "restart_gain_2x", "value": round(100 * float(row.gain_vs_none.iloc[0]), 1),
                        "format": "pct"})
    fit = _csv(r / "perf" / "amdahl_fit.csv")
    strong = _csv(r / "perf" / "strong.csv")
    if fit is not None and len(fit):
        f = fit.iloc[0]
        out += [{"kpi": "amdahl_serial", "value": round(float(f.serial_fraction), 3), "format": "dec3"},
                {"kpi": "amdahl_max_speedup", "value": None if math.isinf(f.max_speedup) else
                 round(float(f.max_speedup), 1), "format": "times"},
                {"kpi": "amdahl_r2", "value": round(float(f.r2), 3), "format": "dec3"}]
    if strong is not None and len(strong):
        best = strong.loc[strong.speedup.idxmax()]
        out += [{"kpi": "speedup_best", "value": round(float(best.speedup), 1), "format": "times"},
                {"kpi": "speedup_best_cores", "value": int(best.cores), "format": "int"},
                {"kpi": "t_one_core_s", "value": int(round(float(strong.loc[strong.cores.idxmin(), "median_s"]))),
                 "format": "seconds"}]                 # whole seconds, as the page prints them
    return out


def _table(path: Path) -> list[dict] | None:
    df = _csv(path)
    return None if df is None else _records(df)


def _timings(path: Path, key: str) -> list[dict] | None:
    """Median, fastest and slowest of the repeated timings per setting."""
    df = _csv(path)
    if df is None:
        return None
    s = df.groupby(key).seconds.agg(["median", "min", "max"]).reset_index()
    return _records(s.rename(columns={"median": "median_s", "min": "min_s", "max": "max_s"}))


def export(paths: Paths, out_dir: Path | None = None) -> list[Path]:
    out_dir = out_dir or paths.results / "dashboard"
    fs(out_dir).mkdir(parents=True, exist_ok=True)
    source = Path(__file__).read_text(encoding="utf-8")
    exported = datetime.now().astimezone().isoformat(timespec="seconds")
    r = paths.results
    corp = corpora(paths)
    sets = {
        "corpora": (corp, "results/survey/survey.json, data/manifest.jsonl, results/quality/quality.json"),
        "stages": (stages(paths, corp), "pipeline outputs and their modification times"),
        "action_mix": (action_mix(paths), "results/quality/quality.json (action_mix)"),
        "kpis": (kpis(paths, corp), "corpora rows, results/curves, results/monitor, results/restart"),
        "curves": (_table(r / "curves" / "summary.csv"), "results/curves/summary.csv"),
        "monitor": (_table(r / "monitor" / "token_savings.csv"), "results/monitor/token_savings.csv"),
        "restart": (_table(r / "restart" / "restart.csv"), "results/restart/restart.csv"),
        "transfer": (_table(r / "transfer" / "transfer.csv"), "results/transfer/transfer.csv"),
        "mast": (_table(r / "mast" / "signal_auc.csv"), "results/mast/signal_auc.csv"),
        "perf_strong": (_table(r / "perf" / "strong.csv"), "results/perf/strong.csv"),
        "perf_weak": (_table(r / "perf" / "weak.csv"), "results/perf/weak.csv"),
        "perf_partitions": (_timings(r / "perf" / "partitions.csv", "shuffle_partitions"),
                            "results/perf/partitions.csv (median, min and max of the repeats)"),
        "perf_formats": (_table(r / "perf" / "formats.csv"), "results/perf/formats.csv"),
        "amdahl": (_table(r / "perf" / "amdahl_fit.csv"), "results/perf/amdahl_fit.csv"),
    }
    written = []
    for name, (rows, inputs) in sets.items():
        if rows is None:
            continue
        meta = [{"label": "agentfail/dashboard.py", "value": source, "type": "code", "lang": "python"},
                {"label": "Input", "value": inputs}, {"label": "Exported", "value": exported}]
        path = out_dir / f"{name}.json"
        fs(path).write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False, allow_nan=False),
                            encoding="utf-8")
        written.append(path)
    return written
