"""Schema survey of the corpora (milestone 1): shards, sizes, rows and columns per dataset.

Uses public metadata only (Hub file listing at the pinned revision and the
dataset server's /info endpoint); nothing is downloaded.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

from .config import Paths
from .ingest.hub import list_hub_shards
from .registry import load_mast_entry, load_registry


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "agentfail-survey"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def _server_info(hf_id: str) -> dict:
    url = "https://datasets-server.huggingface.co/info?dataset=" + urllib.parse.quote(hf_id, safe="/")
    info = _get_json(url).get("dataset_info", {})
    return {cfg: {"rows": {s: v.get("num_examples") for s, v in c.get("splits", {}).items()},
                  "download_bytes": c.get("download_size"), "dataset_bytes": c.get("dataset_size"),
                  "columns": list(c.get("features", {}).keys())}
            for cfg, c in info.items()}


def survey(paths: Paths, log=print) -> dict:
    from huggingface_hub import HfApi

    api = HfApi()
    out: dict = {}
    entries = [(n, e.hf_id, e.revision, e.files, {"framework": e.framework, "label": e.label})
               for n, e in load_registry().items()]
    m = load_mast_entry()
    entries.append(("mast", m.hf_id, m.revision, m.files, {"framework": "multi-agent", "label": "llm-judge"}))
    for name, hf_id, rev, patterns, extra in entries:
        shards = list_hub_shards(hf_id, rev, patterns)
        current = api.dataset_info(hf_id).sha
        server = _server_info(hf_id)
        rows = sum(sum(v for v in c["rows"].values() if v) for k, c in server.items() if k == "default")
        out[name] = {"hf_id": hf_id, "pinned_revision": rev, "current_revision": current,
                     "revision_drift": current != rev, **extra, "shards": len(shards),
                     "shard_bytes": sum(s.size or 0 for s in shards), "rows": rows, "configs": server}
        log(f"[survey] {name:<22} {len(shards):3d} shards {out[name]['shard_bytes'] / 1e9:6.2f} GB "
            f"{rows:>9,} rows{'  (revision changed since pinning!)' if current != rev else ''}")
    path = paths.result("survey", "survey.json")
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = ["# Dataset survey", "", "| dataset | Hub id | framework | label | shards | GB (files) | rows | columns |",
             "|---|---|---|---|---:|---:|---:|---|"]
    for name, d in out.items():
        cols = ", ".join(d["configs"].get("default", {}).get("columns", []))
        lines.append(f"| {name} | `{d['hf_id']}` | {d['framework']} | {d['label']} | {d['shards']} | "
                     f"{d['shard_bytes'] / 1e9:.2f} | {d['rows']:,} | {cols} |")
    paths.result("survey", "survey.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
