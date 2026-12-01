"""Architecture diagrams for the README, report and slides (PNG + SVG), drawn with matplotlib.

    python -m agentfail diagrams          # -> docs/figures/*.png, *.svg

Same visual system as plots.py: light surface, ink text, one hue per layer of the
system (sources, ingestion, Spark tables, analyses, outputs), hue carried by
borders and tints, never by text.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from .config import REPO_ROOT  # noqa: E402
from .plots import AXIS, INK, INK2, MUTED, SERIES, SURFACE, _style  # noqa: E402

OUT_DIR = REPO_ROOT / "docs" / "figures"
LAYER = {"source": SERIES[1], "ingest": SERIES[3], "spark": SERIES[0], "analysis": SERIES[6], "output": SERIES[2]}


def tint(color: str, share: float = 0.12) -> tuple:
    """Opaque mix of a hue with the surface (keeps the SVG free of transparency)."""
    c, s = to_rgb(color), to_rgb(SURFACE)
    return tuple(s[i] + (c[i] - s[i]) * share for i in range(3))


def _canvas(w: float = 16, h: float = 9):
    _style()
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w * 10)
    ax.set_ylim(0, h * 10)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, color, title=None, body=None, *, title_size=10.0, body_size=8.3, fill=0.12,
        lw=1.3, center=False, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", linewidth=lw,
                                edgecolor=color, facecolor=tint(color, fill), linestyle="--" if dashed else "-",
                                zorder=2))
    if center:
        txt = title if body is None else f"{title}\n{body}"
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=title_size, color=INK, zorder=3,
                linespacing=1.35)
        return
    top = y + h - 1.6
    if title:
        ax.text(x + 1.6, top, title, ha="left", va="top", fontsize=title_size, color=INK, fontweight="semibold",
                zorder=3)
        top -= title_size * 0.30 + 1.2
    if body:
        ax.text(x + 1.6, top, body, ha="left", va="top", fontsize=body_size, color=INK2, zorder=3, linespacing=1.4)


def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=1.4, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=12, linewidth=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, zorder=1, shrinkA=0, shrinkB=0))


def elbow(ax, points, color=MUTED, lw=1.4):
    """Polyline through `points` (in the gutters between columns) ending in an arrowhead."""
    xs, ys = zip(*points[:-1])
    ax.plot(list(xs) + [points[-2][0]], list(ys) + [points[-2][1]], color=color, linewidth=lw, zorder=1,
            solid_joinstyle="round")
    arrow(ax, *points[-2], *points[-1], color=color, lw=lw)


def fan(ax, x_line, y_from, ys, x_to, color=MUTED, lw=1.3):
    """A bus line at x_line fed at y_from, with an arrow into every target row ys."""
    lo, hi = min(ys + [y_from]), max(ys + [y_from])
    ax.plot([x_line, x_line], [lo, hi], color=color, linewidth=lw, zorder=1, solid_capstyle="round")
    for y in ys:
        arrow(ax, x_line, y, x_to, y, color=color, lw=lw)


def callout(ax, x, y, w, h, value, caption, color=MUTED):
    """A measured number: big value, small caption, neutral frame."""
    box(ax, x, y, w, h, color, None, None, fill=0.06, lw=1.1)
    ax.text(x + 1.6, y + h - 2.2, value, ha="left", va="top", fontsize=20, color=INK, zorder=3,
            fontfamily=["Georgia", "DejaVu Serif"])
    ax.text(x + 1.6, y + 1.8, caption, ha="left", va="bottom", fontsize=8.4, color=INK2, zorder=3, linespacing=1.35)


def header(ax, x, y, n, text, color):
    ax.add_patch(FancyBboxPatch((x, y - 1.7), 3.4, 3.4, boxstyle="round,pad=0,rounding_size=1.7",
                                facecolor=color, edgecolor=color, zorder=3))
    ax.text(x + 1.7, y, str(n), ha="center", va="center", fontsize=9, color=SURFACE, fontweight="bold", zorder=4)
    ax.text(x + 4.6, y, text, ha="left", va="center", fontsize=11.5, color=INK, fontweight="semibold")


def architecture(out_dir: Path = OUT_DIR) -> list[Path]:
    fig, ax = _canvas()
    ax.text(3, 86.5, "agentfail – system architecture", fontsize=17, color=INK, fontweight="semibold",
            va="center")
    ax.text(3, 82.3, "A PySpark pipeline over 641K public coding-agent trajectories: when does failure become "
                     "predictable, and what would a monitor save?", fontsize=10.5, color=INK2, va="center")

    cols = [(3, "Sources", "source"), (37, "Streaming ingestion", "ingest"), (70, "Spark tables (Parquet)", "spark"),
            (103.5, "Analyses", "analysis"), (138, "Outputs", "output")]
    for i, (x, label, layer) in enumerate(cols, 1):
        header(ax, x, 76, i, label, LAYER[layer])

    # 1 sources
    c = LAYER["source"]
    box(ax, 3, 12, 29, 59.5, c, "Hugging Face Hub", "pinned revisions, ~23 GB Parquet", fill=0.06)
    chips = [("nebius SWE-agent", "80,036 runs - labeled"), ("SWE-rebench (OpenHands)", "67,074 runs - labeled"),
             ("SWE-smith (tool / xml / ticks)", "76,002 runs - labeled"), ("SWE-Zero (OpenHands)", "318,115 runs"),
             ("SWE-Hero (OpenHands)", "34,269 runs"), ("mini-swe-agent", "65,994 successful runs"),
             ("MAST-Data", "1,642 multi-agent traces")]
    for j, (name, sub) in enumerate(chips):
        yy = 57.2 - j * 6.6
        dashed = name == "MAST-Data"
        box(ax, 4.6, yy, 25.8, 5.6, c, None, None, fill=0.16 if j < 3 else 0.09, lw=1.0, dashed=dashed)
        ax.text(6.0, yy + 3.7, name, fontsize=8.6, color=INK, fontweight="semibold", va="center", zorder=3)
        ax.text(6.0, yy + 1.6, sub, fontsize=7.8, color=INK2, va="center", zorder=3)
    ax.text(3, 9.2, "3 labeled corpora = 223,112 runs with an outcome", fontsize=8.3, color=INK2)

    # 2 ingestion
    c = LAYER["ingest"]
    steps = [("Download one shard", "hf_hub_download, pinned commit"), ("Verify SHA-256", "against LFS metadata"),
             ("Format adapter", "6 raw formats → one message\nschema (Spark SQL functions)"),
             ("Compact Parquet", "per message: head + tail 512 chars,\naction ≤ 1,024 chars (4–5× "
                                 "smaller)"),
             ("Delete raw shard", "append manifest.jsonl record\n(sizes, checksums, timings)")]
    heights = [7.2, 7.2, 9.6, 9.6, 9.6]
    yy = 71.5
    mids = {}
    for (t, b), h in zip(steps, heights):
        yy -= h
        box(ax, 37, yy, 29, h, c, t, b, title_size=9.4, body_size=8.0)
        mids[t] = yy + h / 2
        top = yy
        yy -= 2.6
        if t != "Delete raw shard":
            arrow(ax, 51.5, top, 51.5, yy, color=c)
    ax.text(37, 13.6, "One raw shard on disk at a time;\nresumable from the manifest.", fontsize=8.3, color=INK2,
            va="top", linespacing=1.4)
    arrow(ax, 32.2, mids["Download one shard"], 36.8, mids["Download one shard"], color=MUTED)
    # compacted runs go to the first Spark table, through the gutter between the columns
    elbow(ax, [(66.2, mids["Compact Parquet"]), (68.0, mids["Compact Parquet"]), (68.0, 67.0), (69.8, 67.0)])

    # 3 spark tables
    c = LAYER["spark"]
    tables = [("compact runs", "1 row per run, nested messages", 62.6, 8.9),
              ("steps", "1 row per LLM call: explode +\nrunning windows + regex parsing\npartitioned by dataset / model",
               49.2, 11.0),
              ("runs", "outcome, cost, repository, model", 39.6, 7.2),
              ("prefix features", "per run x cut: frac 10-100 %, k = 5-100\n~50 behavior features incl. MinHash\n"
                                  "near-duplicate actions", 23.8, 13.4)]
    for t, b, y0, h in tables:
        box(ax, 70, y0, 29, h, c, t, b, title_size=9.6, body_size=8.0)
    arrow(ax, 84.5, 62.6, 84.5, 60.6, color=c)
    arrow(ax, 84.5, 49.2, 84.5, 47.2, color=c)
    arrow(ax, 84.5, 39.6, 84.5, 37.6, color=c)
    box(ax, 70, 11.5, 29, 9.6, c, "one shuffle per stage",
        "hash-partition by run_id once; every\nwindow is keyed by run_id + more", title_size=9.0, body_size=7.9,
        fill=0.03, dashed=True)

    # 4 analyses
    c = LAYER["analysis"]
    analyses = [("Predictability curves", "AUC vs share of run / steps seen;\nrepo-disjoint 5-fold CV, LR + "
                                          "boosting"),
                ("Cross-framework transfer", "train SWE-agent, test OpenHands,\nand the reverse"),
                ("Online monitor", "stop thresholds at 5 % FPR,\ncross-fitted → token savings"),
                ("Restart policy", "budget-matched replay of logged runs,\napplyInPandas + bootstrap CIs"),
                ("MAST check", "text signals vs 14 failure modes"),
                ("Performance study", "strong / weak scaling, Amdahl,\npartitions, JSON vs Parquet")]
    yy = 71.5
    a_mid = []
    for t, b in analyses:
        h = 7.2 if t == "MAST check" else 9.4
        yy -= h
        box(ax, 103.5, yy, 30, h, c, t, b, title_size=9.4, body_size=7.9)
        a_mid.append(yy + h / 2)
        yy -= 1.2
    fan(ax, 101.4, 30.5, a_mid, 103.3)
    ax.plot([99.2, 101.4], [30.5, 30.5], color=MUTED, linewidth=1.3, zorder=1)

    # 5 outputs
    c = LAYER["output"]
    outs = [("results/*.csv", "every number in the report"), ("figures", "PNG for slides and report"),
            ("HDF5 prefix tensors", "X[runs, cuts, features], y"), ("dashboard", "pipeline status + results"),
            ("replay demo", "one run, step by step,\nwith the monitor's decisions")]
    yy = 71.5
    o_mid = []
    for t, b in outs:
        h = 9.4 if "\n" in b else 7.6
        yy -= h
        box(ax, 138, yy, 19, h, c, t, b, title_size=9.2, body_size=7.8)
        o_mid.append(yy + h / 2)
        yy -= 1.4
    fan(ax, 135.8, a_mid[2], o_mid, 137.8)
    ax.plot([133.7, 135.8], [a_mid[2], a_mid[2]], color=MUTED, linewidth=1.3, zorder=1)

    # runtime band
    box(ax, 3, 1.6, 154, 5.2, MUTED, None, None, fill=0.07, lw=0.9)
    ax.text(5, 4.2, "Runtime   Spark 4.3, local[16] with task retries   |   Ryzen 7 7800X3D (8 cores / 16 threads), "
                    "127 GB RAM, 48 GB driver heap, NVMe   |   Python 3.12, Java 17, Windows 11", fontsize=8.6,
            color=INK2, va="center")
    return _save_both(fig, out_dir, "architecture")


def spark_plan(out_dir: Path = OUT_DIR) -> list[Path]:
    """Physical plan of the feature stage, and the two ways of fitting the models."""
    fig, ax = _canvas(16, 9)
    ax.text(3, 86.5, "How the work is spread over the cores", fontsize=17, color=INK, fontweight="semibold",
            va="center")
    ax.text(3, 82.3, "Top: the feature stage needs a single shuffle.  Bottom: model fitting, one Spark job per fit "
                     "vs one Spark task per cut.", fontsize=10.5, color=INK2, va="center")
    c, a, o = LAYER["spark"], LAYER["analysis"], LAYER["output"]

    header(ax, 3, 75.5, 1, "Feature stage (prefix features + MinHash near-duplicates)", c)
    stages = [("Scan steps", "Parquet, pruned to\n~20 columns"),
              ("Row-wise", "MinHash signature\n(HashingTF → MinHashLSH),\nxxhash64 of command\nand path"),
              ("Exchange", "hashpartitioning(run_id)\n= the only shuffle"),
              ("Windows", "sort within partition per\nkey: (run, step), (run, cmd),\n(run, file), (run, band 1–8)"),
              ("Explode cuts", "each step row emits the\nprefix cuts ending at it\n(filter, no join)"),
              ("Broadcast join", "run attributes\n(~100 MB, one row\nper run)"),
              ("Write", "Parquet partitioned by\ndataset / cut_type")]
    x, w, gap, y0, h = 3, 19.6, 2.5, 52.5, 16.5
    for i, (t, b) in enumerate(stages):
        shuffle = t == "Exchange"
        box(ax, x, y0, w, h, c, t, b, title_size=9.6, body_size=8.0, fill=0.34 if shuffle else 0.10,
            lw=2.4 if shuffle else 1.2)
        if shuffle:
            ax.text(x + w - 1.4, y0 + h - 1.6, "SHUFFLE", ha="right", va="top", fontsize=7.4, color=INK,
                    fontweight="bold", zorder=3)
        if i < len(stages) - 1:
            arrow(ax, x + w + 0.2, y0 + h / 2, x + w + gap - 0.2, y0 + h / 2, color=MUTED)
        x += w + gap
    ax.text(3, 48.6, "Every window is partitioned by run_id plus more keys, which a hash partitioning on run_id "
                     "already satisfies, so Spark only sorts inside each partition.", fontsize=8.8, color=INK2,
            va="center")
    ax.text(3, 45.2, "Measured on the three labeled corpora (8.8 M steps, 223 K runs): 4–12 min with 16 "
                     "threads, depending on what else was running.", fontsize=8.8, color=INK2, va="center")

    header(ax, 3, 38.0, 2, "Model fitting (20 prefix cuts × 5 repository-disjoint folds × up to 4 models "
                           "= 280 fits)", a)
    box(ax, 3, 6, 74, 27.5, MUTED, "Spark ML engine (MLlib)", None, fill=0.05, title_size=10.2)
    ax.text(4.6, 27.6, "each fit is a distributed job over one cut's rows; a boosted-tree\nfit runs one small "
                       "Spark job per tree level (hundreds per model),\nmostly scheduling overhead at this data size",
            fontsize=8.6, color=INK2, va="top", linespacing=1.45)
    ax.text(4.6, 15.4, "Spark jobs, one after another:", fontsize=8.2, color=INK2, va="center")
    for k in range(12):
        box(ax, 4.6 + k * 3.7, 8.4, 2.9, 4.4, MUTED, None, None, fill=0.18, lw=0.7)
    ax.text(4.6 + 12 * 3.7 + 0.4, 10.6, "…", fontsize=12, color=INK2, va="center")
    callout(ax, 53.5, 8.4, 21.6, 14.4, "14 min", "for ONE cut:\n5 boosted-tree folds")

    box(ax, 83, 6, 74, 27.5, a, "Task engine (this project)", None, fill=0.05, title_size=10.2)
    ax.text(84.6, 27.6, "groupBy(cut).applyInPandas: each Spark task gets one cut's rows\nand fits all its folds and "
                        "models with scikit-learn on one core;\nthe cuts run side by side on all cores",
            fontsize=8.6, color=INK2, va="top", linespacing=1.45)
    ax.text(84.6, 19.4, "16 cores, one task per cut:", fontsize=8.2, color=INK2, va="center")
    for k in range(16):
        box(ax, 84.6 + k * 2.6, 8.4, 2.0, 8.8, a, None, None, fill=0.24, lw=0.7)
    callout(ax, 133.5, 8.4, 21.6, 14.4, "4.7 min", "for ALL 20 cuts:\n280 fits")
    ax.text(3, 2.6, "Both timings were taken while SWE-Zero was being downloaded and compacted on the same machine.",
            fontsize=8.3, color=MUTED, va="center")
    return _save_both(fig, out_dir, "spark_plan")


def _save_both(fig, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.svg"]
    fig.savefig(paths[0], dpi=200, facecolor=SURFACE)
    fig.savefig(paths[1], facecolor=SURFACE)
    plt.close(fig)
    return paths


def make_all(out_dir: Path = OUT_DIR) -> list[Path]:
    return architecture(out_dir) + spark_plan(out_dir)


if __name__ == "__main__":
    for p in make_all():
        print(p)
