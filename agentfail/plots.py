"""Figures for the report and slides, drawn from the CSVs under results/.

Styling follows one fixed spec: light chart surface, recessive hairline grid,
2px lines with ringed markers, categorical hues in a fixed order (validated
reference palette), a legend whenever there are two or more series, sparing
direct labels, and never a second y-axis. Each figure's numbers are in the CSV
it was drawn from (the table view).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .config import Paths  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
DIVERGING = LinearSegmentedColormap.from_list("auc", ["#e34948", "#f0efec", "#1c5cab"])


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.labelsize": 9.5,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK2,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })


def _line(ax, x, y, color, label, band=None):
    ax.plot(x, y, color=color, label=label, marker="o", markersize=5.5, markeredgecolor=SURFACE,
            markeredgewidth=1.5, zorder=3)
    if band is not None:
        lo, hi = band
        ax.fill_between(x, lo, hi, color=color, alpha=0.10, linewidth=0, zorder=2)


def _end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK2)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


MODEL_NAMES = {("behavior_rates", "gbt"): "Behavior, length-invariant (GBT)",
               ("behavior_rates", "lr"): "Behavior, length-invariant (LR)",
               ("behavior", "gbt"): "Behavior + counts (GBT)",
               ("behavior", "lr"): "Behavior + counts (LR)"}
DATASET_NAMES = {"nebius_sweagent": "nebius SWE-agent", "swerebench_openhands": "SWE-rebench (OpenHands)",
                 "swesmith": "SWE-smith (SWE-agent)", "swezero": "SWE-Zero (OpenHands)",
                 "swehero": "SWE-Hero (OpenHands)", "minisweagent": "mini-swe-agent"}


def _model_colors(s: pd.DataFrame) -> dict:
    """Model series take palette slots in this canonical order (only those present), so a
    model keeps its color in every panel and figure; the step-count baseline is neutral."""
    present = [k for k in MODEL_NAMES if len(s[(s.feature_set == k[0]) & (s.algo == k[1])])]
    return {k: SERIES[i] for i, k in enumerate(present)}


def predictability_curve(paths: Paths) -> Path | None:
    f = paths.results / "curves" / "summary.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    color = _model_colors(s)
    if "scope" in s:
        s = s[s.scope == "all"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, gridspec_kw={"width_ratios": [1.4, 1]})
    names = MODEL_NAMES
    present = [k for k in color if len(s[(s.feature_set == k[0]) & (s.algo == k[1])])]
    panels = [(a1, "frac", 100.0, "AUC by fraction of the run observed", "Run observed (%)"),
              (a2, "k", 1.0, "AUC after k steps (deployable)", "Steps observed (k)")]
    for ax, cut_type, scale, title, xlabel in panels:
        base = s[(s.cut_type == cut_type) & (s.feature_set == "steps")].sort_values("cut_value")
        if len(base):
            ax.plot(base.cut_value * scale, base.auc, color=MUTED, linewidth=1.5, label="Step-count baseline",
                    zorder=2)
        for key in present:
            d = s[(s.cut_type == cut_type) & (s.feature_set == key[0]) & (s.algo == key[1])].sort_values("cut_value")
            if len(d):
                sd = d.auc_sd.fillna(0)
                _line(ax, d.cut_value * scale, d.auc, color[key], names[key], (d.auc - sd, d.auc + sd))
        ax.axhline(0.5, color=AXIS, linewidth=0.8, zorder=1)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.legend(loc="lower right")
    a1.set_ylabel("Failure-prediction AUC")
    a1.set_ylim(0.45, 1.0)
    return _save(fig, paths.figures / "predictability_curve.png")


def predictability_by_dataset(paths: Paths) -> Path | None:
    """AUC after k steps within each labeled corpus (same pooled model, scored per corpus)."""
    f = paths.results / "curves" / "summary.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    if "scope" not in s:
        return None
    color = _model_colors(s)
    s = s[(s.cut_type == "k") & s.scope.str.startswith("dataset=")]
    datasets = sorted(s.scope.str.split("=", n=1).str[1].unique())
    if not datasets:
        return None
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.6 * len(datasets), 3.6), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], datasets):
        part = s[s.scope == f"dataset={d}"]
        base = part[part.feature_set == "steps"].sort_values("cut_value")
        if len(base):
            ax.plot(base.cut_value, base.auc, color=MUTED, linewidth=1.5, label="Step-count baseline", zorder=2)
        for key in color:
            line = part[(part.feature_set == key[0]) & (part.algo == key[1])].sort_values("cut_value")
            if len(line):
                sd = line.auc_sd.fillna(0)
                _line(ax, line.cut_value, line.auc, color[key], MODEL_NAMES[key], (line.auc - sd, line.auc + sd))
        ax.axhline(0.5, color=AXIS, linewidth=0.8, zorder=1)
        ax.set_title(DATASET_NAMES.get(d, d))
        ax.set_xlabel("Steps observed (k)")
    axes[0][0].set_ylabel("AUC within the corpus")
    axes[0][0].set_ylim(0.45, 1.0)
    handles, labels = axes[0][-1].get_legend_handles_labels()
    for ax in axes[0][:-1]:
        h, lab = ax.get_legend_handles_labels()
        for hh, ll in zip(h, lab):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), bbox_to_anchor=(0.5, -0.01))
    return _save(fig, paths.figures / "predictability_by_dataset.png")


def token_savings(paths: Paths) -> Path | None:
    f = paths.results / "monitor" / "token_savings.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    # The published comparison point is a range at a 5 % false-positive rate, not a band at every rate.
    ax.plot([5, 5], [14.6, 20.4], color=MUTED, linewidth=7, solid_capstyle="round", alpha=0.45, zorder=1)
    ax.annotate("trained 0.6B LLM monitor\n14.6-20.4 % at 5 % FPR", (5, 20.4), xytext=(0, 7),
                textcoords="offset points", fontsize=8, color=INK2, va="bottom", ha="center")
    datasets = sorted(x for x in s.scope.unique() if x.startswith("dataset="))
    for i, scope in enumerate(datasets):
        d = s[s.scope == scope].sort_values("target_fpr")
        _line(ax, d.target_fpr * 100, d.token_savings * 100, SERIES[i], DATASET_NAMES.get(scope.split("=", 1)[1]))
    d = s[s.scope == "all"].sort_values("target_fpr")
    _line(ax, d.target_fpr * 100, d.token_savings * 100, INK, "All labeled runs")
    ax.set_title("Token savings of the behavioral monitor (thresholds per corpus)")
    ax.set_xlabel("Target false-positive rate: resolved runs stopped (%)")
    ax.set_ylabel("Tokens saved (%)")
    ax.set_xticks([1, 2, 5, 10, 20])
    ax.legend(loc="upper left")
    ax.set_ylim(bottom=0)
    return _save(fig, paths.figures / "token_savings.png")


ACTION_GROUPS = [("explore", ("view", "search"), "Explore (view, search)"), ("edit", ("edit", "create"), "Edit / create"),
                 ("test", ("test",), "Run tests"), ("run", ("run",), "Run code"), ("think", ("think",), "Think / plan"),
                 ("submit", ("submit",), "Submit"), ("other", None, "Other (git, install, cleanup, ...)")]


def _quality(paths: Paths) -> dict:
    import json

    f = paths.results / "quality" / "quality.json"
    return json.loads(f.read_text(encoding="utf-8"))["datasets"] if f.exists() else {}


def action_mix(paths: Paths) -> Path | None:
    q = _quality(paths)
    if not q:
        return None
    names = list(q)
    known = {a for _, acts, _ in ACTION_GROUPS if acts for a in acts}
    shares = []
    for n in names:
        mix = q[n].get("action_mix") or {}
        tot = sum(mix.values()) or 1
        shares.append([sum(v for a, v in mix.items() if (a in acts if acts else a not in known)) / tot
                       for _, acts, _ in ACTION_GROUPS])
    shares = np.array(shares)
    fig, ax = plt.subplots(figsize=(8.6, 0.55 * len(names) + 1.6))
    left = np.zeros(len(names))
    for j, (_, _, label) in enumerate(ACTION_GROUPS):
        ax.barh(range(len(names)), shares[:, j], left=left, height=0.62, color=SERIES[j], label=label,
                edgecolor=SURFACE, linewidth=1.5)
        for i, v in enumerate(shares[:, j]):
            if v >= 0.07:
                ax.text(left[i] + v / 2, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=8, color=SURFACE)
        left += shares[:, j]
    ax.set_yticks(range(len(names)), [DATASET_NAMES.get(n, n) for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.set_title("What the agents do: share of steps by action type")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=8)
    return _save(fig, paths.figures / "action_mix.png")


def outcome_lengths(paths: Paths) -> Path | None:
    # Only corpora with both outcomes: success-only corpora (SWE-Hero, mini-swe-agent) have no failed runs.
    q = {n: d for n, d in _quality(paths).items()
         if all(d.get(f"{o}_{k}") is not None for o in ("resolved", "unresolved") for k in ("mean_steps", "error_rate"))}
    if not q:
        return None
    names = list(q)
    y = np.arange(len(names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 0.6 * len(names) + 1.8), sharey=True)
    for ax, key, title, fmt in [(a1, "mean_steps", "Mean steps per run", "{:.0f}"),
                                (a2, "error_rate", "Share of steps with an error", "{:.1%}")]:
        for j, (outcome, color) in enumerate([("resolved", SERIES[2]), ("unresolved", SERIES[1])]):
            vals = np.array([q[n][f"{outcome}_{key}"] for n in names], dtype=float)
            ax.barh(y + (j - 0.5) * 0.36, vals, height=0.36, color=color, edgecolor=SURFACE, linewidth=1.2,
                    label="Resolved runs" if outcome == "resolved" else "Failed runs")
            for yi, v in zip(y + (j - 0.5) * 0.36, vals):
                ax.annotate(fmt.format(v), (v, yi), xytext=(3, 0), textcoords="offset points", va="center",
                            fontsize=8, color=INK2)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a1.set_yticks(y, [DATASET_NAMES.get(n, n) for n in names])
    a1.invert_yaxis()
    a2.legend(loc="lower right")
    return _save(fig, paths.figures / "outcome_lengths.png")


def restart(paths: Paths) -> Path | None:
    f = paths.results / "restart" / "restart.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    s = s[s.scope == "all"]
    caps = s[s.policy.str.startswith("cap_")]
    best_cap = caps.loc[caps.groupby("budget_x").resolve_rate.idxmax()] if len(caps) else caps
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for i, (label, d) in enumerate([("No monitor", s[s.policy == "none"]),
                                    ("Best step cap (tuned per budget)", best_cap),
                                    ("Behavioral monitor, 5% FPR", s[s.policy == "monitor"])]):
        d = d.sort_values("budget_x")
        if len(d):
            _line(ax, d.budget_x, d.resolve_rate * 100, SERIES[i], label, (d.ci_low * 100, d.ci_high * 100))
    ax.set_title("Resolve rate under an equal token budget")
    ax.set_xlabel("Token budget per issue (x median single-run cost)")
    ax.set_ylabel("Issues resolved (%)")
    ax.legend(loc="lower right")
    return _save(fig, paths.figures / "restart_policy.png")


def scaling(paths: Paths) -> Path | None:
    f = paths.results / "perf" / "strong.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f).sort_values("cores")
    fit = pd.read_csv(paths.results / "perf" / "amdahl_fit.csv").iloc[0]
    weak = paths.results / "perf" / "weak.csv"
    fig, axes = plt.subplots(1, 2 if weak.exists() else 1, figsize=(10 if weak.exists() else 5.5, 3.8))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    n = np.linspace(s.cores.min(), s.cores.max(), 100)
    sf = fit.serial_fraction
    ax.plot(s.cores, s.cores / s.cores.min(), color=AXIS, linewidth=1.0, label="Ideal (linear)", zorder=1)
    ax.plot(n, 1 / (sf + (1 - sf) / n) / (1 / (sf + (1 - sf) / s.cores.min())), color=SERIES[1],
            label=f"Amdahl fit, serial fraction {sf:.2f}", zorder=2)
    _line(ax, s.cores, s.speedup, SERIES[0], "Measured (median)")
    spread = {"min_s", "max_s"} <= set(s.columns)
    if spread:                      # fastest to slowest repetition, as a speedup
        t_base = s.median_s.iloc[0] * s.cores.iloc[0]
        lo, hi = t_base / s.max_s, t_base / s.min_s
        ax.errorbar(s.cores, s.speedup, yerr=[s.speedup - lo, hi - s.speedup], fmt="none", ecolor=SERIES[0],
                    elinewidth=1.0, capsize=3, alpha=0.6, zorder=3)
    _end_label(ax, s.cores.iloc[-1], s.speedup.iloc[-1], f"{s.speedup.iloc[-1]:.1f}x")
    ax.set_title("Strong scaling, Spark local[n]")
    ax.set_xlabel("Cores (n)")
    ax.set_xticks(s.cores)
    ax.set_ylabel("Speedup vs smallest n")
    ax.legend(loc="upper left")
    if spread:
        fig.text(0.01, -0.02, "Bars: fastest to slowest repetition of each setting.", fontsize=8, color=INK2,
                 ha="left", va="top")
    if weak.exists():
        w = pd.read_csv(weak).sort_values("cores")
        _line(axes[1], w.cores, w.weak_efficiency * 100, SERIES[0], "Weak-scaling efficiency")
        if {"min_s", "max_s"} <= set(w.columns):
            t1 = w.median_s.iloc[0]
            eff = w.weak_efficiency * 100
            axes[1].errorbar(w.cores, eff, yerr=[eff - 100 * t1 / w.max_s, 100 * t1 / w.min_s - eff], fmt="none",
                             ecolor=SERIES[0], elinewidth=1.0, capsize=3, alpha=0.6, zorder=3)
        axes[1].set_title("Weak scaling (data grows with n)")
        axes[1].set_xlabel("Cores (n)")
        axes[1].set_xticks(w.cores)
        axes[1].set_ylabel("Efficiency T(1)/T(n) (%)")
        axes[1].set_ylim(0, max(110, float(np.nanmax(100 * w.median_s.iloc[0] / w.min_s))) + 5
                         if "min_s" in w.columns else 110)
    return _save(fig, paths.figures / "scaling.png")


def formats(paths: Paths) -> Path | None:
    f = paths.results / "perf" / "formats.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    order = ["json", "json_gz", "parquet_snappy", "parquet_zstd"]
    names = {"json": "JSON", "json_gz": "JSON + gzip", "parquet_snappy": "Parquet + snappy", "parquet_zstd": "Parquet + zstd"}
    sizes = s.drop_duplicates("format").set_index("format").bytes.reindex(order) / 1e6
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"wspace": 0.45})
    y = np.arange(len(order))
    a1.barh(y, sizes.to_numpy(), height=0.5, color=SERIES[0])
    a1.set_yticks(y, [names[o] for o in order])
    a1.invert_yaxis()
    a1.set_title("Size on disk (MB)")
    a1.set_xlim(0, float(sizes.max()) * 1.25)          # room for the value labels at the bar ends
    a1.grid(axis="y", visible=False)
    for yi, v in zip(y, sizes.to_numpy()):
        a1.annotate(f"{v:,.1f}", (v, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK2)
    queries = list(dict.fromkeys(s["query"]))
    h = 0.36
    for i, q in enumerate(queries):
        d = s[s["query"] == q].set_index("format").median_s.reindex(order)
        a2.barh(y + (i - 0.5) * h, d.to_numpy(), height=h, color=SERIES[i], label=q.replace("_", " "),
                edgecolor=SURFACE, linewidth=1.5)
    a2.set_yticks(y, [names[o] for o in order])
    a2.invert_yaxis()
    a2.set_title("Query time (s, median)")
    a2.grid(axis="y", visible=False)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(queries))   # below the bars
    return _save(fig, paths.figures / "formats.png")


def mast_heatmap(paths: Paths) -> Path | None:
    f = paths.results / "mast" / "signal_auc.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    piv = s.pivot_table(index=["code", "failure_mode"], columns="signal", values="auc")
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    im = ax.imshow(piv.to_numpy(), cmap=DIVERGING, vmin=0.25, vmax=0.75, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), [c.replace("_", " ") for c in piv.columns], rotation=30, ha="right")
    ax.set_yticks(range(piv.shape[0]), [f"{c} {n}" for c, n in piv.index])
    ax.grid(False)
    for (i, j), v in np.ndenumerate(piv.to_numpy()):
        if np.isfinite(v) and abs(v - 0.5) >= 0.1:       # label only the strong associations
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if abs(v - 0.5) >= 0.2 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("AUC (0.5 = unrelated)", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("Behavioral signals vs MAST failure modes (LLM-judge labels)")
    return _save(fig, paths.figures / "mast_signals.png")


LABELED = ["nebius_sweagent", "swerebench_openhands", "swesmith"]   # fixed corpus -> color slot, as above
FEATURE_LABELS = {
    "rate_err": "Steps with an error", "err_last5": "Errors, last 5 steps", "rate_traceback": "Tracebacks",
    "rate_exit_nz": "Non-zero exit codes", "rate_edit_fail": "Failed edits", "rate_fmt_err": "Format errors",
    "cnt_err": "Errors so far", "rate_repeat": "Repeated commands", "rate_near_dup": "Near-duplicate commands",
    "rate_consec_repeat": "Same command twice in a row", "distinct_cmd_ratio": "Distinct commands",
    "repeat_last5": "Repeats, last 5 steps", "max_streak": "Longest streak of one command",
    "cnt_near_dup": "Near-duplicates so far", "rate_repeat_fail": "Repeated failing commands",
    "cnt_repeat_fail": "Repeated failing commands so far", "rate_test_fail": "Failing test runs",
    "rate_test_pass": "Passing test runs", "test_fail_last5": "Failing tests, last 5 steps",
    "has_tested": "Has run tests", "last_test_failed": "Last test failed", "since_test_frac": "Time since last test",
    "rate_edit_then_test": "Test right after an edit", "rate_fix_after_fail": "Edit right after a failed test",
    "cnt_test_fail": "Failing tests so far", "cnt_test_pass": "Passing tests so far",
    "ctx_slope_last5": "Context growth, last 5 steps", "ctx_tokens": "Context size", "log_ctx_tokens": "Context size (log)",
    "cost_tokens": "Tokens spent so far", "obs_mean_chars": "Mean observation size",
    "obs_max_chars": "Largest observation", "rate_trunc": "Truncated observations", "rate_empty": "Empty observations",
    "thought_mean_chars": "Mean reasoning length", "action_mean_chars": "Mean action length",
    "since_edit_frac": "Time since last edit", "cnt_edit": "Edits so far", "cnt_files_edited": "Files edited",
    "rate_edit": "Edit steps", "rate_create": "Create-file steps", "rate_view": "File views", "rate_search": "Searches",
    "rate_test": "Test runs", "rate_run": "Code runs", "rate_submit": "Submit steps", "rate_think": "Think steps",
    "rate_git": "Git commands", "rate_install": "Installs", "rate_cleanup": "Cleanup (rm)", "rate_other": "Other commands",
    "rate_noaction": "Steps without an action", "noaction_last5": "No action, last 5 steps", "rate_timeout": "Timeouts",
}


def _mid_cut(values) -> float:
    ks = sorted(set(float(v) for v in values))
    return 20.0 if 20.0 in ks else ks[len(ks) // 2]


def learning_curve(paths: Paths) -> Path | None:
    f = paths.results / "learning_curve" / "summary.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    if s.empty:
        return None
    k = _mid_cut(s.cut_value)
    algos = [a for a in ("lr", "gbt") if a in set(s.algo)]
    titles = {"lr": "Logistic regression", "gbt": "Boosted trees (the monitor's model)"}
    fig, axes = plt.subplots(1, len(algos), figsize=(5.2 * len(algos), 3.9), sharey=True, squeeze=False)
    for ax, algo in zip(axes[0], algos):
        d = s[(s.cut_value == k) & (s.algo == algo)]
        for i, name in enumerate(LABELED):
            line = d[d.scope == f"dataset={name}"].sort_values("fraction")
            if len(line):
                sd = line.auc_sd.fillna(0)
                _line(ax, line.n_train, line.auc, SERIES[i], DATASET_NAMES.get(name, name),
                      (line.auc - sd, line.auc + sd))
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.axhline(0.5, color=AXIS, linewidth=0.8, zorder=1)
        ax.set_title(f"{titles.get(algo, algo)}, after {k:g} steps")
        ax.set_xlabel("Training runs, all corpora (log scale)")
    axes[0][0].set_ylabel("AUC within the corpus")
    axes[0][-1].legend(loc="lower right")
    fig.text(0.01, -0.02, "Each point: mean over 5 repository-disjoint folds, scored on the whole held-out fold; "
                          "band: +-1 sd.", fontsize=8, color=INK2, ha="left", va="top")
    return _save(fig, paths.figures / "learning_curve.png")


def failure_signals(paths: Paths) -> Path | None:
    f = paths.results / "signals" / "permutation.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    if s.empty:
        return None
    k = _mid_cut(s.cut_value)
    g = s[(s.cut_value == k) & (s["kind"] == "group")]
    order = g.groupby("name")["drop"].max().sort_values(ascending=False).index.tolist()
    uni_f = paths.results / "signals" / "single_signal_auc.csv"
    uni = pd.read_csv(uni_f) if uni_f.exists() else pd.DataFrame()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 0.42 * max(len(order), 10) + 1.6),
                                 gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.75})
    y = np.arange(len(order))
    h = 0.8 / len(LABELED)
    for i, name in enumerate(LABELED):
        d = g[g.dataset == name].set_index("name")["drop"].reindex(order)
        a1.barh(y + (i - 1) * h, d.to_numpy(), height=h, color=SERIES[i], label=DATASET_NAMES.get(name, name),
                edgecolor=SURFACE, linewidth=1.0)
    a1.set_yticks(y, order)
    a1.invert_yaxis()
    a1.grid(axis="y", visible=False)
    a1.axvline(0, color=AXIS, linewidth=0.8)
    a1.set_title(f"Drop in AUC when a feature group is shuffled (k = {k:g})")
    a1.set_xlabel("AUC lost (within the corpus)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3)
    if len(uni):
        u = uni[uni.cut_value == k]
        top = (u.sort_values("strength", ascending=False).groupby("dataset").head(4).feature.unique().tolist())
        u = u[u.feature.isin(top)]
        mean_auc = u.groupby("feature").auc.mean().reindex(top).sort_values()
        feats = mean_auc.index.tolist()
        yy = np.arange(len(feats))
        for i, name in enumerate(LABELED):
            d = u[u.dataset == name].set_index("feature").auc.reindex(feats)
            a2.scatter(d.to_numpy(), yy, s=46, color=SERIES[i], edgecolor=SURFACE, linewidth=1.2, zorder=3,
                       label=DATASET_NAMES.get(name, name))
        a2.axvline(0.5, color=AXIS, linewidth=1.0, zorder=1)
        a2.set_yticks(yy, [FEATURE_LABELS.get(x, x) for x in feats])
        a2.set_title(f"Single signals: AUC of one feature alone (k = {k:g})")
        a2.set_xlabel("<- higher in resolved runs      AUC      higher in failing runs ->")
        lo, hi = float(np.nanmin(u.auc)), float(np.nanmax(u.auc))
        span = max(0.5 - lo, hi - 0.5, 0.1) + 0.03
        a2.set_xlim(0.5 - span, 0.5 + span)
        a2.grid(axis="y", visible=False)
        a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3)
    return _save(fig, paths.figures / "failure_signals.png")


POLICY_NAMES = {"monitor": "Behavioral monitor, 5% FPR", "monitor_nofa": "Same monitor without its false alarms",
                "oracle": "Perfect monitor (every failure stopped at step 5)"}
POLICY_COLORS = {"monitor": SERIES[2], "monitor_nofa": SERIES[3], "oracle": SERIES[4]}


def restart_explained(paths: Paths) -> Path | None:
    out_f, pair_f = paths.results / "issues" / "outcomes.csv", paths.results / "issues" / "pair_auc.csv"
    rst_f = paths.results / "restart" / "restart.csv"
    if not (out_f.exists() and pair_f.exists() and rst_f.exists()):
        return None
    outcomes, pairs, rst = pd.read_csv(out_f), pd.read_csv(pair_f), pd.read_csv(rst_f)
    names = [n for n in LABELED if f"dataset={n}" in set(outcomes.scope)]
    short = {"nebius_sweagent": "nebius SWE-agent", "swerebench_openhands": "SWE-rebench", "swesmith": "SWE-smith"}
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.0), gridspec_kw={"width_ratios": [1, 1.15, 0.9], "wspace": 0.5})
    # (1) How outcomes cluster by issue. Colors here are categories of issues, not corpora.
    o = outcomes.set_index("scope")
    y = np.arange(len(names))
    left = np.zeros(len(names))
    for j, (col, label, color, text) in enumerate([("share_never", "No run resolves the issue", SERIES[1], SURFACE),
                                                   ("share_mixed", "Some runs resolve it", AXIS, INK),
                                                   ("share_always", "Every run resolves it", SERIES[0], SURFACE)]):
        vals = np.array([o.loc[f"dataset={n}", col] for n in names], dtype=float)
        a1.barh(y, vals, left=left, height=0.6, color=color, label=label, edgecolor=SURFACE, linewidth=1.5)
        for yi, (l0, v) in enumerate(zip(left, vals)):
            if v >= 0.08:
                a1.text(l0 + v / 2, yi, f"{100 * v:.0f}%", ha="center", va="center", fontsize=8, color=text)
        left += vals
    a1.set_yticks(y, [short.get(n, n) for n in names])
    a1.invert_yaxis()
    a1.set_xlim(0, 1)
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a1.grid(axis="y", visible=False)
    a1.set_title("Issues by the outcomes of their logged runs")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=8)
    # (2) What restarts gain over running every attempt to its end, same token budget (all corpora).
    r = rst[rst.scope == "all"]
    base = r[r.policy == "none"].set_index("budget_x").resolve_rate
    for pol in ("oracle", "monitor_nofa", "monitor"):
        d = r[r.policy == pol].sort_values("budget_x")
        if len(d):
            gain = (d.set_index("budget_x").resolve_rate - base.reindex(d.budget_x)) * 100
            _line(a2, gain.index, gain.to_numpy(), POLICY_COLORS[pol], POLICY_NAMES[pol])
    a2.axhline(0, color=INK2, linewidth=1.0, zorder=1)
    a2.set_title("Restart gain vs running every attempt to the end")
    a2.set_xlabel("Token budget per issue (x median single-run cost)")
    a2.set_ylabel("Issues resolved, difference (points)")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8)
    # (3) Does the score separate attempts at the same issue, or issues? (Pairs from different
    # issues are nearly all pairs, so the all-pairs AUC equals that bar and is left out.)
    k = _mid_cut(pairs.k)
    p = pairs[pairs.k == k].set_index("dataset")
    cols = [("auc_between_issues", "Pairs from different issues", INK2),
            ("auc_within_issue", "Pairs at the same issue", SERIES[6])]
    y = np.arange(len(names))
    h = 0.34
    for j, (col, label, color) in enumerate(cols):
        vals = np.array([p.loc[n, col] if n in p.index else np.nan for n in names], dtype=float)
        a3.barh(y + (j - 0.5) * h, vals, height=h, color=color, label=label, edgecolor=SURFACE, linewidth=1.0)
        for yi, v in zip(y + (j - 0.5) * h, vals):
            if np.isfinite(v):
                a3.annotate(f"{v:.2f}", (v, yi), xytext=(3, 0), textcoords="offset points", va="center",
                            fontsize=7.5, color=INK2)
    a3.axvline(0.5, color=AXIS, linewidth=1.0)
    a3.set_xlim(0.4, 0.85)
    a3.set_yticks(y, [short.get(n, n) for n in names])
    a3.invert_yaxis()
    a3.grid(axis="y", visible=False)
    a3.set_title(f"Monitor score AUC after {k:g} steps")
    a3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=8)
    return _save(fig, paths.figures / "restart_explained.png")


BILLING_NAMES = {"proxy": "No caching (cost proxy)", "cached": "Prompt caching (re-read prefix at 10%)",
                 "cached_output_x5": "Caching + output at 5x input"}


def savings_check(paths: Paths) -> Path | None:
    bill_f, lead_f = paths.results / "monitor" / "billing.csv", paths.results / "monitor" / "lead_time.csv"
    if not (bill_f.exists() and lead_f.exists()):
        return None
    bill, lead = pd.read_csv(bill_f), pd.read_csv(lead_f)
    models = [m for m in BILLING_NAMES if m in set(bill.billing)] + [m for m in bill.billing.unique()
                                                                     if m not in BILLING_NAMES]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.55})
    y = np.arange(len(models))
    series = [(f"dataset={n}", DATASET_NAMES.get(n, n), SERIES[i]) for i, n in enumerate(LABELED)] \
        + [("all", "All labeled runs", INK)]
    h = 0.8 / len(series)
    for j, (scope, label, color) in enumerate(series):
        d = bill[bill.scope == scope].set_index("billing").savings.reindex(models) * 100
        a1.barh(y + (j - (len(series) - 1) / 2) * h, d.to_numpy(), height=h, color=color, label=label,
                edgecolor=SURFACE, linewidth=1.0)
        for yi, v in zip(y + (j - (len(series) - 1) / 2) * h, d.to_numpy()):
            if np.isfinite(v):
                a1.annotate(f"{v:.1f}", (v, yi), xytext=(3, 0), textcoords="offset points", va="center",
                            fontsize=7.5, color=INK2)
    a1.set_yticks(y, [BILLING_NAMES.get(m, m) for m in models])
    a1.invert_yaxis()
    a1.grid(axis="y", visible=False)
    a1.set_title("Tokens saved at 5% FPR under three billing models (%)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)
    c = lead[(lead.outcome == "caught failure") & lead.scope.str.startswith("dataset=")].set_index("scope")
    names = [n for n in LABELED if f"dataset={n}" in c.index]
    y = np.arange(len(names))
    med = np.array([c.loc[f"dataset={n}", "median_steps_left"] for n in names], dtype=float)
    lo = np.array([c.loc[f"dataset={n}", "p25_steps_left"] for n in names], dtype=float)
    hi = np.array([c.loc[f"dataset={n}", "p75_steps_left"] for n in names], dtype=float)
    a2.barh(y, med, height=0.55, color=[SERIES[LABELED.index(n)] for n in names], edgecolor=SURFACE)
    a2.errorbar(med, y, xerr=[med - lo, hi - med], fmt="none", ecolor=INK2, elinewidth=1.0, capsize=3, zorder=3)
    for yi, n in enumerate(names):
        a2.annotate(f"stopped at step {c.loc[f'dataset={n}', 'median_stop_k']:.0f}, "
                    f"{100 * c.loc[f'dataset={n}', 'median_saved_share']:.0f}% of its tokens saved",
                    (hi[yi], yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK2)
    a2.set_yticks(y, [DATASET_NAMES.get(n, n) for n in names])
    a2.invert_yaxis()
    a2.set_xlim(0, float(np.nanmax(hi)) * 2.1 if len(hi) else 1)
    a2.grid(axis="y", visible=False)
    a2.set_title("Caught failures: steps they would still have run (median, IQR)")
    a2.set_xlabel("Steps between the stop and the run's end")
    return _save(fig, paths.figures / "savings_check.png")


# Pre-flight figures: one identity per information source in both (validated as a set on the light surface).
PREFLIGHT_COLORS = {"issue": SERIES[6], "behavior": SERIES[2], "behavior+issue": SERIES[1]}
PREFLIGHT_NAMES = {"issue": "Issue text only (known before step 1)", "behavior": "Agent behavior so far",
                   "behavior+issue": "Behavior + issue score"}
PREFLIGHT_POLICIES = {"monitor": ("Monitor only: stop during the run", "behavior"),
                      "skip": ("Skip by issue text, before step 1", "issue"),
                      "skip+monitor": ("Skip by issue text, then monitor", "behavior+issue")}


def preflight_auc(paths: Paths) -> Path | None:
    """AUC within each corpus by steps observed: the step-0 issue score, the behavior model, and both."""
    cf, sf = paths.results / "preflight" / "curves.csv", paths.results / "preflight" / "step0_auc.csv"
    if not (cf.exists() and sf.exists()):
        return None
    c, s0 = pd.read_csv(cf), pd.read_csv(sf)
    datasets = [d for d in LABELED if d in set(c.dataset)] + sorted(set(c.dataset) - set(LABELED))
    if not datasets:
        return None
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.6 * len(datasets), 3.6), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], datasets):
        part = c[c.dataset == d]
        part = part[part.n >= 0.02 * part.n.max()]       # late checkpoints few runs reach: fold noise only
        start = s0[(s0.dataset == d) & (s0.feature_set == "step0")]
        for variant in ("issue", "behavior", "behavior+issue"):
            line = part[part.variant == variant].sort_values("k")
            x, y = line.k.to_numpy(dtype=float), line.auc.to_numpy(dtype=float)
            sd = line.auc_sd.fillna(0).to_numpy(dtype=float)
            if variant == "issue" and len(start):          # k = 0: every run, before its first step
                x = np.r_[0.0, x]
                y = np.r_[float(start.auc.iloc[0]), y]
                sd = np.r_[float(np.nan_to_num(start.auc_sd.iloc[0])), sd]
            if len(x):
                _line(ax, x, y, PREFLIGHT_COLORS[variant], PREFLIGHT_NAMES[variant], (y - sd, y + sd))
        ax.axhline(0.5, color=AXIS, linewidth=0.8, zorder=1)
        ax.set_title(DATASET_NAMES.get(d, d))
        ax.set_xlabel("Steps observed (k)")
        ax.set_xlim(-3, None)
    axes[0][0].set_ylabel("Failure-prediction AUC within the corpus")
    axes[0][0].set_ylim(0.45, 0.95)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.text(0.01, -0.1, "Issue line: at k = 0 every run, at k > 0 the runs still going at step k. One model per corpus "
             "(boosted trees on behavior; logistic regression on the issue text), 5 repository-disjoint folds; "
             "band: +-1 sd over folds.\nCheckpoints reached by fewer than 2 % of a corpus's runs are left out "
             "(results/preflight/curves.csv has them).", fontsize=8, color=INK2, ha="left", va="top")
    return _save(fig, paths.figures / "preflight_auc.png")


def preflight_savings(paths: Paths) -> Path | None:
    """Tokens saved at the target false-positive rate: monitor alone, skipping by issue text, and both."""
    f = paths.results / "preflight" / "policy.csv"
    if not f.exists():
        return None
    p = pd.read_csv(f)
    scopes = [("all", "All labeled runs")] + [(f"dataset={d}", DATASET_NAMES.get(d, d)) for d in LABELED
                                              if f"dataset={d}" in set(p.scope)]
    pols = [k for k in PREFLIGHT_POLICIES if k in set(p.policy)]
    if not pols:
        return None
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    y = np.arange(len(scopes))
    h = 0.8 / len(pols)
    for j, pol in enumerate(pols):
        name, identity = PREFLIGHT_POLICIES[pol]
        vals = p[p.policy == pol].set_index("scope").token_savings.reindex([s for s, _ in scopes]).to_numpy() * 100
        yy = y + (j - (len(pols) - 1) / 2) * h
        ax.barh(yy, vals, height=h, color=PREFLIGHT_COLORS[identity], label=name, edgecolor=SURFACE, linewidth=1.0)
        for yi, v in zip(yy, vals):
            if np.isfinite(v):
                ax.annotate(f"{v:.1f}", (v, yi), xytext=(3, 0), textcoords="offset points", va="center",
                            fontsize=7.5, color=INK2)
    ax.set_yticks(y, [label for _, label in scopes])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Tokens saved at a {float(p.target_fpr.iloc[0]):.0%} false-positive rate (%)")
    ax.set_xlabel("A skipped or stopped run that would have resolved counts as a false positive")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8)
    return _save(fig, paths.figures / "preflight_savings.png")


def make_all(paths: Paths) -> list[Path]:
    _style()
    out = [fn(paths) for fn in (predictability_curve, predictability_by_dataset, token_savings, restart, scaling,
                                formats, mast_heatmap, action_mix, outcome_lengths, learning_curve, failure_signals,
                                restart_explained, savings_check, preflight_auc, preflight_savings)]
    return [p for p in out if p is not None]
