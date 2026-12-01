"""Prefix features: what a monitor could know after observing part of a run.

Running statistics are computed once per step with window functions
(partitionBy run_id, orderBy step_idx); the features of a prefix of length c are
simply the running statistics of step c-1. Prefixes are cut two ways:

    frac  c = ceil(p * n_steps), p in features.frac_cuts   (analysis lens: needs n_steps)
    k     c = k for runs still running after k steps        (deployable: online monitor)

Leakage note: at frac cuts every absolute count reveals n_steps (c is
proportional to it), and unresolved runs are much longer. Feature set
`behavior_rates` keeps only length-invariant rates for that reason; `steps`
is the step-count baseline; `behavior` adds counts (fine at k cuts, where c is
the same for every run).
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

INDICATORS = ["edit", "create", "view", "search", "test", "run", "submit", "think", "git", "install", "cleanup",
              "other", "noaction", "err", "traceback", "edit_fail", "fmt_err", "timeout", "trunc", "empty", "exit_nz",
              "test_fail", "test_pass"]
DERIVED = ["near_dup", "repeat", "first_cmd", "consec_repeat", "repeat_fail", "edit_then_test",
           "fix_after_fail", "new_file"]

RATE_FEATURES = (
    [f"rate_{x}" for x in INDICATORS + ["near_dup", "repeat", "consec_repeat", "repeat_fail", "edit_then_test",
                                         "fix_after_fail"]]
    + ["distinct_cmd_ratio", "err_last5", "test_fail_last5", "repeat_last5", "noaction_last5", "since_edit_frac",
       "since_test_frac", "has_tested", "last_test_failed", "obs_mean_chars", "thought_mean_chars",
       "action_mean_chars", "ctx_slope_last5"]
)
COUNT_FEATURES = ["n_seen", "cnt_err", "cnt_test_fail", "cnt_test_pass", "cnt_edit", "cnt_repeat_fail",
                  "cnt_edit_fail", "cnt_fmt_err", "cnt_near_dup", "cnt_files_edited", "max_streak", "ctx_tokens",
                  "log_ctx_tokens", "cost_tokens", "obs_max_chars"]
FEATURE_SETS = {
    "steps": ["n_seen"],                               # step-count baseline
    "behavior_rates": RATE_FEATURES,                   # length-invariant
    "behavior": RATE_FEATURES + COUNT_FEATURES,
}
ALL_FEATURES = RATE_FEATURES + COUNT_FEATURES
RUN_ATTRS = ["dataset", "framework", "model", "repo", "instance_id", "label_kind", "fail", "n_steps"]


def _indicators(at: Column) -> dict[str, Column]:
    code = F.col("exit_code")
    return {
        "edit": at == "edit", "create": at == "create", "view": at == "view", "search": at == "search",
        "test": at == "test", "run": at == "run", "submit": at == "submit", "think": at == "think",
        "git": at == "git", "install": at == "install", "cleanup": at == "cleanup", "other": at == "other",
        "noaction": at == "none",
        "err": F.col("is_error"), "traceback": F.col("has_traceback"), "edit_fail": F.col("edit_failed"),
        "fmt_err": F.col("format_error"), "timeout": F.col("is_timeout"), "trunc": F.col("obs_truncated"),
        "empty": F.col("obs_empty"), "exit_nz": code.isNotNull() & (code != 0),
        "test_fail": F.col("test_failed"), "test_pass": F.col("test_passed"),
    }


def step_running_features(steps: DataFrame, cfg: dict, near_dup: bool = False) -> DataFrame:
    """One row per step with every running statistic needed for any prefix ending there.

    Exactly one shuffle: the steps are hash-partitioned by run_id once, and every
    window below is partitioned by run_id (plus more keys), which that partitioning
    already satisfies. Text columns are reduced to 64-bit hashes (and the MinHash
    signature, when near_dup=True) before the shuffle to keep it narrow.
    """
    W = int(cfg["features"]["recent_window"])
    cpt = float(cfg["tokens"]["chars_per_token"])

    s = steps.select("run_id", "step_idx", "n_steps", "action_type", "cmd", "edit_path", "exit_code", "is_error",
                     "has_traceback", "edit_failed", "format_error", "is_timeout", "obs_truncated", "obs_empty",
                     "test_failed", "test_passed", "action_chars", "thought_chars", "obs_chars", "ctx_chars",
                     "cum_cost_chars")
    if near_dup:
        from .minhash import minhash_signature

        s = minhash_signature(s, cfg, "cmd")
    s = (s.withColumn("cmd_k", F.xxhash64(F.coalesce(F.col("cmd"),
                                                     F.concat(F.lit("<"), F.col("action_type"), F.lit(">")))))
          .withColumn("edit_k", F.when(F.col("edit_path").isNotNull(), F.xxhash64("edit_path")))
          .drop("cmd", "edit_path")
          .repartition("run_id"))
    s = s.select("*", *[F.coalesce(e.cast("int"), F.lit(0)).alias("i_" + k)
                        for k, e in _indicators(F.col("action_type")).items()])
    if near_dup:
        from .minhash import add_near_dup

        s = (add_near_dup(s, cfg)
             .withColumn("i_near_dup", F.coalesce(F.col("near_dup").cast("int"), F.lit(0)))
             .drop("sig", "near_dup", "near_dup_sim"))
    else:
        s = s.withColumn("i_near_dup", F.lit(0))

    w = Window.partitionBy("run_id").orderBy("step_idx")
    w_cmd = Window.partitionBy("run_id", "cmd_k").orderBy("step_idx")
    s = s.select("*", F.row_number().over(w_cmd).alias("occ"),
                 F.lag("i_err").over(w_cmd).alias("prev_same_err"),
                 F.lag("cmd_k").over(w).alias("prev_cmd"),
                 F.lag("action_type").over(w).alias("prev_type"),
                 F.lag("i_test_fail").over(w).alias("prev_test_fail"))
    s = s.select(
        "*",
        (F.col("occ") > 1).cast("int").alias("i_repeat"),
        (F.col("occ") == 1).cast("int").alias("i_first_cmd"),
        F.coalesce((F.col("cmd_k") == F.col("prev_cmd")).cast("int"), F.lit(0)).alias("i_consec_repeat"),
        F.coalesce(((F.col("i_err") == 1) & (F.col("prev_same_err") == 1)).cast("int"), F.lit(0)).alias("i_repeat_fail"),
        F.coalesce(((F.col("i_test") == 1) & (F.col("prev_type") == "edit")).cast("int"), F.lit(0)).alias("i_edit_then_test"),
        F.coalesce(((F.col("i_edit") == 1) & (F.col("prev_test_fail") == 1)).cast("int"), F.lit(0)).alias("i_fix_after_fail"),
        (F.col("step_idx") - F.col("occ")).alias("island"),   # constant along a streak of identical commands
    )
    w_file = Window.partitionBy("run_id", "edit_k").orderBy("step_idx")
    s = s.select("*",
                 F.row_number().over(Window.partitionBy("run_id", "cmd_k", "island").orderBy("step_idx")).alias("streak"),
                 F.when(F.col("edit_k").isNotNull() & ((F.col("i_edit") + F.col("i_create")) > 0),
                        (F.row_number().over(w_file) == 1).cast("int")).otherwise(F.lit(0)).alias("i_new_file"))

    wc = w.rowsBetween(Window.unboundedPreceding, Window.currentRow)
    wr = w.rowsBetween(-(W - 1), Window.currentRow)
    cums = [F.sum("i_" + x).over(wc).alias("c_" + x) for x in INDICATORS + DERIVED]
    s = s.select(
        "run_id", "step_idx", "n_steps", "ctx_chars", "cum_cost_chars", *cums,
        F.max("streak").over(wc).alias("max_streak"),
        *[F.avg("i_" + x).over(wr).alias(f"r_{x}") for x in ("err", "test_fail", "repeat", "noaction")],
        F.max(F.when(F.col("i_edit") == 1, F.col("step_idx"))).over(wc).alias("last_edit_step"),
        F.max(F.when(F.col("i_test") == 1, F.col("step_idx"))).over(wc).alias("last_test_step"),
        F.last(F.when(F.col("i_test") == 1, F.col("i_test_fail")), ignorenulls=True).over(wc).alias("last_test_fail"),
        F.sum("obs_chars").over(wc).alias("obs_sum"),
        F.max("obs_chars").over(wc).alias("obs_max"),
        F.sum(F.coalesce(F.col("thought_chars"), F.lit(0))).over(wc).alias("thought_sum"),
        F.sum("action_chars").over(wc).alias("action_sum"),
        F.lag("ctx_chars", W).over(w).alias("ctx_lag"),
    )

    n = (F.col("step_idx") + 1).cast("double")
    ctx_tokens = F.col("ctx_chars") / F.lit(cpt)
    feats = {
        "n_seen": n,
        **{f"rate_{x}": F.col("c_" + x) / n for x in INDICATORS + ["near_dup", "repeat", "consec_repeat",
                                                                  "repeat_fail", "edit_then_test", "fix_after_fail"]},
        "distinct_cmd_ratio": F.col("c_first_cmd") / n,
        "err_last5": F.col("r_err"), "test_fail_last5": F.col("r_test_fail"),
        "repeat_last5": F.col("r_repeat"), "noaction_last5": F.col("r_noaction"),
        "since_edit_frac": (F.col("step_idx") - F.coalesce(F.col("last_edit_step"), F.lit(-1))) / n,
        "since_test_frac": (F.col("step_idx") - F.coalesce(F.col("last_test_step"), F.lit(-1))) / n,
        "has_tested": (F.col("c_test") > 0).cast("double"),
        "last_test_failed": F.coalesce(F.col("last_test_fail"), F.lit(0)).cast("double"),
        "obs_mean_chars": F.col("obs_sum") / n,
        "thought_mean_chars": F.col("thought_sum") / n,
        "action_mean_chars": F.col("action_sum") / n,
        "ctx_slope_last5": (F.col("ctx_chars") - F.coalesce(F.col("ctx_lag"), F.lit(0)))
        / F.least(n, F.lit(float(W))) / F.lit(cpt),
        "cnt_err": F.col("c_err"), "cnt_test_fail": F.col("c_test_fail"), "cnt_test_pass": F.col("c_test_pass"),
        "cnt_edit": F.col("c_edit"), "cnt_repeat_fail": F.col("c_repeat_fail"), "cnt_edit_fail": F.col("c_edit_fail"),
        "cnt_fmt_err": F.col("c_fmt_err"), "cnt_near_dup": F.col("c_near_dup"), "cnt_files_edited": F.col("c_new_file"),
        "max_streak": F.col("max_streak"),
        "ctx_tokens": ctx_tokens,
        "log_ctx_tokens": F.log1p(ctx_tokens),
        "cost_tokens": F.col("cum_cost_chars") / F.lit(cpt),
        "obs_max_chars": F.col("obs_max"),
    }
    return s.select("run_id", "step_idx", "n_steps", *[c.cast("double").alias(k) for k, c in feats.items()])


def extract_cuts(step_feats: DataFrame, cfg: dict) -> DataFrame:
    """Rows of step_feats at every requested prefix length, tagged with cut_type / cut_value.

    Every row already knows its run's length (n_steps), so each step decides on its own
    which cuts end at it: a filter plus explode, with no join and no shuffle.
    """
    fcfg = cfg["features"]
    ks = sorted(set(int(k) for k in fcfg["step_cuts"]) | set(int(k) for k in fcfg["monitor_checkpoints"]))
    fracs = sorted(float(p) for p in fcfg["frac_cuts"])
    idx, n = F.col("step_idx"), F.col("n_steps")
    c = idx + 1                                                    # prefix length ending at this step

    def cut(kind: str, value) -> object:
        return F.struct(F.lit(kind).alias("cut_type"), value.cast("double").alias("cut_value"))

    # k: the run is still going after k steps (an online monitor looks at it there).
    k_cut = F.filter(F.array(cut("k", c)), lambda _: c.isin(ks) & (n > c))
    # frac: c = ceil(p * n); 1e-9 guards against 0.3 * 10 = 3.0000000000000004 -> ceil 4.
    hit = F.filter(F.array(*[F.lit(p) for p in fracs]),
                   lambda p: F.greatest(F.lit(1), F.ceil(p * n - F.lit(1e-9)).cast("int")) == c)
    f_cut = F.transform(hit, lambda p: cut("frac", p))
    return (step_feats.select("*", F.explode(F.concat(k_cut, f_cut)).alias("__cut"))
            .select(*step_feats.columns, "__cut.cut_type", "__cut.cut_value"))


def build_features(steps: DataFrame, runs: DataFrame, cfg: dict, near_dup: bool = False) -> DataFrame:
    cuts = extract_cuts(step_running_features(steps, cfg, near_dup), cfg)
    attrs = runs.select("run_id", *[c for c in RUN_ATTRS if c != "n_steps"])
    # One row per run (~100 MB for the full corpus): broadcast instead of shuffling the cuts.
    return cuts.join(F.broadcast(attrs), "run_id", "inner")
