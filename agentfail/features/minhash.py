"""Near-duplicate actions within a run, with MinHash LSH from Spark ML.

Each action's normalized command is shingled into its whitespace tokens (or
character n-grams, `features.minhash.shingle: char`), hashed with HashingTF and
signed by MinHashLSH (num_hash_tables min-hashes). Tokens, not characters: with
character n-grams `view /testbed/pkg/a.py` and `view /testbed/pkg/b.py` share
most shingles through the common path prefix and count as near-duplicates,
while as token sets they share half (Jaccard 0.5 < 0.7). The
signature is cut into bands of `band_rows` hashes (AND within a band, OR across
bands). Instead of a global self-join, candidates are found with one window per
band over (run, band value): an action is a candidate duplicate of the most
recent earlier action in the same run that shares that band. A candidate is
confirmed when the fraction of equal min-hashes (an estimate of Jaccard
similarity) reaches the threshold.

Both halves are shuffle-free on their own: the signature is computed row by
row, and every window is partitioned by run plus a band key, which a DataFrame
already hash-partitioned by run satisfies. The cost is linear in steps.
"""

from __future__ import annotations

from pyspark.ml.feature import HashingTF, MinHashLSH, NGram
from pyspark.ml.functions import vector_to_array
from pyspark.ml.linalg import Vectors
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

_TMP = "__mh_"


def _settings(cfg: dict) -> tuple[dict, int, int]:
    mh = cfg["features"]["minhash"]
    n_tables, rows = int(mh["num_hash_tables"]), int(mh["band_rows"])
    if n_tables % rows:
        raise ValueError("num_hash_tables must be a multiple of band_rows")
    return mh, n_tables, rows


def minhash_signature(df: DataFrame, cfg: dict, text_col: str = "cmd", out_col: str = "sig") -> DataFrame:
    """Adds `out_col`: num_hash_tables min-hashes (array<long>) of the text's character
    n-grams, or null when the text is shorter than features.minhash.min_chars.

    Row-wise only (no shuffle). The LSH model is fitted on a one-row placeholder: its
    random hash coefficients depend only on the seed and the number of tables, and
    fitting on the real data would launch a job to read its first row.
    """
    mh, n_tables, _ = _settings(cfg)
    # Numbers (line numbers, counters) are normalized so `edit 41:43` ~ `edit 45:47`.
    text = F.trim(F.lower(F.regexp_replace(F.col(text_col), r"\d+", "0")))
    ok = F.coalesce(F.length(text) >= int(mh["min_chars"]), F.lit(False))
    # MinHash needs a non-empty set: rows without usable text get a placeholder and a null signature.
    safe = F.when(ok, text).otherwise(F.lit("~~~~~~~~"))
    if mh.get("shingle", "token") == "char":
        out = df.withColumn(_TMP + "ok", ok).withColumn(_TMP + "chars", F.split(safe, ""))
        out = NGram(n=int(mh["char_ngram"]), inputCol=_TMP + "chars", outputCol=_TMP + "grams").transform(out)
    else:
        out = df.withColumn(_TMP + "ok", ok).withColumn(_TMP + "grams", F.split(safe, r"\s+"))
    out = HashingTF(numFeatures=int(mh["num_features"]), binary=True, inputCol=_TMP + "grams",
                    outputCol=_TMP + "vec").transform(out)
    placeholder = df.sparkSession.createDataFrame([(Vectors.sparse(int(mh["num_features"]), [0], [1.0]),)],
                                                  [_TMP + "vec"])
    lsh = MinHashLSH(inputCol=_TMP + "vec", outputCol=_TMP + "hashes", numHashTables=n_tables,
                     seed=int(cfg["model"]["seed"])).fit(placeholder)
    out = lsh.transform(out)
    sig = F.array(*[vector_to_array(F.col(_TMP + "hashes")[j])[0].cast("long") for j in range(n_tables)])
    return (out.withColumn(out_col, F.when(F.col(_TMP + "ok"), sig))
               .drop(*[c for c in out.columns if c.startswith(_TMP)]))


def add_near_dup(df: DataFrame, cfg: dict, sig_col: str = "sig", run_col: str = "run_id",
                 order_col: str = "step_idx") -> DataFrame:
    """Adds near_dup_sim (estimated Jaccard similarity with the most recent earlier row of
    the same run that shares an LSH band; null without a candidate) and near_dup
    (near_dup_sim >= features.minhash.jaccard_threshold)."""
    mh, n_tables, rows = _settings(cfg)
    sig = F.col(sig_col)
    sims = []
    for b in range(n_tables // rows):
        key = _TMP + f"band{b}"
        df = df.withColumn(key, F.when(sig.isNotNull(), F.xxhash64(*[sig[b * rows + r] for r in range(rows)])))
        prev = F.lag(sig_col).over(Window.partitionBy(run_col, key).orderBy(order_col))
        equal = F.aggregate(F.zip_with(sig, prev, lambda a, c: (a == c).cast("int")), F.lit(0), lambda acc, x: acc + x)
        sim = _TMP + f"sim{b}"
        df = df.withColumn(sim, F.when(sig.isNotNull() & prev.isNotNull(), equal / F.lit(float(n_tables))))
        sims.append(sim)
    best = F.greatest(*[F.col(c) for c in sims]) if len(sims) > 1 else F.col(sims[0])
    return (df.withColumn("near_dup_sim", best)
              .withColumn("near_dup", F.col("near_dup_sim") >= F.lit(float(mh["jaccard_threshold"])))
              .drop(*sims, *[_TMP + f"band{b}" for b in range(n_tables // rows)]))


def near_duplicate_steps(steps: DataFrame, cfg: dict, text_col: str = "cmd") -> DataFrame:
    """Returns (run_id, step_idx, near_dup_sim, near_dup) for steps with a candidate match."""
    s = minhash_signature(steps.select("run_id", "step_idx", F.col(text_col).alias(_TMP + "text")), cfg,
                          _TMP + "text").drop(_TMP + "text")
    s = add_near_dup(s.repartition("run_id"), cfg)
    return s.filter(F.col("near_dup_sim").isNotNull()).select("run_id", "step_idx", "near_dup_sim", "near_dup")
