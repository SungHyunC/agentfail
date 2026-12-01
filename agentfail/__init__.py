"""agentfail: when does coding-agent failure become predictable?

A PySpark pipeline over ~640K public coding-agent trajectories:

    ingest   -> streaming download, per-format adapters, compact nested Parquet
    etl      -> step-level table (explode, parse tool calls / commands / exit codes)
    features -> prefix features with window functions, MinHash near-duplicate actions
    models   -> predictability curves (LR / GBT per prefix), cross-framework transfer
    monitor  -> token savings at a fixed false-positive rate
    policy   -> budget-matched restart-policy replay with bootstrap CIs
    perf     -> strong / weak scaling, Amdahl fit, partition tuning, JSON vs Parquet
"""

__version__ = "0.1.0"
