"""Per-format adapters: raw Hugging Face shard -> unified compact runs."""

from __future__ import annotations

from pyspark.sql import DataFrame

from .base import AdapterContext
from .minisweagent import compact_minisweagent
from .openhands import compact_openhands
from .sweagent import compact_nebius, compact_smith

ADAPTERS = {
    "sweagent_nebius": compact_nebius,
    "sweagent_smith": compact_smith,
    "openhands": compact_openhands,
    "minisweagent": compact_minisweagent,
}


def to_compact(raw: DataFrame, ctx: AdapterContext) -> DataFrame:
    try:
        fn = ADAPTERS[ctx.entry.adapter]
    except KeyError:
        raise ValueError(f"No adapter named {ctx.entry.adapter!r}; known: {sorted(ADAPTERS)}") from None
    return fn(raw, ctx)


__all__ = ["ADAPTERS", "AdapterContext", "to_compact"]
