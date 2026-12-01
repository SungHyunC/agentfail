"""Building blocks shared by the per-format adapters (stage 1: raw shard -> compact runs).

Each adapter maps one raw Hugging Face shard to the unified compact-run schema
(agentfail.schema.COMPACT_RUN_COLUMNS): one row per trajectory with a normalized,
truncated `messages` array. Everything runs as Spark SQL higher-order functions
(transform / aggregate) on the nested arrays, so no Python code runs per message.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from ..registry import DatasetEntry

def NULL_STR() -> Column:  # noqa: N802 - reads like a constant at call sites
    return F.lit(None).cast("string")


def NULL_INT() -> Column:  # noqa: N802
    return F.lit(None).cast("int")

# A fenced block: ```lang\n ... ``` (language tag optional).
FENCE_RE = r"```[A-Za-z0-9_+-]*[ \t]*\r?\n?([\s\S]*?)```"

# SWE-agent's own commands; anything else in a ticks block is a shell command.
SWEAGENT_COMMANDS = (
    "open", "goto", "scroll_up", "scroll_down", "create", "edit", "insert", "find_file",
    "search_dir", "search_file", "submit", "str_replace_editor", "filemap", "exit_forfeit",
)

ACTION_FORMATS = {"sweagent_nebius": "ticks", "openhands": "tool", "minisweagent": "bash_block"}


@dataclass(frozen=True)
class AdapterContext:
    entry: DatasetEntry
    shard_name: str            # raw file name, e.g. train-00000-of-00012.parquet
    head: int = 512
    tail: int = 512
    action_chars: int = 1024

    @classmethod
    def from_config(cls, entry: DatasetEntry, shard_name: str, cfg: dict) -> "AdapterContext":
        ing = cfg["ingest"]
        return cls(entry, PurePosixPath(shard_name).name, int(ing["text_head_chars"]),
                   int(ing["text_tail_chars"]), int(ing["action_chars"]))

    @property
    def shard_stem(self) -> str:
        return PurePosixPath(self.shard_name).stem

    @property
    def action_format(self) -> str:
        if self.entry.adapter == "sweagent_smith":
            # SWE-smith publishes each action format as its own split: tool-*, xml-*, ticks-*.
            for fmt in ("tool", "xml", "ticks"):
                if self.shard_name.startswith(fmt + "-"):
                    return fmt
            return "ticks"
        return ACTION_FORMATS.get(self.entry.adapter, "unknown")


def strip(c: Column) -> Column:
    """Trims all whitespace (Spark's trim() only removes spaces)."""
    return F.regexp_replace(c, r"^\s+|\s+$", "")


def norm_role(role: Column) -> Column:
    r = F.lower(F.coalesce(role, F.lit("")))
    return (F.when(r.isin("assistant", "ai", "model", "agent", "gpt"), F.lit("assistant"))
             .when(r.isin("tool", "function", "observation", "ipython", "environment"), F.lit("tool"))
             .when(r == "system", F.lit("system"))
             .otherwise(F.lit("user")))


def last_fenced_block(text: Column) -> Column:
    """Body of the last ``` block - the action in ticks-style formats."""
    blocks = F.regexp_extract_all(text, F.lit(FENCE_RE), 1)
    return F.when(F.size(blocks) > 0, strip(F.element_at(blocks, -1)))


def first_token(c: Column) -> Column:
    return F.lower(F.regexp_extract(c, r"^\s*(\S+)", 1))


def sweagent_tool(action: Column) -> Column:
    tok = first_token(action)
    return (F.when(action.isNull() | (strip(action) == ""), NULL_STR())
             .when(tok.isin(*SWEAGENT_COMMANDS), tok)
             .otherwise(F.lit("bash")))


def first_tool_call(tool_calls: Column) -> Column:
    return F.when(F.size(tool_calls) > 0, tool_calls.getItem(0))


def tool_args_len(tool_calls: Column) -> Column:
    """Total characters of all tool-call arguments in one message."""
    lens = F.transform(tool_calls, lambda x: F.coalesce(F.length(x["function"]["arguments"]), F.lit(0)))
    return F.coalesce(F.aggregate(lens, F.lit(0), lambda acc, x: acc + x), F.lit(0))


def message(ctx: AdapterContext, idx: Column, role: Column, text: Column, *, text_len: Column | None = None,
            tool: Column | None = None, action: Column | None = None,
            thought_len: Column | None = None) -> Column:
    """One normalized message struct (field order = schema.COMPACT_MESSAGE_FIELDS)."""
    h, t = ctx.head, ctx.tail
    text = F.coalesce(text, F.lit(""))
    n = F.length(text)
    tail = (F.when(n > h + t, text.substr(n - t + 1, F.lit(t)))
             .when(n > h, text.substr(F.lit(h + 1), n - h)))
    if action is not None:
        act = strip(action).substr(F.lit(1), F.lit(ctx.action_chars))
        act = F.when(act != "", act)
    else:
        act = NULL_STR()
    return F.struct(
        idx.cast("int").alias("idx"),
        role.alias("role"),
        (text_len if text_len is not None else n).cast("int").alias("text_len"),
        text.substr(F.lit(1), F.lit(h)).alias("text_head"),
        tail.alias("text_tail"),
        (tool if tool is not None else NULL_STR()).alias("tool"),
        act.alias("action"),
        (thought_len if thought_len is not None else NULL_INT()).cast("int").alias("thought_len"),
    )


def derive_repo(instance_id: Column) -> Column:
    """owner/repo from common instance-id conventions.

    SWE-smith  owner__repo.<8-hex commit>.<bug type>__<hash>
    R2E-style  owner__repo-<7..40 hex commit>
    SWE-bench  owner__repo-<issue number>
    """
    def owner_repo(pattern: str) -> Column:
        owner = F.regexp_extract(instance_id, pattern, 1)
        repo = F.regexp_extract(instance_id, pattern, 2)
        return F.when(owner != "", F.concat(owner, F.lit("/"), repo))

    return F.coalesce(
        owner_repo(r"^([^/]+?)__([^.]+)\.[0-9a-f]{8}\."),
        owner_repo(r"^([^/]+?)__(.+)-[0-9a-f]{7,40}$"),
        owner_repo(r"^([^/]+?)__(.+)-\d+$"),
        instance_id,
    )


def run_frame(df: DataFrame, ctx: AdapterContext, messages: Column, *, instance: Column,
              model: Column | None = None, repo: Column | None = None, resolved: Column | None = None,
              exit_status: Column | None = None, source_id: Column | None = None,
              patch: Column | None = None) -> DataFrame:
    """Assembles the compact-run columns around an adapter's `messages` expression."""
    e = ctx.entry
    row = F.col("_metadata.row_index")  # Parquet row index inside the shard (Spark >= 3.5)
    iid = instance.cast("string")
    return df.select(
        F.concat_ws(":", F.lit(e.name), F.lit(ctx.shard_stem), row.cast("string")).alias("run_id"),
        F.lit(e.name).alias("dataset"),
        F.lit(e.framework).alias("framework"),
        F.lit(ctx.action_format).alias("action_format"),
        F.coalesce(model.cast("string") if model is not None else NULL_STR(), F.lit(e.model or "unknown")).alias("model"),
        iid.alias("instance_id"),
        F.coalesce(repo.cast("string") if repo is not None else NULL_STR(), derive_repo(iid)).alias("repo"),
        (resolved if resolved is not None else F.lit(None)).cast("boolean").alias("resolved"),
        F.lit(e.label).alias("label_kind"),
        (exit_status if exit_status is not None else NULL_STR()).cast("string").alias("exit_status"),
        (source_id if source_id is not None else NULL_STR()).cast("string").alias("source_id"),
        F.lit(ctx.shard_name).alias("source_file"),
        row.cast("long").alias("source_row"),
        (F.length(patch) if patch is not None else NULL_INT()).cast("int").alias("patch_chars"),
        messages.alias("messages"),
    ).withColumn("n_messages", F.coalesce(F.size("messages"), F.lit(0)))


def success_label(ctx: AdapterContext) -> Column | None:
    """Success-only corpora: every published trajectory is a success."""
    return F.lit(True) if ctx.entry.label == "success_only" else None
