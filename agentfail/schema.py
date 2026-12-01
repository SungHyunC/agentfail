"""The unified schemas shared by all frameworks (documented in docs/schema.md)."""

from __future__ import annotations

# Stage 1 output: one row per trajectory, messages normalized and truncated.
COMPACT_MESSAGE_FIELDS = [
    ("idx", "int", "position in the original conversation (0-based)"),
    ("role", "string", "system | user | assistant | tool"),
    ("text_len", "int", "full length in characters before truncation (assistant: text + tool-call arguments)"),
    ("text_head", "string", "first ingest.text_head_chars characters"),
    ("text_tail", "string", "last ingest.text_tail_chars characters (null when the text fits in the head)"),
    ("tool", "string", "assistant only: tool or command name (execute_bash, str_replace_editor, edit, bash, ...)"),
    ("action", "string", "assistant only: the command or tool arguments, truncated to ingest.action_chars"),
    ("thought_len", "int", "assistant only: characters of reasoning text outside the action"),
]

COMPACT_RUN_COLUMNS = [
    ("run_id", "string", "<dataset>:<shard stem>:<row index in shard> - stable for a pinned revision"),
    ("dataset", "string", "registry name, e.g. nebius_sweagent"),
    ("framework", "string", "swe-agent | openhands | mini-swe-agent"),
    ("action_format", "string", "ticks | xml | tool | bash_block"),
    ("model", "string", "generating model (constant per dataset when not published per row)"),
    ("instance_id", "string", "task / issue identifier"),
    ("repo", "string", "owner/repo (from the data, else parsed from instance_id)"),
    ("resolved", "boolean", "outcome; null when unpublished; true for success-only corpora"),
    ("label_kind", "string", "labeled | success_only | unlabeled"),
    ("exit_status", "string", "framework exit status (outcome metadata - never a feature)"),
    ("source_id", "string", "trajectory id published by the dataset, if any"),
    ("source_file", "string", "raw shard file name"),
    ("source_row", "long", "row index inside the raw shard"),
    ("patch_chars", "int", "length of the final patch (outcome metadata - never a feature)"),
    ("messages", "array<struct>", "normalized messages, see COMPACT_MESSAGE_FIELDS"),
    ("n_messages", "int", "number of messages"),
]

# Stage 2 output: one row per agent action (assistant message + its observation).
STEP_COLUMNS = [
    ("run_id", "string", "foreign key to runs"),
    ("framework", "string", ""),
    ("model", "string", ""),
    ("step_idx", "int", "0-based index of the action within the run"),
    ("n_steps", "int", "number of actions in the run"),
    ("tool", "string", "raw tool / command name"),
    ("action_type", "string", "edit | create | view | search | test | run | git | install | think | submit | other | none"),
    ("cmd", "string", "normalized command (whitespace-collapsed, leading `cd dir &&` dropped, <=256 chars)"),
    ("cmd_head", "string", "program name, e.g. python, grep, pytest"),
    ("edit_path", "string", "file touched by an edit/create, when recognizable"),
    ("action_chars", "int", "assistant output size (text + arguments)"),
    ("thought_chars", "int", "reasoning text size"),
    ("in_chars", "long", "conversation size before this action (proxy for input tokens)"),
    ("obs_chars", "long", "size of the observation(s) that answered this action"),
    ("n_obs_msgs", "int", "messages between this action and the next"),
    ("exit_code", "int", "parsed exit code (OpenHands, mini-swe-agent); null when not reported"),
    ("is_error", "boolean", "non-zero exit, traceback, error line, or failed edit"),
    ("has_traceback", "boolean", ""),
    ("edit_failed", "boolean", "editor refused the edit (no match, syntax error introduced, bad path)"),
    ("format_error", "boolean", "framework complained about the agent's output format / no tool call"),
    ("is_timeout", "boolean", ""),
    ("obs_truncated", "boolean", "framework truncated a too-long output"),
    ("obs_empty", "boolean", ""),
    ("is_test", "boolean", "the action runs tests"),
    ("tests_failed", "int", "failed tests reported (pytest/unittest summary)"),
    ("tests_passed", "int", ""),
    ("test_failed", "boolean", "test action whose outcome is a failure"),
    ("test_passed", "boolean", ""),
    ("cost_chars", "long", "in_chars + action_chars: characters billed for this LLM call"),
    ("cum_cost_chars", "long", "running total of cost_chars up to and including this step"),
    ("ctx_chars", "long", "conversation size after this step's observation"),
    ("dataset", "string", "partition column"),
    ("model_key", "string", "partition column: filesystem-safe model name"),
]

RUN_COLUMNS_EXTRA = [
    ("n_steps", "int", ""),
    ("prompt_chars", "long", "system prompt + task statement"),
    ("total_cost_chars", "long", "sum of cost_chars over the run"),
    ("total_tokens_est", "double", "total_cost_chars / tokens.chars_per_token"),
    ("fail", "int", "1 = unresolved, 0 = resolved, null = unknown (the prediction target)"),
    ("model_key", "string", ""),
]


def column_names(spec: list[tuple[str, str, str]]) -> list[str]:
    return [name for name, _, _ in spec]


def check_columns(df, spec: list[tuple[str, str, str]], what: str) -> None:
    missing = [c for c in column_names(spec) if c not in df.columns]
    if missing:
        raise ValueError(f"{what}: missing columns {missing}")
