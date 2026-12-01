# Unified step-level schema

Three agent frameworks and six action formats are mapped to one schema in two
stages. The authoritative definitions live in `agentfail/schema.py`.

## Stage 1 - compact runs (`data/compact/<dataset>/<shard>/`)

One row per trajectory. Written by the ingestion adapters, one folder per raw shard.

| column | type | meaning |
|---|---|---|
| run_id | string | `<dataset>:<shard stem>:<row index in shard>` - stable for a pinned revision |
| dataset | string | registry name (`configs/datasets.yaml`) |
| framework | string | `swe-agent` / `openhands` / `mini-swe-agent` |
| action_format | string | `ticks` / `xml` / `tool` / `bash_block` |
| model | string | generating model (dataset constant when not published per row) |
| instance_id | string | task / issue id |
| repo | string | `owner/repo` (from the data, else parsed from `instance_id`) |
| resolved | boolean | outcome; null if unpublished; true for success-only corpora |
| label_kind | string | `labeled` / `success_only` / `unlabeled` |
| exit_status | string | framework exit status - outcome metadata, never a feature |
| source_id | string | trajectory id published by the dataset |
| source_file, source_row | string, long | provenance in the raw shard |
| patch_chars | int | final patch length - outcome metadata, never a feature |
| messages | array&lt;struct&gt; | normalized messages (below) |
| n_messages | int | |

`messages` element:

| field | type | meaning |
|---|---|---|
| idx | int | position in the conversation |
| role | string | `system` / `user` / `assistant` / `tool` |
| text_len | int | full length before truncation (assistant: text + tool-call arguments) |
| text_head | string | first 512 characters |
| text_tail | string | last 512 characters (null when the text fits in the head) |
| tool | string | assistant: tool or command name (`execute_bash`, `str_replace_editor`, `edit`, `bash`, ...) |
| action | string | assistant: command / arguments, at most 1,024 characters |
| thought_len | int | assistant: reasoning characters outside the action |

How each format is read:

| dataset | where the action is | observations |
|---|---|---|
| nebius SWE-agent | last ``` block of each `ai` message | `user` messages, no exit codes |
| SWE-smith `tool` | `action` field / `tool_calls[0]` | `tool` messages (text-block lists) |
| SWE-smith `xml` | `<function=NAME><parameter=K>V</parameter>` | `user` messages |
| SWE-smith `ticks` | last ``` block | `user` messages |
| OpenHands (3 corpora) | `tool_calls[0]` (`execute_bash` command, editor arguments, ...) | `tool` messages, `[The command completed with exit code N.]` |
| mini-swe-agent | last ```bash block | `user` messages, `<returncode>N</returncode>` |

## Stage 2 - steps (`data/steps/dataset=*/model_key=*/`)

One row per LLM call: an assistant message plus every non-assistant message up
to the next assistant message (its observation). Messages before the first
assistant message are the prompt.

| column | type | meaning |
|---|---|---|
| run_id | string | |
| framework, model | string | |
| step_idx | int | 0-based |
| n_steps | int | actions in the run |
| tool | string | raw tool / command name |
| action_type | string | `edit` `create` `view` `search` `test` `run` `git` `install` `cleanup` (`rm`) `think` (incl. OpenHands `task_tracker`) `submit` `other` `none`; leading `VAR=x`, `sudo`, `env`, `timeout N` are ignored |
| cmd | string | normalized command: whitespace collapsed, leading `cd dir &&` removed, <= 256 chars |
| cmd_head | string | program name |
| edit_path | string | file touched by an edit/create, if recognizable |
| action_chars, thought_chars | int | output size, reasoning size |
| in_chars | long | conversation size before the call (proxy for input tokens) |
| obs_chars | long | observation size |
| n_obs_msgs | int | |
| exit_code | int | parsed exit code (OpenHands, mini-swe-agent), else null |
| is_error | boolean | non-zero exit, traceback, error line, shell error or failed edit |
| has_traceback, edit_failed, format_error, is_timeout, obs_truncated, obs_empty | boolean | observation flags |
| is_test, test_failed, test_passed | boolean | test actions and their outcome |
| tests_failed, tests_passed | int | counts from pytest / unittest summaries |
| cost_chars | long | `in_chars + action_chars`: characters billed for the call |
| cum_cost_chars | long | running total of `cost_chars` |
| ctx_chars | long | conversation size after the observation |
| dataset, model_key | string | partition columns |

## Stage 2 - runs (`data/runs/dataset=*/`)

The compact-run columns without `messages`, plus `n_steps`, `prompt_chars`,
`total_cost_chars`, `total_tokens_est` (= chars / 4), `fail` (1 unresolved, 0
resolved, null unknown) and `model_key`.

## Stage 3 - prefix features (`data/features/dataset=*/cut_type=*/`)

One row per (run, cut): `cut_type` is `frac` (fraction of the run) or `k`
(first k steps, only for runs still running after k), `cut_value` the fraction
or k. Feature groups are listed in `agentfail/features/prefix.py`
(`RATE_FEATURES`, `COUNT_FEATURES`, `FEATURE_SETS`).
