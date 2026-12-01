# Dataset survey (2026-11-27)

Verified against the Hugging Face Hub and dataset server. Revisions are pinned
in `configs/datasets.yaml`; `python -m agentfail survey` regenerates
`results/survey/` and flags any dataset that changed since pinning.

| dataset | Hub id | framework | rows | files (GiB) | label |
|---|---|---|---:|---:|---|
| nebius_sweagent | `nebius/SWE-agent-trajectories` | SWE-agent | 80,036 | 1.04 (12 shards) | `target` (resolved) |
| swerebench_openhands | `nebius/SWE-rebench-openhands-trajectories` | OpenHands 0.54 | 67,074 | 1.98 (1 file) | `resolved` 0/1 |
| swesmith | `SWE-bench/SWE-smith-trajectories` | SWE-agent | 76,002 | 2.95 (24 shards) | `resolved` |
| swezero | `nvidia/SWE-Zero-openhands-trajectories` | OpenHands | 318,115 | 11.37 (64 shards) | none |
| swehero | `nvidia/SWE-Hero-openhands-trajectories` | OpenHands | 34,269 | 2.24 (14 shards) | none |
| minisweagent | `Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k` | mini-swe-agent | 65,994 | 1.47 (47 shards) | success only |
| mast | `mcemri/MAST-Data` | multi-agent | 1,642 | 0.19 (JSON) | 14 failure modes |

Totals: 641,490 trajectories (223,112 labeled, 418,378 unlabeled or
success-only); ~23 GB of files (21 GiB), ~77 GB as rows. This matches the proposal
(640K, 223,112 labeled, ~23 GB / ~77 GB).

## Findings that matter for the analysis

- **MAST labels are LLM-judge annotations.** The card says the 14 failure-mode
  labels of the 1,642 traces come from an LLM judge; only 19 traces (3
  annotators) are human-labelled. The proposal's "human-annotated" should be
  corrected in the report.
- **SWE-Zero is execution-free.** Its trajectories were generated without a
  real sandbox, so observations are not genuine tool output; exit codes and
  error rates there measure something different. Use it for scale (ETL,
  performance) and feature distributions, not as ground truth for behavior.
- **Model is not published per row** for SWE-rebench, SWE-Zero and SWE-Hero
  (all Qwen3-Coder-480B-A35B-Instruct per their cards) nor for mini-swe-agent
  (unknown). nebius has several models; SWE-smith is Claude 3.7 Sonnet.
- **Framework and model are confounded**: every OpenHands labeled run is
  Qwen3-Coder; SWE-agent labeled runs are other models. Transfer results mix
  framework and model shift.
- **SWE-smith ships each run in three action formats** (tool calls, XML,
  backticks) as separate splits. A fourth `data/train-*` copy on the Hub is not
  exposed as a split and is excluded.
- **Exit codes** exist only for OpenHands (`[The command completed with exit
  code N.]`) and mini-swe-agent (`<returncode>`); SWE-agent errors come from text.
- **Several runs per issue** exist in nebius (e.g., three `swe-agent-llama-70b`
  runs of `AnalogJ__lexicon-336`), which the restart replay needs.
- SWE-rebench is a single 1.98 GB file: the largest single shard the streaming
  ingestion must hold.
