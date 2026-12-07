# When Does Agent Failure Become Predictable?

A distributed (PySpark) study of ~640K public coding-agent trajectories.
DCCS 410 Big Data Distributed Processing Systems - final project.

Failed agent runs are common and expensive: in 80,036 SWE-agent runs, 83% did
not resolve their issue, and unresolved runs took 63 steps on average versus 26.
This project measures how early failure becomes predictable from cheap
behavioral signals computed in Spark, and turns the answer into a
budget-matched restart policy.

| # | Question | Where |
|---|---|---|
| 1 | **Predictability curve** - AUC vs fraction of the run observed (10-100%) and vs steps (k = 5, 10, 20); earliest reliable point | `agentfail train` -> `results/curves/` |
| 2 | **Cheap signals vs LLM monitors** - token savings at 5% false-positive rate vs 14.6-20.4% for a trained 0.6B monitor | `agentfail monitor` -> `results/monitor/` |
| 3 | **Cross-framework transfer** - SWE-agent <-> OpenHands | `agentfail transfer` -> `results/transfer/` |
| 4 | **Restart policy** - resolve rate under an equal token budget vs no-monitor and step-cap baselines | `agentfail restart` -> `results/restart/` |

![System architecture](docs/figures/architecture.png)

## Results (2026-11-28)

All six corpora are ingested (162 shards, 641,490 runs) and parsed into 24.5 M steps
(LLM calls); the three corpora with outcome labels drive the models.

| | nebius SWE-agent | SWE-rebench (OpenHands) | SWE-smith | pooled |
|---|---:|---:|---:|---:|
| runs / steps | 80,036 / 2.1 M | 67,074 / 4.3 M | 76,002 / 2.3 M | 223,112 / 8.8 M |
| resolve rate | 16.7 % | 47.9 % | 42.6 % | |
| AUC before step 1, issue text only (per-corpus model) | 0.602 | 0.600 | 0.643 | |
| AUC after 20 steps (boosted trees, within corpus) | 0.722 | 0.590 | 0.622 | 0.724 |
| AUC on the whole run, length-invariant rates | 0.806 | 0.694 | 0.720 | 0.776 |
| earliest k with AUC >= 0.75 | 40 | - | - | |
| monitor at 5 % FPR: failures stopped / tokens saved | 24.6 % / 39.1 % | 11.3 % / 8.6 % | 10.2 % / 12.2 % | 17.1 % / 13.1 % |

- Failure becomes predictable gradually: no early cliff, AUC rises with every step observed. The step count
  alone is no signal at a fixed k (AUC 0.50) but leaks the outcome once the run's length is known.
- A cheap behavioral monitor saves 13 % of tokens at a 5 % false-positive rate (a trained 0.6B LLM monitor
  reports 14.6-20.4 %), most of it on the nebius corpus.
- Budget-matched restarts do not profit: replaying logged runs, the monitor policy resolves 0.3-0.8 points
  fewer issues than running every attempt to its end; short step caps (20-50 steps) lose far more.
- The signals do not transfer across frameworks (AUC 0.44-0.61 vs 0.54-0.76 in-framework).
- On MAST-Data (multi-agent traces, failure modes tagged by an LLM judge), repetition signals mark the
  repetition-type failures: duplicate-line share and MinHash near-duplicate chunks reach AUC 0.83-0.86 for
  conversation reset, unawareness of termination and step repetition. Log length alone reaches 0.88, which
  partly reflects that a longer trace gives the judge more to tag; verification mentions are slightly
  *lower* in failing traces (AUC 0.41-0.47).
- Scaling (steps + parsing + MinHash + prefix features on 20 % of the nebius runs): 138 s on one core,
  33.5 s on 12 threads (4.1x). Amdahl's fit puts the serial share at 0.23 (at most 4.4x, R^2 0.96); the
  Karp-Flatt serial fraction rises from 0.08 at 2 cores to 0.17-0.20 at 4-12, so the loss is overhead that
  grows with n (scheduling, shuffle) rather than a fixed serial part. Weak-scaling efficiency is ~100 % up to
  4 cores and 39 % at 16. 32 shuffle partitions beat the configured 128 (28 s vs 37 s on 16 threads).
- Storage: the nebius step table takes 1.44 GB as JSON, 99 MB as gzip JSON and 55 MB as Parquet + zstd
  (26x smaller); a group-by over every row is 1.7-3x faster on Parquet than on JSON, a two-column filter
  3.5-4.5x.
- Caveat for the timings: an unrelated WSL virtual machine was using about 2 of the 16 hardware threads when
  checked right after the run, so repetitions vary up to 2x and 16 threads ran slower than 12
  (`results/perf/*_raw.csv` has every repetition).

### Follow-up analyses (2026-11-28)

- **More data pays off through the nonlinear model.** After 20 steps, logistic regression levels off with a
  few thousand training runs (nebius AUC 0.66 at 6 K runs, 0.65 with all 120 K). The boosted trees are no
  better than LR below ~10 K runs and keep improving to the full 120 K (nebius 0.61 with 590 runs, 0.67 with
  12 K, 0.72 with 120 K; within 0.01 of the full-data AUC only from ~60 K runs). The other corpora show the
  same shape at lower levels (`results/learning_curve/`).
- **Testing, not looping, separates the runs.** Shuffling one feature group on held-out runs (k = 20) costs
  the most AUC for the action mix and for tests and edit-test churn (up to 0.05); loops cost at most 0.017 and
  repeated failing commands nothing. Read alone, the strongest single signals point the same way in both
  SWE-agent corpora: resolved runs test more (nebius: 7.6 % of steps vs 3.4 %; 44 % have run a test by step 20
  vs 22 %), test right after an edit, and even hit more tracebacks (they reproduce the bug: 12 % of steps vs
  8 %), while failing runs have gone longer since their last test. In SWE-rebench (OpenHands) no single signal
  is further than 0.06 from chance (`results/signals/`).
- **The issue decides the outcome.** In 85 % of the 23,364 issues with at least two logged runs, every run
  fails (49 %) or every run succeeds (36 %). After a failed run, another run at the same issue succeeds 8.3 % of
  the time; after a resolved run, 84.5 %. The issue explains 77 % of the outcome variance (nebius 53 %, the
  others 82-84 %). The monitor's score mostly ranks issues: on pairs of runs at the same issue its AUC (k = 20)
  falls from 0.59 to 0.50 on SWE-rebench, from 0.62 to 0.57 on SWE-smith and from 0.72 to 0.67 on nebius
  (`results/issues/`).
- **So restarts hit a ceiling.** In the same replay, a perfect monitor (every failing run stopped at step 5, no
  false alarm) would add only 2.0-3.9 points over running every attempt to its end (pooled; nebius 3.1-6.7,
  SWE-rebench 3.8-8.8, SWE-smith 0.8-1.3). Dropping the real monitor's false alarms turns its 0.3-0.8-point
  loss into a 0.1-0.3-point gain; the rest of the gap to the ceiling is failures it does not catch early.
- **The savings survive caching.** Caught failures are stopped a median 19 (nebius), 49 (SWE-rebench) and 21
  (SWE-smith) steps before they would have ended, saving 79-84 % of their tokens. Billing the re-read context
  at 10 % of the input price lowers the savings from 13.1 % to 12.0 % (nebius 39.1 % to 32.8 %); pricing output
  at 5x input on top gives 11.8 %. The proxy bill reproduces the monitor's numbers exactly
  (`results/monitor/billing.csv`, `lead_time.csv`).

### Pre-flight check (2026-11-29)

If the issue decides the outcome, how much can be read from the issue before the agent starts?
`agentfail preflight` cuts the issue text out of the first message every run received (a median 295-415
characters survive ingestion; after a short issue they run on into the framework's instructions, which are
the same in every run) and fits one model per corpus on the same repository-disjoint folds.

- **The issue text alone predicts failure before step 1:** AUC 0.60 (nebius), 0.60 (SWE-rebench) and 0.64
  (SWE-smith), from TF-IDF word n-grams in a logistic regression. The LLM (0.50-0.51) and the message length
  (0.49-0.55) add nothing.
- **On two corpora that matches 20 steps of watching.** The per-corpus behavior model reaches 0.58 on
  SWE-rebench and 0.61 on SWE-smith after 20 steps and overtakes the issue text only from about step 30. Adding
  the issue score to the behavior model lifts the early AUC there by 0.02-0.07 (k = 5-20: SWE-smith 0.55 to
  0.62 at k = 5, 0.61 to 0.64 at k = 20). On nebius, where behavior is informative early (0.72 at k = 20), the
  issue adds 0.00-0.02.
- **Skipping by issue text saves almost as much as the monitor.** At the same 5 % false-positive budget (a
  skipped run that would have resolved counts like a stopped one), skipping before the start saves 9.5 % of all
  tokens, against 13.1 % for the monitor. On SWE-smith skipping saves more (13.2 % vs 12.2 %), on SWE-rebench
  about the same (8.4 % vs 8.6 %); on nebius the monitor is far ahead (39.1 % vs 9.1 %). Skipping first and then
  monitoring the rest saves 13.7 %, and 14.4 % when the monitor also gets the issue score (SWE-smith 15.2 %).
  The gain is real but small. The two stages catch mostly different failures (only 16-29 % of the failing runs
  the skip drops are also stopped by the monitor), but they share one false-positive budget, so each catches
  fewer than it would alone.
- **Wording hints: concrete symptoms tend to succeed, open-ended requests to fail.** Among n-grams found in at
  least 10 repositories, the 15 strongest success markers of each corpus include concrete symptoms
  ("exception", "fails with" in nebius; "empty", "not correctly" in SWE-rebench; "is reversed",
  "reverse order" in SWE-smith), and the failure markers include open-ended requests ("way to",
  "should also"; "consistency", "handling of"; "certain", "longer properly"). Runs whose issue says
  "is reversed" fail 14 % of the time in SWE-smith (base rate 57 %), "a way to" fails 98 % in nebius
  (base 83 %). The lists also hold plain tokens ("per", "and", numbers) and counterexamples ("fails on" marks
  failure in nebius), so this is a reading, not a test (`results/preflight/top_terms.csv`).

Figures: [`results/figures/`](results/figures/); how the work is spread over the cores:
[`docs/figures/spark_plan.png`](docs/figures/spark_plan.png). The prefix features are also exported as
HDF5 tensors (641,489 runs x 20 cuts x 57 features, 744 MB gzip from 2.9 GB raw).

## Pipeline

```mermaid
flowchart LR
    HF[(Hugging Face<br/>7 datasets<br/>~23 GB)] -->|one shard at a time<br/>SHA-256 + manifest| ING[ingest<br/>per-format adapters]
    ING -->|compact nested Parquet<br/>raw shard deleted| ETL[etl<br/>explode + parse<br/>Spark SQL]
    ETL --> STEPS[(steps<br/>partitioned by<br/>dataset, model)]
    STEPS --> FEAT[features<br/>window functions<br/>MinHash LSH]
    FEAT --> TRAIN[train<br/>LR / GBT per prefix<br/>repo-disjoint CV]
    TRAIN --> MON[monitor<br/>5% FPR calibration<br/>token savings]
    MON --> RST[restart<br/>applyInPandas replay<br/>bootstrap CIs]
    FEAT --> H5[(HDF5 prefix<br/>tensors)]
    STEPS --> PERF[perf<br/>scaling, Amdahl,<br/>JSON vs Parquet]
```

| Stage | Spark techniques |
|---|---|
| ingest | streaming shard loop, nested-array higher-order functions (`transform`, `aggregate`), `_metadata.row_index` provenance |
| etl | `explode`, running-count windows, `groupBy` with `min_by`/`max_by`, regex parsing in Spark SQL, dynamic partition overwrite |
| features | `lag`, running sums, gaps-and-islands streaks, `MinHashLSH` + banding with windows instead of a self-join |
| models | task-parallel fits: `groupBy(cut).applyInPandas`, one scikit-learn LR / boosted-tree fit per task (default); Spark ML `LogisticRegression` / `GBTClassifier` as the `spark-ml` engine; custom repository-disjoint folds |
| restart | `groupBy(...).applyInPandas` with vectorized numpy replay |
| perf | `local[1..n]`, `noop` sink timing, `spark.sql.shuffle.partitions` sweep, columnar vs row format |

## Data

| dataset | framework | trajectories | label |
|---|---|---:|---|
| `nebius/SWE-agent-trajectories` | SWE-agent | 80,036 | resolved / unresolved |
| `nebius/SWE-rebench-openhands-trajectories` | OpenHands | 67,074 | resolved / unresolved |
| `SWE-bench/SWE-smith-trajectories` | SWE-agent (3 formats) | 76,002 | resolved / unresolved |
| `nvidia/SWE-Zero-openhands-trajectories` | OpenHands (execution-free) | 318,115 | none |
| `nvidia/SWE-Hero-openhands-trajectories` | OpenHands | 34,269 | none |
| `Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k` | mini-swe-agent | 65,994 | success only |
| `mcemri/MAST-Data` | multi-agent | 1,642 | 14 failure modes (LLM judge) |

Revisions are pinned in [`configs/datasets.yaml`](configs/datasets.yaml). Survey
details and caveats: [`docs/dataset_survey.md`](docs/dataset_survey.md).

## Setup

```
git clone https://github.com/SungHyunC/agentfail.git
cd agentfail
```

**Windows** (no admin rights; installs uv, the official signed CPython 3.12 build
from nuget.org, Temurin JDK 17 and the packages into `%USERPROFILE%\.agentfail`,
changes neither PATH nor the registry; every download is checksum-verified):

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
```

```powershell
. .\scripts\env.ps1
```

Run `env.ps1` (with the leading dot) in every new shell. The setup also builds a
small filesystem shim (`tools/winfs`) so Spark writes files without
`winutils.exe`, and pre-loads native libraries for Windows Smart App Control
(`tools/windows/warm_dlls.py`); Spark runs as `local[n,4]` so a transient task
failure is retried instead of ending a long job. Spark's part files have long names; the code
handles paths beyond Windows' 260-character limit, but a short project path
(e.g. `C:\work\agentfail`) keeps every other tool happy too.

**macOS / Linux** (Java 17 or 21, Python 3.10+):

```bash
./scripts/setup_unix.sh && source .venv/bin/activate
```

## Quick start (synthetic data, a few minutes)

```powershell
python -m agentfail demo --skip-perf
```

This generates synthetic trajectories in all six raw formats (with planted
failure signals and several runs per issue) and runs every stage on them with
the lighter settings in [`configs/demo.yaml`](configs/demo.yaml) (LR only,
3 folds). Outputs go to `data/demo/` and `results/demo/`; figures to
`results/demo/figures/`. Single stages can be re-run on the demo data with
`python -m agentfail --config configs/demo.yaml <command>`.

## Notebooks

| notebook | shows | needs |
|---|---|---|
| [`01_pipeline_on_synthetic_data`](notebooks/01_pipeline_on_synthetic_data.ipynb) | every stage on synthetic data, the tables each writes, and the physical plans (one shuffle per stage) | the project's environment; a few minutes, no download |
| [`02_results_walkthrough`](notebooks/02_results_walkthrough.ipynb) | every result of the report, read back from `results/` | pandas and matplotlib; seconds |
| [`03_explore_real_data`](notebooks/03_explore_real_data.ipynb) | Spark SQL on the real tables: the corpora, the testing signal, issue outcomes, one run replayed with the monitor and its issue text | the full study's tables (falls back to notebook 1's synthetic tables) |

They are stored with their outputs, so GitHub shows them as run. Jupyter is not in
`requirements.txt`: open them after `pip install jupyterlab`, or re-run one and store its outputs
without Jupyter:

```powershell
python scripts/run_notebook.py notebooks/02_results_walkthrough.ipynb
```

## Full study

On a large machine, first select the workstation settings
([`configs/workstation.yaml`](configs/workstation.yaml): 16 Spark threads, 48 GB
driver memory, data in `~/.agentfail/data` and Spark scratch in
`~/.agentfail/spark-tmp`, i.e. outside the repository):

```powershell
$env:AGENTFAIL_CONFIG = (Resolve-Path configs\workstation.yaml).Path
```

```powershell
.\scripts\run_all.ps1                     # Windows; or ./scripts/run_all.sh
```

or step by step:

```powershell
python -m agentfail survey                         # schema survey from Hub metadata
python -m agentfail ingest --datasets all          # streaming download (~23 GB, resumable)
python -m agentfail etl                            # steps + runs tables, quality report
python -m agentfail features                       # prefix features + MinHash near-duplicates
python -m agentfail train                          # predictability curves (LR + GBT)
python -m agentfail transfer                       # SWE-agent <-> OpenHands
python -m agentfail monitor                        # token savings at 5% FPR
python -m agentfail restart                        # budget-matched restart replay (+ perfect-monitor reference)
python -m agentfail learning-curve                 # AUC vs amount of training data
python -m agentfail signals                        # which behaviors drive the prediction
python -m agentfail issues                         # outcome clustering by issue, AUC within vs between issues
python -m agentfail savings-check                  # lead time of the stops, savings under other billing models
python -m agentfail preflight                      # what the issue text predicts before step 1; skip-then-monitor policies
python -m agentfail export-hdf5                    # prefix tensors -> data/prefix_features.h5
python -m agentfail mast                           # signals vs MAST failure modes
python -m agentfail perf all --datasets nebius_sweagent --sample 0.2 --cores 1,2,4,8,12,16
python -m agentfail plots                          # results/figures/*.png
python -m agentfail replay --pick caught           # live demo: one run, step by step, with the monitor
```

Useful options: `--datasets labeled` (only the three labeled corpora),
`ingest --max-shards 1` (one shard per dataset for a dry run),
`ingest --only "data/tool-*" --force` (re-process some shards, e.g. after an adapter fix),
`train --algos lr --sample 0.2` (fast development runs), `--master local[8]`,
`perf --sample 0.2` (a single-core pass over the whole corpus would take hours),
`replay --pick caught|kept|missed|false_alarm --seed N` (which kind of run to show),
`--data D:\agentfail-data` or `AGENTFAIL_DATA` (data on another disk). All
settings are in [`configs/pipeline.yaml`](configs/pipeline.yaml); on a large
machine raise `spark.driver_memory` (e.g. 32g) in a small override file passed
with `--config`.

## Outputs

`data/` below is the data directory (`paths.data`; `~/.agentfail/data` with the
workstation settings).

| path | content |
|---|---|
| `data/manifest.jsonl` | one record per ingested shard: revision, SHA-256, sizes, rows, timings |
| `data/compact/`, `data/steps/`, `data/runs/`, `data/features/` | the pipeline's tables (Parquet, zstd) |
| `data/predictions/oof/` | out-of-fold failure probabilities of the monitor model at each checkpoint |
| `data/predictions/preflight_step0/`, `preflight_oof/` | nested step-0 (issue text) scores; per-corpus behavior and behavior + issue scores at each checkpoint |
| `data/prefix_features.h5` | `X[runs, cuts, features]`, `y`, `run_id`, `dataset` (chunked, gzip) |
| `results/quality/` | data-quality report |
| `results/curves/` | per-fold and summary AUC / average precision, pooled (`scope=all`) and within each dataset; earliest reliable point |
| `results/transfer/`, `results/monitor/`, `results/restart/`, `results/mast/`, `results/perf/` | the analyses |
| `results/learning_curve/`, `results/signals/`, `results/issues/`, `results/monitor/{lead_time,billing}.csv` | follow-up analyses: data size, failure signals, restarts explained, savings check |
| `results/preflight/` | pre-flight check: step-0 AUC, issue + behavior curves, skip / monitor policies, issue terms |
| `results/figures/` | report and slide figures |
| `results/dashboard/` | the dashboard's datasets (`python -m agentfail dashboard-data`), JSON rows with their provenance |

## Method notes

Details in [`docs/methodology.md`](docs/methodology.md) and the schema in
[`docs/schema.md`](docs/schema.md). Short version:

- **Leakage control.** At fraction-of-progress cuts any absolute count reveals
  run length, which predicts failure by itself. The `behavior_rates` feature set
  (length-invariant) is the fair model there, and the step-count baseline shows
  how much length alone explains. Step-count cuts (k) are what a live monitor can use.
- **Repository-disjoint folds** (`pmod(xxhash64(repo), 5)`); thresholds for the
  monitor are cross-fitted on repository-disjoint halves.
- **Within-dataset AUC.** One model is trained on all labeled corpora, but the
  corpora fail at different rates (83% vs 52%), so the pooled AUC also rewards
  telling them apart. The AUC within each corpus is reported next to it.
- **One shuffle per stage.** Steps and features are hash-partitioned by run once;
  every window (and the MinHash banding) is partitioned by run plus more keys,
  which that partitioning already satisfies.
- **Token cost proxy** = conversation before each call + output, 4 chars/token,
  identical for every policy.
- **MAST labels come from an LLM judge** (dataset card); only 19 traces are human-labelled.

## Tests

```powershell
python -m pytest -m "not slow"     # unit tests (~1 min)
python -m pytest                   # + end-to-end pipeline on synthetic data
```

## Status (2026-12-07)

| proposal milestone | state |
|---|---|
| Streaming ingestion, schema survey | done: all 162 shards (641,490 runs), survey verified against the Hub |
| Unified schema, Spark ETL, data-quality checks | done on all six corpora (24.5 M steps); `results/quality/` |
| Behavioral feature mining | done (prefix features, MinHash near-duplicates, HDF5 export) |
| Predictability curves, MAST check | done |
| Transfer tests, restart-policy simulation | done |
| Scaling experiments, tuning, Amdahl | measured on a 20 % sample of the nebius corpus (`results/perf/`) |
| Follow-up: learning curve, failure signals, issue clustering, savings check | done (`results/learning_curve/`, `signals/`, `issues/`, `monitor/`) |
| Follow-up: pre-flight check (what the issue predicts before step 1) | done 2026-11-29 (`results/preflight/`) |
| Notebooks | done 2026-11-30 (`notebooks/`, stored with outputs) |
| Slides | done; talk on 2026-12-09, as an offline HTML deck with a demo slide in [`presentation/`](presentation/) |
| Report | draft written 2026-11-30 (due 2026-12-16) |
| Public GitHub release | repository public since 2026-12-01; final version due 2026-12-16 |

## Repository layout

```
agentfail/            the package (python -m agentfail ...)
  adapters/           per-format raw -> compact mappers
  ingest/             streaming download, manifest
  etl/                steps/runs tables, parsing rules, quality report
  features/           prefix features, MinHash near-duplicates
  models/             curves, transfer, monitor calibration and savings
  policy/             restart-policy replay
  perf/               scaling and format benchmarks
  mast/               MAST signal check
  export/             HDF5 export
configs/              datasets.yaml (pinned revisions), pipeline.yaml (all settings)
docs/                 schema, methodology, dataset survey
notebooks/            pipeline walkthrough, results, real-data exploration (stored with outputs)
presentation/         the in-class talk: offline HTML deck with a demo slide, its PDF and build scripts
scripts/              setup and full-run scripts; run_notebook.py executes a notebook without Jupyter
tools/                Windows helpers (winutils-free filesystem shim, DLL warm-up)
tests/                unit and end-to-end tests
```
