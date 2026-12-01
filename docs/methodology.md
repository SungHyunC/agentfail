# Methodology

## 1. Ingestion under a disk budget

The corpus is ~23 GB of Parquet on the Hub (~77 GB as in-memory rows), more
than the proposal's laptop could hold next to the intermediate tables (27 GB
free disk, 16 GB RAM). `agentfail ingest` streams it one shard at a time:
download at a pinned revision, verify SHA-256 against the Hub's LFS metadata,
compact with Spark, delete the shard, append a manifest record (sizes,
checksums, row counts, timings). Peak disk = compact output + one raw shard.
The Xet chunk cache is disabled for the same reason. An interrupted run resumes
from the manifest.

Compaction keeps, per message, the role, the full length, the first and last
512 characters, the extracted action (<= 1,024 characters) and the reasoning
length. Exit codes, tracebacks and test summaries sit at the start or end of an
observation, so head + tail keep what the features need while the long middle
(file dumps, logs) is dropped.

## 2. Unified steps

See `docs/schema.md`. Exploding messages produces the step table (tens of
millions of rows on the full corpus). Messages are hash-partitioned by run once;
the running counts that number the steps, the grouping into steps and the
running cost all reuse that partitioning, so building the step table costs a
single shuffle. Only the fields the grouping reads cross it (an assistant
message's action, an observation's text). The run table is then computed from
the written step table rather than by recomputing it.

Parsing is a set of Spark SQL regular expressions (`agentfail/etl/parse.py`);
no Python UDFs run per row. SWE-agent observations carry no exit codes, so
errors there come from text (tracebacks, error lines, editor refusals). A
search command (`grep`, `find`, ...) that exits with 1 found nothing; that is
not counted as an error. OpenHands' planning tool (`task_tracker`) counts as a
`think` step.

**Token cost proxy.** The cost of one LLM call is the conversation before it
(`in_chars`) plus its output (`action_chars`), divided by 4 characters per
token. Run cost is the sum over calls. This ignores prompt caching and
SWE-agent's history truncation, so absolute numbers overstate real bills, but
every policy is measured with the same proxy, so savings and budget comparisons
are fair.

## 3. Prefix features

Running statistics per step come from window functions over
`partitionBy(run_id).orderBy(step_idx)`:

- action mix (edit / view / search / test / run / submit / think / none ...)
- errors: error rate, tracebacks, failed edits, non-zero exits, format errors, timeouts
- loops: repeated commands (`row_number` over `(run_id, cmd)`), consecutive
  repeats (`lag`), longest identical streak (gaps-and-islands), repeated
  *failing* commands, MinHash near-duplicate actions
- edit-test churn: test right after an edit, edit right after a failed test,
  last test outcome, steps since last edit/test
- context growth: context tokens, growth over the last 5 steps, observation sizes
- recency: error / failure / repeat rates over the last 5 steps

The step table is hash-partitioned by `run_id` once. Every window is
partitioned by `run_id` plus possibly more keys (`(run_id, cmd)`,
`(run_id, file)`, `(run_id, band)`), and a hash partitioning on `run_id`
already satisfies all of them, so Spark only sorts within partitions; text
columns are reduced to 64-bit hashes before that one shuffle.

**MinHash LSH (Spark ML).** Commands (digits normalized) become sets of
whitespace tokens -> HashingTF -> MinHashLSH with 16 hash tables, grouped as
8 bands x 2 rows; the signature is computed row by row. Candidate duplicates are
found with one window per band over `(run_id, band value)` - the previous action
in the same run sharing that band - and confirmed when the share of equal
min-hashes (a Jaccard estimate) is >= 0.7. This avoids a global self-join and
adds no shuffle; cost stays linear in the number of steps. Tokens rather than
character 4-grams: on the real data, 4-grams made viewing two files of the same
directory a near-duplicate (shared path prefix), flagging 18-43% of all steps;
with tokens the near-duplicate rate sits a few points above the exact-repeat
rate, i.e. it adds the "almost the same command again" cases.

**Cuts.** `frac` cuts take the first `ceil(p * n_steps)` steps for p = 0.1..1.0;
`k` cuts take the first k steps of runs still running after k steps (a monitor
only acts on running agents). Every step row knows its run's length, so each
row decides by itself which cuts end there (a filter and an `explode`, no join).

**Leakage.** At a `frac` cut the number of observed steps is proportional to the
run's length, and unresolved runs are much longer (63 vs 26 steps on average in
the nebius data). Any absolute count therefore leaks the outcome. The study reports
three feature sets: `steps` (step-count baseline), `behavior_rates`
(length-invariant rates only - the honest model for `frac` cuts) and `behavior`
(rates + counts; legitimate at `k` cuts, where every run has the same length so
far). Outcome metadata (`exit_status`, patch length) is never a feature.

## 4. Models and evaluation

Logistic regression and gradient-boosted trees, one model per cut, trained on all
labeled corpora together. The fits are distributed as Spark tasks: feature rows
are grouped by cut and `groupBy(cut).applyInPandas` hands each cut to a Python
worker that fits all of that cut's folds and models with scikit-learn on one
core (LR on standardized features, HistGradientBoosting). With Spark ML instead
(`model.engine: spark-ml`), a boosted-tree fit runs one small Spark job per tree
level; at this data size (<= 180 K training rows) that is mostly scheduling
overhead: one cut's five boosted folds took 14 minutes, all 20 cuts (280 fits)
take 4.7 minutes as tasks, both measured while ingestion ran on the same machine. Folds are repository-disjoint
(`fold = pmod(xxhash64(repo), 5)`), so no repository is on both sides. Metrics:
ROC AUC and average precision with failure as the positive class (average
precision must be read against the failure base rate), computed on each held-out
fold:

- `scope = all`: over every test run. The corpora fail at very different rates
  (nebius 83%, SWE-rebench 52%), so this number also rewards recognizing which
  corpus a run comes from.
- `scope = dataset=<name>`: within one corpus. This is the number that measures
  predicting failure from behavior, and the one to quote.

The *earliest reliable point* is the first `k` whose best AUC reaches 0.75
(configurable). Cross-framework transfer trains on SWE-agent runs (nebius +
SWE-smith) and tests on OpenHands (SWE-rebench), and the reverse; in-domain
repository-disjoint CV on the target is the reference. Framework and model are
confounded in these corpora (OpenHands runs are all Qwen3-Coder), which the
report must state.

## 5. Monitor, false positives and token savings

At checkpoints k in {5, 10, 15, 20, 30, 40, 50, 60, 80, 100} the monitor reads
the out-of-fold failure probability p_k and stops the run when p_k > tau_k. tau_k
is the (1 - alpha) quantile of p_k among resolved runs reaching k; one alpha is
shared by all checkpoints and found by bisection so that the overall false-positive
rate (resolved runs stopped at any checkpoint) equals 5%. Thresholds are
calibrated per corpus (a deployed monitor knows which agent it watches), on one
repository-disjoint half, and applied to the other, then the halves swap. A single
pooled calibration lets the corpus with the highest failure rate absorb the
stops: on our data it stopped 22 % of nebius's resolved runs and almost no
SWE-rebench runs while the pooled false-positive rate read 5 %. Savings = 1 - tokens with monitor / tokens without, where a stopped
run costs what it spent through step k. The 14.6-20.4% reported for a trained
0.6B prefix monitor is the comparison point; it was measured on SWE-bench
Verified only, so the comparison is indicative, not head-to-head.

## 6. Budget-matched restart policy

Issues with at least two logged runs are replayed offline. For each issue and
each of R = 64 random run orders, a policy spends a budget of B = m x (median
single-run cost of that corpus), m in {1, 1.5, 2, 3, 4, 6}: `none` (every attempt
runs to its end), `cap_S` (attempts stopped after S steps) and `monitor` (stopped
when flagged at 5% FPR). A stopped attempt costs what it spent and cannot
succeed; the next logged run starts; an attempt that does not fit in the
remaining budget fails. Issues are replayed in parallel with
`groupBy(issue).applyInPandas`, vectorized over orders and budgets with numpy.
95% confidence intervals come from 1,000 bootstrap resamples of issues. The
gain is reported relative to `none` at the same budget, next to the 66.6-71.8%
reported for live restarts. Logged restarts may come from different models
(nebius) - the issue key can include `model` to restrict restarts to one model
(`policy.issue_key`).

## 7. Performance study

`agentfail perf` times the core workload (step construction + parsing + MinHash
signatures + prefix features, forced with Spark's `noop` sink so output I/O is
excluded) with `local[n]`:

- strong scaling: fixed data, n = 1..16; Amdahl fit T(n) = T1 (s + (1 - s)/n) by
  least squares; Karp-Flatt serial fraction per n
- weak scaling: data grows with n (n / max(n) of the corpus)
- shuffle partitions: 8 .. 256 with adaptive execution off
- storage: the step table as JSON, JSON+gzip, Parquet+snappy, Parquet+zstd -
  size, a full-scan aggregation and a two-column filter

Measure on the real corpus (or a large subset): on the synthetic demo data
(~850 runs) each run lasts a few seconds and is dominated by fixed per-job
overhead (planning, scheduling), so speedup is flat and the Amdahl fit is
meaningless. Repeat each configuration (`perf.repeats`) and keep other work
off the machine while timing. On an 8-core / 16-thread CPU, n > 8 uses SMT
threads, so the curve is expected to flatten there.

The reported run uses 20 % of the nebius corpus's runs (chosen by a hash of the
run id, so every setting sees the same runs), n in {1, 2, 4, 8, 12, 16}, one
warm-up and two timed repetitions per setting, on an AMD Ryzen 7 7800X3D
(8 cores / 16 threads, 128 GB). Each `local[n]` gets a fresh Spark session. The
storage comparison writes the whole nebius step table and times each query five
times after one untimed run (a first pass without that run charged the first
JSON scan with start-up costs).

The machine was not quiet: right after the run, a WSL virtual machine that is
not part of this project was using about two hardware threads. Repetitions of
the same setting differ by up to 2x, and 16 Spark threads plus that load
oversubscribe the 16 hardware threads, which is the likely reason the 16-thread
median is slower than the 12-thread one. The summaries therefore keep the
median, fastest and slowest repetition (`results/perf/strong.csv`,
`weak.csv`); the raw times are in `*_raw.csv`. For cleaner numbers, rerun
`agentfail perf` with more repetitions when that virtual machine is idle.

Results (medians):

| | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| strong scaling, seconds | 138.5 | 74.7 | 55.4 | 40.3 | 33.5 | 50.1 |
| speedup | 1.0 | 1.9 | 2.5 | 3.4 | 4.1 | 2.8 |
| Karp-Flatt serial fraction | | 0.08 | 0.20 | 0.19 | 0.17 | 0.32 |
| weak-scaling efficiency | 100 % | 89 % | 102 % | 70 % | 47 % | 39 % |

The Amdahl fit gives s = 0.23 (R^2 0.96), a ceiling of 4.4x. That the
Karp-Flatt fraction grows with n says the loss is parallel overhead (task
scheduling, the shuffle, the driver's planning) rather than a fixed serial part;
at this data size (a fifth of the corpus, roughly 0.4 M steps) a 16-thread run
spends a large share of its time on such costs. Shuffle partitions on 16
threads, adaptive execution off: 8 and 16 partitions 42 s (too few tasks to
balance the load), 32 partitions 28 s, then slower again as the tasks get
smaller and their fixed cost dominates (128: 37 s, 256: 52 s).

Storage (whole nebius step table, 2.1 M rows): JSON 1,438 MB, gzip JSON 99 MB,
Parquet + snappy 90 MB, Parquet + zstd 55 MB. Group-by over every row: 2.07 s,
1.73 s, 0.68 s, 1.21 s; filter on one column and average another: 0.61 s, 0.93 s,
0.13 s, 0.18 s. Parquet reads only the columns a query names; JSON has to parse
whole records, and gzip adds decompression on top.

## 8. MAST signal check

MAST-Data traces are free-form logs, so the signals are re-expressed at the
text level: duplicate-line ratio, MinHash near-duplicate 400-character chunks,
error density, verification and test mentions, termination markers, length.
For every (signal, failure mode) pair the raw-signal AUC is reported. The
dataset card states that the 1,642 traces were labelled by an LLM judge; only 19
traces were human-labelled (`MAD_human_labelled_dataset.json`), so this is a
check against an automated taxonomy, not human ground truth.

Reading the result (1,638 traces in the analysis): the repetition signals are
strongest exactly where repetition is the failure - duplicate-line share and
near-duplicate chunks reach AUC 0.83-0.86 for conversation reset (2.1),
unawareness of termination (1.5) and step repetition (1.3). Both are shares, so
they do not grow with the trace's length. Log length itself is the single
strongest signal for most modes (up to 0.88), but that is partly a counting
effect: a longer trace gives the judge more material in which to find any
failure. Verification mentions are slightly lower in failing traces
(AUC 0.41-0.47), the only signal that points the other way.

## 9. HDF5 export

`agentfail export-hdf5` writes the prefix features as a dense tensor for
non-Spark consumers: `X[runs, cuts, features]` (float32, NaN where a run ended
before a `k` cut), `y`, `run_id` and `dataset`, chunked by 2,048 runs and
gzip-compressed with the byte-shuffle filter. Spark writes a long table sorted
by run and cut; pyarrow streams it in record batches into the HDF5 dataset, so
memory is bounded by a batch, not by the corpus. On the full corpus: 641,489
runs x 20 cuts x 57 features, 744 MB on disk (2.9 GB raw), 5.4 minutes. One of
the 641,490 ingested runs (in nebius) has no LLM call at all, so it has no prefix
and is not in the tensor.

## 10. Follow-up analyses

Five analyses added after the main run, each a CLI command with its settings under `analysis:` in
`configs/pipeline.yaml`. They reuse the feature table, the out-of-fold monitor scores and the monitor
decisions; none changes an earlier result.

**Learning curve (`agentfail learning-curve`).** At k in {10, 20, 40}, LR and boosted trees on the monitor's
feature set are refitted on nested random subsets of the training folds (0.5 % to 100 % of the training runs;
a run's membership is fixed by a hash of its id, so the 1 % subset is inside the 2 % subset) and scored on
the whole held-out fold of the same repository-disjoint 5-fold split. Every point of a curve is therefore
measured on the same test runs. Distributed as one Spark task per (cut, fraction): the cut's rows are
cross-joined with the broadcast list of fractions and grouped.

**Failure signals (`agentfail signals`).** Grouped permutation importance: the monitor model is refitted on
each training side; on the held-out fold, within each corpus, the columns of one feature group are shuffled
together (one permutation of the rows, 3 repeats) and the drop in AUC is recorded. The 57 features form 10
groups (`FEATURE_GROUPS` in `agentfail/models/signals.py`); the first four are the signals the proposal named:
action loops, repeated failing commands, tests and edit-test churn, context growth. Correlated groups share
credit, so a small drop means the model can do without the group, not that the group is unrelated. Single
features are shuffled the same way. Next to it, every feature alone as a failure score (its AUC within the
corpus) gives the direction: above 0.5 the feature is higher in failing runs.

**Why restarts do not pay off (`agentfail issues`, reference policies in `restart`).** Three views of one
question. (1) Outcome clustering: per corpus, the share of issues that none / some / all of their logged runs
resolve, the chance that another logged run of the same issue succeeds after a failed and after a resolved
run, and the share of outcome variance explained by the issue (one-way ANOVA R^2 of the 0/1 outcome).
(2) Pair AUCs of the out-of-fold monitor scores: the AUC over all (failed, resolved) pairs of a corpus, split
into pairs at the same issue and pairs from different issues (Mann-Whitney U counted per issue from ranks).
Only the within-issue ranking can tell which attempt at an issue is worth continuing. (3) Two reference
policies in the restart replay: `monitor_nofa` keeps the monitor's stops of failing runs and drops its false
alarms; `oracle` stops every failing run at the first checkpoint (k = 5) and no resolved run. Neither is
deployable; together they bound what a better monitor could gain.

**Savings check (`agentfail savings-check`).** Lead time: for every run the monitor stops at 5 % FPR, the
steps it would still have taken and the share of its tokens saved, for caught failures and false alarms
separately. Billing models: the cost proxy bills every input character of every call. With prompt caching,
the previous call's prompt and answer are a cached prefix of the next prompt; the cost of call i becomes
`cache_read x cached_i + (in_i - cached_i) + output x out_i` with `cached_i = min(in_i, in_{i-1} + out_{i-1})`,
the most favourable case for caching (SWE-agent's history truncation breaks the prefix in reality). The
monitor's decisions stay the same; only the bill changes. Three models: the proxy (1, 1), caching at 10 % of
the input price, and caching with output at 5x the input price. The proxy row reproduces `monitor`'s numbers
exactly (a built-in check).

**Pre-flight check (`agentfail preflight`).** What the task statement predicts before the agent's first step,
and what watching the agent adds. Ingestion kept the first 512 characters of every message and its full length,
so the first user message (the issue as the agent received it) is available for every run; a regular
expression in Spark cuts off the framework's scaffold up to the first issue marker (`ISSUE:`,
`<issue_description>`, `<pr_description>`). *Step-0 models*: logistic regression on TF-IDF-weighted hashed word
1-2 grams of that text, on the log length of the task message, on the LLM, and on all three; one model per
corpus (a pooled model would also learn which corpus a template belongs to), on the same repository-disjoint
folds as everywhere else, so no repository's issues are seen in both training and test. *Issue + behavior*: at
every monitor checkpoint the monitor model (boosted trees on the behavior features) is refitted per corpus
with and without the step-0 score as one more feature, on the runs that reach the checkpoint, and the step-0
score alone is scored on the same runs. The step-0 score is nested so that no model sees the labels it is
scored on: for test fold f, the training rows' scores come from an inner cross-validation over the other four
folds, the test rows' from a model fitted on all folds but f. *Policies* at the 5 % false-positive budget:
`skip` drops a run before it starts when its step-0 score is above a threshold; `skip+monitor` then runs the
monitor on the remaining runs. Both stages share the budget (a skipped run that would have resolved counts
like a stopped one); the share spent on skipping (0, 20, ..., 100 %) is chosen on one repository half, where
it saves the most, and applied to the other half, then the halves swap, like the monitor's own thresholds. A
skipped run costs nothing. `monitor` alone reproduces `agentfail monitor` exactly (a built-in check);
`monitor_pc`, `monitor+issue` and `skip+monitor+issue` use the per-corpus behavior scores without and with
the issue score. *Issue terms*: the word n-grams with the largest failure and success weights in a
vocabulary-based logistic regression per corpus, among n-grams found in at least 10 repositories so that
repository names drop out, with the failure rate of the runs whose issue contains them. Distributed as one
Spark task per (corpus, outer fold) for the eight step-0 fits of each (the corpus's rows cross-joined with the
fold ids) and one per (corpus, checkpoint) for the ten behavior fits of each.

Results (real data; AUC within each corpus unless stated):

- *Learning curve.* At k = 20 logistic regression levels off after a few thousand training runs (nebius 0.66
  with 6 K runs, 0.65 with all 120 K). The boosted trees match LR up to ~10 K runs and keep improving to 120 K:
  nebius 0.61 (590 runs), 0.67 (12 K), 0.72 (120 K), within 0.01 of the full-data AUC only from ~60 K runs;
  SWE-rebench 0.53 to 0.59, SWE-smith 0.57 to 0.62. At k = 40 the nebius trees still gain 0.015 between 37 K
  and 75 K runs (0.747 to 0.762) while LR peaks at 0.67 with 7.5 K. The nonlinear model is where the corpus
  size pays off. All 240 fits (3 cuts x 8 fractions x 2 algorithms x 5 folds) ran as 24 Spark tasks in 130 s.
- *Failure signals (k = 20).* The largest group drops: nebius action mix 0.044, errors 0.043, tests and
  edit-test churn 0.034; SWE-smith tests and edit-test churn 0.051, action mix 0.035; SWE-rebench observation
  size 0.030, action mix 0.029, context growth 0.022. Loops cost at most 0.017 (nebius), repeated failing
  commands at most 0.002: the proposal's loop signals add little once the rest is known. Single signals give
  the direction: in nebius, resolved runs test on 7.6 % of their steps (failing runs 3.4 %), 44 % have run a
  test by step 20 (22 %), they test right after an edit more often and hit more tracebacks (12 % vs 8 % of
  steps, plausibly reproducing the bug); failing runs have gone longer since their last test (AUC 0.61).
  SWE-smith shows the same testing signals more weakly; in SWE-rebench every single signal stays within 0.06
  of chance. "Errors" are therefore not simply bad news: early errors often mark a run that is working on the
  bug.
- *Issues.* Of the 23,364 issues with at least two logged runs, 49.1 % are never resolved and 36.0 % always
  (nebius 76.7 % / 0.8 %, SWE-rebench 39.8 % / 32.5 %, SWE-smith 46.2 % / 47.1 %). Another run at the same
  issue succeeds 8.3 % of the time after a failure and 84.5 % after a success (base rate 34.9 %); the issue
  explains 77 % of the outcome variance (53 %, 82 %, 84 %). Pair AUCs at k = 20 (all pairs / same issue):
  nebius 0.724 / 0.668, SWE-smith 0.617 / 0.570, SWE-rebench 0.590 / 0.495; restricting further to the same
  model changes little (0.650, 0.552, 0.495). Pairs from different issues make up nearly all pairs, so their
  AUC equals the all-pairs value. The SWE-rebench score carries no information about which attempt at an issue
  will succeed.
- *Restart references.* Pooled over corpora, the perfect monitor adds 2.0-3.9 points over `none` across the
  budgets (nebius 3.1-6.7, SWE-rebench 3.8-8.8, SWE-smith 0.8-1.3); `monitor_nofa` adds 0.1-0.3 where the
  real monitor loses 0.3-0.8. The monitor's false alarms cost 0.3-1.2 points; the remaining gap to the
  ceiling comes from the failures it catches late or not at all (it stops 10-25 % of failing runs at 5 % FPR).
- *Savings check.* Caught failures stop at a median step of 10 (nebius), 30 (SWE-rebench) and 15 (SWE-smith),
  a median 19, 49 and 21 steps before their end, saving 84 %, 83 % and 79 % of their tokens. False alarms stop
  at steps 5, 15 and 10. Savings at 5 % FPR, proxy / cached / cached with output at 5x: all 13.1 / 12.0 /
  11.8 %, nebius 39.1 / 32.8 / 31.5 %, SWE-rebench 8.6 / 8.1 / 8.0 %, SWE-smith 12.2 / 10.6 / 10.1 %.
- *Pre-flight check.* Issue text was found in every labeled run (median 415, 295 and 345 characters kept for
  nebius, SWE-rebench and SWE-smith). Step-0 AUC (mean over 5 folds, sd 0.014-0.028): issue text 0.602 / 0.600
  / 0.643, message length 0.546 / 0.524 / 0.487, LLM 0.508 / 0.500 / 0.512, all three 0.595 / 0.603 / 0.639.
  Per-corpus behavior model / behavior + issue score / issue score alone on the same runs, at k = 5, 20 and 40:
  nebius 0.652 / 0.646 / 0.595, 0.722 / 0.736 / 0.594, 0.760 / 0.760 / 0.558; SWE-rebench 0.543 / 0.579 /
  0.603, 0.582 / 0.606 / 0.603, 0.650 / 0.656 / 0.598; SWE-smith 0.548 / 0.618 / 0.639, 0.610 / 0.642 / 0.628,
  0.627 / 0.648 / 0.597. The issue score alone is at least as good as behavior up to k = 20 on SWE-rebench and
  SWE-smith; behavior overtakes it from k = 30. Policies at 5 % FPR (tokens saved; realized FPR 5.2-5.7 % for
  every policy, as for the monitor): `monitor` 13.1 % (reproduces `agentfail monitor`), `skip` 9.5 % (8.0 % of
  runs skipped), `skip+monitor` 13.7 %, `monitor_pc` 13.3 %, `monitor+issue` 14.1 %, `skip+monitor+issue`
  14.4 %; per corpus `monitor` / `skip` / `skip+monitor+issue`: nebius 39.1 / 9.1 / 40.6 %, SWE-rebench 8.6 /
  8.4 / 9.2 %, SWE-smith 12.2 / 13.2 / 15.2 %. The skip share chosen on the calibration halves varies from 0 to
  100 % (`results/preflight/policy_choices.csv`), so the split barely matters. The two stages catch mostly
  different failures: of the failing runs `skip` drops, 16-29 % are also stopped by `monitor` (nebius 28-29 %,
  SWE-rebench and SWE-smith 16 %). But they share one false-positive budget, and each catches fewer runs with
  part of it than with all of it; folding the issue score into the monitor's model uses both signals in one
  score and gains more (+1.0 points) than splitting the budget (+0.6). Issue terms (15 per corpus and direction): the success lists include
  concrete symptoms ("fails with", "exception"; "empty", "not correctly", "username"; "is reversed", "reverse
  order", "before it") and the failure lists open-ended requests ("way to", "should also", "users";
  "consistency", "handling of", "notebook"; "certain", "longer properly", "appears when"), next to plain tokens
  ("per", "and", numbers) and counterexamples ("fails on" is a failure marker in nebius). This is a reading of
  the lists, not a test.
  Limits: only the first 512 characters of the task message survive ingestion, so a model on the full issue
  text may do better, and after a short issue those characters run on into the framework's instructions,
  which are the same in every run and mostly mark the issue as short; SWE-smith's issues are LLM-written descriptions of injected bugs, whose wording may name
  the bug type more directly than a human report; and because every run of an issue sees the same text, a skip
  decision is in effect per issue.

