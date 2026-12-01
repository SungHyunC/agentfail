#!/usr/bin/env bash
# Full study on the real corpora (macOS / Linux). Resumable step by step.
#   ./scripts/run_all.sh                 # everything
#   DATASETS=labeled ./scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DATASETS="${DATASETS:-all}"
MASTER="${MASTER:-local[*]}"

step() { echo; echo "==== $1 ===="; shift; python -m agentfail --master "$MASTER" "$@"; }

step survey   survey
step ingest   ingest --datasets $DATASETS
step etl      etl --datasets $DATASETS
step features features --datasets $DATASETS
step train    train
step transfer transfer
step monitor  monitor
step restart  restart
step learning-curve learning-curve
step signals  signals
step issues   issues
step savings-check savings-check
step preflight preflight
step export   export-hdf5
step mast     mast
[ "${SKIP_PERF:-0}" = "1" ] || step perf perf all
step plots    plots
