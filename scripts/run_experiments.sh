#!/usr/bin/env bash
# run_experiments.sh — build, test, (re)generate data, run all experiments, analyse.
#
# Main study : 5 variants x 3 modes (ga_only, ma_basic, ma_adaptive) x 10 seeds = 150 runs
# Ablation   : variants 3-4 x 3 fixed rates (p_LS = 0.15, 0.60, 1.00) x 10 seeds = 60 runs
#
# Usage: ./scripts/run_experiments.sh [jobs]     (from any directory; default jobs = 1)
# The results directory is deleted and recreated, so stale runs cannot enter the analysis.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

JOBS="${1:-1}"
BUILD_DIR="build"
DATA_DIR="data"
RESULTS_DIR="results"
NUM_SEEDS=10
CXX="${CXX:-g++}"

rm -rf "$RESULTS_DIR"
mkdir -p "$BUILD_DIR" "$RESULTS_DIR"
LOG_FILE="$RESULTS_DIR/run.log"
: > "$LOG_FILE"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"; }

log "Experiments START (jobs=$JOBS, seeds=$NUM_SEEDS)"

# 1. Build
log "Building with $CXX ..."
"$CXX" -std=c++17 -O2 -Wall -Wextra -I src -o "$BUILD_DIR/generate"      src/generate.cpp
"$CXX" -std=c++17 -O3 -Wall -Wextra -I src -o "$BUILD_DIR/schedule"      src/schedule.cpp
"$CXX" -std=c++17 -O2 -Wall -Wextra -I src -o "$BUILD_DIR/tests"         tests/test_main.cpp
"$CXX" -std=c++17 -O2 -Wall -Wextra -I src -o "$BUILD_DIR/eval_schedule" tests/eval_schedule.cpp

# 2. Tests (abort on failure)
log "Running tests ..."
"$BUILD_DIR/tests" 2>&1 | tee -a "$LOG_FILE"
python3 tests/crosscheck_evaluator.py 40 2>&1 | tee -a "$LOG_FILE"

# 3. Data (deterministic generator; seeds 42..46)
"$BUILD_DIR/generate" "$DATA_DIR" 2>&1 | tee -a "$LOG_FILE"

# 4. Manifest
{
  echo "date: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "git_commit: $(git rev-parse HEAD 2>/dev/null || echo n/a)"
  echo "git_dirty: $(git status --porcelain 2>/dev/null | wc -l | tr -d ' ') files"
  echo "compiler: $("$CXX" --version | head -1)"
  echo "flags: -std=c++17 -O3"
  echo "uname: $(uname -srm)"
  echo "cpus: $(getconf _NPROCESSORS_ONLN)"
  echo "parallel_jobs: $JOBS"
  echo "seeds: 1000..$((1000 + NUM_SEEDS - 1))"
  for v in 0 1 2 3 4; do
    echo "data_variant$v: $(cat "$DATA_DIR/variant$v/meta.csv" "$DATA_DIR/variant$v/requirements.csv" | sha256sum | cut -c1-16)"
  done
} > "$RESULTS_DIR/manifest.txt"

# 5. Job list
JOBLIST="$RESULTS_DIR/jobs.txt"
: > "$JOBLIST"
for v in 0 1 2 3 4; do for m in 0 1 2; do for ((s=0; s<NUM_SEEDS; s++)); do
  echo "$v $m $((1000 + s))" >> "$JOBLIST"; done; done; done
for v in 3 4; do for m in 3 4 5; do for ((s=0; s<NUM_SEEDS; s++)); do
  echo "$v $m $((1000 + s))" >> "$JOBLIST"; done; done; done
TOTAL=$(wc -l < "$JOBLIST")
log "Running $TOTAL runs ..."

./scripts/run_pending.sh "$JOBS" 0 | tee -a "$LOG_FILE"

if [ -s "$RESULTS_DIR/FAILED.txt" ]; then
  log "ERROR: $(wc -l < "$RESULTS_DIR/FAILED.txt") run(s) failed — see $RESULTS_DIR/FAILED.txt"
  exit 1
fi
N_SUMMARIES=$(find "$RESULTS_DIR" -name summary.csv | wc -l | tr -d ' ')
if [ "$N_SUMMARIES" -ne "$TOTAL" ]; then
  log "ERROR: expected $TOTAL summaries, found $N_SUMMARIES"; exit 1
fi
log "All $TOTAL runs finished."

# 6. Analysis (also re-validates every final schedule with the Python reference)
python3 scripts/analyze_results.py "$RESULTS_DIR" "$DATA_DIR" 2>&1 | tee -a "$LOG_FILE"
log "DONE"
date '+%Y-%m-%d %H:%M:%S' > "$RESULTS_DIR/DONE.log"
