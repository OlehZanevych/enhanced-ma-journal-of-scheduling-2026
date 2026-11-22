#!/usr/bin/env bash
# run_experiments.sh — preflight, build, test, run all experiments, analyse.
# Works with the macOS system Bash (3.2) and with Linux.
#
# Study: 5 instances x 3 configurations (ga_only, ma_basic, ma_adaptive)
#        + fixed-rate ablation (instances 3-4 x p_LS = 0.15, 0.60, 1.00),
#        NUM_SEEDS seeds each (default 20 -> 420 runs), in a seeded random order.
#
# Usage (from any directory):
#   scripts/run_experiments.sh            # new study into an EMPTY results directory
#   FRESH=1  scripts/run_experiments.sh   # delete an existing results directory first
#   RESUME=1 scripts/run_experiments.sh   # continue an interrupted study (same solver, data,
#                                          # binary, budget and JOBS as recorded in the manifest)
#
# Settings (environment variables, defaults in brackets):
#   PYTHON      Python with NumPy          [.venv/bin/python if present, else python3]
#   CXX         C++17 compiler             [clang++ if available, else g++]
#   JOBS        parallel solver processes  [1 — recommended for timing measurements]
#   NUM_SEEDS   runs per configuration     [20 -> seeds 1000..1019]
#   MAX_ITER    generation budget          [5000]
#   RESULTS_DIR output directory           [results]
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

JOBS_GIVEN="${JOBS:-}"
RESULTS_DIR="${RESULTS_DIR:-results}"
BUILD_DIR="build"
DATA_DIR="data"
JOBS="${JOBS:-1}"
NUM_SEEDS="${NUM_SEEDS:-20}"
MAX_ITER="${MAX_ITER:-5000}"
FRESH="${FRESH:-0}"
RESUME="${RESUME:-0}"
CXXFLAGS="-std=c++17 -O3 -Wall -Wextra"
if [ -z "${PYTHON:-}" ]; then
  if [ -x ".venv/bin/python" ]; then PYTHON=".venv/bin/python"; else PYTHON="python3"; fi
fi
if [ -z "${CXX:-}" ]; then
  if command -v clang++ >/dev/null 2>&1; then CXX="clang++"; else CXX="g++"; fi
fi

die() { echo "ERROR: $*" >&2; exit 1; }

# ── 1. Preflight (no files are created, deleted or modified here) ──────────
echo "Preflight checks ..."
for x in "$JOBS" "$NUM_SEEDS" "$MAX_ITER"; do
  case "$x" in ''|*[!0-9]*|0) die "JOBS, NUM_SEEDS and MAX_ITER must be positive integers" ;; esac
done
[ "$FRESH" = 1 ] && [ "$RESUME" = 1 ] && die "use either FRESH=1 or RESUME=1, not both"
for s in scripts/run_experiments.sh scripts/run_pending.sh; do
  bash -n "$s" || die "shell syntax error in $s"
done
command -v "$CXX" >/dev/null 2>&1 || die "compiler '$CXX' not found (set CXX=...)"
command -v "$PYTHON" >/dev/null 2>&1 || [ -x "$PYTHON" ] || die "Python '$PYTHON' not found (set PYTHON=...)"
"$PYTHON" -B -c 'import numpy' 2>/dev/null || die "NumPy is not available for '$PYTHON'.
  Create a project environment:   python3 -m venv .venv && .venv/bin/python -m pip install numpy
  (the script uses .venv/bin/python automatically) or set PYTHON=/path/to/python-with-numpy"
for v in 0 1 2 3 4; do
  [ -f "$DATA_DIR/variant$v/meta.csv" ] && [ -f "$DATA_DIR/variant$v/requirements.csv" ] \
    || die "missing input data $DATA_DIR/variant$v"
done
if [ -d "$RESULTS_DIR" ] && [ -n "$(ls -A "$RESULTS_DIR" 2>/dev/null)" ]; then
  if [ "$RESUME" = 1 ]; then
    [ -f "$RESULTS_DIR/manifest.json" ] && [ -f "$RESULTS_DIR/jobs.txt" ] \
      || die "$RESULTS_DIR has no manifest.json/jobs.txt — cannot resume"
  elif [ "$FRESH" != 1 ]; then
    die "$RESULTS_DIR is not empty. Use RESUME=1 to continue it, FRESH=1 to delete it,
  or RESULTS_DIR=<new directory> to keep it."
  fi
elif [ "$RESUME" = 1 ]; then
  die "nothing to resume in $RESULTS_DIR"
fi
echo "  compiler: $("$CXX" --version 2>/dev/null | head -1)"
echo "  python:   $("$PYTHON" -B -c 'import sys, numpy; print(sys.version.split()[0], "NumPy", numpy.__version__)')"
echo "  study:    $NUM_SEEDS seeds per configuration, $MAX_ITER generations, $JOBS parallel process(es)"

# Keep the Mac awake while this script runs (no effect elsewhere).
if command -v caffeinate >/dev/null 2>&1; then caffeinate -i -w $$ & fi

# ── 2. Results directory, build and tests ───────────────────────────────────
if [ "$FRESH" = 1 ] && [ -d "$RESULTS_DIR" ]; then
  echo "Deleting existing $RESULTS_DIR (FRESH=1) ..."
  rm -rf "$RESULTS_DIR"
fi
mkdir -p "$RESULTS_DIR" "$BUILD_DIR"
LOG_FILE="$RESULTS_DIR/run.log"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"; }

if [ "$RESUME" = 1 ]; then
  log "Resuming study in $RESULTS_DIR"
  [ -x "$BUILD_DIR/schedule" ] || die "missing $BUILD_DIR/schedule — cannot resume with the same binary"
  "$PYTHON" -B scripts/make_manifest.py check "$RESULTS_DIR" "$PROJECT_DIR" "$BUILD_DIR" "$DATA_DIR" \
    | tee -a "$LOG_FILE"
  MAX_ITER=$("$PYTHON" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["study"]["max_iter"])' "$RESULTS_DIR/manifest.json")
  # A resumed study keeps the recorded number of parallel processes (timing comparability).
  REC_JOBS=$("$PYTHON" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["study"]["parallel_jobs"])' "$RESULTS_DIR/manifest.json")
  if [ -n "$JOBS_GIVEN" ] && [ "$JOBS_GIVEN" != "$REC_JOBS" ]; then
    die "this study was started with JOBS=$REC_JOBS; resume it with the same value"
  fi
  JOBS="$REC_JOBS"
else
  log "New study in $RESULTS_DIR"
  log "Building with $CXX $CXXFLAGS ..."
  "$CXX" $CXXFLAGS -I src -o "$BUILD_DIR/schedule"      src/schedule.cpp
  "$CXX" -std=c++17 -O2 -Wall -Wextra -I src -o "$BUILD_DIR/generate"      src/generate.cpp
  "$CXX" -std=c++17 -O2 -Wall -Wextra -I src -o "$BUILD_DIR/tests"         tests/test_main.cpp
  "$CXX" -std=c++17 -O2 -Wall -Wextra -I src -o "$BUILD_DIR/eval_schedule" tests/eval_schedule.cpp
  log "Running tests ..."
  "$BUILD_DIR/tests" 2>&1 | tee -a "$LOG_FILE"
  "$PYTHON" -B tests/crosscheck_evaluator.py 40 2>&1 | tee -a "$LOG_FILE"
  # The input data are fixed files; the generator is only used to confirm that
  # it reproduces them on this machine (the files themselves are not changed).
  GEN_TMP="$BUILD_DIR/generated_check"
  rm -rf "$GEN_TMP"
  "$BUILD_DIR/generate" "$GEN_TMP" > /dev/null
  for v in 0 1 2 3 4; do
    for f in meta.csv requirements.csv; do
      cmp -s "$GEN_TMP/variant$v/$f" "$DATA_DIR/variant$v/$f" \
        || log "WARNING: generator output differs from $DATA_DIR/variant$v/$f (the fixed data files are used)"
    done
  done
  rm -rf "$GEN_TMP"
  "$PYTHON" -B scripts/make_manifest.py create "$RESULTS_DIR" "$PROJECT_DIR" "$BUILD_DIR" "$DATA_DIR" \
    "$NUM_SEEDS" "$MAX_ITER" "$JOBS" "$CXX" "$CXXFLAGS" | tee -a "$LOG_FILE"
fi

# ── 3. Runs ─────────────────────────────────────────────────────────────────
TOTAL=$(wc -l < "$RESULTS_DIR/jobs.txt" | tr -d ' ')
log "Running $TOTAL runs (already completed runs are skipped) ..."
if ! bash scripts/run_pending.sh "$RESULTS_DIR" "$BUILD_DIR" "$DATA_DIR" "$MAX_ITER" "$JOBS" 2>&1 | tee -a "$LOG_FILE"; then
  log "Some runs failed (see $RESULTS_DIR/FAILED.txt). Fix the cause and rerun with RESUME=1."
  exit 1
fi
log "All $TOTAL runs completed."

# ── 4. Analysis (validates every run against the plan and the Python reference)
"$PYTHON" -B scripts/analyze_results.py "$RESULTS_DIR" "$DATA_DIR" > "$RESULTS_DIR/analysis_console.txt" 2>&1 \
  || { tail -20 "$RESULTS_DIR/analysis_console.txt"; die "analysis or validation failed — see $RESULTS_DIR/analysis_console.txt"; }
log "Analysis written to $RESULTS_DIR/analysis.txt, analysis.json, figures/ and latex/"
date '+%Y-%m-%d %H:%M:%S' > "$RESULTS_DIR/DONE.log"
log "DONE"
