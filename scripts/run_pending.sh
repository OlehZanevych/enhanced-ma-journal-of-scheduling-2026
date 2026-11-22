#!/usr/bin/env bash
# run_pending.sh — runs every job of <results_dir>/jobs.txt whose output
# directory is not complete yet (resumable). Compatible with macOS Bash 3.2.
#
# Usage: scripts/run_pending.sh <results_dir> <build_dir> <data_dir> <max_iter> [jobs]
#   jobs = number of solver processes run at the same time (default 1).
# Low-level helper: it does NOT check the manifest (sources, data, binary, budget).
# To resume a study use  RESUME=1 scripts/run_experiments.sh , which performs these checks.
# Exit status: 0 if every job of this pass succeeded, 1 otherwise
# (failed jobs are listed in <results_dir>/FAILED.txt).
set -euo pipefail

if [ "$#" -lt 4 ] || [ "$#" -gt 5 ]; then
  echo "Usage: $0 <results_dir> <build_dir> <data_dir> <max_iter> [jobs]" >&2
  exit 2
fi
RESULTS_DIR="$1"; BUILD_DIR="$2"; DATA_DIR="$3"; MAX_ITER="$4"; JOBS="${5:-1}"
case "$JOBS" in ''|*[!0-9]*|0) echo "jobs must be a positive integer" >&2; exit 2 ;; esac
case "$MAX_ITER" in ''|*[!0-9]*|0) echo "max_iter must be a positive integer" >&2; exit 2 ;; esac
[ -f "$RESULTS_DIR/jobs.txt" ] || { echo "missing $RESULTS_DIR/jobs.txt" >&2; exit 2; }
[ -x "$BUILD_DIR/schedule" ] || { echo "missing executable $BUILD_DIR/schedule" >&2; exit 2; }

mode_name() {
  case "$1" in
    0) echo ga_only ;;
    1) echo ma_basic ;;
    2) echo ma_adaptive ;;
    3) echo ma_fixed015 ;;
    4) echo ma_fixed060 ;;
    5) echo ma_fixed100 ;;
    *) echo "invalid mode: $1" >&2; return 1 ;;
  esac
}

# A run is complete when its final directory (renamed by the solver only after
# all outputs were written) contains the three output files.
is_complete() {
  local d="$RESULTS_DIR/v$1_$(mode_name "$2")/seed$3"
  [ -f "$d/summary.csv" ] && [ -f "$d/iterations.csv" ] && [ -f "$d/schedule.csv" ]
}

# Directories of interrupted runs are incomplete by definition: remove them
# (their jobs are pending and will be rerun).
for d in "$RESULTS_DIR"/v*_*/seed*.partial; do
  [ -d "$d" ] && rm -rf "$d"
done

PENDING="$RESULTS_DIR/pending.txt"
: > "$PENDING"
while read -r v m s; do
  [ -z "${v:-}" ] && continue
  is_complete "$v" "$m" "$s" || echo "$v $m $s" >> "$PENDING"
done < "$RESULTS_DIR/jobs.txt"
N_PENDING=$(wc -l < "$PENDING" | tr -d ' ')
echo "pending runs: $N_PENDING (parallel solver processes: $JOBS)"

FAILED="$RESULTS_DIR/FAILED.txt"
: > "$FAILED"                           # failures of this pass only
export RESULTS_DIR BUILD_DIR DATA_DIR MAX_ITER FAILED

run_one() {
  if ! "$BUILD_DIR/schedule" "$1" "$2" "$3" "$DATA_DIR" "$RESULTS_DIR" "$MAX_ITER" \
       >> "$RESULTS_DIR/runs.log" 2>&1; then
    echo "$1 $2 $3" >> "$FAILED"
    echo "FAILED: variant=$1 mode=$2 seed=$3 (see $RESULTS_DIR/runs.log)" >&2
  fi
  return 0
}
export -f run_one

if [ "$N_PENDING" -gt 0 ]; then
  if [ "$JOBS" -eq 1 ]; then
    k=0
    while read -r v m s; do
      k=$((k + 1))
      printf '[%s] run %d/%d: variant=%s mode=%s seed=%s\n' "$(date '+%H:%M:%S')" "$k" "$N_PENDING" "$v" "$(mode_name "$m")" "$s"
      run_one "$v" "$m" "$s"
    done < "$PENDING"
  else
    xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _ < "$PENDING"
  fi
fi
rm -f "$PENDING"

if [ -s "$FAILED" ]; then
  echo "$(wc -l < "$FAILED" | tr -d ' ') run(s) failed in this pass — see $FAILED" >&2
  exit 1
fi
rm -f "$FAILED"
echo "all pending runs completed"
