#!/usr/bin/env bash
# run_pending.sh — runs the jobs listed in results/jobs.txt whose summary.csv
# does not exist yet (resumable). Used by run_experiments.sh; can also be
# called repeatedly with a launch deadline on machines that limit the length
# of a session.
#
# Usage: ./scripts/run_pending.sh [jobs] [launch_deadline_seconds]
#   No job is STARTED after the deadline (0 = no deadline); running jobs finish.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

JOBS="${1:-1}"
DEADLINE="${2:-0}"
export BUILD_DIR="build" DATA_DIR="data" RESULTS_DIR="results"
export START_TS="$(date +%s)" DEADLINE

pending() {
  while read -r v m s; do
    name=$(case $m in 0) echo ga_only;; 1) echo ma_basic;; 2) echo ma_adaptive;;
                      3) echo ma_fixed015;; 4) echo ma_fixed060;; 5) echo ma_fixed100;; esac)
    [ -f "$RESULTS_DIR/v${v}_${name}/seed${s}/summary.csv" ] || echo "$v $m $s"
  done < "$RESULTS_DIR/jobs.txt"
}

run_one() {
  if [ "$DEADLINE" -gt 0 ] && [ $(( $(date +%s) - START_TS )) -gt "$DEADLINE" ]; then exit 0; fi
  "$BUILD_DIR/schedule" "$1" "$2" "$3" "$DATA_DIR" "$RESULTS_DIR" >> "$RESULTS_DIR/runs.log" 2>&1 \
    || echo "$1 $2 $3" >> "$RESULTS_DIR/FAILED.txt"
}
export -f run_one

pending | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _
echo "pending after this pass: $(pending | wc -l | tr -d ' ')"
