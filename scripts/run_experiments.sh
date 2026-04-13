#!/usr/bin/env bash
# run_experiments.sh — builds, generates data, runs all experiments (25 seeds each)
# 5 variants × 3 modes × 25 seeds = 375 runs
#
# Usage: ./scripts/run_experiments.sh   (from project root)
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

BUILD_DIR="build"
DATA_DIR="data"
RESULTS_DIR="results"
LOG_FILE="$RESULTS_DIR/run.log"
DONE_FILE="$RESULTS_DIR/DONE.log"
NUM_SEEDS=10

mkdir -p "$BUILD_DIR" "$RESULTS_DIR"
> "$LOG_FILE"

log() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
    echo "$msg" | tee -a "$LOG_FILE"
}

log "=========================================="
log "Enhanced Memetic Algorithm Experiments — START"
log "Project directory: $PROJECT_DIR"
log "Seeds: $NUM_SEEDS per configuration"
log "=========================================="

# ── 1. Build ──────────────────────────────────────────────────────────────────
log "Building executables..."
clang++ -std=c++17 -O2 -Wall -I src -o "$BUILD_DIR/generate" src/generate.cpp 2>&1 | tee -a "$LOG_FILE"
clang++ -std=c++17 -O3 -Wall -I src -o "$BUILD_DIR/schedule" src/schedule.cpp 2>&1 | tee -a "$LOG_FILE"
log "Build complete."

# ── 2. Generate input data ────────────────────────────────────────────────────
log "Generating input data (5 variants)..."
"$BUILD_DIR/generate" "$DATA_DIR" 2>&1 | tee -a "$LOG_FILE"
log "Input data generation complete."

# ── 3. Run experiments ────────────────────────────────────────────────────────
MODES=("ga_only" "ma_basic" "ma_adaptive")
TOTAL=$((5 * 3 * NUM_SEEDS))
DONE_CNT=0
FAILED=0

SEEDS=()
for ((s=0; s<NUM_SEEDS; s++)); do
    SEEDS+=($((1000 + s)))
done

for variant in 0 1 2 3 4; do
    for mode in 0 1 2; do
        MODE_STR="${MODES[$mode]}"
        log "--- variant=$variant mode=$MODE_STR ($NUM_SEEDS seeds) ---"

        for seed in "${SEEDS[@]}"; do
            DONE_CNT=$((DONE_CNT + 1))
            if "$BUILD_DIR/schedule" "$variant" "$mode" "$seed" "$DATA_DIR" "$RESULTS_DIR" 2>&1 | tee -a "$LOG_FILE"; then
                : # success
            else
                log "ERROR: variant=$variant mode=$MODE_STR seed=$seed FAILED"
                FAILED=$((FAILED + 1))
            fi
        done

        log "variant=$variant mode=$MODE_STR: $NUM_SEEDS seeds completed [$DONE_CNT/$TOTAL]"
    done
done

# ── 4. Run analysis ──────────────────────────────────────────────────────────
log "Running statistical analysis..."
python3 scripts/analyze_results.py "$RESULTS_DIR" 2>&1 | tee -a "$LOG_FILE"
log "Analysis complete."

# ── 5. Completion report ──────────────────────────────────────────────────────
log "=========================================="
log "All experiments finished: $((DONE_CNT - FAILED)) succeeded, $FAILED failed out of $TOTAL"
log "=========================================="

if [ "$FAILED" -eq 0 ]; then
    {
        echo "All $TOTAL experiments completed successfully."
        echo "Timestamp: $(date '+%Y-%m-%d %H:%M:%S')"
        echo "Seeds: ${SEEDS[*]}"
        echo ""
        echo "Analysis output: $RESULTS_DIR/analysis.csv, $RESULTS_DIR/analysis.txt"
    } | tee "$DONE_FILE"
    log "SUCCESS — see $DONE_FILE"
else
    log "WARNING — $FAILED experiment(s) failed. $DONE_FILE not written."
    exit 1
fi
