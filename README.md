# Enhanced Memetic Algorithm for University Course Timetabling

C++ implementation of an enhanced Memetic Algorithm (MA) for the University Course Timetabling Problem (UCTP), with multi-seed experimental framework and statistical analysis.

## Problem

The UCTP assigns courses to timeslots and rooms while satisfying:

- **Hard constraints**: no lecturer, student group, or room double-booked at the same timeslot
- **Soft constraints**: minimize idle time gaps (windows) in lecturer and student daily schedules

The objective function is a weighted penalty: f(σ) = Σ βᵢ · Πᵢ(σ)^αᵢ, where Πᵢ counts violations for constraint i.

## Algorithm

Three modes are compared:

| Mode | Description |
|---|---|
| `ga_only` | Baseline GA: 3-parent crossover, adaptive mutation, tournament selection, elitism, restart |
| `ma_basic` | GA + fixed-rate local search (30% of mutants per iteration) |
| `ma_adaptive` | GA + adaptive LS probability (increases on improvement, decays otherwise) |

### Local search features

- **Two-phase design**: Phase 1 repairs hard constraint violations (overlap repair with 3 neighbourhoods: reassign, swap, chain move). Phase 2 reduces window gaps (limited to a few moves per call to leave work for the GA).
- **Simulated annealing acceptance** within overlap repair to escape local optima
- **Tabu mechanism** to prevent cycling
- **Selective application**: LS is applied to the worst-scoring mutants, preserving diversity in better individuals

### Test instances

Five problem scales with increasing constraint tightness:

| Variant | V (classes) | L (lecturers) | G (groups) | A (rooms) | Room utilization |
|---|---|---|---|---|---|
| 0 | 30 | 8 | 6 | 5 | 20% |
| 1 | 60 | 12 | 10 | 8 | 25% |
| 2 | 120 | 20 | 15 | 10 | 40% |
| 3 | 250 | 35 | 25 | 15 | 56% |
| 4 | 500 | 60 | 40 | 20 | 83% |

## Project structure

```
├── src/
│   ├── types.h            # Timetable model (Gene, Schedule, Problem)
│   ├── fitness.h           # Objective function and ScheduleIndex
│   ├── local_search.h      # Multi-neighbourhood LS with SA + tabu
│   ├── ma.h                # Memetic Algorithm main loop
│   ├── schedule.cpp        # Experiment driver
│   └── generate.cpp        # Test data generator
├── scripts/
│   ├── run_experiments.sh  # Full experiment pipeline (build → generate → run → analyze)
│   └── analyze_results.py  # Statistical analysis (mean±std, Wilcoxon tests)
├── CMakeLists.txt
└── .gitignore
```

Generated at runtime (gitignored):
```
├── build/                  # Compiled binaries
├── data/                   # Generated test instances
│   └── variant{0..4}/     # meta.csv + requirements.csv per variant
└── results/                # Experiment outputs
    ├── v{0..4}_{mode}/
    │   └── seed{N}/       # iterations.csv, summary.csv, schedule.csv
    ├── analysis.csv        # Machine-readable statistics
    ├── analysis.txt        # Human-readable report with Wilcoxon tests
    └── run.log             # Full experiment log
```

## Building and running

### Prerequisites

- C++17 compiler (clang++ or g++)
- Python 3 (for analysis script, no external dependencies)

### Quick start

```bash
# Run all experiments (5 variants × 3 modes × 25 seeds = 375 runs)
./scripts/run_experiments.sh
```

This builds the executables, generates test data, runs all experiments, and produces the statistical analysis. Expected runtime: ~2 hours.

### Manual usage

```bash
# Build
mkdir -p build
clang++ -std=c++17 -O2 -Wall -I src -o build/generate src/generate.cpp
clang++ -std=c++17 -O3 -Wall -I src -o build/schedule src/schedule.cpp

# Generate test data
build/generate data

# Run a single experiment
build/schedule <variant 0-4> <mode 0-2> <seed> [data_dir] [results_dir]
# Example: variant 2, ma_adaptive, seed 1000
build/schedule 2 2 1000 data results

# Analyze results
python3 scripts/analyze_results.py results
```

## License

This code accompanies a scientific article. See the article for full algorithmic details.
