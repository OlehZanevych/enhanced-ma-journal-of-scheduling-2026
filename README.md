# Adaptive Memetic Algorithm for University Course Timetabling

C++ implementation of the genetic / memetic algorithms, data generator, experiment pipeline
and statistical analysis accompanying the article *"Adaptive Memetic Algorithm with
Multi-Neighbourhood Local Search for University Course Timetabling"* (submitted to
*Mathematical Modeling and Computing*).

## Problem

Classes (requirements) are assigned a day, a period, a room and — for fortnightly classes —
a week parity (numerator / denominator) of a two-week cycle.

- **Hard constraints** (H1–H3): no lecturer, student group or room is used by two classes that
  are held at the same day and period in the same week. Two fortnightly classes of opposite
  parity never conflict.
- **Soft constraints** (S4–S5): idle periods (windows) in the daily timetables of lecturers and
  groups, computed separately for each week on the *set* of occupied periods.

The objective is the mean of the two weekly objectives:

```
f = 1/2 Σ_w [ 150 Σ_ℓ C_ℓw² + 100 Σ_g C_gw² + 50 Σ_a C_aw² + 5 Σ_ℓ,d W_ℓdw² + 20 Σ_g,d W_gdw² ]
```

where `C_ew` is the number of conflicting class pairs of entity `e` in week `w` and `W_edw` the
number of windows of entity `e` on day `d` in week `w`. `f = 0` certifies a proven optimum.

## Algorithm

| Mode (id) | Description |
|---|---|
| `ga_only` (0) | GA: three-parent crossover, mutation of the worst genes, elitist tournament survivor selection, restarts |
| `ma_basic` (1) | GA + local search on a fixed fraction `p_LS = 0.30` of the mutants |
| `ma_adaptive` (2) | GA + local search with adaptive `p_LS` (init 0.30, +0.06 after an improvement of the best-so-far, −0.01 otherwise, bounds [0.15, 1.0], reset to 0.30 at restarts) |
| `ma_fixed015/060/100` (3/4/5) | ablation: fixed `p_LS` = 0.15 / 0.60 / 1.00 |

All memetic modes use identical local-search settings. Local search (`src/local_search.h`):

- **Phase 1 – conflict repair** (week-aware): N1 reassignment (strictly improving, tabu-aware),
  N2 two-step ejection chain (strictly improving), N3 swap with simulated-annealing acceptance
  (T0 = 10, cooling 0.92 per Phase-1 iteration); FIFO tabu list of 7 vacated placements; returns
  the visited state with the smallest total overlap.
- **Phase 2 – bounded window reduction**: at most 5 attempts on feasible schedules; only
  relocations with a strictly negative exact change of the weighted soft cost are accepted.
- **Selective application**: LS is applied to the `max(1, floor(p_LS · 20))` highest-penalty
  mutants of each generation (20 mutants = one per parent; no cap).

## Project structure

```
├── src/
│   ├── types.h            # timetable model (Gene, Schedule, Problem, week masks)
│   ├── fitness.h          # week-aware ScheduleIndex, objective, local surrogate
│   ├── local_search.h     # two-phase multi-neighbourhood LS
│   ├── ma.h               # GA / MA main loop
│   ├── schedule.cpp       # experiment driver
│   └── generate.cpp       # deterministic test-data generator
├── tests/
│   ├── test_main.cpp            # unit tests (objective, index, LS, operators, restart rule)
│   ├── eval_schedule.cpp        # prints the C++ objective of a schedule CSV
│   └── crosscheck_evaluator.py  # C++ evaluator vs independent Python reference
├── scripts/
│   ├── run_experiments.sh  # full pipeline: build → tests → data → runs → analysis
│   ├── run_pending.sh      # resumable runner used by run_experiments.sh
│   ├── reference_eval.py   # independent Python implementation of the objective
│   └── analyze_results.py  # validation, statistics, PGF figures
├── data/variant{0..4}/     # generated instances (meta.csv, requirements.csv)
├── results/                # outputs of the experiments reported in the article
├── CMakeLists.txt
└── LICENSE                 # MIT License
```

`results/v<k>_<mode>/seed<N>/` contains `iterations.csv` (per-generation log, including the
`p_LS` used and the number of LS calls), `summary.csv` (final objective, components,
feasibility, LS statistics) and `schedule.csv`. `results/analysis.txt|json` and
`results/figures/*.pgf` are produced by the analysis script; `results/manifest.txt` records the
environment.

## Building and running

Prerequisites: a C++17 compiler (g++ or clang++), Python 3 with NumPy.

```bash
# full pipeline (deletes and recreates results/): 210 runs, 3 in parallel
./scripts/run_experiments.sh 3

# manual use
g++ -std=c++17 -O3 -I src -o build/schedule src/schedule.cpp
build/schedule <variant 0-4> <mode 0-5> <seed> [data_dir] [results_dir] [max_iter]
python3 scripts/analyze_results.py results data
```

The experiments reported in the article (5 instances × 3 modes × 10 seeds, plus the fixed-rate
ablation on instances 3–4) were run in the following environment (also recorded in
`results/manifest.txt`):

| Item | Value |
|---|---|
| OS | Ubuntu 22.04.5 LTS (Linux 6.8.0, aarch64) virtual machine |
| Virtual hardware | 4 vCPUs, 4 GB RAM |
| Compiler | g++ 11.4.0, `-std=c++17 -O3` |
| Analysis | Python 3.10.12, NumPy 2.2.6 |
| Execution | single-threaded runs, 3 executed concurrently |

## License

Released under the MIT License; see [LICENSE](LICENSE).
