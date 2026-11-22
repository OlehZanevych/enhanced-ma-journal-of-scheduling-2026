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
│   ├── ma.h               # GA / MA main loop, parameter validation
│   ├── io.h               # strict loading of instance files
│   ├── schedule.cpp       # experiment driver (one run)
│   └── generate.cpp       # deterministic test-data generator
├── tests/
│   ├── test_main.cpp            # unit tests (objective, index, LS, operators, restarts, input)
│   ├── eval_schedule.cpp        # prints the C++ objective of a schedule CSV
│   └── crosscheck_evaluator.py  # C++ evaluator vs independent Python reference
├── scripts/
│   ├── run_experiments.sh  # full study: preflight → build → tests → runs → analysis
│   ├── run_pending.sh      # resumable runner (runs the incomplete jobs of a study)
│   ├── make_manifest.py    # run plan (shuffled job order) and provenance manifest
│   ├── reference_eval.py   # independent Python implementation of the objective
│   └── analyze_results.py  # validation, paired statistics, LaTeX tables, PGF figures
├── data/variant{0..4}/     # fixed input instances (meta.csv, requirements.csv)
├── results/                # outputs of a study (created by run_experiments.sh)
├── CMakeLists.txt
└── LICENSE                 # MIT License
```

A study directory contains `manifest.json` (environment, parameters, SHA-256 hashes of all
sources, data and the compiled solver), `jobs.txt` (the planned runs in their execution order),
`v<k>_<mode>/seed<N>/` with `iterations.csv`, `summary.csv` and `schedule.csv` for every run,
and the analysis outputs `analysis.txt`, `analysis.json`, `figures/*.pgf` and `latex/*.tex`.
Each run is written to `seed<N>.partial/` and renamed only when all of its files are complete.
`manifest.json` describes the sources used **when the runs were executed** and is never
rewritten. Each analysis run writes `analysis_provenance.json` with the hashes of the analysis
code and of every generated output, so later post-processing changes (e.g. table formatting) are
recorded separately from the experiment provenance.

## Running the experiments

Prerequisites: a C++17 compiler (Apple Clang or g++), Python 3 with NumPy, and Bash
(the macOS system Bash 3.2 is sufficient).

```bash
cd enhanced-ma-mathematical-modeling-and-computing-2026

# one-time: Python environment with NumPy (used automatically by the scripts)
python3 -m venv .venv
.venv/bin/python -m pip install numpy

# full study: 20 seeds x 21 configurations = 420 runs, one solver process at a time
./scripts/run_experiments.sh
```

The script first checks the compiler, Python/NumPy, the input files and the shell scripts, and
refuses to write into a non-empty results directory. It then builds the programs, runs the unit
tests and the evaluator cross-check, records the manifest, executes all runs in a seeded random
order (keeping a Mac awake with `caffeinate`), validates every run and writes the analysis.

Options (environment variables): `JOBS` (parallel solver processes, default 1 — keep 1 for
timing measurements), `NUM_SEEDS` (default 20), `MAX_ITER` (default 5000), `RESULTS_DIR`
(default `results`), `PYTHON`, `CXX`, `FRESH=1` (delete an existing results directory first),
`RESUME=1` (continue an interrupted study; the solver sources, data, binary, budget and `JOBS`
must match the manifest — changed tests or scripts are only reported). Use `run_experiments.sh`
for resuming; `run_pending.sh` is a low-level helper without these checks.

Single run and analysis by hand:

```bash
clang++ -std=c++17 -O3 -I src -o build/schedule src/schedule.cpp
build/schedule <variant 0-4> <mode 0-5> <seed> [data_dir] [results_dir] [max_iter]
.venv/bin/python scripts/analyze_results.py results data
```

### Study reported in the article

420 runs (20 seeds × 21 configurations), executed one at a time on a 16-inch MacBook Pro (2024,
Mac16,5) with an Apple M4 Max (14-core CPU) and 36 GB of memory, macOS 15.1, Apple Clang 16.0.0
(`-std=c++17 -O3`), on mains power. The exact environment, parameters and file hashes are recorded
in `results/manifest.json`.

### Statistical analysis

Runs with the same seed start from the same initial population, so configurations are compared
**paired by seed** with the exact two-sided Wilcoxon signed-rank test (mid-ranks for ties, zero
differences dropped) and the paired probability of superiority (ties counted as one half).
Holm's correction is applied within three declared families: the 15 main comparisons of final
values, the 6 equal-time comparisons and the 8 fixed-rate-versus-adaptive ablation comparisons.

## License

Released under the MIT License; see [LICENSE](LICENSE).
