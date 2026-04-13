#!/usr/bin/env python3
"""analyze_results.py — Statistical analysis of multi-seed MA experiment results.

Reads results/<variant>_<mode>/seed<N>/summary.csv files,
computes mean ± std for each (variant, mode) configuration,
performs Wilcoxon rank-sum tests between modes,
and outputs results/analysis.csv + results/analysis.txt.
"""

import os
import csv
import math
from collections import defaultdict
from pathlib import Path

import sys

RESULTS_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
MODES = ["ga_only", "ma_basic", "ma_adaptive"]
VARIANTS = range(5)


def load_summaries():
    """Load all summary.csv files into a dict keyed by (variant, mode)."""
    data = defaultdict(list)
    for v in VARIANTS:
        for mode in MODES:
            mode_dir = RESULTS_DIR / f"v{v}_{mode}"
            if not mode_dir.exists():
                continue
            for seed_dir in sorted(mode_dir.iterdir()):
                if not seed_dir.is_dir() or not seed_dir.name.startswith("seed"):
                    continue
                summary_file = seed_dir / "summary.csv"
                if not summary_file.exists():
                    continue
                with open(summary_file) as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        data[(v, mode)].append({
                            "seed": int(row["seed"]),
                            "V": int(row["V"]),
                            "score": float(row["final_best_score"]),
                            "iters": int(row["iterations_run"]),
                            "time": float(row["total_time_sec"]),
                            "converged": int(row["converged"]),
                            "restarts": int(row["restarts_count"]),
                            "avg_iter_time": float(row["avg_iter_time_sec"]),
                        })
    return data


def mean_std(values):
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mu = sum(values) / n
    if n == 1:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in values) / (n - 1)
    return mu, math.sqrt(var)


def median(values):
    s = sorted(values)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2


def wilcoxon_rank_sum(x, y):
    """Simple Wilcoxon rank-sum (Mann-Whitney U) test.
    Returns U statistic and approximate two-sided p-value (normal approx).
    """
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan"), float("nan")

    combined = [(v, "x") for v in x] + [(v, "y") for v in y]
    combined.sort(key=lambda t: t[0])

    # Assign ranks with tie handling
    ranks = [0.0] * len(combined)
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j

    r_x = sum(ranks[i] for i in range(len(combined)) if combined[i][1] == "x")
    u_x = r_x - nx * (nx + 1) / 2
    u_y = nx * ny - u_x
    u = min(u_x, u_y)

    # Normal approximation
    mu_u = nx * ny / 2
    sigma_u = math.sqrt(nx * ny * (nx + ny + 1) / 12)
    if sigma_u == 0:
        return u, 1.0
    z = (u - mu_u) / sigma_u
    # Two-sided p-value from z (using approximation)
    p = 2 * (1 - _norm_cdf(abs(z)))
    return u, p


def _norm_cdf(x):
    """Approximation of standard normal CDF."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def analyze(data):
    """Compute statistics and return structured results."""
    stats = {}
    for (v, mode), runs in sorted(data.items()):
        scores = [r["score"] for r in runs]
        times = [r["time"] for r in runs]
        iters = [r["iters"] for r in runs]
        conv = sum(r["converged"] for r in runs)

        s_mean, s_std = mean_std(scores)
        t_mean, t_std = mean_std(times)
        i_mean, i_std = mean_std(iters)

        stats[(v, mode)] = {
            "V": runs[0]["V"],
            "n": len(runs),
            "score_mean": s_mean,
            "score_std": s_std,
            "score_median": median(scores),
            "score_min": min(scores),
            "score_max": max(scores),
            "time_mean": t_mean,
            "time_std": t_std,
            "iters_mean": i_mean,
            "iters_std": i_std,
            "converged": conv,
            "conv_rate": conv / len(runs) if runs else 0,
            "scores": scores,
        }
    return stats


def write_csv(stats):
    out = RESULTS_DIR / "analysis.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "variant", "V", "mode", "n",
            "score_mean", "score_std", "score_median", "score_min", "score_max",
            "time_mean", "time_std",
            "iters_mean", "iters_std",
            "converged", "conv_rate",
        ])
        for (v, mode), s in sorted(stats.items()):
            w.writerow([
                v, s["V"], mode, s["n"],
                f"{s['score_mean']:.2f}", f"{s['score_std']:.2f}",
                f"{s['score_median']:.2f}", f"{s['score_min']:.2f}", f"{s['score_max']:.2f}",
                f"{s['time_mean']:.3f}", f"{s['time_std']:.3f}",
                f"{s['iters_mean']:.1f}", f"{s['iters_std']:.1f}",
                s["converged"], f"{s['conv_rate']:.2f}",
            ])
    print(f"Saved {out}")


def write_report(stats):
    out = RESULTS_DIR / "analysis.txt"
    lines = []

    def add(s=""):
        lines.append(s)

    add("=" * 80)
    add("ENHANCED MEMETIC ALGORITHM — STATISTICAL ANALYSIS")
    add("=" * 80)
    add()

    # ── Summary table ────────────────────────────────────────────────────
    add("1. SUMMARY TABLE (mean ± std over N seeds)")
    add()
    add(f"{'Var':>3} {'V':>4} {'Mode':<14} {'N':>3} {'Score':>18} {'Median':>8} "
        f"{'Min':>8} {'Max':>8} {'Time(s)':>14} {'Conv':>6}")
    add("-" * 100)

    for v in VARIANTS:
        for mode in MODES:
            key = (v, mode)
            if key not in stats:
                continue
            s = stats[key]
            add(f"{v:>3} {s['V']:>4} {mode:<14} {s['n']:>3} "
                f"{s['score_mean']:>8.1f} ± {s['score_std']:<7.1f} "
                f"{s['score_median']:>8.1f} {s['score_min']:>8.1f} {s['score_max']:>8.1f} "
                f"{s['time_mean']:>6.2f} ± {s['time_std']:<5.2f} "
                f"{s['converged']:>3}/{s['n']}")
        add()

    # ── Pairwise Wilcoxon tests ──────────────────────────────────────────
    add()
    add("2. PAIRWISE WILCOXON RANK-SUM TESTS (p-values)")
    add()
    add(f"{'Var':>3} {'V':>4} {'Comparison':<30} {'U':>10} {'p-value':>10} {'Sig':>5}")
    add("-" * 70)

    pairs = [
        ("ga_only", "ma_basic"),
        ("ga_only", "ma_adaptive"),
        ("ma_basic", "ma_adaptive"),
    ]
    for v in VARIANTS:
        for m1, m2 in pairs:
            k1, k2 = (v, m1), (v, m2)
            if k1 not in stats or k2 not in stats:
                continue
            s1, s2 = stats[k1]["scores"], stats[k2]["scores"]
            u, p = wilcoxon_rank_sum(s1, s2)
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            V = stats[k1]["V"]
            add(f"{v:>3} {V:>4} {m1+' vs '+m2:<30} {u:>10.1f} {p:>10.4f} {sig:>5}")
        add()

    # ── Overhead analysis ────────────────────────────────────────────────
    add()
    add("3. PER-ITERATION OVERHEAD (mean time ratio vs ga_only)")
    add()
    add(f"{'Var':>3} {'V':>4} {'ga_only(s)':>12} {'ma_basic':>14} {'ma_adaptive':>14}")
    add("-" * 55)

    for v in VARIANTS:
        ga_key = (v, "ga_only")
        if ga_key not in stats:
            continue
        ga_time = stats[ga_key]["time_mean"] / stats[ga_key]["iters_mean"] if stats[ga_key]["iters_mean"] > 0 else 0
        parts = [f"{v:>3} {stats[ga_key]['V']:>4} {ga_time:>12.5f}"]
        for mode in ["ma_basic", "ma_adaptive"]:
            key = (v, mode)
            if key not in stats or stats[key]["iters_mean"] == 0:
                parts.append(f"{'N/A':>14}")
                continue
            m_time = stats[key]["time_mean"] / stats[key]["iters_mean"]
            ratio = m_time / ga_time if ga_time > 0 else 0
            parts.append(f"{m_time:.5f} ({ratio:.2f}x)")
        add("  ".join(parts))
    add()

    # ── Convergence rate ─────────────────────────────────────────────────
    add()
    add("4. CONVERGENCE RATE (fraction of runs reaching score=0)")
    add()
    add(f"{'Var':>3} {'V':>4} {'ga_only':>10} {'ma_basic':>10} {'ma_adaptive':>12}")
    add("-" * 50)

    for v in VARIANTS:
        parts = [f"{v:>3}"]
        V_str = ""
        for mode in MODES:
            key = (v, mode)
            if key not in stats:
                parts.append(f"{'N/A':>10}")
                continue
            s = stats[key]
            V_str = f"{s['V']:>4}"
            parts.append(f"{s['converged']:>3}/{s['n']}")
        add(f"{parts[0]} {V_str} {'':>4}".rstrip() + "  ".join(parts[1:]))
    add()

    report = "\n".join(lines)
    with open(out, "w") as f:
        f.write(report)
    print(f"Saved {out}")
    print()
    print(report)


def main():
    data = load_summaries()
    if not data:
        print("No results found in results/ directory.")
        return

    total_runs = sum(len(v) for v in data.values())
    configs = len(data)
    print(f"Loaded {total_runs} runs across {configs} configurations.")

    stats = analyze(data)
    write_csv(stats)
    write_report(stats)


if __name__ == "__main__":
    main()
