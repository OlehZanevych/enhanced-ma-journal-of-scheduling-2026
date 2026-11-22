#!/usr/bin/env python3
"""analyze_results.py — validation and statistical analysis of the experiments.

Usage: python3 scripts/analyze_results.py [results_dir] [data_dir]

1. Validation of every run:
   * the final schedule is re-evaluated with the independent Python reference
     (scripts/reference_eval.py) and compared with summary.csv;
   * structural checks (each requirement once, bounds, periodicity preserved);
   * iteration logs: best-so-far monotone, n_LS = max(1, floor(p_LS * 20)),
     restarts after exactly 30 non-improving generations.
2. Summary statistics, exact two-sided permutation rank-sum tests (ties handled
   by mid-ranks; exact enumeration of all C(20,10) label assignments), Holm
   correction over the 15 main comparisons, Vargha-Delaney A12 effect sizes.
3. Component decomposition, per-iteration cost, equal-time comparisons.
4. PGF figures (results/figures/*.pgf) generated directly from the logs.

Outputs: results/analysis.txt, results/analysis.json, results/figures/*.pgf
"""
import csv
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference_eval as ref  # noqa: E402

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
DATA = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data")
MAIN_MODES = ["ga_only", "ma_basic", "ma_adaptive"]
ABL_MODES = ["ma_fixed015", "ma_basic", "ma_fixed060", "ma_fixed100", "ma_adaptive"]
VARIANTS = range(5)
N_MUT = 20
STAGNATION = 30
PAIRS = [("ga_only", "ma_basic"), ("ga_only", "ma_adaptive"), ("ma_basic", "ma_adaptive")]

out_lines = []


def say(s=""):
    out_lines.append(s)
    print(s)


# ── Loading ─────────────────────────────────────────────────────────────────
def load_runs():
    runs = {}
    for d in sorted(RESULTS.glob("v*_*/seed*")):
        summ = d / "summary.csv"
        if not summ.exists():
            continue
        with open(summ) as f:
            row = next(csv.DictReader(f))
        it = np.genfromtxt(d / "iterations.csv", delimiter=",", names=True, dtype=None,
                           encoding=None)
        it = np.atleast_1d(it)
        key = (int(row["variant"]), row["mode"])
        runs.setdefault(key, []).append({"dir": d, "row": row, "it": it})
    for k in runs:
        runs[k].sort(key=lambda r: int(r["row"]["seed"]))
    return runs


def f(r, name):
    return float(r["row"][name])


# ── Validation ──────────────────────────────────────────────────────────────
def validate(runs):
    problems = {v: ref.load_problem(str(DATA / f"variant{v}")) for v in VARIANTS}
    n_ok = n = 0
    issues = []
    for (v, mode), lst in runs.items():
        meta, reqs = problems[v]
        for r in lst:
            n += 1
            sched = ref.load_schedule(r["dir"] / "schedule.csv")
            ok = True
            try:
                ref.validate(meta, reqs, sched)
            except AssertionError as e:
                ok = False; issues.append(f"{r['dir']}: structure {e}")
            res = ref.evaluate(meta, reqs, sched)
            for a, b in (("total", "final_best_score"), ("h1", "h1_lec"), ("h2", "h2_grp"),
                         ("h3", "h3_room"), ("s4", "s4_lec_win"), ("s5", "s5_grp_win"),
                         ("conflict_pairs", "conflict_pairs"), ("lec_windows", "lec_windows"),
                         ("grp_windows", "grp_windows")):
                if abs(res[a] - f(r, b)) > 1e-3:
                    ok = False; issues.append(f"{r['dir']}: {a} ref={res[a]} cpp={f(r, b)}")
            if (res["conflict_pairs"] == 0) != (int(r["row"]["feasible"]) == 1):
                ok = False; issues.append(f"{r['dir']}: feasibility flag")
            it = r["it"]
            best = it["best_score"]
            if np.any(np.diff(best) > 1e-9):
                ok = False; issues.append(f"{r['dir']}: best not monotone")
            p = it["ls_prob_used"]
            exp_nls = np.where(p > 0, np.maximum(1, np.floor(p * N_MUT + 1e-9)), 0)
            if np.any(exp_nls != it["n_ls"]):
                ok = False; issues.append(f"{r['dir']}: n_ls rule")
            # Generation 1 is compared with the (unlogged) initial population, so
            # whether it improved is unknown: the count may be one lower until the
            # first observed improvement or restart.
            since, uncertain = 0, True
            for k in range(len(it)):
                if k > 0:
                    if best[k] < best[k - 1] - 1e-12:
                        since, uncertain = 0, False
                    else:
                        since += 1
                if it["restart"][k] == 1:
                    if not (since == STAGNATION or (uncertain and since == STAGNATION - 1)):
                        ok = False; issues.append(f"{r['dir']}: restart after {since} at {k+1}")
                    since, uncertain = 0, False
                elif since >= STAGNATION:
                    ok = False; issues.append(f"{r['dir']}: missing restart at {k+1}")
            n_ok += ok
    say(f"VALIDATION: {n_ok}/{n} runs passed all checks "
        "(reference objective, structure, monotone archive, n_LS rule, restart rule)")
    for s in issues[:20]:
        say("  " + s)
    return n_ok == n


# ── Statistics ──────────────────────────────────────────────────────────────
def mean_sd(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def midranks(z):
    order = np.argsort(z, kind="mergesort")
    ranks = np.empty(len(z))
    zs = z[order]
    i = 0
    while i < len(z):
        j = i
        while j < len(z) and zs[j] == zs[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


_COMB = {}


def perm_ranksum(x, y):
    """Exact two-sided permutation p-value of the rank-sum statistic (mid-ranks)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    z = np.concatenate([x, y])
    r = midranks(z)
    key = (nx, ny)
    if key not in _COMB:
        _COMB[key] = np.array(list(combinations(range(nx + ny), nx)), dtype=np.int16)
    idx = _COMB[key]
    sums = r[idx].sum(axis=1)
    center = nx * (nx + ny + 1) / 2.0
    obs = abs(r[:nx].sum() - center)
    return float(np.mean(np.abs(sums - center) >= obs - 1e-9))


def a12(x, y):
    """Vargha-Delaney A: probability that a run of y is better (lower) than one of x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(x) * len(y)))


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def incumbent_at(it, t):
    """Best-so-far score at wall-clock time t (stepwise; final value carried forward)."""
    ct = it["cumul_time_sec"]
    k = np.searchsorted(ct, t, side="right") - 1
    if k < 0:
        return math.nan
    return float(it["best_score"][k])


def score_at_iter(it, k):
    """Best-so-far after iteration k (terminated runs carry their final value)."""
    if k <= len(it):
        return float(it["best_score"][k - 1])
    return float(it["best_score"][-1])


# ── PGF output ──────────────────────────────────────────────────────────────
def pgf_convergence(runs, v, path, ymin):
    grid = sorted(set([1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700,
                       1000, 1500, 2000, 3000, 4000, 5000]))
    styles = {"ga_only": "blue, mark=square*", "ma_basic": "red, mark=triangle*",
              "ma_adaptive": "green!60!black, mark=o"}
    lines = [f"% Generated by scripts/analyze_results.py from results/v{v}_*/seed*/iterations.csv",
             "% Mean (over 10 runs) of the best-so-far objective after each generation (runs that stopped at f = 0 contribute 0).",
             "\\begin{tikzpicture}", "\\begin{axis}[",
             "    width=\\textwidth, height=5.6cm,",
             "    xlabel={Generation}, ylabel={Mean best objective},",
             "    xmode=log, ymode=log, xmin=1, xmax=5000,",
             f"    ymin={ymin},",
             "    legend style={at={(0.97,0.97)}, anchor=north east, font=\\scriptsize},",
             "    tick label style={font=\\scriptsize}, label style={font=\\small},",
             "    grid=major, grid style={gray!30}, thick]"]
    for mode in MAIN_MODES:
        pts = []
        for k in grid:
            vals = [score_at_iter(r["it"], k) for r in runs[(v, mode)]]
            pts.append(f"({k},{max(np.mean(vals), ymin):.1f})")
        lines.append(f"\\addplot[{styles[mode]}, mark size=1.4pt] coordinates {{")
        lines.append("    " + " ".join(pts))
        lines.append("};")
        lines.append(f"\\addlegendentry{{{mode.replace('_', chr(92) + '_')}}}")
    lines += ["\\end{axis}", "\\end{tikzpicture}"]
    path.write_text("\n".join(lines) + "\n")


def pgf_lsprob(runs, path):
    grid = sorted(set(np.unique(np.round(np.logspace(0, math.log10(5000), 60)).astype(int))))
    styles = {3: "blue, thick", 4: "red, dashed, thick"}
    lines = ["% Generated by scripts/analyze_results.py from results/v{3,4}_ma_adaptive/seed*/iterations.csv",
             "% Mean (over 10 runs) of the fraction p_LS USED in each generation",
             "% (generation 1 uses the initial value 0.30).",
             "\\begin{tikzpicture}", "\\begin{axis}[",
             "    width=\\textwidth, height=5cm,",
             "    xlabel={Generation}, ylabel={Mean $p_{\\mathrm{LS}}$},",
             "    xmode=log, xmin=1, xmax=5000, ymin=0, ymax=1.05,",
             "    legend style={at={(0.97,0.97)}, anchor=north east, font=\\scriptsize},",
             "    tick label style={font=\\scriptsize}, label style={font=\\small},",
             "    grid=major, grid style={gray!30}]"]
    for v, V in ((3, 250), (4, 500)):
        pts = []
        for k in grid:
            vals = [float(r["it"]["ls_prob_used"][k - 1]) for r in runs[(v, "ma_adaptive")]
                    if k <= len(r["it"])]
            if vals:
                pts.append(f"({k},{np.mean(vals):.3f})")
        lines.append(f"\\addplot[{styles[v]}] coordinates {{")
        lines.append("    " + " ".join(pts))
        lines.append("};")
        lines.append(f"\\addlegendentry{{$V = {V}$}}")
    lines += ["\\end{axis}", "\\end{tikzpicture}"]
    path.write_text("\n".join(lines) + "\n")


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    runs = load_runs()
    n_runs = sum(len(x) for x in runs.values())
    say("=" * 96)
    say("ANALYSIS OF THE CORRECTED EXPERIMENTS")
    say("=" * 96)
    say(f"Loaded {n_runs} runs in {len(runs)} configurations from {RESULTS}")
    manifest = RESULTS / "manifest.txt"
    if manifest.exists():
        say(manifest.read_text().strip())
    say()
    all_valid = validate(runs)
    say()
    J = {"valid": all_valid, "summary": {}, "tests": [], "components": {}, "overhead": {},
         "time_budget": {}, "ablation": {}, "ls_stats": {}, "lsprob": {}, "early": {}}

    # 1. Summary
    say("1. FINAL OBJECTIVE (mean ± sample SD over 10 runs), optimal (f=0) and hard-feasible runs")
    say(f"{'Var':>3} {'V':>4} {'Mode':<12} {'mean':>9} {'sd':>8} {'median':>8} {'min':>8} {'max':>8}"
        f" {'f=0':>5} {'feas':>5} {'iters':>7} {'time(s)':>8}")
    for v in VARIANTS:
        for mode in MAIN_MODES + ["ma_fixed015", "ma_fixed060", "ma_fixed100"]:
            if (v, mode) not in runs:
                continue
            lst = runs[(v, mode)]
            sc = [f(r, "final_best_score") for r in lst]
            m, sd = mean_sd(sc)
            opt = sum(int(r["row"]["optimal"]) for r in lst)
            feas = sum(int(r["row"]["feasible"]) for r in lst)
            iters = np.mean([f(r, "iterations_run") for r in lst])
            tm = np.mean([f(r, "total_time_sec") for r in lst])
            iters_opt = [f(r, "iterations_run") for r in lst if int(r["row"]["optimal"])]
            J["summary"][f"{v}/{mode}"] = dict(V=int(lst[0]["row"]["V"]), n=len(lst), mean=m, sd=sd,
                                               median=float(np.median(sc)), min=min(sc), max=max(sc),
                                               optimal=opt, feasible=feas, iters=float(iters),
                                               time=float(tm), scores=sc,
                                               iters_to_opt=float(np.mean(iters_opt)) if iters_opt else None,
                                               time_total=float(np.sum([f(r, "total_time_sec") for r in lst])),
                                               iters_total=float(np.sum([f(r, "iterations_run") for r in lst])))
            say(f"{v:>3} {lst[0]['row']['V']:>4} {mode:<12} {m:>9.1f} {sd:>8.1f} {np.median(sc):>8.1f}"
                f" {min(sc):>8.1f} {max(sc):>8.1f} {opt:>3}/{len(lst)} {feas:>2}/{len(lst)}"
                f" {iters:>7.0f} {tm:>8.2f}")
        say()

    # 2. Tests
    say("2. EXACT PERMUTATION RANK-SUM TESTS (two-sided), Holm over the 15 main comparisons")
    say("   A12 = probability that a run of the second method has a lower objective than one of the first")
    tests = []
    for v in VARIANTS:
        for a, b in PAIRS:
            x = [f(r, "final_best_score") for r in runs[(v, a)]]
            y = [f(r, "final_best_score") for r in runs[(v, b)]]
            tests.append(dict(variant=v, a=a, b=b, p=perm_ranksum(x, y), A12=a12(x, y)))
    adj = holm([t["p"] for t in tests])
    for t, h in zip(tests, adj):
        t["p_holm"] = h
        say(f"  v{t['variant']} {t['a']:>11} vs {t['b']:<11} p={t['p']:.5f} p_Holm={h:.5f} A12={t['A12']:.2f}")
    J["tests"] = tests
    say()

    # 3. Components
    say("3. OBJECTIVE COMPONENTS (mean over 10 runs; weighted, week-averaged)")
    say(f"{'V':>4} {'Mode':<12} {'H1':>8} {'H2':>8} {'H3':>8} {'S4':>8} {'S5':>8} {'total':>9}"
        f" {'pairs':>6} {'lecW':>6} {'grpW':>6} feas")
    for v in VARIANTS:
        for mode in MAIN_MODES:
            lst = runs[(v, mode)]
            comp = {c: float(np.mean([f(r, c) for r in lst]))
                    for c in ("h1_lec", "h2_grp", "h3_room", "s4_lec_win", "s5_grp_win",
                              "final_best_score", "conflict_pairs", "lec_windows", "grp_windows")}
            comp["feasible"] = sum(int(r["row"]["feasible"]) for r in lst)
            J["components"][f"{v}/{mode}"] = comp
            say(f"{lst[0]['row']['V']:>4} {mode:<12} {comp['h1_lec']:>8.1f} {comp['h2_grp']:>8.1f}"
                f" {comp['h3_room']:>8.1f} {comp['s4_lec_win']:>8.1f} {comp['s5_grp_win']:>8.1f}"
                f" {comp['final_best_score']:>9.1f} {comp['conflict_pairs']:>6.1f}"
                f" {comp['lec_windows']:>6.1f} {comp['grp_windows']:>6.1f} {comp['feasible']}/10")
    say()

    # 4. Per-iteration cost (pooled: total time / total iterations)
    say("4. PER-ITERATION COST (pooled total search time / total iterations, ms) and ratio to ga_only")
    for v in VARIANTS:
        base = None
        parts = []
        for mode in MAIN_MODES + ["ma_fixed015", "ma_fixed060", "ma_fixed100"]:
            if (v, mode) not in runs:
                continue
            s = J["summary"][f"{v}/{mode}"]
            ms = 1000 * s["time_total"] / s["iters_total"]
            if mode == "ga_only":
                base = ms
            J["overhead"][f"{v}/{mode}"] = dict(ms=ms, ratio=ms / base)
            parts.append(f"{mode}={ms:.3f} ({ms / base:.2f}x)")
        say(f"  v{v}: " + "  ".join(parts))
    say()

    # 5. Early convergence and time budget comparisons
    say("5. MEAN BEST-SO-FAR AFTER k ITERATIONS")
    for v in (3, 4):
        for mode in MAIN_MODES:
            vals = {k: float(np.mean([score_at_iter(r["it"], k) for r in runs[(v, mode)]]))
                    for k in (1, 10, 50, 100, 500, 1000, 5000)}
            J["early"][f"{v}/{mode}"] = vals
            say(f"  v{v} {mode:<12} " + " ".join(f"{k}:{x:.1f}" for k, x in vals.items()))
    say()
    say("   First iteration at which the best-so-far schedule is hard-feasible (mean over runs; all runs)")
    for v in (2, 3, 4):
        for mode in MAIN_MODES:
            firsts, tfirst = [], []
            for r in runs[(v, mode)]:
                it = r["it"]
                k = np.nonzero(it["best_conflicts"] == 0)[0]
                if len(k):
                    firsts.append(int(it["iteration"][k[0]]))
                    tfirst.append(float(it["cumul_time_sec"][k[0]]))
            J["early"][f"{v}/{mode}/first_feasible"] = dict(n=len(firsts),
                                                            iter=float(np.mean(firsts)) if firsts else None,
                                                            time=float(np.mean(tfirst)) if tfirst else None)
            say(f"  v{v} {mode:<12} reached by {len(firsts)}/10; mean iter "
                f"{np.mean(firsts) if firsts else float('nan'):.1f}; mean time {np.mean(tfirst) if tfirst else float('nan'):.3f}s")
    say()
    say("6. EQUAL WALL-CLOCK COMPARISON: mean incumbent at budget t (stepwise, carried forward)")
    for v in (3, 4):
        budgets = {}
        ga_time = J["summary"][f"{v}/ga_only"]["time"]
        budgets["t_ga"] = ga_time
        budgets["t_half"] = ga_time / 2
        for name, t in budgets.items():
            row = {}
            for mode in MAIN_MODES + ["ma_fixed015", "ma_fixed060", "ma_fixed100"]:
                if (v, mode) not in runs:
                    continue
                vals = [incumbent_at(r["it"], t) for r in runs[(v, mode)]]
                row[mode] = dict(mean=float(np.nanmean(vals)), sd=float(np.nanstd(vals, ddof=1)),
                                 values=vals)
            J["time_budget"][f"{v}/{name}"] = dict(t=t, **row)
            say(f"  v{v} t={t:6.2f}s ({name}): " +
                "  ".join(f"{m}={d['mean']:.1f}±{d['sd']:.1f}" for m, d in row.items()))
        # tests at t_ga for the main pairs
        t = budgets["t_ga"]
        for a, b in PAIRS:
            x = J["time_budget"][f"{v}/t_ga"][a]["values"]
            y = J["time_budget"][f"{v}/t_ga"][b]["values"]
            p = perm_ranksum(x, y)
            J["time_budget"][f"{v}/t_ga"][f"p_{a}_vs_{b}"] = p
            say(f"     at t_ga: {a} vs {b}: p={p:.5f} A12={a12(x, y):.2f}")
    say()

    # 7. Ablation (fixed rates)
    if (4, "ma_fixed015") in runs:
        say("7. FIXED-RATE ABLATION (identical LS settings; only the p_LS rule differs)")
        for v in (3, 4):
            for mode in ABL_MODES:
                s = J["summary"][f"{v}/{mode}"]
                lscalls = np.mean([f(r, "ls_calls") / max(1.0, f(r, "iterations_run")) for r in runs[(v, mode)]])
                J["ablation"][f"{v}/{mode}"] = dict(mean=s["mean"], sd=s["sd"], feasible=s["feasible"],
                                                    ms=J["overhead"][f"{v}/{mode}"]["ms"],
                                                    ls_per_gen=float(lscalls),
                                                    at_tga=J["time_budget"][f"{v}/t_ga"][mode]["mean"])
                say(f"  v{v} {mode:<12} {s['mean']:>8.1f} ± {s['sd']:<7.1f} feas {s['feasible']}/10 "
                    f"LS/gen {lscalls:5.2f}  ms/iter {J['overhead'][f'{v}/{mode}']['ms']:.3f}"
                    f"  incumbent@t_ga {J['time_budget'][f'{v}/t_ga'][mode]['mean']:.1f}")
            x = J["summary"][f"{v}/ma_adaptive"]["scores"]
            for mode in ABL_MODES[:-1]:
                y = J["summary"][f"{v}/{mode}"]["scores"]
                p = perm_ranksum(y, x)
                J["ablation"][f"{v}/{mode}"]["p_vs_adaptive"] = p
                J["ablation"][f"{v}/{mode}"]["A12_adaptive_better"] = a12(y, x)
                say(f"     {mode} vs ma_adaptive: p={p:.5f}  A12(adaptive better)={a12(y, x):.2f}")
        say()

    # 8. LS statistics and p_LS dynamics
    say("8. LOCAL-SEARCH STATISTICS (totals per run, mean over runs)")
    for v in VARIANTS:
        for mode in ("ma_basic", "ma_adaptive"):
            lst = runs[(v, mode)]
            st = {c: float(np.mean([f(r, c) for r in lst])) for c in
                  ("ls_calls", "ls_improved_calls", "ls_phase1_iters", "ls_n1_moves", "ls_n2_moves",
                   "ls_n3_moves", "ls_phase2_runs", "ls_phase2_moves", "restarts_count")}
            J["ls_stats"][f"{v}/{mode}"] = st
            say(f"  v{v} {mode:<12} calls {st['ls_calls']:.0f} improved {st['ls_improved_calls']:.0f} "
                f"N1 {st['ls_n1_moves']:.0f} N2 {st['ls_n2_moves']:.0f} N3 {st['ls_n3_moves']:.0f} "
                f"P2runs {st['ls_phase2_runs']:.0f} P2moves {st['ls_phase2_moves']:.0f} restarts {st['restarts_count']:.1f}")
    say()
    say("   Mean p_LS used by ma_adaptive in iteration windows")
    for v in (3, 4):
        segs = [(1, 1), (2, 10), (11, 50), (51, 100), (101, 500), (501, 1000), (1001, 5000)]
        res = {}
        for a, b in segs:
            vals = np.concatenate([r["it"]["ls_prob_used"][a - 1:b] for r in runs[(v, "ma_adaptive")]])
            res[f"{a}-{b}"] = float(vals.mean()) if len(vals) else None
        frac_min = np.mean(np.concatenate([r["it"]["ls_prob_used"][100:] for r in runs[(v, "ma_adaptive")]]) <= 0.15 + 1e-9)
        res["frac_at_min_after_100"] = float(frac_min)
        res["max_any"] = float(max(r["it"]["ls_prob_used"].max() for r in runs[(v, "ma_adaptive")]))
        J["lsprob"][str(v)] = res
        say(f"  v{v}: " + "  ".join(f"[{k}] {x:.3f}" for k, x in res.items() if x is not None))
    say()

    figdir = RESULTS / "figures"
    figdir.mkdir(exist_ok=True)
    pgf_convergence(runs, 3, figdir / "convergence_v250.pgf", ymin=10)
    pgf_convergence(runs, 4, figdir / "convergence_v500.pgf", ymin=300)
    pgf_lsprob(runs, figdir / "ls_prob_trajectory.pgf")
    say(f"Figures written to {figdir}")

    (RESULTS / "analysis.txt").write_text("\n".join(out_lines) + "\n")
    with open(RESULTS / "analysis.json", "w") as fh:
        json.dump(J, fh, indent=1, default=float)
    print(f"Saved {RESULTS / 'analysis.txt'} and {RESULTS / 'analysis.json'}")
    return 0 if all_valid else 1


if __name__ == "__main__":
    sys.exit(main())
