#!/usr/bin/env python3
"""analyze_results.py — validation and statistical analysis of a study.

Usage: python3 scripts/analyze_results.py [results_dir] [data_dir]

1. Validation (the script exits with status 1 if anything fails):
   * the set of runs equals the plan in jobs.txt exactly (no missing, extra or
     incomplete runs, no leftover *.partial directories), identifiers in
     summary.csv match the directory, and all runs use the planned budget;
   * every final schedule is re-evaluated with the independent Python
     reference (scripts/reference_eval.py): total, components, conflict and
     window counts, structure (each requirement once, bounds, periodicity);
   * every iteration log: finite values, number of rows, final value, best-so-far
     monotone and consistent with the logged improvement flag, stagnation
     counter and restarts (restart exactly when the counter reaches 30),
     n_LS = max(1, floor(p_LS * 20)), Σ n_LS = number of LS calls, p_LS used in
     generation t+1 equals the value set after generation t, and the adaptive /
     fixed update rules.
2. Statistics. Runs with the same seed share the initial population, so all
   comparisons are PAIRED by seed: exact two-sided Wilcoxon signed-rank test
   (zero differences dropped, mid-ranks for tied |differences|, exact null
   distribution of all 2^n sign assignments). Effect size: paired probability
   of superiority  PS = P(d > 0) + 0.5 P(d = 0),  d = f_first - f_second, i.e.
   the fraction of seeds on which the second method is better, ties counted as
   one half. Holm correction within each declared family:
     primary   — 15 main comparisons of final values (3 pairs x 5 instances);
     secondary — 6 equal-time comparisons (3 pairs x 2 largest instances);
     ablation  — 8 comparisons fixed rate vs adaptive (4 rates x 2 instances).
3. Summary, components, cost, equal-time and ablation tables (LaTeX, rounded
   half-up), and PGF figures (mean with inter-quartile band) from the logs.

Outputs: <results>/analysis.txt, analysis.json, figures/*.pgf, latex/*.tex
"""
import csv
import json
import math
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference_eval as ref  # noqa: E402

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
DATA = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data")
MODE_NAMES = ["ga_only", "ma_basic", "ma_adaptive", "ma_fixed015", "ma_fixed060", "ma_fixed100"]
MAIN_MODES = MODE_NAMES[:3]
FIXED_P = {"ma_basic": 0.30, "ma_fixed015": 0.15, "ma_fixed060": 0.60, "ma_fixed100": 1.00,
           "ga_only": 0.0}
ABL_ORDER = ["ga_only", "ma_fixed015", "ma_basic", "ma_adaptive", "ma_fixed060", "ma_fixed100"]
VARIANTS = range(5)
N_MUT, STAGNATION = 20, 30
ADAPT = dict(init=0.30, lo=0.15, hi=1.0, inc=0.06, dec=0.01)
PAIRS = [("ga_only", "ma_basic"), ("ga_only", "ma_adaptive"), ("ma_basic", "ma_adaptive")]
LABEL = {"ga_only": "ga\\_only", "ma_basic": "ma\\_basic", "ma_adaptive": "ma\\_adaptive",
         "ma_fixed015": "ma\\_fixed015", "ma_fixed060": "ma\\_fixed060", "ma_fixed100": "ma\\_fixed100"}

out_lines = []


def say(s=""):
    out_lines.append(s)
    print(s)


def r(x, nd=1):
    """Round half-up (one convention for all tables and the text)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def fmt_p(p):
    """p-value for LaTeX tables: three decimals, or m x 10^-k below 0.001."""
    if p < 0.001:
        m, e = f"{p:.1e}".split("e")
        return f"${m}{{\\times}}10^{{{int(e)}}}$"
    return r(p, 3)


# ── Loading ─────────────────────────────────────────────────────────────────
def load_plan():
    plan = []
    for line in (RESULTS / "jobs.txt").read_text().split("\n"):
        if line.strip():
            v, m, s = map(int, line.split())
            plan.append((v, MODE_NAMES[m], s))
    return plan


def load_iterations(path):
    """Numeric columns of iterations.csv as a structured float array (also for 0 rows)."""
    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    cols = [c for c in header if c != "mode"]
    arr = np.zeros(len(rows), dtype=[(c, "f8") for c in cols])
    for k, r in enumerate(rows):
        for c, x in zip(header, r):
            if c != "mode":
                arr[k][c] = float(x)
    return arr


def load_runs():
    runs = {}
    for d in sorted(RESULTS.glob("v*_*/seed*")):
        if not d.is_dir():
            continue
        with open(d / "summary.csv") as f:
            rows = list(csv.DictReader(f))
        it = load_iterations(d / "iterations.csv")
        runs[(d.parent.name, d.name)] = {"dir": d, "rows": rows, "row": rows[0] if rows else None, "it": it}
    return runs


def num(run, name):
    return float(run["row"][name])


# ── Validation ──────────────────────────────────────────────────────────────
def validate(plan, runs, max_iter, manifest):
    issues = []
    if manifest:
        st = manifest["study"]
        exp_plan = {(v, MODE_NAMES[m], s) for v, m in st["configurations_main"] + st["configurations_ablation"]
                    for s in st["seeds"]}
        if exp_plan != set(plan):
            issues.append("jobs.txt does not equal the configurations x seeds recorded in manifest.json")
    problems = {v: ref.load_problem(str(DATA / f"variant{v}")) for v in VARIANTS}
    partial = sorted(str(p) for p in RESULTS.glob("v*_*/seed*.partial"))
    if partial:
        issues.append(f"incomplete run directories: {partial[:5]}")
    expected = {(f"v{v}_{m}", f"seed{s}") for v, m, s in plan}
    if len(expected) != len(plan):
        issues.append("duplicate entries in jobs.txt")
    missing, extra = expected - set(runs), set(runs) - expected
    if missing:
        issues.append(f"{len(missing)} planned runs missing, e.g. {sorted(missing)[:3]}")
    if extra:
        issues.append(f"{len(extra)} unplanned run directories, e.g. {sorted(extra)[:3]}")
    by_key = {}
    n_ok = 0
    for v, mode, seed in plan:
        key = (f"v{v}_{mode}", f"seed{seed}")
        if key not in runs:
            continue
        run = runs[key]
        tag = f"{key[0]}/{key[1]}"
        ok = True

        def bad(msg):
            nonlocal ok
            ok = False
            issues.append(f"{tag}: {msg}")

        if len(run["rows"]) != 1:
            bad("summary.csv must contain exactly one row")
            continue
        row = run["row"]
        if (int(row["variant"]), row["mode"], int(row["seed"])) != (v, mode, seed):
            bad("identifiers in summary.csv do not match the directory")
        if int(row["max_iter"]) != max_iter:
            bad(f"max_iter {row['max_iter']} != planned {max_iter}")
        vals = [float(x) for k, x in row.items() if k not in ("mode",)]
        if not all(math.isfinite(x) for x in vals):
            bad("non-finite value in summary.csv")
        it = run["it"]
        if any(not np.all(np.isfinite(it[c])) for c in it.dtype.names):
            bad("non-finite value in iterations.csv")
        n_it = int(row["iterations_run"])
        if len(it) != n_it or not np.array_equal(it["iteration"], np.arange(1, n_it + 1)):
            bad("iteration rows do not match iterations_run")
        best = it["best_score"]
        final = num(run, "final_best_score")
        last = best[-1] if n_it > 0 else num(run, "initial_best_score")
        if abs(last - final) > 1e-3:
            bad("final best in log differs from summary")
        if n_it > 0:
            ct, dt = it["cumul_time_sec"], it["iter_time_sec"]
            if np.any(dt < 0) or np.any(np.diff(ct) < -1e-9) or ct[-1] > num(run, "total_time_sec") + 1e-6:
                bad("time log not monotone or inconsistent with total time")
        if int(row["optimal"]) != int(final == 0.0):
            bad("optimal flag inconsistent")
        if final > 0 and n_it != max_iter:
            bad("run stopped early without reaching f = 0")
        # reference evaluation of the final schedule
        meta, reqs = problems[v]
        sched = ref.load_schedule(run["dir"] / "schedule.csv")
        try:
            ref.validate(meta, reqs, sched)
        except AssertionError as e:
            bad(f"structure: {e}")
        res = ref.evaluate(meta, reqs, sched)
        for a, b in (("total", "final_best_score"), ("h1", "h1_lec"), ("h2", "h2_grp"), ("h3", "h3_room"),
                     ("s4", "s4_lec_win"), ("s5", "s5_grp_win"), ("conflict_pairs", "conflict_pairs"),
                     ("lec_windows", "lec_windows"), ("grp_windows", "grp_windows")):
            if abs(res[a] - num(run, b)) > 1e-3:
                bad(f"{a}: reference {res[a]} != summary {num(run, b)}")
        if (res["conflict_pairs"] == 0) != (int(row["feasible"]) == 1):
            bad("feasibility flag inconsistent")
        if n_it > 0 and int(it["best_conflicts"][-1]) != res["conflict_pairs"]:
            bad("logged conflicts of the final best differ from the reference")
        # log consistency
        prev_best, prev_stag = num(run, "initial_best_score"), 0
        prev_next = ADAPT["init"] if mode == "ma_adaptive" else FIXED_P[mode]
        for k in range(n_it):
            imp, rst, stag = int(it["improved"][k]), int(it["restart"][k]), int(it["stagnation"][k])
            b = best[k]
            if imp and not b < prev_best - 1e-9:
                bad(f"gen {k+1}: improved flag without improvement"); break
            if not imp and not rst and abs(b - prev_best) > 1e-9:
                bad(f"gen {k+1}: best changed without improvement or restart"); break
            if b > prev_best + 1e-9:
                bad(f"gen {k+1}: best-so-far increased"); break
            if stag != (0 if imp else prev_stag + 1):
                bad(f"gen {k+1}: stagnation counter"); break
            if bool(rst) != (stag >= STAGNATION):
                bad(f"gen {k+1}: restart rule"); break
            pu, pn, nls = float(it["ls_prob_used"][k]), float(it["ls_prob_next"][k]), int(it["n_ls"][k])
            if abs(pu - prev_next) > 1e-6:
                bad(f"gen {k+1}: p_LS used != value set after the previous generation"); break
            if nls != (max(1, math.floor(pu * N_MUT + 1e-9)) if pu > 0 else 0):
                bad(f"gen {k+1}: n_LS rule"); break
            if mode == "ma_adaptive":
                exp = ADAPT["init"] if rst else (min(ADAPT["hi"], pu + ADAPT["inc"]) if imp
                                                 else max(ADAPT["lo"], pu - ADAPT["dec"]))
            else:
                exp = FIXED_P[mode]
            if abs(pn - exp) > 1e-6:
                bad(f"gen {k+1}: p_LS update rule"); break
            prev_best, prev_stag, prev_next = b, (0 if rst else stag), pn
        if int(it["n_ls"].sum()) != int(row["ls_calls"]):
            bad("sum of n_LS differs from ls_calls")
        if int(row["restarts_count"]) != int(it["restart"].sum()):
            bad("restart count")
        n_ok += ok
        by_key.setdefault((v, mode), []).append(run)
    for k in by_key:
        by_key[k].sort(key=lambda x: int(x["row"]["seed"]))
    # every configuration of an instance must have the same seed list (pairing by seed)
    for v in VARIANTS:
        lists = {m: [int(x["row"]["seed"]) for x in lst] for (vv, m), lst in by_key.items() if vv == v}
        if len({tuple(x) for x in lists.values()}) > 1:
            issues.append(f"variant {v}: configurations have different seed lists — pairing impossible")
    say(f"VALIDATION: {n_ok}/{len(plan)} planned runs passed all checks; "
        f"{len(missing)} missing, {len(extra)} unplanned, {len(partial)} incomplete")
    for s in issues[:30]:
        say("  " + s)
    return not issues, by_key


# ── Statistics ──────────────────────────────────────────────────────────────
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


def signed_rank_exact(x, y):
    """Exact two-sided Wilcoxon signed-rank test for paired samples x, y."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    rk2 = np.rint(2 * midranks(np.abs(d))).astype(int)      # doubled mid-ranks (integers)
    total = int(rk2.sum())
    counts = np.zeros(total + 1, dtype=object)
    counts[0] = 1
    for w in rk2:                                           # distribution of T+ (doubled)
        counts[w:] = counts[w:] + counts[:total + 1 - w].copy()
    t_obs = int(rk2[d > 0].sum())
    center = total / 2.0
    dev = abs(t_obs - center)
    t = np.arange(total + 1)
    hit = np.abs(t - center) >= dev - 1e-9
    return float(sum(counts[hit]) / 2 ** n)


def paired_ps(x, y):
    """(wins + ties/2) / n, computed from integer counts to avoid rounding artefacts."""
    d = np.asarray(x, float) - np.asarray(y, float)
    wins, ties = int(np.sum(d > 0)), int(np.sum(d == 0))
    return (2 * wins + ties) / (2 * len(d))


def boot_ci_mean_diff(x, y, n_boot=10000, seed=1):
    d = np.asarray(x, float) - np.asarray(y, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def incumbent_at(run, t):
    """Best-so-far value at wall-clock time t (stepwise; the final value is carried forward).
    Before the first logged generation the best initial value is returned."""
    it = run["it"]
    k = np.searchsorted(it["cumul_time_sec"], t, side="right") - 1
    return num(run, "initial_best_score") if k < 0 else float(it["best_score"][k])


def score_at_gen(run, k):
    """Best-so-far value after generation k (a run that stopped earlier keeps its final value)."""
    it = run["it"]
    return num(run, "initial_best_score") if len(it) == 0 else float(it["best_score"][min(k, len(it)) - 1])


# ── Figures ─────────────────────────────────────────────────────────────────
GRID = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700,
        1000, 1500, 2000, 3000, 4000, 5000]


def pgf_convergence(runs, v, path, max_iter, notes):
    styles = {"ga_only": ("blue", "square*"), "ma_basic": ("red", "triangle*"),
              "ma_adaptive": ("green!60!black", "o")}
    grid = [k for k in GRID if k <= max_iter]
    series = {}
    for mode in MAIN_MODES:
        mat = np.array([[score_at_gen(rn, k) for k in grid] for rn in runs[(v, mode)]])
        series[mode] = (mat.mean(0), np.percentile(mat, 25, 0), np.percentile(mat, 75, 0))
    pos = [x for m in series.values() for x in m[0] if x > 0]
    ymin = 10 ** math.floor(math.log10(min(pos))) if pos else 1
    lines = [f"% Generated by scripts/analyze_results.py from {RESULTS.name}/v{v}_*/seed*/iterations.csv.",
             "% Lines: mean best-so-far objective over all runs (a run that stopped at f = 0",
             "% contributes 0 afterwards). Bands: inter-quartile range; band values below the",
             "% lower axis limit are drawn at that limit. Means equal to 0 are not drawn.",
             "\\begin{tikzpicture}", "\\begin{axis}[",
             "    width=\\textwidth, height=5.6cm,",
             "    xlabel={Generation}, ylabel={Best objective},",
             f"    xmode=log, ymode=log, xmin=1, xmax={grid[-1]}, ymin={ymin},",
             "    legend style={at={(0.97,0.97)}, anchor=north east, font=\\scriptsize},",
             "    tick label style={font=\\scriptsize}, label style={font=\\small},",
             "    grid=major, grid style={gray!30}, thick]"]
    clipped = omitted = 0
    for mode in MAIN_MODES:
        col, mark = styles[mode]
        mean, q1, q3 = series[mode]
        lo = np.maximum(q1, ymin); hi = np.maximum(q3, ymin)
        clipped += int(np.sum(q1 < ymin))
        upper = " ".join(f"({k},{y:.2f})" for k, y in zip(grid, hi))
        lower = " ".join(f"({k},{y:.2f})" for k, y in zip(reversed(grid), reversed(lo)))
        lines.append(f"\\addplot[draw=none, fill={col}, fill opacity=0.12, forget plot] coordinates {{ {upper} {lower} }} --cycle;")
        pts = [(k, y) for k, y in zip(grid, mean) if y > 0]
        omitted += len(grid) - len(pts)
        lines.append(f"\\addplot[{col}, mark={mark}, mark size=1.3pt] coordinates {{ " +
                     " ".join(f"({k},{y:.2f})" for k, y in pts) + " };")
        lines.append(f"\\addlegendentry{{{LABEL[mode]}}}")
    lines += ["\\end{axis}", "\\end{tikzpicture}"]
    path.write_text("\n".join(lines) + "\n")
    notes[f"convergence_v{v}"] = dict(ymin=ymin, band_points_clipped=clipped, mean_points_omitted=omitted)


def pgf_lsprob(runs, path, max_iter, notes):
    grid = sorted(set(int(x) for x in np.round(np.logspace(0, math.log10(max_iter), 60))))
    styles = {3: ("blue", "solid"), 4: ("red", "dashed")}
    lines = [f"% Generated by scripts/analyze_results.py from {RESULTS.name}/v{{3,4}}_ma_adaptive/seed*/iterations.csv.",
             "% Mean and inter-quartile band of the fraction p_LS USED in each generation, over the",
             "% runs still running at that generation (generation 1 uses the initial value 0.30).",
             "\\begin{tikzpicture}", "\\begin{axis}[",
             "    width=\\textwidth, height=5cm,",
             "    xlabel={Generation}, ylabel={$p_{\\mathrm{LS}}$},",
             f"    xmode=log, xmin=1, xmax={max_iter}, ymin=0, ymax=1.05,",
             "    legend style={at={(0.97,0.97)}, anchor=north east, font=\\scriptsize},",
             "    tick label style={font=\\scriptsize}, label style={font=\\small},",
             "    grid=major, grid style={gray!30}]"]
    min_running = {}
    for v, V in ((3, 250), (4, 500)):
        col, dash = styles[v]
        pts, lo, hi = [], [], []
        min_n = 10 ** 9
        for k in grid:
            vals = [float(rn["it"]["ls_prob_used"][k - 1]) for rn in runs[(v, "ma_adaptive")] if k <= len(rn["it"])]
            if vals:
                min_n = min(min_n, len(vals))
                pts.append((k, np.mean(vals))); lo.append((k, np.percentile(vals, 25))); hi.append((k, np.percentile(vals, 75)))
        min_running[V] = min_n
        band = " ".join(f"({k},{y:.3f})" for k, y in hi) + " " + " ".join(f"({k},{y:.3f})" for k, y in reversed(lo))
        lines.append(f"\\addplot[draw=none, fill={col}, fill opacity=0.12, forget plot] coordinates {{ {band} }} --cycle;")
        lines.append(f"\\addplot[{col}, {dash}, thick] coordinates {{ " + " ".join(f"({k},{y:.3f})" for k, y in pts) + " };")
        lines.append(f"\\addlegendentry{{$V = {V}$}}")
    lines += ["\\end{axis}", "\\end{tikzpicture}"]
    path.write_text("\n".join(lines) + "\n")
    notes["lsprob_min_running_runs"] = min_running


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    plan = load_plan()
    manifest = json.loads((RESULTS / "manifest.json").read_text()) if (RESULTS / "manifest.json").exists() else {}
    max_iter = manifest.get("study", {}).get("max_iter", 5000)
    runs_raw = load_runs()
    say("=" * 96)
    say("ANALYSIS")
    say("=" * 96)
    if manifest:
        say("Environment: " + json.dumps(manifest.get("environment", {})))
        say("Study: " + json.dumps({k: v for k, v in manifest["study"].items() if k != "seeds"}) +
            f" seeds {manifest['study']['seeds'][0]}..{manifest['study']['seeds'][-1]}")
    valid, runs = validate(plan, runs_raw, max_iter, manifest)
    if not valid:
        (RESULTS / "analysis.txt").write_text("\n".join(out_lines) + "\n")
        say("Validation failed — no statistics produced.")
        return 1
    seeds = sorted({s for _, _, s in plan})
    n = len(seeds)
    modes_present = sorted({m for (_, m) in runs}, key=MODE_NAMES.index)
    J = {"n_seeds": n, "max_iter": max_iter, "summary": {}, "tests": {}, "components": {}, "overhead": {},
         "time_budget": {}, "ablation": {}, "ls_stats": {}, "lsprob": {}, "early": {}, "figure_notes": {}}
    S = lambda v, m: [num(x, "final_best_score") for x in runs[(v, m)]]  # noqa: E731

    # 1. Summary
    say()
    say(f"1. FINAL OBJECTIVE (n = {n} runs per configuration)")
    for v in VARIANTS:
        for mode in modes_present:
            if (v, mode) not in runs:
                continue
            lst, sc = runs[(v, mode)], np.array(S(v, mode))
            opt = [x for x in lst if int(x["row"]["optimal"])]
            d = dict(V=int(lst[0]["row"]["V"]), mean=float(sc.mean()), sd=float(sc.std(ddof=1)),
                     median=float(np.median(sc)), min=float(sc.min()), max=float(sc.max()),
                     optimal=len(opt), feasible=sum(int(x["row"]["feasible"]) for x in lst),
                     iters=float(np.mean([num(x, "iterations_run") for x in lst])),
                     time=float(np.mean([num(x, "total_time_sec") for x in lst])),
                     iters_to_opt=float(np.mean([num(x, "iterations_run") for x in opt])) if opt else None,
                     time_total=float(sum(num(x, "total_time_sec") for x in lst)),
                     iters_total=float(sum(num(x, "iterations_run") for x in lst)), scores=sc.tolist())
            J["summary"][f"{v}/{mode}"] = d
            say(f"  v{v} V={d['V']:>3} {mode:<12} {r(d['mean'])} ± {r(d['sd'])} median {r(d['median'])} "
                f"opt {d['optimal']}/{n} feas {d['feasible']}/{n} gens {d['iters']:.0f} "
                f"gens-to-opt {d['iters_to_opt'] if d['iters_to_opt'] is None else round(d['iters_to_opt'], 1)} "
                f"time {d['time']:.3f}s")

    # 2. Primary tests
    say()
    say("2. PRIMARY FAMILY: exact paired signed-rank tests of final values, Holm over 15")
    prim = []
    for v in VARIANTS:
        for a, b in PAIRS:
            x, y = S(v, a), S(v, b)
            mdiff, lo, hi = boot_ci_mean_diff(x, y)
            prim.append(dict(variant=v, a=a, b=b, p=signed_rank_exact(x, y), PS=paired_ps(x, y),
                             mean_diff=mdiff, ci=[lo, hi]))
    for t, h in zip(prim, holm([t["p"] for t in prim])):
        t["p_holm"] = h
        say(f"  v{t['variant']} {t['a']:>11} vs {t['b']:<11} p={t['p']:.6f} Holm={h:.6f} PS={t['PS']:.3f} "
            f"mean diff {t['mean_diff']:.2f} [{t['ci'][0]:.2f}, {t['ci'][1]:.2f}]")
    J["tests"]["primary"] = prim

    # 3. Components
    say()
    say("3. OBJECTIVE COMPONENTS (means over runs)")
    for v in VARIANTS:
        for mode in MAIN_MODES:
            lst = runs[(v, mode)]
            c = {k: float(np.mean([num(x, k) for x in lst])) for k in
                 ("h1_lec", "h2_grp", "h3_room", "s4_lec_win", "s5_grp_win", "final_best_score",
                  "conflict_pairs", "lec_windows", "grp_windows")}
            c["feasible"] = sum(int(x["row"]["feasible"]) for x in lst)
            J["components"][f"{v}/{mode}"] = c
            say(f"  v{v} {mode:<12} " + " ".join(f"{k}={r(val, 2)}" for k, val in c.items()))

    # 4. Cost
    say()
    say("4. COST PER GENERATION (pooled total time / total generations, ms; ratio to ga_only)")
    for v in VARIANTS:
        base = None
        parts = []
        for mode in ["ga_only"] + [m for m in ABL_ORDER[1:] if (v, m) in runs]:
            s = J["summary"][f"{v}/{mode}"]
            ms = 1000 * s["time_total"] / s["iters_total"]
            base = ms if mode == "ga_only" else base
            lscalls = float(np.mean([num(x, "ls_calls") / max(1.0, num(x, "iterations_run")) for x in runs[(v, mode)]]))
            J["overhead"][f"{v}/{mode}"] = dict(ms=ms, ratio=ms / base, ls_per_gen=lscalls)
            parts.append(f"{mode}={ms:.3f}ms ({ms / base:.2f}x, LS/gen {lscalls:.2f})")
        say(f"  v{v}: " + "  ".join(parts))

    # 5. Early behaviour
    say()
    say("5. EARLY BEHAVIOUR")
    for v in (2, 3, 4):
        for mode in MAIN_MODES:
            e = {str(k): float(np.mean([score_at_gen(x, k) for x in runs[(v, mode)]]))
                 for k in (1, 10, 50, 100, 500, 1000, max_iter)}
            firsts = [(int(x["it"]["iteration"][np.nonzero(x["it"]["best_conflicts"] == 0)[0][0]]),
                       float(x["it"]["cumul_time_sec"][np.nonzero(x["it"]["best_conflicts"] == 0)[0][0]]))
                      for x in runs[(v, mode)] if np.any(x["it"]["best_conflicts"] == 0)]
            e["first_feasible_runs"] = len(firsts)
            e["first_feasible_gen"] = float(np.mean([a for a, _ in firsts])) if firsts else None
            e["first_feasible_time"] = float(np.mean([b for _, b in firsts])) if firsts else None
            J["early"][f"{v}/{mode}"] = e
            say(f"  v{v} {mode:<12} " + " ".join(f"{k}:{val if val is None else round(val, 2)}" for k, val in e.items()))

    # 6. Equal time (secondary family)
    say()
    say("6. EQUAL WALL-CLOCK TIME: best-so-far at t_GA = mean run time of ga_only (secondary family, Holm over 6)")
    sec = []
    for v in (3, 4):
        t = J["summary"][f"{v}/ga_only"]["time"]
        row = {"t": t}
        for mode in [m for m in ABL_ORDER if (v, m) in runs]:
            vals = [incumbent_at(x, t) for x in runs[(v, mode)]]
            row[mode] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)), values=vals)
        J["time_budget"][str(v)] = row
        for a, b in PAIRS:
            x, y = row[a]["values"], row[b]["values"]
            sec.append(dict(variant=v, a=a, b=b, p=signed_rank_exact(x, y), PS=paired_ps(x, y),
                            reduction=1 - row[b]["mean"] / row[a]["mean"] if row[a]["mean"] else None))
        say(f"  v{v} t={t:.3f}s: " + "  ".join(f"{m}={r(d['mean'])}" for m, d in row.items() if m != "t"))
    for t, h in zip(sec, holm([t["p"] for t in sec])):
        t["p_holm"] = h
        say(f"     v{t['variant']} {t['a']} vs {t['b']}: p={t['p']:.6f} Holm={h:.6f} PS={t['PS']:.3f}")
    J["tests"]["equal_time"] = sec

    # 7. Ablation family
    if (4, "ma_fixed015") in runs:
        say()
        say("7. FIXED-RATE ABLATION vs ma_adaptive (ablation family, Holm over 8)")
        abl = []
        for v in (3, 4):
            x_ad = S(v, "ma_adaptive")
            for mode in ("ma_fixed015", "ma_basic", "ma_fixed060", "ma_fixed100"):
                y = S(v, mode)
                abl.append(dict(variant=v, mode=mode, p=signed_rank_exact(y, x_ad), PS_adaptive_better=paired_ps(y, x_ad)))
        for t, h in zip(abl, holm([t["p"] for t in abl])):
            t["p_holm"] = h
            say(f"  v{t['variant']} {t['mode']:<12} vs ma_adaptive: p={t['p']:.6f} Holm={h:.6f} "
                f"PS(adaptive better)={t['PS_adaptive_better']:.3f}")
        J["tests"]["ablation"] = abl

    # 8. LS statistics and p_LS dynamics
    say()
    say("8. LOCAL-SEARCH STATISTICS (means per run)")
    for v in VARIANTS:
        for mode in [m for m in ABL_ORDER[1:] if (v, m) in runs]:
            st = {c: float(np.mean([num(x, c) for x in runs[(v, mode)]])) for c in
                  ("ls_calls", "ls_improved_calls", "ls_phase1_iters", "ls_n1_moves", "ls_n2_moves",
                   "ls_n3_moves", "ls_phase2_runs", "ls_phase2_moves", "restarts_count")}
            J["ls_stats"][f"{v}/{mode}"] = st
            say(f"  v{v} {mode:<12} " + " ".join(f"{k}={val:.1f}" for k, val in st.items()))
    say("   p_LS used by ma_adaptive (mean over generations and runs)")
    for v in (3, 4):
        segs = [(1, 1), (2, 10), (11, 50), (51, 100), (101, 500), (501, 1000), (1001, max_iter)]
        res = {}
        for a, b in segs:
            vals = np.concatenate([x["it"]["ls_prob_used"][a - 1:b] for x in runs[(v, "ma_adaptive")]])
            res[f"{a}-{b}"] = float(vals.mean()) if len(vals) else None
        after = np.concatenate([x["it"]["ls_prob_used"][100:] for x in runs[(v, "ma_adaptive")]])
        res["frac_at_min_after_100"] = float(np.mean(after <= ADAPT["lo"] + 1e-9)) if len(after) else None
        J["lsprob"][str(v)] = res
        say(f"  v{v}: " + "  ".join(f"[{k}] {val:.3f}" for k, val in res.items() if val is not None))

    # Figures
    figdir = RESULTS / "figures"
    figdir.mkdir(exist_ok=True)
    pgf_convergence(runs, 3, figdir / "convergence_v250.pgf", max_iter, J["figure_notes"])
    pgf_convergence(runs, 4, figdir / "convergence_v500.pgf", max_iter, J["figure_notes"])
    pgf_lsprob(runs, figdir / "ls_prob_trajectory.pgf", max_iter, J["figure_notes"])
    say()
    say("Figure notes: " + json.dumps(J["figure_notes"]))

    # LaTeX tables
    write_latex(J, runs, n)
    say(f"Figures written to {figdir}; LaTeX tables to {RESULTS / 'latex'}")
    (RESULTS / "analysis.txt").write_text("\n".join(out_lines) + "\n")
    with open(RESULTS / "analysis.json", "w") as fh:
        json.dump(J, fh, indent=1, default=float)
    write_provenance()
    return 0


def write_provenance():
    """Records which analysis code produced the outputs (separately from the run manifest,
    which describes the sources used when the experiments were run)."""
    import hashlib
    import platform
    from datetime import datetime
    here = Path(__file__).resolve().parent
    h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    outs = sorted([p for p in RESULTS.glob("latex/*.tex")] + [p for p in RESULTS.glob("figures/*.pgf")] +
                  [RESULTS / "analysis.json", RESULTS / "analysis.txt"])
    prov = {"date": datetime.now().astimezone().isoformat(timespec="seconds"),
            "python": platform.python_version(), "numpy": np.__version__,
            "analysis_sources": {"scripts/analyze_results.py": h(here / "analyze_results.py"),
                                 "scripts/reference_eval.py": h(here / "reference_eval.py")},
            "outputs": {str(p.relative_to(RESULTS)): h(p) for p in outs}}
    (RESULTS / "analysis_provenance.json").write_text(json.dumps(prov, indent=1))


def write_latex(J, runs, n):
    d = RESULTS / "latex"
    d.mkdir(exist_ok=True)
    hdr = f"% Generated by scripts/analyze_results.py from {RESULTS.name}/ (n = {n} runs per configuration).\n"
    best = {}
    for v in VARIANTS:
        best[v] = min(J["summary"][f"{v}/{m}"]["mean"] for m in MAIN_MODES)
    # Table: summary
    rows = []
    for v in VARIANTS:
        cells = []
        for m in MAIN_MODES:
            s = J["summary"][f"{v}/{m}"]
            txt = f"{r(s['mean'])} \\pm {r(s['sd'])}"
            txt = f"$\\mathbf{{{txt}}}$" if r(s["mean"]) == r(best[v]) else f"${txt}$"
            cells.append(f"{txt} & {s['optimal']} & {s['feasible']}")
        rows.append(f"{v} & {J['summary'][f'{v}/ga_only']['V']:>3} & " + " & ".join(cells) + " \\\\")
    (d / "tab_results.tex").write_text(hdr + "\n".join(rows) + "\n")
    # Table: primary tests
    rows = []
    tests = {(t["variant"], t["a"], t["b"]): t for t in J["tests"]["primary"]}
    for v in VARIANTS:
        cells = [f"{fmt_p(tests[(v, a, b)]['p_holm'])} ({r(tests[(v, a, b)]['PS'], 2)})" for a, b in PAIRS]
        rows.append(f"{v} & {J['summary'][f'{v}/ga_only']['V']:>3} & " + " & ".join(cells) + " \\\\")
    (d / "tab_tests.tex").write_text(hdr + "\n".join(rows) + "\n")
    # Table: cost / equal time / ablation
    rows = []
    abl = {(t["variant"], t["mode"]): t for t in J["tests"].get("ablation", [])}
    eq = {(t["variant"], t["a"], t["b"]): t for t in J["tests"]["equal_time"]}
    names = {"ga_only": "ga\\_only", "ma_fixed015": "ma\\_fixed015 ($\\pLS = 0.15$)",
             "ma_basic": "ma\\_basic ($\\pLS = 0.30$)", "ma_adaptive": "ma\\_adaptive",
             "ma_fixed060": "ma\\_fixed060 ($\\pLS = 0.60$)", "ma_fixed100": "ma\\_fixed100 ($\\pLS = 1.00$)"}
    for v in (3, 4):
        modes = [m for m in ABL_ORDER if (v, m) in runs]
        for i, m in enumerate(modes):
            s, o = J["summary"][f"{v}/{m}"], J["overhead"][f"{v}/{m}"]
            tb = J["time_budget"][str(v)][m]["mean"]
            if m == "ma_adaptive":
                pcol = "---"
            elif m == "ga_only":
                pcol = fmt_p(tests[(v, "ga_only", "ma_adaptive")]["p_holm"])
                pcol += "\\textsuperscript{\\dag}"
            else:
                pcol = fmt_p(abl[(v, m)]["p_holm"]) if (v, m) in abl else "--"
            lscol = r(o["ls_per_gen"], 2) if m == "ma_adaptive" else str(int(round(o["ls_per_gen"])))
            first = f"\\multirow{{{len(modes)}}}{{*}}{{{J['summary'][f'{v}/ga_only']['V']}}}" if i == 0 else ""
            rows.append(f"{first} & {names[m]} & {lscol} & {r(o['ms'], 2)} ({r(o['ratio'], 2)}) & "
                        f"${r(s['mean'])} \\pm {r(s['sd'])}$ & {s['feasible']} & {r(tb)} & {pcol} \\\\")
        if v == 3:
            rows.append("\\midrule")
    (d / "tab_cost.tex").write_text(hdr + "\n".join(rows) + "\n")
    # Table: decomposition
    rows = []
    for v in (3, 4):
        for i, m in enumerate(MAIN_MODES):
            c = J["components"][f"{v}/{m}"]
            first = f"\\multirow{{3}}{{*}}{{{J['summary'][f'{v}/ga_only']['V']}}}" if i == 0 else ""
            rows.append(f"{first} & {LABEL[m]} & {r(c['h1_lec'])} & {r(c['h2_grp'])} & {r(c['h3_room'])} & "
                        f"{r(c['s4_lec_win'])} & {r(c['s5_grp_win'])} & {r(c['lec_windows'])} & "
                        f"{r(c['grp_windows'])} & {c['feasible']} \\\\")
        if v == 3:
            rows.append("\\midrule")
    (d / "tab_decomposition.tex").write_text(hdr + "\n".join(rows) + "\n")


if __name__ == "__main__":
    sys.exit(main())
