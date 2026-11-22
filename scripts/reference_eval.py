#!/usr/bin/env python3
"""reference_eval.py — independent reference implementation of the two-week
objective (written separately from the C++ code, used for validation).

Each class is expanded into the actual weeks in which it is held
(weekly -> weeks 1 and 2, numerator -> week 1, denominator -> week 2).
For every week w the weekly timetable is evaluated:
  C_{e,w}   = number of unordered pairs of classes of entity e held at the same
              (day, period) in week w   (e = lecturer, group, room);
  W_{e,d,w} = (last - first + 1) - |occupied periods| on day d in week w.
f = 1/2 * sum_w [150 sum_l C^2 + 100 sum_g C^2 + 50 sum_a C^2
                 + 5 sum_{l,d} W^2 + 20 sum_{g,d} W^2].

Usage: reference_eval.py <data_dir/variantK> <schedule.csv>
"""
import csv
import sys
from collections import defaultdict
from itertools import combinations

WEEKS = {"weekly": (0, 1), "numerator": (0,), "denominator": (1,)}
INPUT_FREQ = {0: "weekly", 1: "numerator", 2: "denominator"}


def load_problem(data_dir):
    with open(f"{data_dir}/meta.csv") as f:
        meta = next(csv.DictReader(f))
    meta = {k: int(v) for k, v in meta.items()}
    reqs = {}
    with open(f"{data_dir}/requirements.csv") as f:
        for row in csv.DictReader(f):
            reqs[int(row["req_id"])] = {
                "lec": int(row["lecturer_id"]),
                "groups": [int(g) for g in row["group_ids"].split(";") if g],
                "freq": INPUT_FREQ[int(row["freq"])],
            }
    return meta, reqs


def load_schedule(path):
    with open(path) as f:
        return [{"req": int(r["req_id"]), "day": int(r["day"]), "slot": int(r["slot"]),
                 "room": int(r["room"]), "freq": r["freq"]} for r in csv.DictReader(f)]


def validate(meta, reqs, sched):
    """Structural checks: every requirement exactly once, bounds, periodicity."""
    ids = sorted(g["req"] for g in sched)
    assert ids == list(range(meta["V"])), "each requirement must appear exactly once"
    for g in sched:
        assert 0 <= g["day"] < meta["days"] and 0 <= g["slot"] < meta["slots"]
        assert 0 <= g["room"] < meta["A"]
        weekly_in = reqs[g["req"]]["freq"] == "weekly"
        assert (g["freq"] == "weekly") == weekly_in, "periodicity must be preserved"


def evaluate(meta, reqs, sched):
    occ = {"lec": defaultdict(list), "grp": defaultdict(list), "room": defaultdict(list)}
    for g in sched:
        r = reqs[g["req"]]
        for w in WEEKS[g["freq"]]:
            occ["lec"][(r["lec"], w)].append((g["day"], g["slot"]))
            occ["room"][(g["room"], w)].append((g["day"], g["slot"]))
            for gr in r["groups"]:
                occ["grp"][(gr, w)].append((g["day"], g["slot"]))

    def conflicts(places):
        return sum(1 for a, b in combinations(places, 2) if a == b)

    def windows(places, day):
        occupied = {s for d, s in places if d == day}
        return 0 if not occupied else max(occupied) - min(occupied) + 1 - len(occupied)

    res = {"h1": 0.0, "h2": 0.0, "h3": 0.0, "s4": 0.0, "s5": 0.0,
           "conflict_pairs": 0, "lec_windows": 0, "grp_windows": 0}
    for kind, beta_h, beta_s, n_ent in (("lec", 150, 5, meta["L"]), ("grp", 100, 20, meta["G"]),
                                        ("room", 50, None, meta["A"])):
        hkey = {"lec": "h1", "grp": "h2", "room": "h3"}[kind]
        for e in range(n_ent):
            for w in (0, 1):
                places = occ[kind].get((e, w), [])
                c = conflicts(places)
                res["conflict_pairs"] += c
                res[hkey] += 0.5 * beta_h * c * c
                if beta_s is not None:
                    for d in range(meta["days"]):
                        win = windows(places, d)
                        res["s4" if kind == "lec" else "s5"] += 0.5 * beta_s * win * win
                        res["lec_windows" if kind == "lec" else "grp_windows"] += win
    res["total"] = res["h1"] + res["h2"] + res["h3"] + res["s4"] + res["s5"]
    return res


if __name__ == "__main__":
    meta, reqs = load_problem(sys.argv[1])
    sched = load_schedule(sys.argv[2])
    validate(meta, reqs, sched)
    print(evaluate(meta, reqs, sched))
