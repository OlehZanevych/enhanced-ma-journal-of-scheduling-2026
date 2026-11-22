#!/usr/bin/env python3
"""crosscheck_evaluator.py — compares the C++ evaluator (build/eval_schedule)
with the independent Python reference on random schedules of all five
instances (random week parities included).

Usage: python3 tests/crosscheck_evaluator.py [n_per_variant]   (from project root)
"""
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import reference_eval as ref  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
rng = random.Random(2026)
bad = 0
total = 0
for v in range(5):
    data = f"data/variant{v}"
    meta, reqs = ref.load_problem(data)
    for k in range(n):
        # mix of fully random and compressed schedules (few days/periods -> many conflicts and gaps)
        nd = meta["days"] if k % 2 == 0 else rng.randint(1, meta["days"])
        sched = []
        for r in range(meta["V"]):
            f = reqs[r]["freq"]
            if f != "weekly":
                f = rng.choice(["numerator", "denominator"])
            sched.append({"req": r, "day": rng.randrange(nd), "slot": rng.randrange(meta["slots"]),
                          "room": rng.randrange(meta["A"]), "freq": f})
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
            fh.write("req_id,day,slot,room,freq\n")
            for g in sched:
                fh.write(f"{g['req']},{g['day']},{g['slot']},{g['room']},{g['freq']}\n")
            path = fh.name
        out = subprocess.run(["build/eval_schedule", data, path], capture_output=True, text=True,
                             check=True).stdout.strip().split(",")
        os.unlink(path)
        cpp = [float(x) for x in out]
        r = ref.evaluate(meta, reqs, sched)
        py = [r["total"], r["h1"], r["h2"], r["h3"], r["s4"], r["s5"],
              r["conflict_pairs"], r["lec_windows"], r["grp_windows"]]
        total += 1
        if any(abs(a - b) > 1e-6 for a, b in zip(cpp, py)):
            bad += 1
            print("MISMATCH", v, k, cpp, py)
print(f"{total - bad}/{total} random schedules: C++ evaluator == Python reference")
sys.exit(1 if bad else 0)
