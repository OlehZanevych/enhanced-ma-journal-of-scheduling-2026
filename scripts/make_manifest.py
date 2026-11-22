#!/usr/bin/env python3
"""make_manifest.py — writes the experiment plan and provenance record.

Usage:
  make_manifest.py create <results_dir> <project_dir> <build_dir> <data_dir> \
                          <num_seeds> <max_iter> <jobs> <cxx> <cxxflags>
  make_manifest.py check  <results_dir> <project_dir> <build_dir> <data_dir>

create: writes <results_dir>/manifest.json (environment, parameters, SHA-256
        hashes of all sources, tests, scripts, data and the compiled solver)
        and <results_dir>/jobs.txt (all runs in a seeded random order).
check:  verifies that the solver sources, data and solver binary have the same
        hashes as recorded in the manifest (used before resuming); changed tests
        or scripts are reported but do not block resumption.
"""
import hashlib
import json
import platform
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

MAIN = [(v, m) for v in range(5) for m in range(3)]                  # 15 main configurations
ABLATION = [(v, m) for v in (3, 4) for m in (3, 4, 5)]               # fixed-rate ablation
JOB_ORDER_SEED = 20261122


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tracked_hashes(project, build, data):
    files = {}
    for folder in ("src", "tests", "scripts"):
        for p in sorted((project / folder).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                files[str(p.relative_to(project))] = sha(p)
    for p in sorted(Path(data).rglob("*.csv")):
        files["data/" + str(p.relative_to(data))] = sha(p)
    files["build/schedule (binary)"] = sha(Path(build) / "schedule")
    return files


def cmd(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return "n/a"


def environment(cxx):
    env = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "compiler": cmd([cxx, "--version"]).splitlines()[0] if cmd([cxx, "--version"]) else "n/a",
    }
    try:
        import numpy
        env["numpy"] = numpy.__version__
    except ImportError:
        env["numpy"] = "missing"
    if platform.system() == "Darwin":
        env["macos"] = cmd(["sw_vers", "-productVersion"])
        env["hw_model"] = cmd(["sysctl", "-n", "hw.model"])
        env["cpu"] = cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        env["cpu_cores"] = cmd(["sysctl", "-n", "hw.ncpu"])
        mem = cmd(["sysctl", "-n", "hw.memsize"])
        env["memory_gb"] = round(int(mem) / 2**30, 1) if mem.isdigit() else "n/a"
        env["power_source"] = cmd(["pmset", "-g", "batt"]).splitlines()[0] if cmd(["pmset", "-g", "batt"]) else "n/a"
    else:
        env["os_release"] = cmd(["sh", "-c", ". /etc/os-release && echo $PRETTY_NAME"])
        env["cpu"] = cmd(["sh", "-c", "lscpu | grep -i 'model name' | head -1"])
        env["cpu_cores"] = cmd(["getconf", "_NPROCESSORS_ONLN"])
        env["memory"] = cmd(["sh", "-c", "grep MemTotal /proc/meminfo"])
    return env


def git_info(project):
    return {"commit": cmd(["git", "-C", str(project), "rev-parse", "HEAD"]) or "n/a",
            "status_short": cmd(["git", "-C", str(project), "status", "--short", "--", "src", "tests",
                                 "scripts", "data", "CMakeLists.txt"]).splitlines()}


def create(results, project, build, data, num_seeds, max_iter, jobs, cxx, cxxflags):
    seeds = list(range(1000, 1000 + num_seeds))
    plan = [(v, m, s) for v, m in MAIN + ABLATION for s in seeds]
    random.Random(JOB_ORDER_SEED).shuffle(plan)
    (results / "jobs.txt").write_text("".join(f"{v} {m} {s}\n" for v, m, s in plan))
    manifest = {
        "study": {"seeds": seeds, "max_iter": max_iter, "parallel_jobs": jobs,
                  "configurations_main": MAIN, "configurations_ablation": ABLATION,
                  "n_runs": len(plan), "job_order": f"random shuffle, seed {JOB_ORDER_SEED}",
                  "cxx": cxx, "cxxflags": cxxflags},
        "environment": environment(cxx),
        "git": git_info(project),
        "sha256": tracked_hashes(project, build, data),
    }
    (results / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {results / 'manifest.json'} and {results / 'jobs.txt'} ({len(plan)} runs)")


def is_simulation_critical(key):
    """Files that determine the results of the runs: solver sources, input data and the
    compiled solver. Tests and scripts (runner, analysis) do not change run outputs."""
    return key.startswith("src/") or key.startswith("data/") or key.startswith("build/")


def check(results, project, build, data):
    m = json.loads((results / "manifest.json").read_text())
    now = tracked_hashes(project, build, data)
    diff = sorted(k for k in set(now) | set(m["sha256"]) if now.get(k) != m["sha256"].get(k))
    critical = [k for k in diff if is_simulation_critical(k)]
    tooling = [k for k in diff if not is_simulation_critical(k)]
    if tooling:
        print("note: tooling files changed since the study started (run outputs unaffected):")
        for k in tooling:
            print("   ", k)
    if critical:
        print("ERROR: solver sources, data or binary differ from the manifest of this results directory:")
        for k in critical:
            print("   ", k)
        sys.exit(1)
    print("manifest check passed: solver sources, data and solver binary are unchanged")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "create":
        r, p, b, d = map(Path, sys.argv[2:6])
        create(r, p, b, d, int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]), sys.argv[9], sys.argv[10])
    elif action == "check":
        check(*map(Path, sys.argv[2:6]))
    else:
        sys.exit("unknown action")
