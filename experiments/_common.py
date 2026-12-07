"""Shared helpers: multi-seed runs, mean +/- sd tables, JSON result logging."""

import json
import math
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ase.config import ASEConfig  # noqa: E402
from ase.runner import run  # noqa: E402
from evaluation.metrics import summarize  # noqa: E402

RESULTS_DIR = os.path.join(ROOT, "logs", "results")


def run_condition(name, seeds, steps, **overrides):
    rows = []
    for seed in seeds:
        cfg = ASEConfig(seed=seed, **overrides)
        rows.append(summarize(run(cfg, steps, persist=False), cfg.n_contexts))
    return {"name": name, "overrides": overrides, "runs": rows}


def agg(cond, key):
    vals = [r[key] for r in cond["runs"]]
    return statistics.fmean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def paired_diff(a, b, key):
    """Mean and sd of per-seed differences (a - b); same seed => same environment."""
    d = [x[key] - y[key] for x, y in zip(a["runs"], b["runs"])]
    m = statistics.fmean(d)
    sd = statistics.stdev(d) if len(d) > 1 else 0.0
    wins = sum(1 for v in d if v > 0)
    return m, sd, wins, len(d)


def print_table(conditions, keys):
    w = max(len(c["name"]) for c in conditions) + 2
    print("".ljust(w) + "".join(k[:20].rjust(22) for k in keys))
    for c in conditions:
        cells = []
        for k in keys:
            m, sd = agg(c, k)
            cells.append(f"{m:8.3f} +/- {sd:5.3f}".rjust(22))
        print(c["name"].ljust(w) + "".join(cells))


def sign_test_p(wins, n):
    """One-sided exact sign test: P(>= wins successes out of n | p = 0.5)."""
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def print_verdict(label, a, b, key, higher_is_support=True):
    """Paired-by-seed comparison. SUPPORTED: p < 0.05; TREND: p < 0.2; else NOT SUPPORTED."""
    m, sd, wins, n = paired_diff(a, b, key)
    if not higher_is_support:
        wins = n - wins
    p = sign_test_p(wins, n)
    status = "SUPPORTED" if p < 0.05 else ("TREND (inconclusive)" if p < 0.2 else "NOT SUPPORTED")
    print(f"  {label}: diff {key} = {m:+.3f} +/- {sd:.3f}, wins {wins}/{n}, sign-test p={p:.3f} -> {status}")
    return status


def save(experiment, payload):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    payload = dict(payload, experiment=experiment, timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"))
    path = os.path.join(RESULTS_DIR, f"{experiment}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved -> {os.path.relpath(path, ROOT)}")
