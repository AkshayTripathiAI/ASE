"""H3: does memory create continuity that changes future behaviour?

Session 2 is always a fresh trajectory (new context order, new reward noise). Conditions:
  * continuous      - same agent resumes from session 1, SAME world (its memories are valid)
  * world-changed   - same agent resumes, but the world's arm mapping changed (memories mislead)
  * amnesic         - new agent, no history, episodic memory on
  * no-memory       - new agent, episodic memory disabled
Prediction if H3 holds: continuous > amnesic early in session 2, and world-changed < continuous
(i.e. history matters *because of what it contains*, not just because there is more of it).

    python experiments/memory_ablation.py [--seeds 10]
"""

import argparse
import os
import statistics
import tempfile

from _common import ASEConfig, print_verdict, run, save
from evaluation.metrics import mean_reward, optimal_rate, summarize

MODES = ("continuous", "world-changed", "amnesic", "no-memory")


def session2(seed, steps, mode, early_n):
    with tempfile.TemporaryDirectory() as d:
        cfg = ASEConfig(seed=seed, db_path=os.path.join(d, "mem.sqlite"),
                        memory=(mode != "no-memory"))
        if mode in ("continuous", "world-changed"):
            run(cfg, steps, env_seed=seed, world_seed=seed)
        world2 = seed + 50_000 if mode == "world-changed" else seed
        res = run(cfg, steps, env_seed=seed + 10_000, world_seed=world2)
    early = res["trace"][:early_n]
    s = summarize(res, cfg.n_contexts)
    s.update(early_reward=mean_reward(early), early_optimal=optimal_rate(early),
             resumed=res["resumed"])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--early", type=int, default=120, help="steps counted as 'early' in session 2")
    a = ap.parse_args()
    conds = {m: {"name": m, "runs": [session2(s, a.steps, m, a.early) for s in range(a.seeds)]}
             for m in MODES}
    print(f"\nMemory ablation - session-2 performance, {a.seeds} seeds\n")
    print(f"{'':16s}{f'early_optimal({a.early})':>22s}{'optimal_rate':>16s}{'mean_reward':>14s}")
    for c in conds.values():
        r = c["runs"]
        print(f"{c['name']:16s}{statistics.fmean(x['early_optimal'] for x in r):22.3f}"
              f"{statistics.fmean(x['optimal_rate'] for x in r):16.3f}"
              f"{statistics.fmean(x['mean_reward'] for x in r):14.3f}")
    print("\nVerdicts (paired by seed):")
    print_verdict("H3 history helps (same world)  ", conds["continuous"], conds["amnesic"], "early_optimal")
    print_verdict("H3 content matters (vs changed)", conds["continuous"], conds["world-changed"], "early_optimal")
    print_verdict("H3 episodic recall helps       ", conds["amnesic"], conds["no-memory"], "optimal_rate")
    save("memory_ablation", {"conditions": list(conds.values())})


if __name__ == "__main__":
    main()
