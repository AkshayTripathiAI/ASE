"""Run every single-component ablation side by side.

    python experiments/ablation_suite.py [--seeds 10]
"""

import argparse

from _common import print_table, run_condition, save

KEYS = ["mean_reward", "adaptation", "perturbation_horizon", "context_decodability",
        "integration_proxy", "self_state_skill"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=800)
    a = ap.parse_args()
    seeds = range(a.seeds)
    conds = [run_condition("full", seeds, a.steps),
             run_condition("-recurrence", seeds, a.steps, recurrence=False),
             run_condition("-memory", seeds, a.steps, memory=False),
             run_condition("-valence", seeds, a.steps, valence=False),
             run_condition("-self_model", seeds, a.steps, self_model=False),
             run_condition("bare (all off)", seeds, a.steps, recurrence=False, memory=False,
                           valence=False, self_model=False)]
    print(f"\nAblation suite - {a.seeds} seeds x {a.steps} steps\n")
    print_table(conds, KEYS)
    save("ablation_suite", {"conditions": conds})


if __name__ == "__main__":
    main()
