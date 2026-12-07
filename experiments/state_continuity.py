"""H1 + H2: does internal state persist and integrate over time?

Compares the full recurrent architecture with a feed-forward control (recurrence off).
Prediction if H1/H2 hold: recurrent > feed-forward on perturbation horizon,
lag-1 autocorrelation, and context decodability after the cue has disappeared.

    python experiments/state_continuity.py [--seeds 10] [--steps 800]
"""

import argparse

from _common import print_table, print_verdict, run_condition, save

KEYS = ["perturbation_horizon", "lag1_autocorr", "context_decodability", "integration_proxy", "mean_reward"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=800)
    a = ap.parse_args()
    seeds = range(a.seeds)
    full = run_condition("recurrent (full)", seeds, a.steps)
    ff = run_condition("feed-forward", seeds, a.steps, recurrence=False)
    print(f"\nState continuity - {a.seeds} seeds x {a.steps} steps\n")
    print_table([full, ff], KEYS)
    print("\nVerdicts (paired by seed):")
    print_verdict("H1 persistence", full, ff, "perturbation_horizon")
    print_verdict("H1 continuity ", full, ff, "lag1_autocorr")
    print_verdict("H2 holds context", full, ff, "context_decodability")
    print_verdict("H2 integration", full, ff, "integration_proxy")
    print("\nReminder: persistence and integration are computational properties, not experience.")
    save("state_continuity", {"conditions": [full, ff]})


if __name__ == "__main__":
    main()
