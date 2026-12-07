"""H5: do internal valence/arousal signals change behaviour usefully?

In v0.1 arousal (|RPE| average) raises exploration temperature and learning rate,
a "frustration -> change strategy" mechanism. Prediction if H5 holds: valence-on
adapts faster after a context switch than valence-off.

    python experiments/valence_test.py [--seeds 10]
"""

import argparse

from _common import print_table, print_verdict, run_condition, save

KEYS = ["adaptation", "optimal_rate", "mean_reward", "mean_valence"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=800)
    a = ap.parse_args()
    seeds = range(a.seeds)
    conds = [run_condition("valence on (gain 2.0)", seeds, a.steps),
             run_condition("valence on (gain 0.5)", seeds, a.steps, arousal_gain=0.5),
             run_condition("valence off", seeds, a.steps, valence=False)]
    print(f"\nValence / arousal - {a.seeds} seeds\n")
    print_table(conds, KEYS)
    print("\nVerdicts (paired by seed):")
    print_verdict("H5 faster adaptation (gain 2.0)", conds[0], conds[2], "adaptation")
    print_verdict("H5 faster adaptation (gain 0.5)", conds[1], conds[2], "adaptation")
    print_verdict("H5 overall reward   (gain 2.0)", conds[0], conds[2], "mean_reward")
    save("valence_test", {"conditions": conds})


if __name__ == "__main__":
    main()
