"""H4: does a self-model let the agent forecast its own internal state better than chance?

Skill = 1 - MSE(self-model) / MSE("nothing changes" baseline), measured on the second
half of each run. Skill > 0 means the agent has learned something about its own dynamics.
Also checks the self-model across architectures: what is it modelling?

    python experiments/self_model_test.py [--seeds 10]
"""

import argparse

from _common import agg, print_table, print_verdict, run_condition, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=800)
    a = ap.parse_args()
    seeds = range(a.seeds)
    full = run_condition("self-model on", seeds, a.steps)
    off = run_condition("self-model off", seeds, a.steps, self_model=False)
    ff = run_condition("self-model on, feed-forward", seeds, a.steps, recurrence=False)
    print(f"\nSelf-model forecasting skill - {a.seeds} seeds\n")
    print_table([full, off, ff], ["self_valence_skill", "self_state_skill", "mean_reward"])
    print("\nVerdicts (paired by seed):")
    print_verdict("H4 forecasts own affect", full, off, "self_valence_skill")
    print_verdict("H4 forecasts own state ", full, off, "self_state_skill")
    m, _ = agg(full, "mean_reward")
    m_off, _ = agg(off, "mean_reward")
    print(f"  Behavioural effect of self-model: dreward = {m - m_off:+.3f} "
          "(v0.1 self-model is read-only: it monitors but does not steer behaviour)")
    save("self_model_test", {"conditions": [full, off, ff]})


if __name__ == "__main__":
    main()
