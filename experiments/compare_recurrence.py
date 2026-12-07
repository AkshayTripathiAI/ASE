"""Quick single-seed look at how a tiny state perturbation decays, with vs without recurrence.

    python experiments/compare_recurrence.py
"""

from _common import ASEConfig, run
from evaluation.metrics import perturbation_horizon


def bar(v, width=40):
    return "#" * max(0, min(width, int(round(v * width))))


def main():
    print("Perturbation decay |h_a - h_b| / eps over the next steps (1.0 = undiminished)\n")
    for name, rec in (("recurrent", True), ("feed-forward", False)):
        cfg = ASEConfig(seed=0, recurrence=rec)
        res = run(cfg, 400, persist=False)
        p = perturbation_horizon(res["core"], res["trace"])
        print(f"{name}: horizon = {p['horizon']:.1f} steps")
        for k in (0, 1, 2, 5, 10, 20, 40):
            if k < len(p["curve"]):
                print(f"  t+{k + 1:<3d} {p['curve'][k]:7.4f} {bar(p['curve'][k])}")
        print()


if __name__ == "__main__":
    main()
