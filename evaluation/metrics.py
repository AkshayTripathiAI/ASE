"""Evaluation metrics. Each one measures a computational property, never experience.

perturbation_horizon  H1  How long does a tiny nudge to the internal state keep
                          influencing future states? (0 = no persistence)
lag1_autocorrelation  H1  How similar is the internal state to itself one step later?
context_decodability  H2/H3 Can the hidden context be read out of h *after the cue
                          is gone*? (requires the state to have held it)
integration_proxy     H2  How much better is the next state predicted by the whole
                          system than by its two halves in isolation?
                          A crude linear stand-in, NOT IIT's Phi.
self_model_skill      H4  1 - MSE(self-model) / MSE(persistence baseline); > 0 means
                          the agent predicts its own future state better than "no change".
adaptation_reward     H5  Mean reward in the first N steps after a context switch.
"""

import random
import statistics

from ase.linalg import lstsq, norm, scale, sub


def mean_reward(trace):
    return statistics.fmean(r["reward"] for r in trace) if trace else 0.0


def optimal_rate(trace):
    return statistics.fmean(1.0 if r["action"] == r["best_arm"] else 0.0 for r in trace)


def adaptation_reward(trace, window=10):
    """Rate of choosing the correct arm in the first `window` steps of each block (after the first)."""
    vals = [1.0 if r["action"] == r["best_arm"] else 0.0
            for r in trace if r["t"] >= window * 4 and r["t_in_block"] < window and r["t"] > 40]
    return statistics.fmean(vals) if vals else 0.0


def perturbation_horizon(core, trace, starts=10, horizon=60, eps=1e-3, threshold=0.01, seed=0):
    """Replay recorded inputs open-loop from `starts` points with a perturbed copy of h.

    Returns mean number of steps until the perturbation shrinks below `threshold` of its
    initial size, plus the mean decay curve.
    """
    rng = random.Random(seed)
    n = len(trace)
    horizon = min(horizon, n - 2)
    if horizon < 10:
        return {"horizon": float("nan"), "curve": []}
    idxs = [rng.randrange(1, n - horizon) for _ in range(starts)]
    horizons, curves = [], []
    for i in idxs:
        h_a = trace[i - 1]["h"]
        d = [rng.gauss(0, 1) for _ in h_a]
        d = scale(d, eps / norm(d))
        h_b = [a + b for a, b in zip(h_a, d)]
        curve, hit = [], horizon
        for k in range(horizon):
            rec = trace[i + k]
            h_a = core.step(h_a, rec["x"], rec["affect_in"])
            h_b = core.step(h_b, rec["x"], rec["affect_in"])
            ratio = norm(sub(h_a, h_b)) / eps
            curve.append(ratio)
            if ratio < threshold and hit == horizon:
                hit = k
        horizons.append(hit)
        curves.append(curve)
    mean_curve = [statistics.fmean(c[k] for c in curves) for k in range(horizon)]
    return {"horizon": statistics.fmean(horizons), "curve": mean_curve}


def lag1_autocorrelation(trace):
    hs = [r["h"] for r in trace]
    dims = len(hs[0])
    vals = []
    for j in range(dims):
        xs = [h[j] for h in hs]
        if statistics.pvariance(xs) < 1e-12:
            continue
        vals.append(statistics.correlation(xs[:-1], xs[1:]))
    return statistics.fmean(vals) if vals else 0.0


def _r2(xs, ys, w):
    preds = [[sum(x[i] * w[i][k] for i in range(len(x))) for k in range(len(ys[0]))] for x in xs]
    sse = sum((y[k] - p[k]) ** 2 for y, p in zip(ys, preds) for k in range(len(y)))
    means = [statistics.fmean(y[k] for y in ys) for k in range(len(ys[0]))]
    sst = sum((y[k] - means[k]) ** 2 for y in ys for k in range(len(y)))
    return 1.0 - sse / sst if sst > 0 else 0.0, sse


def integration_proxy(trace, ridge=1e-2):
    """(SSE_parts - SSE_whole) / SSE_parts for a linear one-step model of h. 0 = fully separable."""
    hs = [r["h"] for r in trace]
    half = len(hs[0]) // 2
    xs = [h + [1.0] for h in hs[:-1]]
    ys = hs[1:]
    _, sse_whole = _r2(xs, ys, lstsq(xs, ys, ridge))
    sse_parts = 0.0
    for lo, hi in ((0, half), (half, len(hs[0]))):
        xp = [h[lo:hi] + [1.0] for h in hs[:-1]]
        yp = [h[lo:hi] for h in hs[1:]]
        sse_parts += _r2(xp, yp, lstsq(xp, yp, ridge))[1]
    return (sse_parts - sse_whole) / sse_parts if sse_parts > 0 else 0.0


def context_decodability(trace, n_contexts, min_t_in_block=10, ridge=1e-2):
    """Held-out accuracy of a linear readout of the hidden context from h, using only
    steps where the cue has been gone for at least `min_t_in_block - cue_steps` steps."""
    rows = [r for r in trace if r["t_in_block"] >= min_t_in_block]
    if len(rows) < 40:
        return 0.0
    split = len(rows) // 2
    def onehot(c):
        v = [0.0] * n_contexts
        v[c] = 1.0
        return v
    xs = [r["h"] + [1.0] for r in rows[:split]]
    ys = [onehot(r["context"]) for r in rows[:split]]
    w = lstsq(xs, ys, ridge)
    correct = 0
    for r in rows[split:]:
        x = r["h"] + [1.0]
        scores = [sum(x[i] * w[i][k] for i in range(len(x))) for k in range(n_contexts)]
        correct += max(range(n_contexts), key=lambda k: scores[k]) == r["context"]
    return correct / (len(rows) - split)


def self_model_skill(trace, burn_in=0.5):
    """Skill vs persistence baseline, for valence forecast and for full-state forecast."""
    recs = [r for r in trace if r["self_pred"] is not None]
    recs = recs[int(len(recs) * burn_in):]
    if not recs:
        return {"valence_skill": 0.0, "state_skill": 0.0}
    def skill(sl):
        m = sum((r["self_actual"][i] - r["self_pred"][i]) ** 2 for r in recs for i in sl)
        b = sum((r["self_actual"][i] - r["self_baseline"][i]) ** 2 for r in recs for i in sl)
        return 1.0 - m / b if b > 0 else 0.0
    n = len(recs[0]["self_actual"])
    return {"valence_skill": skill(range(0, 2)), "state_skill": skill(range(2, n))}


def summarize(result, n_contexts):
    trace = result["trace"]
    sm = self_model_skill(trace)
    return {
        "steps": len(trace),
        "mean_reward": mean_reward(trace),
        "optimal_rate": optimal_rate(trace),
        "adaptation": adaptation_reward(trace),
        "perturbation_horizon": perturbation_horizon(result["core"], trace)["horizon"],
        "lag1_autocorr": lag1_autocorrelation(trace),
        "context_decodability": context_decodability(trace, n_contexts),
        "integration_proxy": integration_proxy(trace),
        "self_valence_skill": sm["valence_skill"],
        "self_state_skill": sm["state_skill"],
        "mean_valence": statistics.fmean(r["valence"] for r in trace),
        "halted": result["halted"],
    }
